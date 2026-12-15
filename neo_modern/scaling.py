"""Unified low-rank scaling laws, fair baselines, LoRA+ grouping, and FP32/WiSE-FT merging."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ScalingRule = Literal["alpha_2r", "rslora", "fixed_alpha"]
ParameterizationMode = Literal["lora", "rslora", "fixed_alpha", "dora", "same_module_dense", "full"]


def compute_expected_scaling(
    rule: ScalingRule,
    rank: int,
    ref_rank: int = 64,
    ref_scaling: float = 2.0,
) -> float:
    """
    Compute the effective LoRA multiplier s(r) anchored so that s(ref_rank) == ref_scaling.

    - `alpha_2r`:    s(r) = s_0                (legacy lora_alpha = s_0 * r)
    - `rslora`:      s(r) = s_0 * sqrt(r_0/r)  (with use_rslora=True, lora_alpha = s_0 * sqrt(r_0))
    - `fixed_alpha`: s(r) = s_0 * (r_0 / r)    (with use_rslora=False, lora_alpha = s_0 * r_0)
    """
    if rank <= 0 or ref_rank <= 0:
        raise ValueError(f"rank ({rank}) and ref_rank ({ref_rank}) must be positive.")
    if rule == "alpha_2r":
        return float(ref_scaling)
    if rule == "rslora":
        return float(ref_scaling * math.sqrt(ref_rank / rank))
    if rule == "fixed_alpha":
        return float(ref_scaling * (ref_rank / rank))
    raise ValueError(f"Unknown scaling rule: {rule}")


def compute_lora_alpha(
    rule: ScalingRule,
    rank: int,
    ref_rank: int = 64,
    ref_scaling: float = 2.0,
) -> Tuple[float | int, bool]:
    """
    Return `(lora_alpha, use_rslora)` to pass to PEFT so actual multiplier equals `compute_expected_scaling`.
    """
    if rule == "alpha_2r":
        val = ref_scaling * rank
        use_rslora = False
    elif rule == "rslora":
        val = ref_scaling * math.sqrt(ref_rank)
        use_rslora = True
    elif rule == "fixed_alpha":
        val = ref_scaling * ref_rank
        use_rslora = False
    else:
        raise ValueError(f"Unknown scaling rule: {rule}")

    if abs(val - round(val)) < 1e-12:
        return int(round(val)), use_rslora
    return float(val), use_rslora


@dataclass
class LoRAScalingSpec:
    """Explicit, non-ambiguous LoRA scaling specification anchored at (ref_rank, ref_scaling)."""

    rule: ScalingRule = "alpha_2r"
    rank: int = 64
    ref_rank: int = 64
    ref_scaling: float = 2.0
    lora_dropout: float = 0.0
    use_dora: bool = False
    init_lora_weights: Optional[Union[bool, str]] = None
    target_modules: Union[str, List[str]] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    modules_to_save: Optional[List[str]] = None

    @property
    def expected_scaling(self) -> float:
        return compute_expected_scaling(self.rule, self.rank, self.ref_rank, self.ref_scaling)

    @property
    def lora_alpha(self) -> float | int:
        alpha, _ = compute_lora_alpha(self.rule, self.rank, self.ref_rank, self.ref_scaling)
        return alpha

    @property
    def use_rslora(self) -> bool:
        _, rslora = compute_lora_alpha(self.rule, self.rank, self.ref_rank, self.ref_scaling)
        return rslora

    def to_peft_kwargs(self) -> Dict[str, Any]:
        kw: Dict[str, Any] = {
            "r": self.rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
            "target_modules": self.target_modules,
            "modules_to_save": self.modules_to_save,
        }
        if self.init_lora_weights is not None:
            kw["init_lora_weights"] = self.init_lora_weights
        return kw


class StandaloneLoRALinear(nn.Module):
    """
    Pure-PyTorch LoRA Linear layer mirroring PEFT's exact initialization and scaling semantics.

    Useful both as a dependency-free reference implementation and for CPU invariant testing.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int,
        lora_alpha: float | int,
        use_rslora: bool = False,
        lora_dropout: float = 0.0,
        adapter_name: str = "default",
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {r}")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = {adapter_name: int(r)}
        self.lora_alpha = {adapter_name: float(lora_alpha)}
        self.use_rslora = {adapter_name: bool(use_rslora)}
        scale = float(lora_alpha) / math.sqrt(r) if use_rslora else float(lora_alpha) / float(r)
        self.scaling = {adapter_name: scale}
        self.active_adapter = adapter_name

        dev = base_layer.weight.device
        self.lora_A = nn.ModuleDict(
            {adapter_name: nn.Linear(self.in_features, r, bias=False, dtype=torch.float32, device=dev)}
        )
        self.lora_B = nn.ModuleDict(
            {adapter_name: nn.Linear(r, self.out_features, bias=False, dtype=torch.float32, device=dev)}
        )
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B[adapter_name].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        ad = self.active_adapter
        a_w = self.lora_A[ad].weight
        b_w = self.lora_B[ad].weight
        dropped = self.lora_dropout(x.to(a_w.dtype))
        delta = F.linear(F.linear(dropped, a_w), b_w) * self.scaling[ad]
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def delta_weight_fp32(self, adapter_name: Optional[str] = None) -> torch.Tensor:
        ad = adapter_name or self.active_adapter
        return compute_lora_delta_fp32(
            self.lora_A[ad].weight,
            self.lora_B[ad].weight,
            self.scaling[ad],
        )

    @torch.no_grad()
    def merge_fp32(self, lam: float = 1.0, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        w0 = self.base_layer.weight.detach().to(torch.float32)
        dw = self.delta_weight_fp32()
        merged = w0 + float(lam) * dw
        return merged.to(out_dtype or self.base_layer.weight.dtype)


def find_target_linear_names(
    model: nn.Module,
    exclude_names: Sequence[str] = ("lm_head", "embed_tokens", "wte", "embed_in"),
) -> List[str]:
    """Find all nn.Linear leaf module suffixes excluding embeddings/LM head."""
    names = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(ex in name for ex in exclude_names):
            names.add(name.split(".")[-1])
    return sorted(names)


def verify_lora_scaling(
    model: nn.Module,
    spec: LoRAScalingSpec,
    adapter_name: str = "default",
    atol: float = 1e-7,
) -> float:
    """Assert every LoRA layer's active multiplier matches `spec.expected_scaling` within `atol`."""
    expected = spec.expected_scaling
    checked = 0
    for name, mod in model.named_modules():
        scaling_attr = getattr(mod, "scaling", None)
        if isinstance(scaling_attr, dict) and adapter_name in scaling_attr:
            actual = float(scaling_attr[adapter_name])
            if abs(actual - expected) > atol:
                raise AssertionError(
                    f"LoRA scaling mismatch at {name!r}: actual={actual:.10f}, "
                    f"expected={expected:.10f} (rule={spec.rule}, r={spec.rank}, "
                    f"alpha={spec.lora_alpha}, use_rslora={spec.use_rslora})"
                )
            checked += 1
    if checked == 0:
        raise AssertionError(f"No LoRA modules with adapter {adapter_name!r} found in model.")
    return expected


def configure_same_module_dense_kd(
    model: nn.Module,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    train_bias: bool = False,
) -> Tuple[int, int]:
    """
    Freeze all parameters, then unfreeze ONLY the linear layers matching `target_modules`.

    Isolates the confounding variable of trainable module scope when comparing Dense-KD vs LoRA-KD.
    Returns `(trainable_param_count, total_param_count)`.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    target_set = set(target_modules)
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod_name.split(".")[-1] in target_set:
            mod.weight.requires_grad_(True)
            if train_bias and mod.bias is not None:
                mod.bias.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def configure_full_kd(model: nn.Module, freeze_embeddings: bool = False) -> Tuple[int, int]:
    """Configure Full-KD (optionally freezing input/output embeddings)."""
    for name, param in model.named_parameters():
        if freeze_embeddings and any(k in name for k in ("embed_tokens", "lm_head", "wte")):
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def compute_amplitude_matched_lr(
    rank: int,
    scaling: float,
    *,
    amplitude_match_power: float,
    ref_rank: int,
    ref_lr: float,
    ref_scaling: float = 2.0,
) -> float:
    """
    Compute amplitude-matched learning rate eta(r) = ref_lr * (ref_rank^gamma * ref_scaling) / (rank^gamma * scaling).
    Supports gamma in {0.0, 0.5, 1.0}.
    """
    if rank <= 0 or ref_rank <= 0 or scaling <= 0.0 or ref_scaling <= 0.0 or ref_lr <= 0.0:
        raise ValueError("rank, ref_rank, scaling, ref_scaling, and ref_lr must all be positive.")
    if float(amplitude_match_power) not in (0.0, 0.5, 1.0):
        raise ValueError(f"amplitude_match_power must be in {{0.0, 0.5, 1.0}}, got {amplitude_match_power}")
    gamma = float(amplitude_match_power)
    num = (float(ref_rank) ** gamma) * float(ref_scaling)
    den = (float(rank) ** gamma) * float(scaling)
    return float(ref_lr) * (num / den)


def compute_update_amplitude_metrics(
    rank: int,
    scaling: float,
    learning_rate: float,
) -> Dict[str, float]:
    """Compute exact step-size / update-amplitude invariants u0=s*eta, u05=sqrt(r)*s*eta, u1=r*s*eta."""
    r = float(max(rank, 1))
    s = float(scaling)
    eta = float(learning_rate)
    return {
        "effective_lr": eta,
        "u0_s_eta": s * eta,
        "u05_sqrtr_s_eta": math.sqrt(r) * s * eta,
        "u1_r_s_eta": r * s * eta,
    }


def resolve_scaling_spec(
    parameterization: ParameterizationMode,
    scaling_rule: Optional[ScalingRule] = None,
    *,
    lora_rank: int = 64,
    ref_rank: int = 64,
    ref_scaling: float = 2.0,
    lora_dropout: float = 0.0,
    init_lora_weights: Optional[Union[bool, str]] = None,
    target_modules: Optional[Union[str, List[str]]] = None,
    modules_to_save: Optional[List[str]] = None,
) -> Optional[LoRAScalingSpec]:
    """
    Resolve an unambiguous `LoRAScalingSpec` from `parameterization` and `scaling_rule`, rejecting conflicts.
    """
    if parameterization in ("full", "same_module_dense"):
        return None
    if parameterization == "rslora":
        if scaling_rule is not None and scaling_rule != "rslora":
            raise ValueError(f"Conflict: parameterization='rslora' vs scaling_rule={scaling_rule!r}.")
        rule: ScalingRule = "rslora"
    elif parameterization == "fixed_alpha":
        if scaling_rule is not None and scaling_rule != "fixed_alpha":
            raise ValueError(f"Conflict: parameterization='fixed_alpha' vs scaling_rule={scaling_rule!r}.")
        rule = "fixed_alpha"
    else:
        rule = scaling_rule or "alpha_2r"

    kwargs: Dict[str, Any] = {
        "rule": rule,
        "rank": lora_rank,
        "ref_rank": ref_rank,
        "ref_scaling": ref_scaling,
        "lora_dropout": lora_dropout,
        "use_dora": (parameterization == "dora"),
        "init_lora_weights": init_lora_weights,
        "modules_to_save": modules_to_save,
    }
    if target_modules is not None:
        kwargs["target_modules"] = target_modules
    return LoRAScalingSpec(**kwargs)


def apply_parameterization(
    model: nn.Module,
    mode: ParameterizationMode,
    spec: Optional[LoRAScalingSpec] = None,
    use_peft_if_available: bool = True,
    cast_lora_to_fp32: bool = True,
    target_modules: Optional[Sequence[str]] = None,
) -> nn.Module:
    """
    Apply LoRA/rsLoRA/fixed_alpha/DoRA, Same-Module Dense-KD, or Full-KD uniformly.

    When `use_peft_if_available=True` and `peft` is installed, wraps via `peft.get_peft_model` and
    asserts `verify_lora_scaling`. Otherwise wraps target `nn.Linear` layers with `StandaloneLoRALinear`.
    """
    if mode == "full":
        configure_full_kd(model)
        return model

    if mode == "same_module_dense":
        targets = (
            list(target_modules)
            if target_modules is not None
            else (
                spec.target_modules
                if (spec is not None and isinstance(spec.target_modules, list))
                else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
        )
        configure_same_module_dense_kd(model, targets)
        return model

    if spec is None:
        rule: ScalingRule = "rslora" if mode == "rslora" else ("fixed_alpha" if mode == "fixed_alpha" else "alpha_2r")
        spec = LoRAScalingSpec(rule=rule, use_dora=(mode == "dora"))

    if use_peft_if_available:
        try:
            from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

            peft_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, **spec.to_peft_kwargs())
            peft_model = get_peft_model(model, peft_cfg)
            if cast_lora_to_fp32:
                for p in peft_model.parameters():
                    if p.requires_grad:
                        p.data = p.data.to(torch.float32)
            verify_lora_scaling(peft_model, spec)
            return peft_model
        except ImportError:
            pass

    if spec.use_dora:
        raise ImportError("peft is required when use_dora=True and standalone DoRA is not enabled.")

    target_set = (
        set(spec.target_modules)
        if isinstance(spec.target_modules, (list, tuple, set))
        else set(find_target_linear_names(model))
    )
    for param in model.parameters():
        param.requires_grad_(False)

    # Replace matching leaf nn.Linear modules with StandaloneLoRALinear
    replacements: List[Tuple[nn.Module, str, StandaloneLoRALinear]] = []
    for parent_name, parent in model.named_modules():
        for child_name, child in parent.named_children():
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and child_name in target_set and "lm_head" not in full_name:
                wrapped = StandaloneLoRALinear(
                    base_layer=child,
                    r=spec.rank,
                    lora_alpha=spec.lora_alpha,
                    use_rslora=spec.use_rslora,
                    lora_dropout=spec.lora_dropout,
                )
                replacements.append((parent, child_name, wrapped))

    for parent, child_name, wrapped in replacements:
        setattr(parent, child_name, wrapped)

    verify_lora_scaling(model, spec)
    return model


def build_optimizer_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.0,
    loraplus_lr_ratio: Optional[float] = None,
    loraplus_lr_embedding: float = 1e-6,
) -> List[Dict[str, Any]]:
    """
    Build clean AdamW parameter groups supporting LoRA+ (lr_B = gamma * lr_A) without misclassifying 1D params.

    Fixes legacy LLaMA-Factory bug where `param.ndim == 1` (e.g., DoRA magnitude vectors, biases, norms)
    were lumped into `lora_b_nodecay` and multiplied by `loraplus_lr_ratio`.
    """
    no_decay_tokens = ("bias", "layernorm", "layer_norm", "rmsnorm", "rms_norm", ".norm.", "lora_magnitude_vector")

    def is_no_decay(name: str, param: nn.Parameter) -> bool:
        lname = name.lower()
        return param.ndim <= 1 or any(tok in lname for tok in no_decay_tokens)

    groups: Dict[Tuple[str, float, float], List[nn.Parameter]] = {}

    def add_param(tag: str, lr: float, wd: float, param: nn.Parameter) -> None:
        key = (tag, float(lr), float(wd))
        groups.setdefault(key, []).append(param)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if is_no_decay(name, param) else weight_decay
        if loraplus_lr_ratio is not None:
            if "lora_embedding_B" in name:
                add_param("lora_emb_b", loraplus_lr_embedding, wd, param)
            elif "lora_B" in name and param.ndim >= 2:
                add_param("lora_b", base_lr * loraplus_lr_ratio, wd, param)
            elif "lora_A" in name or "lora_embedding_A" in name:
                add_param("lora_a", base_lr, wd, param)
            else:
                add_param("other_trainable", base_lr, wd, param)
        else:
            add_param("decay" if wd > 0 else "no_decay", base_lr, wd, param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd, "group_name": tag}
        for (tag, lr, wd), params in groups.items()
        if params
    ]


@torch.no_grad()
def compute_lora_delta_fp32(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dora_magnitude: Optional[torch.Tensor] = None,
    base_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact FP32 weight increment Delta_W = s * (B @ A), with optional DoRA directional scaling."""
    delta = (lora_b.detach().to(torch.float32) @ lora_a.detach().to(torch.float32)) * float(scaling)
    if dora_magnitude is not None:
        if base_weight is None:
            raise ValueError("base_weight is required when dora_magnitude is provided.")
        w0 = base_weight.detach().to(torch.float32)
        adapted = w0 + delta
        row_norm = adapted.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        mag = dora_magnitude.detach().to(torch.float32).view(-1, 1)
        return (mag / row_norm) * adapted - w0
    return delta


@torch.no_grad()
def extract_lora_deltas_fp32(
    model: nn.Module,
    adapter_name: str = "default",
    base_state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Extract `(deltas_fp32, extra_tuned_fp32)` from StandaloneLoRALinear or PEFT LoraLayer modules.

    Handles `_orig_mod.` (torch.compile), `fan_in_fan_out` transposition, LoRA biases, and `modules_to_save`.
    If `base_state_dict` is provided, keys are validated against it to prevent silent prefix mismatches.
    """
    deltas: Dict[str, torch.Tensor] = {}
    tuned: Dict[str, torch.Tensor] = {}

    def _clean_key(mod_name: str) -> str:
        clean = mod_name
        if clean.startswith("_orig_mod."):
            clean = clean[len("_orig_mod.") :]
        for prefix in ("base_model.model.", "base_model."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                break
        return clean

    for mod_name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling"):
            lora_a_dict = getattr(mod, "lora_A")
            lora_b_dict = getattr(mod, "lora_B")
            scaling_dict = getattr(mod, "scaling")
            if adapter_name not in lora_a_dict or adapter_name not in lora_b_dict:
                continue
            base_layer = getattr(mod, "base_layer", mod)
            base_w = getattr(base_layer, "weight", None)
            mag_dict = getattr(mod, "lora_magnitude_vector", None)
            dora_mag = mag_dict[adapter_name].weight if (mag_dict and adapter_name in mag_dict) else None
            delta = compute_lora_delta_fp32(
                lora_a_dict[adapter_name].weight,
                lora_b_dict[adapter_name].weight,
                float(scaling_dict[adapter_name]),
                dora_magnitude=dora_mag,
                base_weight=base_w,
            )
            if getattr(mod, "fan_in_fan_out", False):
                delta = delta.T
            clean_name = _clean_key(mod_name)
            w_key = f"{clean_name}.weight" if clean_name else "weight"
            if base_state_dict is not None and w_key in base_state_dict and base_w is not None:
                orig_w = base_state_dict[w_key].detach().to(device=delta.device, dtype=torch.float32)
                cur_base_w = base_w.detach().to(device=delta.device, dtype=torch.float32)
                if getattr(mod, "fan_in_fan_out", False):
                    cur_base_w = cur_base_w.T
                # Account for residual-mutating initializations (e.g., PiSSA / OLoRA where W_base = W_0 - s * B_0 A_0)
                if not torch.allclose(cur_base_w, orig_w, atol=1e-3, rtol=1e-3):
                    delta = (cur_base_w - orig_w) + delta
            deltas[w_key] = delta
            if getattr(lora_b_dict[adapter_name], "bias", None) is not None:
                b_key = f"{clean_name}.bias" if clean_name else "bias"
                deltas[b_key] = lora_b_dict[adapter_name].bias.detach().to(torch.float32)

        # Capture PEFT modules_to_save weights
        mts = getattr(mod, "modules_to_save", None)
        if mts is not None and hasattr(mts, "__contains__") and adapter_name in mts:
            clean_name = _clean_key(mod_name)
            for pname, pval in mts[adapter_name].named_parameters():
                full_key = f"{clean_name}.{pname}" if clean_name else pname
                tuned[full_key] = pval.detach().to(torch.float32)

    if base_state_dict is not None:
        for d_dict in (deltas, tuned):
            missing = set(d_dict.keys()) - set(base_state_dict.keys())
            if missing:
                raise KeyError(f"Extracted delta/tuned keys do not exist in base_state_dict: {sorted(missing)}")
            for k, v in d_dict.items():
                if v.shape != base_state_dict[k].shape:
                    raise ValueError(f"Shape mismatch for {k}: {v.shape} vs base {base_state_dict[k].shape}")

    return deltas, tuned


@torch.no_grad()
def wise_ft_merge_state_dict(
    base_state_dict: Dict[str, torch.Tensor],
    delta_or_tuned_state_dict: Dict[str, torch.Tensor],
    lam: float = 1.0,
    is_delta: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    extra_tuned_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    strict_keys: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Compute W_export = out_dtype(fp32(W_0) + lam * fp32(Delta_W)) without low-precision accumulation loss.
    """
    if strict_keys:
        missing = set(delta_or_tuned_state_dict.keys()) - set(base_state_dict.keys())
        if missing:
            raise KeyError(f"Unmatched keys in delta_or_tuned_state_dict: {sorted(missing)}")
        if extra_tuned_state_dict:
            missing_ex = set(extra_tuned_state_dict.keys()) - set(base_state_dict.keys())
            if missing_ex:
                raise KeyError(f"Unmatched keys in extra_tuned_state_dict: {sorted(missing_ex)}")

    merged: Dict[str, torch.Tensor] = {}
    lam_f = float(lam)
    for k, w0 in base_state_dict.items():
        if not torch.is_floating_point(w0):
            merged[k] = w0.clone()
            continue
        w0_f32 = w0.detach().to(torch.float32)
        if k in delta_or_tuned_state_dict:
            other_f32 = delta_or_tuned_state_dict[k].detach().to(torch.float32).to(w0_f32.device)
            if other_f32.shape != w0_f32.shape:
                raise ValueError(f"Shape mismatch on key {k}: {other_f32.shape} vs {w0_f32.shape}")
            dw_f32 = other_f32 if is_delta else (other_f32 - w0_f32)
            out_f32 = w0_f32 + lam_f * dw_f32
        elif extra_tuned_state_dict is not None and k in extra_tuned_state_dict:
            ex_f32 = extra_tuned_state_dict[k].detach().to(torch.float32).to(w0_f32.device)
            if ex_f32.shape != w0_f32.shape:
                raise ValueError(f"Shape mismatch on extra key {k}: {ex_f32.shape} vs {w0_f32.shape}")
            out_f32 = w0_f32 + lam_f * (ex_f32 - w0_f32)
        else:
            out_f32 = w0_f32
        merged[k] = out_f32.to(out_dtype)
    return merged


@torch.no_grad()
def export_wise_ft_model(
    base_model: nn.Module,
    export_dir: str | Path,
    *,
    delta_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    tuned_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    extra_tuned_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    lam: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
    tokenizer: Any = None,
) -> Path:
    """
    Merge deltas in FP32 with WiSE-FT coefficient `lam`, cast once to `out_dtype`, and save HuggingFace checkpoint.
    """
    if (delta_state_dict is None) == (tuned_state_dict is None):
        raise ValueError("Provide exactly one of `delta_state_dict` or `tuned_state_dict`.")

    out_path = Path(export_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_sd = base_model.state_dict()
    if delta_state_dict is not None:
        merged_sd = wise_ft_merge_state_dict(
            base_sd,
            delta_state_dict,
            lam=lam,
            is_delta=True,
            out_dtype=out_dtype,
            extra_tuned_state_dict=extra_tuned_state_dict,
            strict_keys=True,
        )
    else:
        assert tuned_state_dict is not None
        merged_sd = wise_ft_merge_state_dict(
            base_sd,
            tuned_state_dict,
            lam=lam,
            is_delta=False,
            out_dtype=out_dtype,
            extra_tuned_state_dict=extra_tuned_state_dict,
            strict_keys=True,
        )

    if hasattr(base_model, "save_pretrained"):
        if hasattr(base_model, "config"):
            base_model.config.dtype = out_dtype
            base_model.config.torch_dtype = out_dtype
            base_model.config.use_cache = True
        base_model.save_pretrained(str(out_path), state_dict=merged_sd, safe_serialization=True)
    else:
        from safetensors.torch import save_file

        save_file(merged_sd, str(out_path / "model.safetensors"))

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_path))
    return out_path
