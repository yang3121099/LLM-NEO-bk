"""SCOPE-10: Zero-Tuning 10-Step Spectral, Schedule-Invariant `(u_1, u_{1/2})`, Intruder, & `G_beta` Predictor.

Remediates Round-2 `Opus 5.5` (`P1 #3`) and `Astra` (`P0 #2`, `P1 #4`) findings:
  1. Uses explicit `is None` lookup on `base_weights_by_module` (eliminating multi-element `Tensor` boolean `RuntimeError`).
  2. Calls locked `neo_modern.probes.compute_weight_delta_spectrum(dw, w0, top_k=16, base_compare_k=None,
     intruder_cos_threshold=0.5)` directly so `Demo-1` intruder counts compare top-16 singular vectors of
     `W_0 + Delta_W` against ALL singular vectors of `W_0`, matching `Addendum 4 §2.1` (`P2-W1..W3`) verbatim!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..probes import compute_weight_delta_spectrum

SCOPE10_DIVERGENCES: Tuple[str, ...] = ("fkl", "jsd", "skl", "rkl", "seqkd")


@dataclass(frozen=True)
class MatrixSpectralInvariants:
    """Scale-invariant spectral summary of a 2D weight delta or gradient matrix."""

    sigma_1: float
    frob_norm: float
    nuclear_norm: float
    k_1_stable_rank: float
    k_half_effective_rank: float
    spectral_u1_ratio: float
    spectral_uhalf_ratio: float
    nominal_rank: int


def compute_addendum4_schedule_invariants(
    *,
    lora_rank: int,
    scaling: float,
    learning_rate: float,
    steps: int = 625,
    ref_rank: int = 16,
    ref_scaling: float = 2.0,
    ref_lr: float = 2e-5,
    ref_steps: int = 625,
) -> Dict[str, float]:
    """Compute exact `Addendum 4 §2` schedule coordinates `(u_1, u_{1/2})` normalized to `(1.0, 1.0)` at `r=16, lr=2e-5`."""
    if lora_rank <= 0 or ref_rank <= 0 or steps <= 0 or ref_steps <= 0:
        raise ValueError("Ranks and step counts must be positive integers.")
    if learning_rate < 0.0 or ref_lr <= 0.0 or scaling < 0.0 or ref_scaling <= 0.0:
        raise ValueError("Learning rates and scaling factors must be positive.")
    num_common = abs(float(scaling)) * float(learning_rate) * float(steps)
    den_common = abs(float(ref_scaling)) * float(ref_lr) * float(ref_steps)
    u1 = (float(lora_rank) * num_common) / (float(ref_rank) * den_common)
    uhalf = (math.sqrt(float(lora_rank)) * num_common) / (math.sqrt(float(ref_rank)) * den_common)
    return {"u_1_schedule": u1, "u_half_schedule": uhalf}


def compute_singular_invariants_from_sv(
    singular_values: torch.Tensor,
    *,
    nominal_rank: int,
) -> MatrixSpectralInvariants:
    """Compute `(sigma_1, ||.||_F, ||.||_*, k_1, k_{1/2})` using scale-invariant `sv / sigma_1` normalization."""
    if nominal_rank <= 0:
        raise ValueError(f"nominal_rank must be >= 1, got {nominal_rank}")
    sv_raw = singular_values.detach().to(torch.float64)
    if not bool(torch.isfinite(sv_raw).all().item()):
        raise ValueError("singular_values contains non-finite (NaN/Inf) entries!")
    sv = sv_raw.clamp_min(0.0)
    if sv.numel() == 0:
        return MatrixSpectralInvariants(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(nominal_rank))
    sv_sorted = torch.sort(sv, descending=True).values
    sig1 = float(sv_sorted[0].item())
    if sig1 == 0.0:
        return MatrixSpectralInvariants(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(nominal_rank))

    ratios = sv_sorted / sig1
    k1 = float((ratios * ratios).sum().item())
    sum_ratios = float(ratios.sum().item())
    khalf = (sum_ratios * sum_ratios) / k1
    frob = sig1 * math.sqrt(k1)
    nuc = sig1 * sum_ratios
    r_f = float(nominal_rank)
    return MatrixSpectralInvariants(
        sigma_1=sig1,
        frob_norm=frob,
        nuclear_norm=nuc,
        k_1_stable_rank=k1,
        k_half_effective_rank=khalf,
        spectral_u1_ratio=min(max(k1 / r_f, 0.0), 1.0),
        spectral_uhalf_ratio=min(max(khalf / r_f, 0.0), 1.0),
        nominal_rank=int(nominal_rank),
    )


@torch.no_grad()
def compute_lora_pair_singular_values_exact(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    *,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Exact non-zero singular values of `scaling * (B @ A)` via reduced QR and `r x r` SVD."""
    if lora_b.ndim != 2 or lora_a.ndim != 2:
        raise ValueError(f"Expected 2D (B, A), got {lora_b.shape} and {lora_a.shape}")
    if lora_b.size(1) != lora_a.size(0):
        raise ValueError(f"Inner LoRA rank mismatch: B={lora_b.shape} vs A={lora_a.shape}")
    if not (bool(torch.isfinite(lora_b).all().item()) and bool(torch.isfinite(lora_a).all().item())):
        raise ValueError("Non-finite weights in LoRA (B, A) pair!")
    r = int(lora_b.size(1))
    if r == 0 or lora_b.numel() == 0 or lora_a.numel() == 0:
        return torch.zeros((0,), dtype=torch.float64)
    b64 = lora_b.detach().to(device="cpu", dtype=torch.float64)
    a64 = lora_a.detach().to(device="cpu", dtype=torch.float64)
    scale_b = float(b64.abs().max().item())
    scale_a = float(a64.abs().max().item())
    if scale_b == 0.0 or scale_a == 0.0 or float(scaling) == 0.0:
        return torch.zeros((r,), dtype=torch.float64)
    _, r_b = torch.linalg.qr(b64 / scale_b, mode="reduced")
    _, r_a = torch.linalg.qr((a64 / scale_a).T, mode="reduced")
    core = r_b @ r_a.T
    sv = torch.linalg.svdvals(core) * (abs(float(scaling)) * scale_b * scale_a)
    return sv


@torch.no_grad()
def compute_lora_intruder_count_against_base(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    base_weight: torch.Tensor,
    *,
    cached_base_u0: Optional[torch.Tensor] = None,
    scaling: float = 2.0,
    top_k: int = 16,
    cosine_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Exact match to locked `neo_modern.probes.compute_weight_delta_spectrum` (`Opus R2-P1 #3` &
    `Astra R2-P1 #4`), optionally reusing pre-computed `U_0` (`torch.linalg.svd(W_0, full_matrices=False)[0]`)
    across all 20 `Batch 2D.1` adapters so `W_0` SVD is computed only ONCE per layer (`Opus Note #27` 20x speedup!).
    """
    if base_weight.ndim != 2 or lora_b.size(0) != base_weight.size(0) or lora_a.size(1) != base_weight.size(1):
        raise ValueError(
            f"Shape mismatch: B={lora_b.shape}, A={lora_a.shape} vs base_weight={base_weight.shape}"
        )
    dw = float(scaling) * (
        lora_b.detach().to(device="cpu", dtype=torch.float32)
        @ lora_a.detach().to(device="cpu", dtype=torch.float32)
    )
    w0 = base_weight.detach().to(device="cpu", dtype=torch.float32)
    if cached_base_u0 is None:
        stats = compute_weight_delta_spectrum(
            dw,
            w0,
            top_k=int(top_k),
            base_compare_k=None,
            intruder_cos_threshold=float(cosine_threshold),
        )
        return {
            "intruder_count": int(stats.intruder_count or 0),
            "intruder_min_max_cos": float(stats.intruder_min_max_cos or 0.0),
            "intruder_mean_max_cos": float(stats.intruder_mean_max_cos or 0.0),
            "top_base_subspace_energy_ratio": float(stats.top_base_subspace_energy_ratio or 0.0),
        }

    # Algebraically identical fast path reusing pre-cached full `U_0` of `W_0` (`probes.py:585-600` verbatim!)
    u0 = cached_base_u0.to(device="cpu", dtype=torch.float32)
    frob_sq = float((dw * dw).sum().item())
    k_eff = min(int(top_k), u0.size(1))
    u0_k = u0[:, :k_eff]
    proj_energy = float(((u0_k.T @ dw) ** 2).sum().item())
    subspace_ratio = proj_energy / (frob_sq + 1e-12) if frob_sq > 1e-12 else 0.0
    u1, _, _ = torch.linalg.svd(w0 + dw, full_matrices=False)
    u1_k = u1[:, :k_eff]
    max_cos = torch.abs(u1_k.T @ u0).max(dim=1).values
    return {
        "intruder_count": int((max_cos < float(cosine_threshold)).sum().item()),
        "intruder_min_max_cos": float(max_cos.min().item()),
        "intruder_mean_max_cos": float(max_cos.mean().item()),
        "top_base_subspace_energy_ratio": subspace_ratio,
    }


def _should_audit_base_intruder_layer(module_prefix: str) -> bool:
    """Select `o_proj` and `down_proj` every 4th transformer layer (`0, 4, 8, ...`) per `Addendum 4 §2.1`."""
    if not (module_prefix.endswith("o_proj") or module_prefix.endswith("down_proj")):
        return False
    m = re.search(r"layers\.([0-9]+)\.", module_prefix)
    return True if m is None else (int(m.group(1)) % 4 == 0)


@torch.no_grad()
def analyze_lora_state_dict_spectrum(
    state_dict: Mapping[str, torch.Tensor],
    *,
    lora_alpha: Optional[float] = None,
    scaling_override: Optional[float] = None,
    learning_rate: Optional[float] = None,
    steps: int = 625,
    base_weights_by_module: Optional[Mapping[str, torch.Tensor]] = None,
    cached_base_u0_by_module: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Compute layerwise/aggregate spectral invariants, schedule `(u_1, u_{1/2})`, and exact `probes.py` intruder count."""
    a_keys: Dict[str, torch.Tensor] = {}
    b_keys: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v) or v.ndim != 2:
            continue
        if ".lora_A." in k or k.endswith("lora_A.weight"):
            prefix = k.split(".lora_A")[0]
            a_keys[prefix] = v
        elif ".lora_B." in k or k.endswith("lora_B.weight"):
            prefix = k.split(".lora_B")[0]
            b_keys[prefix] = v

    matched = sorted(set(a_keys.keys()) & set(b_keys.keys()))
    if not matched:
        raise ValueError("No matching (lora_A, lora_B) weight pairs found in state_dict!")

    per_layer: List[Dict[str, Any]] = []
    total_intruders = 0
    audited_intruder_layers = 0
    sc_used = 2.0

    for pref in matched:
        wa = a_keys[pref]
        wb = b_keys[pref]
        r = int(wa.size(0))
        if scaling_override is not None:
            sc_used = float(scaling_override)
        elif lora_alpha is not None:
            sc_used = float(lora_alpha) / float(max(r, 1))
        else:
            sc_used = 2.0
        sv = compute_lora_pair_singular_values_exact(wb, wa, scaling=sc_used)
        inv = compute_singular_invariants_from_sv(sv, nominal_rank=r)
        row = asdict(inv)
        row["module"] = pref

        if base_weights_by_module is not None and _should_audit_base_intruder_layer(pref):
            cand_key = pref.replace("base_model.model.", "") + ".weight"
            # Explicit `is None` lookup (`Astra R2-P0 #2` fix: never evaluates `bool(Tensor)`!)
            w0 = base_weights_by_module.get(pref)
            lookup_k = pref
            if w0 is None:
                w0 = base_weights_by_module.get(cand_key)
                lookup_k = cand_key
            if w0 is not None:
                u0_cached = None
                if cached_base_u0_by_module is not None:
                    u0_cached = cached_base_u0_by_module.get(lookup_k)
                    if u0_cached is None:
                        u0_cached = torch.linalg.svd(w0.detach().to(device="cpu", dtype=torch.float32), full_matrices=False)[0]
                        cached_base_u0_by_module[lookup_k] = u0_cached
                intr = compute_lora_intruder_count_against_base(wb, wa, w0, cached_base_u0=u0_cached, scaling=sc_used)
                row["intruder_count"] = intr["intruder_count"]
                row["intruder_min_max_cos"] = intr["intruder_min_max_cos"]
                total_intruders += int(intr["intruder_count"])
                audited_intruder_layers += 1

        per_layer.append(row)

    n_l = float(len(per_layer))
    nominal_r = int(per_layer[0]["nominal_rank"])
    out: Dict[str, Any] = {
        "num_lora_modules": len(per_layer),
        "nominal_rank": nominal_r,
        "scaling_factor": sc_used,
        "mean_sigma_1": sum(x["sigma_1"] for x in per_layer) / n_l,
        "max_sigma_1": max(x["sigma_1"] for x in per_layer),
        "mean_frob_norm": sum(x["frob_norm"] for x in per_layer) / n_l,
        "mean_k_1_stable_rank": sum(x["k_1_stable_rank"] for x in per_layer) / n_l,
        "mean_k_half_effective_rank": sum(x["k_half_effective_rank"] for x in per_layer) / n_l,
        "mean_spectral_u1_ratio": sum(x["spectral_u1_ratio"] for x in per_layer) / n_l,
        "mean_spectral_uhalf_ratio": sum(x["spectral_uhalf_ratio"] for x in per_layer) / n_l,
        "per_layer": per_layer,
    }
    if learning_rate is not None and learning_rate > 0.0:
        out.update(
            compute_addendum4_schedule_invariants(
                lora_rank=nominal_r,
                scaling=sc_used,
                learning_rate=learning_rate,
                steps=steps,
            )
        )
    if audited_intruder_layers > 0:
        out["total_intruder_count"] = total_intruders
        out["audited_intruder_layers"] = audited_intruder_layers
        out["mean_intruders_per_audited_layer"] = total_intruders / float(audited_intruder_layers)
    return out


def load_safetensors_or_pt_state(path: str | Path) -> Dict[str, torch.Tensor]:
    """Load `adapter_weights.safetensors` (or `.bin`/`.pt`) on CPU without loading any base model."""
    p = Path(path)
    if p.is_dir():
        for cand in ("adapter_weights.safetensors", "adapter_model.safetensors", "adapter_model.bin"):
            if (p / cand).is_file():
                p = p / cand
                break
    if not p.is_file():
        raise FileNotFoundError(f"Adapter weight file not found: {path}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(p), device="cpu")
    obj = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict state_dict in {p}, got {type(obj)}")
    return obj


@torch.no_grad()
def compute_gate_closed_mass(
    teacher_logits: torch.Tensor,
    student_orig_logits: torch.Tensor,
    *,
    skew_beta: float = 0.1,
    valid_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> float:
    """Compute pre-training `gate_closed_mass` (`G_beta`) with empty-input and finiteness guards."""
    if not (0.0 < float(skew_beta) < 1.0):
        raise ValueError(f"skew_beta must be in (0, 1), got {skew_beta}")
    if teacher_logits.shape != student_orig_logits.shape:
        raise ValueError(f"Logits shape mismatch: {teacher_logits.shape} vs {student_orig_logits.shape}")
    if teacher_logits.numel() == 0 or teacher_logits.size(-1) == 0:
        return 0.0
    if not (bool(torch.isfinite(teacher_logits).all().item()) and bool(torch.isfinite(student_orig_logits).all().item())):
        raise ValueError("Non-finite logits passed to compute_gate_closed_mass!")

    log_p = F.log_softmax(teacher_logits.float(), dim=-1)
    log_q0 = F.log_softmax(student_orig_logits.float(), dim=-1)
    log_thresh = math.log((1.0 - float(skew_beta)) / float(skew_beta))

    gated = (log_p - log_q0.clamp(min=math.log(eps))) > log_thresh
    p = log_p.exp()
    per_tok_mass = torch.where(gated, p, torch.zeros_like(p)).sum(dim=-1)

    if valid_mask is not None:
        vm = valid_mask.to(device=per_tok_mass.device, dtype=torch.bool)
        if not bool(vm.any().item()):
            return 0.0
        return float(per_tok_mass[vm].mean().item())
    return float(per_tok_mass.mean().item())


def predict_scope10_gamma_star(
    k_1_gradient_rank: float,
    *,
    target_high_rank: int = 64,
) -> float:
    """Zero-tuning rank-scaling exponent prediction `gamma_star in [0.5, 1.0]`."""
    if target_high_rank <= 0:
        raise ValueError(f"target_high_rank must be >= 1, got {target_high_rank}")
    if not math.isfinite(k_1_gradient_rank) or k_1_gradient_rank <= 0.0:
        raise ValueError(f"k_1_gradient_rank must be finite and > 0 (got {k_1_gradient_rank!r}); refusing silent gamma*=1!")
    util = min(max(float(k_1_gradient_rank) / float(target_high_rank), 0.0), 1.0)
    return float(1.0 - 0.5 * util)


@torch.no_grad()
def compute_logit_gradient_matrix_for_divergence(
    hidden_states: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    divergence: str,
    skew_beta: float = 0.1,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute exact per-batch readout gradient proxy `G = (dL / dz_S)^T @ H` (`[V, D]`) in FP32."""
    div_name = str(divergence).lower().strip()
    if div_name not in SCOPE10_DIVERGENCES:
        raise ValueError(f"Unsupported SCOPE-10 divergence {divergence!r}; expected one of {SCOPE10_DIVERGENCES}")

    h_shift = hidden_states[:, :-1, :].float()
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float()
    y_shift = labels[:, 1:].long()

    coords = torch.nonzero(y_shift.ne(ignore_index), as_tuple=False)
    if int(coords.size(0)) == 0:
        return torch.zeros((s_shift.size(-1), h_shift.size(-1)), dtype=torch.float32, device=s_shift.device)

    h_v = h_shift[coords[:, 0], coords[:, 1], :]
    z_s = s_shift[coords[:, 0], coords[:, 1], :].detach().requires_grad_(True)
    z_t = t_shift[coords[:, 0], coords[:, 1], :].detach()
    y_v = y_shift[coords[:, 0], coords[:, 1]]

    with torch.enable_grad():
        if div_name == "seqkd":
            loss = F.cross_entropy(z_s, y_v, reduction="mean")
        else:
            from ..losses import _compute_token_divergence

            obj = "jsd" if div_name == "jsd" else div_name
            log_q = F.log_softmax(z_s, dim=-1)
            log_p = F.log_softmax(z_t, dim=-1)
            loss = _compute_token_divergence(log_q, log_p, objective=obj, skew_beta=skew_beta).mean()
        (grad_z,) = torch.autograd.grad(loss, z_s, retain_graph=False, create_graph=False)

    return grad_z.detach().T @ h_v


def summarize_scope10_gradient_accumulators(
    grad_matrices_by_div: Mapping[str, Sequence[torch.Tensor]],
    *,
    probe_rank: int = 16,
    target_high_rank: int = 64,
    gate_closed_mass_beta01: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate accumulated gradient matrices across `fkl`, `jsd`, `skl`, `rkl`, `seqkd`."""
    by_div: Dict[str, Dict[str, Any]] = {}
    for div_name, mats in grad_matrices_by_div.items():
        if not mats:
            continue
        mean_k1 = 0.0
        mean_kh = 0.0
        mean_u1 = 0.0
        mean_uh = 0.0
        valid_m = 0
        for g in mats:
            g64 = g.detach().to(device="cpu", dtype=torch.float64)
            sv = torch.linalg.svdvals(g64)
            inv = compute_singular_invariants_from_sv(sv, nominal_rank=probe_rank)
            if inv.k_1_stable_rank <= 0.0:
                continue
            valid_m += 1
            mean_k1 += inv.k_1_stable_rank
            mean_kh += inv.k_half_effective_rank
            mean_u1 += inv.spectral_u1_ratio
            mean_uh += inv.spectral_uhalf_ratio
        if valid_m == 0:
            raise ValueError(f"All gradient matrices for divergence={div_name!r} were identically zero!")
        m_n = float(valid_m)
        k1_avg = mean_k1 / m_n
        kh_avg = mean_kh / m_n
        by_div[div_name] = {
            "num_modules": valid_m,
            "k_1_stable_rank": k1_avg,
            "k_half_effective_rank": kh_avg,
            "spectral_u1_at_probe_rank": mean_u1 / m_n,
            "spectral_uhalf_at_probe_rank": mean_uh / m_n,
            "predicted_gamma_star": predict_scope10_gamma_star(k1_avg, target_high_rank=target_high_rank),
        }

    out: Dict[str, Any] = {
        "probe_rank": int(probe_rank),
        "target_high_rank": int(target_high_rank),
        "gate_closed_mass_G_beta01": gate_closed_mass_beta01,
        "by_divergence": by_div,
    }
    if "fkl" in by_div and "rkl" in by_div:
        out["gamma_star_fkl_lt_rkl"] = bool(
            by_div["fkl"]["predicted_gamma_star"] < by_div["rkl"]["predicted_gamma_star"]
        )
    if all(d in by_div for d in ("fkl", "jsd", "skl")):
        out["jsd_between_fkl_and_skl"] = bool(
            by_div["fkl"]["predicted_gamma_star"]
            <= by_div["jsd"]["predicted_gamma_star"]
            <= by_div["skl"]["predicted_gamma_star"]
        )
    return out
