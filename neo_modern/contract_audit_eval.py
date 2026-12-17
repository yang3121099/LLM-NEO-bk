"""Standalone read-only Interface-Contract & Execution-Determinism Audit Sidecar (`Step 1` & `Step 2` Three-Score Reporting).

Strictly preserves frozen Stage-2 provenance files (`neo_modern/eval_harness.py` and `neo_modern/data_pipeline.py`)
byte-for-byte untouched. Writes all artifacts under an independent `audit_*` filename and protocol-hash namespace,
and enforces the registered Stage-2 (`2D.1` / `2D.2`) cryptographic blind-freeze barrier before loading any benchmark.
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import gc
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

from .data_pipeline import (
    _canonical_hash,
    classify_code_error,
    extract_mbpp_target_info,
    format_mbpp_prompt,
    load_benchmark_suites_from_hf,
)
from .eval_harness import (
    EVAL_HARNESS_VERSION,
    GSM8K_FEWSHOT_PREFIX,
    MATH_FEWSHOT_PREFIX,
    EvalProtocol,
    compute_model_dir_weights_sha256,
    extract_boxed_answer,
    extract_gsm8k_answer,
    format_gsm8k_prompt,
    format_math_prompt,
    format_mcq_prompt,
    format_prompt_for_protocol,
    normalize_math_answer,
    normalize_numeric_str,
    paired_bootstrap_diff,
    score_mcq_loglikelihood_batch,
)
from .scaling import apply_parameterization, resolve_scaling_spec

CONTRACT_AUDIT_VERSION = "neo_contract_audit_v1.1"
FROZEN_EVAL_HARNESS_SHA256 = "ef9aefaf268204ef668fae38af7130482634c26fcec6d114278c25985ceff8ce"
FROZEN_DATA_PIPELINE_SHA256 = "95ac9fbd53661127d544b8bbe4bf61d32fe23240ba06398477c49d1f7ccc6b91"

EXACT_MATH_FEWSHOT_ECHO_LITERALS: Set[str] = {"[2,5)", "24", "16", "\\frac{5}{6}"}

FIVE_BUCKET_NAMES: Tuple[str, ...] = (
    "general_code_body",
    "math_derivation_body",
    "math_final_boxed",
    "terminal_eos_fence_delim",
    "mcq_label",
)

CONCISE_STRONG_BOXED_MATH_PREFIX = (
    "Solve each math problem concisely step by step and put ONLY your final simplified answer inside \\boxed{...}.\n\n"
    + MATH_FEWSHOT_PREFIX
)


def verify_frozen_stage2_files_untouched(
    repo_root: Optional[str | Path] = None,
    *,
    log_banner: bool = False,
) -> Dict[str, str]:
    """Fail closed if frozen Stage-2 `eval_harness.py` or `data_pipeline.py` bytes were altered."""
    neo_dir = (Path(repo_root) / "neo_modern") if repo_root is not None else Path(__file__).resolve().parent
    eh_sha = hashlib.sha256((neo_dir / "eval_harness.py").read_bytes()).hexdigest()
    dp_sha = hashlib.sha256((neo_dir / "data_pipeline.py").read_bytes()).hexdigest()
    if eh_sha != FROZEN_EVAL_HARNESS_SHA256:
        raise RuntimeError(f"Frozen eval_harness.py SHA-256 mutated: {eh_sha} != {FROZEN_EVAL_HARNESS_SHA256}")
    if dp_sha != FROZEN_DATA_PIPELINE_SHA256:
        raise RuntimeError(f"Frozen data_pipeline.py SHA-256 mutated: {dp_sha} != {FROZEN_DATA_PIPELINE_SHA256}")
    if log_banner:
        print(
            f"[contract-audit] Frozen Stage-2 SHA-256 verified: eval_harness={eh_sha[:16]}.. data_pipeline={dp_sha[:16]}..",
            flush=True,
        )
    return {"eval_harness_sha256": eh_sha, "data_pipeline_sha256": dp_sha}


def compute_contract_audit_protocol_hash(
    gate_name: str,
    *,
    extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Compute independent versioned SHA-256 protocol hash for `contract_audit_eval.py` outputs."""
    frozen = verify_frozen_stage2_files_untouched()
    here = Path(__file__).resolve()
    h = hashlib.sha256()
    h.update(CONTRACT_AUDIT_VERSION.encode("utf-8"))
    h.update(here.read_bytes())
    h.update(frozen["eval_harness_sha256"].encode("utf-8"))
    h.update(frozen["data_pipeline_sha256"].encode("utf-8"))
    cfg_str = json.dumps({"gate": gate_name, "cfg": extra_config or {}}, sort_keys=True, separators=(",", ":"))
    h.update(cfg_str.encode("utf-8"))
    return h.hexdigest()


def enforce_blind_cohort_barrier_if_applicable(
    *,
    run_id: str,
    model_path: Optional[str | Path] = None,
    peft_lora_dir: Optional[str | Path] = None,
    bundle_dir_for_runtime: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    blind_freeze_json: Optional[str | Path] = None,
) -> None:
    """
    Fail closed if ANY supplied identity (`run_id`, `model_path`, `peft_lora_dir`, or `bundle_dir_for_runtime`)
    resolves to any registered `2D.1` / `2D.2` blind candidate without a cryptographically validated
    `blind_freeze_json`, and reject conflicting dual-adapter arguments (`P0-15` fix).
    """
    from .orchestrator import resolve_registered_blind_cohort_specs, validate_blind_freeze_json

    if peft_lora_dir is not None and bundle_dir_for_runtime is not None:
        raise ValueError(
            "Conflicting adapter arguments: pass at most one of `peft_lora_dir` or `bundle_dir_for_runtime` "
            "so vLLM generation, PyTorch evaluation, and blind-barrier checks share one unambiguous identity."
        )

    probes_to_check = [
        (model_path, peft_lora_dir),
        (model_path, bundle_dir_for_runtime),
        (peft_lora_dir, None),
        (bundle_dir_for_runtime, None),
    ]
    matched_by_id: Dict[str, Any] = {}
    inferred_root_final = output_root
    for ev_dir, prov_dir in probes_to_check:
        b_specs, inf_root = resolve_registered_blind_cohort_specs(
            run_id=run_id,
            eval_only_dir=ev_dir,
            provenance_dir=prov_dir,
            output_root=output_root,
        )
        for sp in b_specs:
            matched_by_id[sp.run_id] = sp
        if inferred_root_final is None and inf_root is not None:
            inferred_root_final = inf_root

    if matched_by_id:
        blind_specs = list(matched_by_id.values())
        if not blind_freeze_json:
            matched_ids = sorted(matched_by_id.keys())[:5]
            raise RuntimeError(
                f"Blind-cohort barrier triggered for {run_id!r} (matched={matched_ids}): "
                "--blind_freeze_json is mandatory before evaluating any registered 2D.1/2D.2 candidate."
            )
        validate_blind_freeze_json(
            blind_freeze_json,
            blind_specs,
            output_root=inferred_root_final,
        )


# ==============================================================================
# Gate 1A: Canonical Cross-Wrapper LoRA Loader, PyTorch FP32 Equivalence & A/A
# ==============================================================================


def canonicalize_lora_param_key(key: str) -> str:
    """
    Canonicalize LoRA parameter keys across `StandaloneLoRALinear`, `PEFT`, and `torch.compile` wrappers:
      - Strips leading `_orig_mod.`, `base_model.model.`, `base_model.`
      - Normalizes `.lora_A.default.weight` <-> `.lora_A.weight` (and `lora_B`, `lora_magnitude_vector`).
    """
    clean = str(key)
    if clean.startswith("_orig_mod."):
        clean = clean[len("_orig_mod.") :]
    for prefix in ("base_model.model.", "base_model."):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    clean = re.sub(r"\.(lora_A|lora_B|lora_magnitude_vector)\.default\.", r".\1.", clean)
    return clean


def load_lora_state_dict_strict_canonical(
    model: nn.Module,
    weights_sd: Dict[str, torch.Tensor],
    *,
    expected_rank: Optional[int] = None,
    source_label: str = "bundle",
) -> int:
    """
    Load saved LoRA weights into `model` via strict canonical key bijection, preventing cross-wrapper
    (`PEFT` <-> `StandaloneLoRALinear`) mismatches from silently leaving `lora_B == 0`.
    """
    if not weights_sd:
        raise ValueError(f"Empty LoRA state_dict in {source_label}")

    saved_canon: Dict[str, torch.Tensor] = {}
    for raw_k, tensor in weights_sd.items():
        ck = canonicalize_lora_param_key(raw_k)
        if ck in saved_canon:
            raise KeyError(f"Duplicate canonical LoRA key {ck!r} in saved {source_label}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values in saved LoRA tensor {ck!r} ({source_label})")
        saved_canon[ck] = tensor

    trainable_canon: Dict[str, nn.Parameter] = {}
    for raw_k, param in model.named_parameters():
        if param.requires_grad:
            ck = canonicalize_lora_param_key(raw_k)
            if ck in trainable_canon:
                raise KeyError(f"Duplicate canonical trainable parameter {ck!r} in target model")
            trainable_canon[ck] = param

    if not trainable_canon or set(saved_canon.keys()) != set(trainable_canon.keys()):
        missing = sorted(set(trainable_canon.keys()) - set(saved_canon.keys()))[:8]
        extra = sorted(set(saved_canon.keys()) - set(trainable_canon.keys()))[:8]
        raise KeyError(
            f"Strict canonical LoRA coverage mismatch for {source_label}: "
            f"missing_trainable={missing}, extra_saved={extra}"
        )

    # Verify paired A/B matrices and expected rank
    lora_a_keys = {k for k in saved_canon if ".lora_A." in k}
    lora_b_keys = {k for k in saved_canon if ".lora_B." in k}
    if {k.replace(".lora_A.", ".lora_B.") for k in lora_a_keys} != lora_b_keys:
        raise ValueError(f"Unpaired lora_A / lora_B tensors in {source_label}")
    if expected_rank is not None:
        for ak in lora_a_keys:
            a_t = saved_canon[ak]
            b_t = saved_canon[ak.replace(".lora_A.", ".lora_B.")]
            if a_t.size(0) != int(expected_rank) or b_t.size(1) != int(expected_rank):
                raise ValueError(
                    f"LoRA rank mismatch on {ak!r}: expected r={expected_rank}, got A={tuple(a_t.shape)}, B={tuple(b_t.shape)}"
                )

    with torch.no_grad():
        for ck, tensor in saved_canon.items():
            target_p = trainable_canon[ck]
            if tuple(tensor.shape) != tuple(target_p.shape):
                raise ValueError(
                    f"Shape mismatch on {ck!r} in {source_label}: saved={tuple(tensor.shape)} vs model={tuple(target_p.shape)}"
                )
            target_p.copy_(tensor.to(device=target_p.device, dtype=target_p.dtype))
    return len(saved_canon)


def load_runtime_unmerged_bundle_model(
    bundle_dir: str | Path,
    *,
    base_dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device | str] = None,
    verify_weights_sha256: bool = True,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """
    Reconstruct an unmerged runtime LoRA model (`FP32` LoRA branch active over `base_dtype` frozen base)
    from `adapter_meta.json` + `adapter_weights.safetensors` with canonical cross-wrapper verification.
    """
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bdir = Path(bundle_dir)
    meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    if not meta.get("is_lora", False):
        raise ValueError(f"Bundle {bdir} is not a LoRA bundle (`is_lora={meta.get('is_lora')!r}`).")

    w_file = bdir / str(meta.get("weights_file", "adapter_weights.safetensors"))
    if not w_file.is_file():
        raise FileNotFoundError(f"Missing LoRA weights file {w_file}")
    if verify_weights_sha256 and meta.get("weights_sha256"):
        actual_sha = compute_model_dir_weights_sha256(w_file)
        if actual_sha != str(meta["weights_sha256"]):
            raise ValueError(
                f"LoRA weights SHA-256 mismatch at {w_file}: actual={actual_sha} != meta={meta['weights_sha256']}"
            )

    student_model = str(meta["student_model"])
    param_mode = meta["parameterization"]
    rank = int(meta["lora_rank"])
    spec = resolve_scaling_spec(
        param_mode,
        meta.get("scaling_rule"),
        lora_rank=rank,
        ref_rank=int(meta.get("ref_rank", 64)),
        ref_scaling=float(meta.get("ref_scaling", 2.0)),
        init_lora_weights=meta.get("init_lora_weights"),
        target_modules=meta.get("target_modules"),
    )
    if meta.get("scaling_s") is not None and abs(spec.expected_scaling - float(meta["scaling_s"])) > 1e-6:
        raise ValueError(
            f"Scaling multiplier mismatch in {bdir}: resolved={spec.expected_scaling} != meta={meta['scaling_s']}"
        )

    tokenizer = AutoTokenizer.from_pretrained(student_model)
    if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(student_model, torch_dtype=base_dtype)
    model = apply_parameterization(
        model,
        mode=param_mode,
        spec=spec,
        target_modules=meta.get("target_modules"),
    )
    weights_sd = load_file(str(w_file))
    load_lora_state_dict_strict_canonical(model, weights_sd, expected_rank=rank, source_label=str(bdir))

    target_dev = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    )
    model = model.to(target_dev)
    model.eval()
    return model, tokenizer, meta


def export_peft_adapter_dir_from_bundle(bundle_dir: str | Path, out_peft_dir: str | Path) -> Path:
    """
    Convert a `neo_modern` `adapter_weights.safetensors` + `adapter_meta.json` bundle into a standard
    HuggingFace PEFT directory (`adapter_config.json` + `adapter_model.safetensors`) compatible with
    `vLLM(enable_lora=True)` and `peft.PeftModel.from_pretrained`.
    """
    from safetensors.torch import load_file, save_file

    bdir = Path(bundle_dir)
    out_dir = Path(out_peft_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    if not meta.get("is_lora", False):
        raise ValueError(f"Cannot export PEFT directory from non-LoRA bundle {bdir}")

    w_file = bdir / str(meta.get("weights_file", "adapter_weights.safetensors"))
    if meta.get("weights_sha256"):
        actual_sha = compute_model_dir_weights_sha256(w_file)
        if actual_sha != str(meta["weights_sha256"]):
            raise ValueError(f"LoRA weights SHA-256 mismatch at {w_file}: {actual_sha} != {meta['weights_sha256']}")

    rank = int(meta["lora_rank"])
    spec = resolve_scaling_spec(
        meta["parameterization"],
        meta.get("scaling_rule"),
        lora_rank=rank,
        ref_rank=int(meta.get("ref_rank", 64)),
        ref_scaling=float(meta.get("ref_scaling", 2.0)),
        init_lora_weights=meta.get("init_lora_weights"),
        target_modules=meta.get("target_modules"),
    )
    if spec.use_dora:
        raise ValueError(f"Cannot export vLLM runtime PEFT directory for DoRA bundle {bdir} (DoRA unsupported in vLLM LoRA).")
    raw_sd = load_file(str(w_file))
    if not raw_sd:
        raise ValueError(f"Empty adapter_weights.safetensors in {bdir}")

    peft_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite LoRA tensor {k!r} in {bdir}")
        ck = canonicalize_lora_param_key(k)
        peft_k = f"base_model.model.{ck}"
        if peft_k in peft_sd:
            raise KeyError(f"Duplicate PEFT export key {peft_k!r} in {bdir}")
        peft_sd[peft_k] = v.detach().cpu().contiguous()

    save_file(peft_sd, str(out_dir / "adapter_model.safetensors"))
    t_mods = spec.target_modules if isinstance(spec.target_modules, list) else [str(spec.target_modules)]
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": meta["student_model"],
        "r": int(spec.rank),
        "lora_alpha": spec.lora_alpha,
        "lora_dropout": float(spec.lora_dropout),
        "use_rslora": bool(spec.use_rslora),
        "use_dora": bool(spec.use_dora),
        "target_modules": t_mods,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
    return out_dir


@torch.no_grad()
def compare_pytorch_merged_vs_fp32_runtime_probe(
    merged_model: nn.Module,
    runtime_unmerged_model: nn.Module,
    probe_items: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    cutoff_len: int = 4096,
) -> Dict[str, Any]:
    """
    Direct PyTorch-level comparison between `BF16 Merged Export` and `Unmerged FP32-LoRA Runtime Adapter`
    (eliminating vLLM's internal BF16 LoRA cast so true FP32-branch vs BF16-merge sub-ULP rounding is measured).
    """
    merged_model.eval()
    runtime_unmerged_model.eval()
    dev_m = next(merged_model.parameters()).device
    dev_r = next(runtime_unmerged_model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id.")

    ce_m_sum = 0.0
    ce_r_sum = 0.0
    kl_r_to_m_sum = 0.0
    argmax_agreements = 0
    total_tokens = 0
    eos_prob_diffs: List[float] = []

    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for ex in probe_items:
        p_ids = list(tokenizer.encode(str(ex.get("prompt", "")), add_special_tokens=True))
        r_raw = list(tokenizer.encode(str(ex.get("response", "")), add_special_tokens=False))
        if not p_ids or not r_raw:
            continue
        r_ids = list(r_raw) if (r_raw[-1] == eos_id or ex.get("teacher_finish_reason") == "length") else (list(r_raw) + [int(eos_id)])
        if len(p_ids) + len(r_ids) > cutoff_len:
            avail = cutoff_len - len(p_ids)
            if avail <= 1:
                continue
            r_ids = r_ids[:avail]
        seq = p_ids + r_ids
        pred_pos = [len(p_ids) + j - 1 for j in range(len(r_ids))]
        targets = torch.tensor(r_ids, dtype=torch.long, device=dev_m)

        lm = merged_model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev_m), return_dict=True).logits[0, pred_pos].float()
        lr = runtime_unmerged_model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev_r), return_dict=True).logits[0, pred_pos].float().to(dev_m)

        ce_m_sum += float(loss_fn(lm, targets).item())
        ce_r_sum += float(loss_fn(lr, targets).item())
        lpm = torch.log_softmax(lm, dim=-1)
        lpr = torch.log_softmax(lr, dim=-1)
        pr = torch.exp(lpr)
        kl_r_to_m_sum += float((pr * (lpr - lpm)).sum().clamp_min(0.0).item())
        argmax_agreements += int((lm.argmax(dim=-1) == lr.argmax(dim=-1)).sum().item())
        total_tokens += len(r_ids)
        if r_ids[-1] == eos_id:
            eos_prob_diffs.append(float((torch.exp(lpm[-1, int(eos_id)]) - torch.exp(lpr[-1, int(eos_id)])).abs().item()))

    if total_tokens == 0:
        raise ValueError("0 valid probe tokens in compare_pytorch_merged_vs_fp32_runtime_probe")

    ce_m = ce_m_sum / total_tokens
    ce_r = ce_r_sum / total_tokens
    return {
        "total_valid_tokens": total_tokens,
        "merged_bf16_probe_ce": ce_m,
        "runtime_fp32_lora_probe_ce": ce_r,
        "abs_probe_ce_diff": abs(ce_m - ce_r),
        "kl_runtime_fp32_to_merged_bf16": kl_r_to_m_sum / total_tokens,
        "next_token_argmax_agreement_rate": argmax_agreements / total_tokens,
        "terminal_eos_prob_abs_diff_median": (float(statistics.median(eos_prob_diffs)) if eos_prob_diffs else 0.0),
    }


def score_math_p0_compatible_records(
    items: Sequence[Dict[str, Any]],
    raw_generations: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Score MATH-500 items using the exact frozen Stage-2 `P0` fallback extractor
    (`extract_boxed_answer(text) or extract_gsm8k_answer(text)`), while co-recording `strict_boxed_correct`.
    """
    if len(items) == 0 or len(items) != len(raw_generations):
        raise ValueError(f"Expected non-empty matching MATH items/generations, got {len(items)} vs {len(raw_generations)}")
    seen_ids: Set[str] = set()
    scored: List[Dict[str, Any]] = []
    for it, gen in zip(items, raw_generations):
        iid = str(it.get("id", ""))
        if not iid or iid in seen_ids:
            raise ValueError(f"Missing or duplicate item ID {iid!r} in MATH P0 scoring.")
        seen_ids.add(iid)
        text = str(gen.get("text", ""))
        boxed = extract_boxed_answer(text)
        fallback = boxed or extract_gsm8k_answer(text)
        gold_norm = normalize_math_answer(str(it["answer"]).strip())
        pred_norm = normalize_math_answer(fallback)
        strict_norm = normalize_math_answer(boxed)
        ok = 1.0 if (pred_norm is not None and gold_norm is not None and pred_norm == gold_norm) else 0.0
        strict_ok = 1.0 if (strict_norm is not None and gold_norm is not None and strict_norm == gold_norm) else 0.0
        scored.append(
            {
                **gen,
                "id": iid,
                "parsed_answer": fallback,
                "strict_boxed_answer": boxed,
                "correct": ok,
                "strict_boxed_correct": strict_ok,
            }
        )
    return scored


def _collect_strict_eos_ints(raw_v: Any, source_desc: str) -> Set[int]:
    if raw_v is None:
        return set()
    if type(raw_v) is int:
        if raw_v < 0:
            raise ValueError(f"Negative eos_token_id={raw_v!r} in {source_desc} (`Astra R15-9` fail-closed)!")
        return {int(raw_v)}
    if isinstance(raw_v, (list, tuple, set)):
        if len(raw_v) == 0:
            raise ValueError(f"Empty eos_token_id container in {source_desc} (`Astra R15-9` fail-closed)!")
        out_s: Set[int] = set()
        for item_x in raw_v:
            if type(item_x) is not int or item_x < 0:
                raise ValueError(
                    f"Malformed non-integer or negative eos_token_id element {item_x!r} in {source_desc} (`Astra R15-9` fail-closed)!"
                )
            out_s.add(int(item_x))
        return out_s
    raise ValueError(f"Malformed eos_token_id={raw_v!r} in {source_desc} (`Astra R15-9` fail-closed)!")


def resolve_model_eos_id_set(
    model_path: Optional[str | Path] = None,
    tokenizer: Any = None,
    *,
    family_hint_override: Optional[str] = None,
) -> Set[int]:
    """
    Collect and authenticate native EOS token IDs from `tokenizer` and `generation_config.json`,
    separating Qwen3 Base students (`{151643}`) from Qwen3-8B chat teachers (`{151643, 151645}`)
    and OLMo-2 (`{100257}`) (`Astra R15-2A`, `Astra R15-9`, & `Astra R16 §5.2` fail-closed).
    """
    eos_ids: Set[int] = set()
    if tokenizer is not None and hasattr(tokenizer, "eos_token_id"):
        eos_ids |= _collect_strict_eos_ints(getattr(tokenizer, "eos_token_id", None), "tokenizer.eos_token_id")
    family_hint = str(family_hint_override or "").lower()
    cfg_model_type = ""
    if model_path is not None:
        mp_str = str(model_path)
        family_hint = f"{family_hint} {mp_str.lower()}".strip()
        mp = Path(mp_str)
        if mp.is_dir():
            cfg_p = mp / "config.json"
            if cfg_p.is_file():
                cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg_obj, dict):
                    nop = str(cfg_obj.get("_name_or_path") or "").lower()
                    cfg_model_type = str(cfg_obj.get("model_type") or "").lower()
                    if nop:
                        family_hint = f"{family_hint} {nop}".strip()
                    if cfg_model_type:
                        family_hint = f"{family_hint} model_type:{cfg_model_type}".strip()
                    if "eos_token_id" in cfg_obj:
                        if cfg_obj.get("eos_token_id") is None:
                            raise ValueError(
                                f"Explicit null eos_token_id in config.json at {cfg_p} (`Astra R17 §8` fail-closed)!"
                            )
                        eos_ids |= _collect_strict_eos_ints(cfg_obj.get("eos_token_id"), f"config.json ({cfg_p})")
            gc_p = mp / "generation_config.json"
            if gc_p.is_file():
                gcfg = json.loads(gc_p.read_text(encoding="utf-8"))
                if not isinstance(gcfg, dict):
                    raise ValueError(f"Malformed non-object generation_config.json at {gc_p} (`Astra R14-3`)!")
                if "eos_token_id" in gcfg:
                    if gcfg.get("eos_token_id") is None:
                        raise ValueError(
                            f"Explicit null eos_token_id in generation_config.json at {gc_p} (`Astra R16 §5.2` fail-closed)!"
                        )
                    eos_ids |= _collect_strict_eos_ints(gcfg.get("eos_token_id"), f"generation_config.json ({gc_p})")
        elif "/" in mp_str and not mp.exists():
            try:
                from transformers import GenerationConfig

                hub_gcfg = GenerationConfig.from_pretrained(mp_str)
                if hasattr(hub_gcfg, "eos_token_id"):
                    eos_ids |= _collect_strict_eos_ints(getattr(hub_gcfg, "eos_token_id", None), f"Hub GenerationConfig ({mp_str})")
            except ValueError:
                raise
            except Exception:
                pass

    if "olmo" in family_hint:
        if not eos_ids:
            eos_ids = {100257}
        if eos_ids != {100257}:
            raise ValueError(
                f"OLMo-2 model {model_path!r} resolved invalid EOS set {sorted(eos_ids)} != [100257] (`Astra R15-2A/R15-9` fail-closed)!"
            )
    elif "qwen" in family_hint or any(tag in family_hint for tag in ("w3_g", "w3_h", "s2a_", "s2d1_", "p2_qwen")):
        is_qwen_chat_teacher = (
            ("qwen3-8b" in family_hint or "qwen/qwen3-8b" in family_hint or "-instruct" in family_hint)
            and ("-base" not in family_hint)
            and not any(tag in family_hint for tag in ("w3_g", "w3_h", "s2a_", "s2d1_", "p2_qwen", "step1_merged"))
        )
        is_qwen_base_student = (not is_qwen_chat_teacher) and (
            "-base" in family_hint
            or "_base" in family_hint
            or "qwen3_1p7b" in family_hint
            or "qwen3_4b" in family_hint
            or "step1_merged" in family_hint
            or "model_type:qwen3" in family_hint
            or any(tag in family_hint for tag in ("w3_g", "w3_h", "s2a_", "s2d1_", "p2_qwen"))
        )
        if is_qwen_base_student:
            if not eos_ids:
                eos_ids = {151643}
            if eos_ids != {151643}:
                raise ValueError(
                    f"Qwen3 Base student {model_path!r} resolved drifted EOS set {sorted(eos_ids)} != [151643] (`Astra R15-2A/R16 §5.2` fail-closed)!"
                )
        elif is_qwen_chat_teacher:
            if eos_ids and not eos_ids.issubset({151643, 151645}):
                raise ValueError(
                    f"Qwen3 teacher {model_path!r} resolved unexpected EOS set {sorted(eos_ids)} outside [151643, 151645] (`Astra R15-9` fail-closed)!"
                )
            if tokenizer is None or not eos_ids or eos_ids == {151643, 151645}:
                if eos_ids in (set(), {151643, 151645}):
                    eos_ids = {151643, 151645}
            if eos_ids != {151643, 151645}:
                raise ValueError(
                    f"Qwen3 teacher {model_path!r} resolved incomplete EOS set {sorted(eos_ids)} != [151643, 151645] (`Astra R15-9` fail-closed)!"
                )
    return eos_ids


_FINAL_TOKEN_UNSET = object()


def _is_native_eos_termination(
    finish_reason: Any,
    stop_reason: Any,
    eos_id_set: Optional[Set[int]] = None,
    *,
    final_token_id: Any = _FINAL_TOKEN_UNSET,
    num_tokens: Any = _FINAL_TOKEN_UNSET,
) -> bool:
    """
    Recognize native EOS termination including vLLM secondary `generation_config` EOS token IDs
    (`P1-8`, `Astra R11-1`, & `Astra R12-1`): reconciles `finish_reason`, `stop_reason`, positive `num_tokens`,
    and terminal `final_token_id` under vLLM's token-recording contract!
    """
    if type(finish_reason) is not str or finish_reason != "stop":
        return False
    if num_tokens is not _FINAL_TOKEN_UNSET:
        if type(num_tokens) is not int or num_tokens <= 0:
            return False
    if final_token_id is not _FINAL_TOKEN_UNSET:
        if type(final_token_id) is not int or final_token_id < 0:
            return False
        if eos_id_set and int(final_token_id) not in eos_id_set:
            return False
    if stop_reason is None:
        return True
    if eos_id_set and (not isinstance(stop_reason, bool)) and isinstance(stop_reason, int) and int(stop_reason) in eos_id_set:
        if final_token_id is not _FINAL_TOKEN_UNSET and int(final_token_id) != int(stop_reason):
            return False
        return True
    return False


def summarize_paired_execution_repeatability(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    *,
    is_math500: bool = True,
    expected_count: Optional[int] = None,
    eos_id_set: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Compare two evaluations (`A/A` same-card repeat or `BF16 Merged` vs `Runtime Adapter`) item-by-item,
    failing closed on empty inputs, duplicate IDs, or count mismatches.
    """
    if len(recs_a) == 0 or len(recs_b) == 0:
        raise ValueError("Repeatability comparison requires non-empty paired record sequences.")
    if len(recs_a) != len(recs_b):
        raise ValueError(f"Record count mismatch: {len(recs_a)} vs {len(recs_b)}")
    if expected_count is not None and len(recs_a) != int(expected_count):
        raise ValueError(f"Expected exactly {expected_count} records, got {len(recs_a)}")

    ids_a = [str(r.get("id") or "") for r in recs_a]
    ids_b = [str(r.get("id") or "") for r in recs_b]
    if any(not x for x in ids_a) or len(set(ids_a)) != len(ids_a):
        raise ValueError("Missing or duplicate item IDs in recs_a.")
    if ids_a != ids_b:
        raise ValueError("Item ID ordering mismatch between paired execution runs.")

    n = len(recs_a)
    flips = 0
    text_diffs = 0
    first_div_positions: List[int] = []

    def _echo_count(recs: Sequence[Dict[str, Any]]) -> int:
        if not is_math500:
            return 0
        cnt = 0
        for r in recs:
            ok = float(r.get("correct", 0.0)) >= 0.5
            ans = str(r.get("parsed_answer") or "").strip()
            if (not ok) and (ans in EXACT_MATH_FEWSHOT_ECHO_LITERALS):
                cnt += 1
        return cnt

    def _nat_eos(r: Dict[str, Any]) -> float:
        return 1.0 if _is_native_eos_termination(r.get("finish_reason"), r.get("stop_reason"), eos_id_set) else 0.0

    scores_a = [float(r.get("correct", 0.0)) for r in recs_a]
    scores_b = [float(r.get("correct", 0.0)) for r in recs_b]
    eos_a = [_nat_eos(r) for r in recs_a]
    eos_b = [_nat_eos(r) for r in recs_b]

    for ra, rb in zip(recs_a, recs_b):
        if (float(ra.get("correct", 0.0)) >= 0.5) != (float(rb.get("correct", 0.0)) >= 0.5):
            flips += 1
        ta = list(ra.get("token_ids") or ())
        tb = list(rb.get("token_ids") or ())
        if ta and tb:
            if ta != tb:
                text_diffs += 1
                div_idx = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                first_div_positions.append(div_idx)
        elif str(ra.get("text", "")) != str(rb.get("text", "")):
            text_diffs += 1
            sa, sb = str(ra.get("text", "")), str(rb.get("text", ""))
            div_c = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))
            first_div_positions.append(div_c)

    acc_a = sum(scores_a) / n
    acc_b = sum(scores_b) / n
    abs_acc_diff = abs(acc_a - acc_b)
    flip_rate = flips / n
    nat_eos_a = sum(eos_a) / n
    nat_eos_b = sum(eos_b) / n
    echo_a = _echo_count(recs_a) / n
    echo_b = _echo_count(recs_b) / n

    gate_passed = (abs_acc_diff <= 0.01 + 1e-12) and (flip_rate <= 0.03 + 1e-12)
    return {
        "n_items": n,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_diff_a_minus_b": acc_a - acc_b,
        "abs_acc_diff": abs_acc_diff,
        "correctness_flips": flips,
        "correctness_flip_rate": flip_rate,
        "output_divergence_count": text_diffs,
        "median_first_divergent_index": (
            float(statistics.median(first_div_positions)) if first_div_positions else None
        ),
        "natural_eos_a": nat_eos_a,
        "natural_eos_b": nat_eos_b,
        "natural_eos_diff_a_minus_b": nat_eos_a - nat_eos_b,
        "exact_4literal_wrong_echo_rate_a": echo_a,
        "exact_4literal_wrong_echo_rate_b": echo_b,
        "echo_investigation_triggered": (echo_a > 0.05 or echo_b > 0.05) if is_math500 else False,
        "paired_bootstrap": paired_bootstrap_diff(scores_a, scores_b, ids_a=ids_a, ids_b=ids_b),
        "gate_1a_passed": gate_passed,
    }


# ==============================================================================
# Gate 1B: True External Stop-String Disabling & Self-Terminated Accuracy
# ==============================================================================

_GSM8K_NEXT_Q_DELIMS: Tuple[str, ...] = ("\n\nQuestion:", "\nQuestion:")
_MATH_NEXT_Q_DELIMS: Tuple[str, ...] = ("\n\nProblem:", "\nProblem:")


def build_true_stop_disabled_prompts(
    benchmark: Literal["gsm8k", "math500"],
    items: Sequence[Dict[str, Any]],
    *,
    protocol: EvalProtocol = "plain_fewshot",
    tokenizer: Any = None,
    use_concise_boxed_math: bool = False,
) -> Tuple[List[str], None]:
    """
    Construct prompts while explicitly forcing `stop_sequences = None` AFTER prompt construction.
    """
    prompts: List[str] = []
    if benchmark == "gsm8k":
        for it in items:
            prompts.append(format_gsm8k_prompt(str(it["question"]), protocol, tokenizer=tokenizer))
    elif benchmark == "math500":
        for it in items:
            if use_concise_boxed_math and protocol == "plain_fewshot":
                prompts.append(f"{CONCISE_STRONG_BOXED_MATH_PREFIX}Problem:\n{str(it['question']).strip()}\nSolution:\n")
            else:
                prompts.append(format_math_prompt(str(it["question"]), protocol, tokenizer=tokenizer))
    else:
        raise ValueError(f"Unsupported stop-intervention benchmark: {benchmark!r}")
    return prompts, None


def _split_at_first_delimiter(text: str, delims: Sequence[str]) -> Tuple[str, Optional[str]]:
    best_pos: Optional[int] = None
    hit_delim: Optional[str] = None
    for d in delims:
        idx = text.find(d)
        if idx != -1 and (best_pos is None or idx < best_pos):
            best_pos = idx
            hit_delim = d
    if best_pos is None:
        return text, None
    return text[:best_pos], hit_delim


def _decode_canonical_skip_special(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Single canonical deterministic decoder (`skip_special_tokens=True`) pinning one unique string per token sequence (`Astra R17-1`)."""
    tlist = [int(x) for x in token_ids]
    try:
        return str(tokenizer.decode(tlist, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(tlist))


def _build_gpt2_unicode_to_byte_map() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE: Dict[str, int] = _build_gpt2_unicode_to_byte_map()


def _resolve_canonical_decode_and_utf8_tail(
    content_tids: Sequence[int],
    tokenizer: Any,
) -> Tuple[str, bool]:
    """
    Determine from `(content_tids, tokenizer)` ALONE whether `content_tids` ends with genuinely incomplete
    trailing UTF-8 bytes (`UnicodeDecodeError.reason == 'unexpected end of data'`) versus complete UTF-8
    vocabulary tokens encoding literal `U+FFFD` (including Qwen single `5691 -> ''`, double `9973 -> ''`,
    `29333 -> ' '`, `82266 -> '.'`, and multi-token `[0xEF, 0xBF, 0xBD]`), guaranteeing that identical
    `token_ids` ALWAYS map to ONE unique canonical scoring string (`Astra R19-1 / R18-1` & `Opus N1` fail-closed).
    """
    canonical_dec = _decode_canonical_skip_special(tokenizer, content_tids)
    if not canonical_dec.endswith("\ufffd") or len(content_tids) == 0:
        return canonical_dec, False

    # Astra R20-1 Fix: Filter out special tokens that `skip_special_tokens=True` ignores (e.g. `[21704, 151644]` where
    # `151644 = <|im_start|>` is skipped by canonical decode) BEFORE inspecting trailing visible bytes!
    spec_id_set: Set[int] = {
        int(x) for x in (getattr(tokenizer, "all_special_ids", None) or ()) if isinstance(x, int) and not isinstance(x, bool)
    }
    visible_tail_rev: List[int] = []
    for raw_tid in reversed(content_tids):
        t_cand = int(raw_tid)
        if t_cand in spec_id_set:
            continue
        try:
            if _decode_canonical_skip_special(tokenizer, [t_cand]) == "" and str(
                tokenizer.decode([t_cand], skip_special_tokens=False)
            ) != "":
                continue
        except Exception:
            pass
        visible_tail_rev.append(t_cand)
        if len(visible_tail_rev) >= 16:
            break
    tail_ids = list(reversed(visible_tail_rev))
    if not tail_ids:
        return canonical_dec, False

    # 1. Exact RFC-3629 raw-byte tail suffix check on ByteLevel BPE / `<0xHH>` byte-fallback tokenizers:
    #    Scan BACKWARDS from `tail_ids[-1]` until `>= 4` raw tail bytes are collected (or an added special-token
    #    boundary is reached), then test ONLY the final `1..3`-byte character candidate `[last_non_cont:]` so an
    #    orphan continuation byte 8 tokens earlier (`[21704, 249, ..., 21704]`, `Astra R19-1`) NEVER masks a
    #    genuine incomplete UTF-8 tail!
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            tok_strs = tokenizer.convert_ids_to_tokens(tail_ids)
        except Exception:
            tok_strs = None
        if isinstance(tok_strs, list) and len(tok_strs) == len(tail_ids):
            byte_dec = getattr(tokenizer, "byte_decoder", None) or _GPT2_UNICODE_TO_BYTE
            rev_chunks: List[bytes] = []
            collected_bytes = 0
            tail_ok = True
            for ts in reversed(tok_strs):
                if not isinstance(ts, str) or not ts:
                    if collected_bytes == 0:
                        tail_ok = False
                    break
                if len(ts) == 6 and ts.startswith("<0x") and ts.endswith(">"):
                    try:
                        rev_chunks.append(bytes([int(ts[3:5], 16)]))
                        collected_bytes += 1
                        if collected_bytes >= 4:
                            break
                        continue
                    except ValueError:
                        pass
                if all(ch in byte_dec for ch in ts):
                    b_piece = bytes(int(byte_dec[ch]) for ch in ts)
                    rev_chunks.append(b_piece)
                    collected_bytes += len(b_piece)
                    if collected_bytes >= 4:
                        break
                else:
                    if collected_bytes == 0:
                        tail_ok = False
                    break
            if tail_ok and collected_bytes > 0:
                raw_tail_bytes = b"".join(reversed(rev_chunks))
                last_non_cont_k: Optional[int] = None
                for k_back in range(1, min(3, len(raw_tail_bytes)) + 1):
                    b_val = raw_tail_bytes[-k_back]
                    if not (0x80 <= b_val <= 0xBF):
                        last_non_cont_k = k_back
                        break
                if last_non_cont_k is None:
                    # Ends in 3+ orphan continuation bytes (or <3 bytes all continuation) -> malformed, NOT truncated prefix!
                    return canonical_dec, False
                tail_char_bytes = raw_tail_bytes[-last_non_cont_k:]
                try:
                    tail_char_bytes.decode("utf-8", errors="strict")
                    # Valid complete UTF-8 char (including `EF BF BD` in `5691`, `9973`, `29333`, `82266`)!
                    return canonical_dec, False
                except UnicodeDecodeError as uerr:
                    if (
                        uerr.reason == "unexpected end of data"
                        and uerr.start == 0
                        and uerr.end == len(tail_char_bytes)
                    ):
                        # Under Unicode/WHATWG maximal-subpart replacement, a single incomplete 1..3-byte UTF-8 prefix
                        # produces EXACTLY ONE trailing U+FFFD (`canonical_dec[:-1]`), preserving any preceding literal `9973`!
                        return canonical_dec[:-1], True
                    return canonical_dec, False

    # 2. Fallback for synthetic byte tokenizers (e.g. `_DummyByteUTF8Tokenizer` with `4 <= tid < 260`):
    #    reject ANY round-tripping literal `\ufffd` * k suffix (`1..3`, covering single & double replacement tokens)
    #    and require actual trailing raw bytes `4 <= tid < 260` to fail UTF-8 with `unexpected end of data`!
    if hasattr(tokenizer, "encode"):
        for k_rep in (1, 2, 3):
            if canonical_dec.endswith("\ufffd" * k_rep):
                try:
                    lit_ids = [int(x) for x in tokenizer.encode("\ufffd" * k_rep, add_special_tokens=False)]
                except TypeError:
                    lit_ids = [int(x) for x in tokenizer.encode("\ufffd" * k_rep)]
                if lit_ids and len(tail_ids) >= len(lit_ids) and list(tail_ids[-len(lit_ids) :]) == lit_ids:
                    return canonical_dec, False

    for m_peel in (1, 2, 3):
        if len(tail_ids) < m_peel:
            break
        peeled = [int(x) for x in tail_ids[-m_peel:]]
        if not all(4 <= tid < 260 for tid in peeled):
            continue
        raw_peeled = bytes(tid - 4 for tid in peeled)
        try:
            raw_peeled.decode("utf-8", errors="strict")
            continue
        except UnicodeDecodeError as perr:
            if perr.reason != "unexpected end of data" or perr.end != len(raw_peeled) or perr.start != 0:
                continue
        peeled_set_cnt = m_peel
        rem_vis = list(content_tids)
        while peeled_set_cnt > 0 and rem_vis:
            last_v = int(rem_vis.pop())
            if last_v in spec_id_set:
                continue
            try:
                if _decode_canonical_skip_special(tokenizer, [last_v]) == "" and str(
                    tokenizer.decode([last_v], skip_special_tokens=False)
                ) != "":
                    continue
            except Exception:
                pass
            peeled_set_cnt -= 1
        prefix_dec = _decode_canonical_skip_special(tokenizer, rem_vis)
        if canonical_dec.startswith(prefix_dec):
            rem = canonical_dec[len(prefix_dec) :]
            if 1 <= len(rem) <= 3 and set(rem) == {"\ufffd"}:
                return prefix_dec, True

    return canonical_dec, False


def _reconcile_vllm_incremental_utf8_holdback(
    comp_text: str,
    tids: Sequence[int],
    eos_set_norm: Set[int],
    tokenizer: Any,
) -> str:
    """
    Reconcile vLLM's incremental detokenizer holdback when trailing token(s) decode with a trailing `U+FFFD`
    (such as space+partial-UTF8 `11995 -> ' \\xe2\\x88'`, multi-token `' \\xe2' + '\\x88'`, or complete
    replacement-bearing tokens `29333 -> ' \\ufffd'`, `82266 -> '.\\ufffd'`, `9973 -> '\\ufffd\\ufffd'`).
    Accepts `comp_text` ONLY if every withheld trailing token step `0..j-1` ended with `U+FFFD` and
    `decode(content_tids[:-j]) == comp_text`, mapping uniquely to `unique_scoring_text` while strictly
    rejecting any dropped normal trailing token (`Opus R19-N1` & `Astra R19-1`).
    """
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return comp_text
    content_tids = list(tids[:-1]) if (len(tids) >= 1 and eos_set_norm and int(tids[-1]) in eos_set_norm) else list(tids)
    if not content_tids:
        return comp_text
    unique_txt, _ = _resolve_canonical_decode_and_utf8_tail(content_tids, tokenizer)
    if comp_text == unique_txt:
        return unique_txt
    for j_hold in range(1, len(content_tids) + 1):
        prev_slice = content_tids if j_hold == 1 else content_tids[: len(content_tids) - (j_hold - 1)]
        if not _decode_canonical_skip_special(tokenizer, prev_slice).endswith("\ufffd"):
            break
        held_prefix_dec = _decode_canonical_skip_special(tokenizer, content_tids[: len(content_tids) - j_hold])
        if comp_text == held_prefix_dec:
            return unique_txt
    return comp_text


def _verify_decoded_text_matches_token_ids(
    text: str,
    tids: Sequence[int],
    eos_set_norm: Set[int],
    tokenizer: Any,
    ctx_lbl: str,
    *,
    allowed_stop_sequences: Optional[Sequence[str]] = None,
    raw_stop_reason: Any = None,
    finish_reason: Optional[str] = None,
) -> str:
    """
    Reconcile decoded `text` against `token_ids` under a SINGLE canonical `skip_special_tokens=True` bijection
    without `.strip()` whitespace erasure (`Astra R18-1`, `Astra R17-1/2`, & `Opus N3` fail-closed):
      - Rejects dual `skip_special_tokens=False` vs `True` interpretations (`[198, 151644, ...]` resolves uniquely!),
      - Requires genuine delimiter presence `canonical_dec[len(text):].startswith(raw_stop_reason)` on external stops,
      - Maps every non-externally-stopped `token_ids` sequence to EXACTLY ONE unique scoring text (`unique_scoring_text`),
        distinguishing genuine dangling incomplete UTF-8 bytes from literal `U+FFFD` tokens (`5691`, `9973`, etc.).
    """
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return text
    content_tids = list(tids[:-1]) if (len(tids) >= 1 and int(tids[-1]) in eos_set_norm) else list(tids)
    canonical_dec = _decode_canonical_skip_special(tokenizer, content_tids)
    if type(raw_stop_reason) is str:
        allowed_stops = tuple(str(s) for s in (allowed_stop_sequences or ()) if s)
        if (
            not raw_stop_reason
            or finish_reason != "stop"
            or not allowed_stops
            or raw_stop_reason not in allowed_stops
        ):
            raise ValueError(
                f"External stop_reason={raw_stop_reason!r} (finish_reason={finish_reason!r}) not permitted under "
                f"allowed_stop_sequences={allowed_stops!r} on {ctx_lbl!r} (`Opus R16-1 / Astra R17-2` fail-closed)!"
            )
        if not (
            canonical_dec.startswith(text)
            and len(canonical_dec) > len(text)
            and canonical_dec[len(text) :].startswith(raw_stop_reason)
        ):
            raise ValueError(
                f"Stopped decoded text={text!r} + stop_reason={raw_stop_reason!r} lacks matching decoded stop delimiter in "
                f"token_ids (decoded={canonical_dec!r}, len={len(tids)}) on {ctx_lbl!r} (`Astra R17-2` fail-closed)!"
            )
        return text
    unique_scoring_text, has_dangling_utf8 = _resolve_canonical_decode_and_utf8_tail(content_tids, tokenizer)
    if has_dangling_utf8 and finish_reason not in ("length", "stop", None):
        unique_scoring_text = canonical_dec
    if text == unique_scoring_text:
        return unique_scoring_text
    raise ValueError(
        f"Decoded text={text!r} contradicts unique canonical token_ids text={unique_scoring_text!r} "
        f"(raw_decode={canonical_dec!r}, dangling_utf8={has_dangling_utf8}, len={len(tids)}, preview={list(tids[:8])}) "
        f"on {ctx_lbl!r} (`Astra R15-2B/R16-2/R17-1/R18-1` fail-closed)!"
    )


def score_termination_intervention_records(
    benchmark: Literal["gsm8k", "math500"],
    items: Sequence[Dict[str, Any]],
    raw_generations: Sequence[Dict[str, Any]],
    *,
    eos_id_set: Optional[Set[int]] = None,
    max_new_tokens: int = 2048,
    tokenizer: Any = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Score un-stopped (`stop=None`, `"eos_only_no_external_stops"`) GSM8K or MATH generations, separating:
      - `first_answer_accuracy`: answer extracted strictly before any hallucinated `\\nQuestion:` / `\\nProblem:`
      - `full_output_accuracy`: answer extracted from the entire un-stopped output
      - `self_terminated_accuracy`: `first_answer_correct == 1.0` AND native EOS emitted before next-problem delimiter.
    Enforces strict raw integer token counts (`1 <= num_tokens <= max_new_tokens`) and two-branch EOS-only termination
    (`"stop"` on native EOS vs `"length"` at `num_tokens == max_new_tokens` on non-EOS; `Astra R13-1` fail-closed).
    """
    if len(items) == 0 or len(items) != len(raw_generations):
        raise ValueError(f"Items ({len(items)}) != raw_generations ({len(raw_generations)})")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError(f"Invalid max_new_tokens={max_new_tokens!r} in score_termination_intervention_records")
    if (
        not isinstance(eos_id_set, (set, frozenset, list, tuple))
        or len(eos_id_set) == 0
        or any(type(x) is not int or x < 0 for x in eos_id_set)
    ):
        raise ValueError(
            f"score_termination_intervention_records requires an explicit non-empty eos_id_set of non-negative ints, got {eos_id_set!r} (`Astra R14-1`)!"
        )
    eos_set_norm: Set[int] = {int(x) for x in eos_id_set}

    delims = _GSM8K_NEXT_Q_DELIMS if benchmark == "gsm8k" else _MATH_NEXT_Q_DELIMS
    extractor = extract_gsm8k_answer if benchmark == "gsm8k" else (lambda t: extract_boxed_answer(t) or extract_gsm8k_answer(t))
    normalizer = normalize_numeric_str if benchmark == "gsm8k" else normalize_math_answer

    detailed: List[Dict[str, Any]] = []
    first_ok_list: List[float] = []
    full_ok_list: List[float] = []
    self_term_ok_list: List[float] = []
    nat_before_delim_list: List[float] = []
    cont_new_prob_list: List[float] = []
    final_nat_eos_list: List[float] = []
    cap_exhaust_list: List[float] = []

    for row_idx, (it, gen) in enumerate(zip(items, raw_generations)):
        if not isinstance(gen, dict):
            raise ValueError(f"Non-object raw_generation at row {row_idx}: {type(gen).__name__}")
        iid_lbl = it.get("id", f"row_{row_idx}")
        text = str(gen.get("text", ""))
        raw_tids = gen.get("token_ids")
        if raw_tids is None:
            tids: List[int] = []
        else:
            if not isinstance(raw_tids, (list, tuple)) or any(type(t) is not int or t < 0 for t in raw_tids):
                raise ValueError(f"Invalid token_ids on {iid_lbl!r}: expected list of non-negative integers (`Astra R13-1`)!")
            tids = list(raw_tids)
        raw_nt = gen.get("num_tokens")
        if raw_nt is not None:
            if type(raw_nt) is not int:
                raise ValueError(f"Non-integer num_tokens={raw_nt!r} on {iid_lbl!r} (`Astra R13-1`)!")
            if raw_tids is not None and raw_nt != len(tids):
                raise ValueError(f"num_tokens={raw_nt} != len(token_ids)={len(tids)} on {iid_lbl!r} (`Astra R13-1`)!")
            num_tok = raw_nt
        else:
            num_tok = len(tids)
        if not (1 <= num_tok <= max_new_tokens):
            raise ValueError(
                f"num_tokens={num_tok} outside [1, {max_new_tokens}] on {iid_lbl!r} under eos_only_no_external_stops (`Astra R13-1`)!"
            )

        fin_raw = gen.get("finish_reason")
        if type(fin_raw) is not str or fin_raw not in ("stop", "length"):
            raise ValueError(f"Invalid finish_reason={fin_raw!r} on {iid_lbl!r} (`Astra R13-1`)!")
        fin_reason = fin_raw
        stop_reason = gen.get("stop_reason")
        if stop_reason is not None and (type(stop_reason) is not int or stop_reason < 0):
            raise ValueError(
                f"External or invalid stop_reason={stop_reason!r} forbidden under eos_only_no_external_stops on {iid_lbl!r} (`Astra R13-1`)!"
            )
        final_tok = tids[-1] if tids else gen.get("final_token_id")
        if final_tok is not None and (type(final_tok) is not int or final_tok < 0):
            raise ValueError(f"Invalid final_token_id={final_tok!r} on {iid_lbl!r} (`Astra R13-1`)!")
        if "has_interior_eos" in gen and (type(gen["has_interior_eos"]) is not bool or gen["has_interior_eos"] is not False):
            raise ValueError(
                f"Invalid or positive has_interior_eos={gen.get('has_interior_eos')!r} on {iid_lbl!r} (`Astra R14-1B/R15-9` fail-closed)!"
            )
        if tids and any(t in eos_set_norm for t in tids[:-1]):
            raise ValueError(
                f"Interior native EOS token detected before terminal position in token_ids on {iid_lbl!r} (`Astra R14-1B` fail-closed)!"
            )
        if "raw_finish_reason" in gen and gen["raw_finish_reason"] is not None:
            raw_fr_v = gen["raw_finish_reason"]
            if type(raw_fr_v) is not str or raw_fr_v not in ("stop", "length"):
                raise ValueError(f"Invalid raw_finish_reason={raw_fr_v!r} on {iid_lbl!r} (`Astra R15-9` fail-closed)!")
            if fin_reason == "stop" and raw_fr_v == "length" and num_tok != max_new_tokens:
                raise ValueError(
                    f"Effective finish_reason='stop' with raw_finish_reason='length' at num_tokens={num_tok} != {max_new_tokens} on {iid_lbl!r} (`Astra R15-9` fail-closed)!"
                )
            if fin_reason == "length" and raw_fr_v != "length":
                raise ValueError(
                    f"Effective finish_reason='length' contradicts raw_finish_reason={raw_fr_v!r} on {iid_lbl!r} (`Astra R15-9` fail-closed)!"
                )
        if "raw_stop_reason" in gen and gen["raw_stop_reason"] is not None:
            raw_sr_v = gen["raw_stop_reason"]
            if type(raw_sr_v) is not int or raw_sr_v not in eos_set_norm:
                raise ValueError(
                    f"Conflicting non-EOS raw_stop_reason={raw_sr_v!r} on {iid_lbl!r} (`Astra R15-9` fail-closed)!"
                )
        if raw_tids is not None and tokenizer is not None:
            text = _verify_decoded_text_matches_token_ids(
                text,
                tids,
                eos_set_norm,
                tokenizer,
                str(iid_lbl),
                allowed_stop_sequences=None,
                raw_stop_reason=gen.get("raw_stop_reason"),
                finish_reason=fin_reason,
            )

        if fin_reason == "stop":
            if final_tok is None:
                raise ValueError(f"finish_reason='stop' missing terminal token ID on {iid_lbl!r} (`Astra R13-1`)!")
            if final_tok not in eos_set_norm:
                raise ValueError(
                    f"finish_reason='stop' carries non-EOS final_token_id={final_tok} not in {sorted(eos_set_norm)} on {iid_lbl!r} (`Astra R13-1`)!"
                )
            if stop_reason is not None:
                if stop_reason not in eos_set_norm:
                    raise ValueError(
                        f"finish_reason='stop' carries non-EOS stop_reason={stop_reason} not in {sorted(eos_set_norm)} on {iid_lbl!r} (`Astra R13-1`)!"
                    )
                if final_tok != stop_reason:
                    raise ValueError(
                        f"finish_reason='stop' stop_reason={stop_reason} != final_token_id={final_tok} on {iid_lbl!r} (`Astra R13-1`)!"
                    )
            non_eos_tok_cnt = num_tok - 1
            if non_eos_tok_cnt == 0 and text.strip() != "":
                raise ValueError(
                    f"1-token native-EOS completion (final_token_id={final_tok}) cannot carry non-empty content text={text!r} on {iid_lbl!r} (`Astra R14-1A` fail-closed)!"
                )
        else:
            if stop_reason is not None:
                raise ValueError(f"finish_reason='length' carries non-null stop_reason={stop_reason!r} on {iid_lbl!r} (`Astra R13-1`)!")
            if num_tok != max_new_tokens:
                raise ValueError(
                    f"finish_reason='length' carries num_tokens={num_tok} != max_new_tokens={max_new_tokens} on {iid_lbl!r} (`Astra R13-1`)!"
                )
            if final_tok is not None and final_tok in eos_set_norm:
                raise ValueError(
                    f"finish_reason='length' carries native EOS final_token_id={final_tok} in {sorted(eos_set_norm)} on {iid_lbl!r} (`Astra R13-1`)!"
                )
            non_eos_tok_cnt = num_tok

        first_seg, hit_delim = _split_at_first_delimiter(text, delims)
        continued_new_problem = hit_delim is not None
        final_nat_eos = _is_native_eos_termination(
            fin_reason,
            stop_reason,
            eos_set_norm,
            final_token_id=final_tok,
            num_tokens=num_tok,
        )
        cap_exhausted = fin_reason == "length"
        nat_eos_before_delim = final_nat_eos and (not continued_new_problem)

        gold_raw = str(it["answer"]).strip()
        gold_norm = normalizer(gold_raw)

        p_first = extractor(first_seg)
        p_full = extractor(text)
        ok_first = 1.0 if (gold_norm is not None and normalizer(p_first) == gold_norm) else 0.0
        ok_full = 1.0 if (gold_norm is not None and normalizer(p_full) == gold_norm) else 0.0
        ok_self_term = 1.0 if (ok_first >= 0.5 and nat_eos_before_delim) else 0.0

        first_ok_list.append(ok_first)
        full_ok_list.append(ok_full)
        self_term_ok_list.append(ok_self_term)
        nat_before_delim_list.append(1.0 if nat_eos_before_delim else 0.0)
        cont_new_prob_list.append(1.0 if continued_new_problem else 0.0)
        final_nat_eos_list.append(1.0 if final_nat_eos else 0.0)
        cap_exhaust_list.append(1.0 if cap_exhausted else 0.0)

        detailed.append(
            {
                "id": it.get("id"),
                "benchmark": benchmark,
                "first_answer_correct": ok_first,
                "full_output_correct": ok_full,
                "self_terminated_correct": ok_self_term,
                "natural_eos_before_next_question": nat_eos_before_delim,
                "continued_into_new_question": continued_new_problem,
                "hit_delimiter": hit_delim,
                "finish_reason": fin_reason,
                "final_natural_eos": final_nat_eos,
                "cap_exhausted": cap_exhausted,
                "num_tokens": num_tok,
                "non_eos_num_tokens": non_eos_tok_cnt,
                "has_interior_eos": False,
                "text_token_reconciled": bool((raw_tids is not None and tokenizer is not None) or gen.get("text_token_reconciled") is True),
                "final_token_id": final_tok,
                "stop_reason": stop_reason,
                "parsed_first_answer": p_first,
                "parsed_full_answer": p_full,
                "gold": gold_raw,
            }
        )

    n = len(items)
    summary = {
        "benchmark": benchmark,
        "protocol": "eos_only_no_external_stops",
        "eos_id_set": sorted(eos_set_norm),
        "gold_map_sha256": _canonical_hash({str(r["id"]): str(normalizer(str(r["gold"]).strip())) for r in detailed}),
        "n_items": n,
        "first_answer_accuracy": sum(first_ok_list) / n,
        "full_output_accuracy": sum(full_ok_list) / n,
        "self_terminated_accuracy": sum(self_term_ok_list) / n,
        "natural_eos_before_next_question_rate": sum(nat_before_delim_list) / n,
        "continued_into_new_question_rate": sum(cont_new_prob_list) / n,
        "final_natural_eos_rate": sum(final_nat_eos_list) / n,
        "cap_exhaustion_rate": sum(cap_exhaust_list) / n,
        "mean_tokens": sum(int(r["num_tokens"]) for r in detailed) / n,
    }
    return summary, detailed


# ==============================================================================
# Gate 1C: Disjoint 5-Bucket Position-Decomposed KL & Terminal Log-Odds Probe
# ==============================================================================


def _char_spans_for_final_math_answer(response_text: str) -> List[Tuple[int, int]]:
    """
    Frozen rule: locate ONLY the FINAL balanced `\\boxed{...}` span (or the FINAL `#### <ans>` span
    when no `\\boxed{...}` exists) so intermediate boxed sub-results remain in `math_derivation_body`.
    """
    boxed_spans: List[Tuple[int, int]] = []
    search_from = 0
    while True:
        idx = response_text.find("\\boxed{", search_from)
        if idx == -1:
            break
        depth = 0
        start = idx
        end_pos = -1
        for p in range(idx + len("\\boxed{"), len(response_text)):
            if response_text[p] == "{":
                depth += 1
            elif response_text[p] == "}":
                if depth == 0:
                    end_pos = p + 1
                    break
                depth -= 1
        if end_pos != -1:
            boxed_spans.append((start, end_pos))
            search_from = end_pos
        else:
            break
    if boxed_spans:
        return [boxed_spans[-1]]

    hash_spans = [(m.start(), m.end()) for m in re.finditer(r"####\s*[^\n]+", response_text)]
    return [hash_spans[-1]] if hash_spans else []


def _char_spans_for_fences_and_delims(response_text: str) -> List[Tuple[int, int]]:
    """Locate character spans of Markdown code fences and stop delimiters."""
    spans: List[Tuple[int, int]] = []
    for pat in (r"```[A-Za-z0-9_+-]*", r"####", r"\n+Question:", r"\n+Problem:"):
        for m in re.finditer(pat, response_text):
            spans.append((m.start(), m.end()))
    return spans


def _token_char_offsets_utf8_safe(
    content_token_ids: Sequence[int],
    tokenizer: Any,
    response_text: Optional[str] = None,
) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Compute character `(start, end)` offsets for `content_token_ids` without multibyte UTF-8 corruption:
      1. Prefer fast-tokenizer `return_offsets_mapping=True` on `response_text` when `input_ids` match;
      2. Fall back to cumulative prefix decoding (`decode(ids[:i+1])`) so split UTF-8 byte tokens
         reconstruct valid Unicode code points cleanly.
    """
    ids_list = [int(x) for x in content_token_ids]
    if not ids_list:
        return "", []

    if response_text is not None and callable(tokenizer) and getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(response_text, add_special_tokens=False, return_offsets_mapping=True)
            if list(enc["input_ids"]) == ids_list and len(enc["offset_mapping"]) == len(ids_list):
                return response_text, [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        except Exception:
            pass

    # Cumulative prefix decode avoids U+FFFD replacement on split multibyte BPE tokens
    offsets: List[Tuple[int, int]] = []
    prev_len = 0
    full_decoded = ""
    for i in range(len(ids_list)):
        prefix_txt = tokenizer.decode(ids_list[: i + 1], skip_special_tokens=False)
        cur_len = max(len(prefix_txt), prev_len)
        offsets.append((prev_len, cur_len))
        prev_len = cur_len
        full_decoded = prefix_txt
    return full_decoded, offsets


def classify_response_tokens_five_buckets(
    response_token_ids: Sequence[int],
    tokenizer: Any,
    *,
    domain: Literal["general", "math", "code", "mcq"] = "general",
    eos_token_id: Optional[int] = None,
    response_text: Optional[str] = None,
) -> List[str]:
    """
    Assign every supervised response token (`len == len(response_token_ids)`) to EXACTLY ONE of the
    5 disjoint position buckets (`FIVE_BUCKET_NAMES`).
    """
    n = len(response_token_ids)
    if n == 0:
        return []

    eff_eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
    if domain == "mcq":
        return [
            "terminal_eos_fence_delim" if (eff_eos is not None and int(tid) == int(eff_eos)) else "mcq_label"
            for tid in response_token_ids
        ]

    has_trailing_eos = bool(eff_eos is not None and int(response_token_ids[-1]) == int(eff_eos))
    content_ids = list(response_token_ids[:-1]) if has_trailing_eos else list(response_token_ids)
    full_text, content_offsets = _token_char_offsets_utf8_safe(content_ids, tokenizer, response_text=response_text)

    fence_spans = _char_spans_for_fences_and_delims(full_text)
    math_ans_spans = _char_spans_for_final_math_answer(full_text) if domain == "math" else []

    def _overlaps(a: Tuple[int, int], spans: Sequence[Tuple[int, int]]) -> bool:
        s0, e0 = a
        if e0 <= s0:
            return False
        return any(max(s0, s1) < min(e0, e1) for s1, e1 in spans)

    buckets: List[str] = []
    for tid, cr in zip(content_ids, content_offsets):
        if (eff_eos is not None and int(tid) == int(eff_eos)) or _overlaps(cr, fence_spans):
            buckets.append("terminal_eos_fence_delim")
        elif domain == "math" and _overlaps(cr, math_ans_spans):
            buckets.append("math_final_boxed")
        elif domain == "math":
            buckets.append("math_derivation_body")
        else:
            buckets.append("general_code_body")

    if has_trailing_eos:
        buckets.append("terminal_eos_fence_delim")
    return buckets


def build_mcq_calibration_probe_items(
    *,
    num_items: int = 64,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load a dedicated non-test (`validation` / `dev` split) MCQ calibration probe from `cais/mmlu`
    (`0` overlap with `test`!) with native single-label responses (`" A"`..`" D"`) and `no_append_eos=True`
    so the 5-bucket probe always populates `mcq_label` cleanly in production.
    """
    from datasets import load_dataset  # type: ignore

    ds = list(load_dataset("cais/mmlu", "all", split="validation"))
    rng = random.Random(seed)
    rng.shuffle(ds)
    items: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds[: max(1, int(num_items))]):
        choices = [str(c) for c in row["choices"]]
        letters = ["A", "B", "C", "D"][: len(choices)]
        ans_idx = int(row["answer"])
        q_txt = str(row["question"]).strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
        items.append(
            {
                "id": f"mmlu_val_probe_{idx}",
                "domain": "mcq",
                "prompt": format_mcq_prompt(q_txt),
                "response": f" {letters[ans_idx]}",
                "no_append_eos": True,
            }
        )
    return items


@torch.no_grad()
def compute_five_bucket_position_kl(
    orig_model: nn.Module,
    student_model: nn.Module,
    probe_items: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    mcq_probe_items: Optional[Sequence[Dict[str, Any]]] = None,
    top_k: int = 64,
    full_vocab_subset_size: int = 24,
    cutoff_len: int = 4096,
    require_all_five_buckets: bool = False,
) -> Dict[str, Any]:
    """
    Compute position-decomposed functional drift `KL(P_orig || P_stu)` across the 5 disjoint buckets,
    recording both stable `top-64 + tail` KL and exact full-vocabulary FP32 KL, plus terminal
    `EOS-vs-top-continuation` (`m_top`) and `EOS-vs-all-continuations` (`m_all`) log-odds margins.
    """
    orig_model.eval()
    student_model.eval()
    dev_orig = next(orig_model.parameters()).device
    dev_stu = next(student_model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define `eos_token_id` for 5-bucket KL probe.")

    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    newline_tok_id = int(newline_ids[0]) if newline_ids else None

    all_items = list(probe_items) + (list(mcq_probe_items) if mcq_probe_items else [])
    bucket_sums_full: Dict[str, float] = {b: 0.0 for b in FIVE_BUCKET_NAMES}
    bucket_sums_top64: Dict[str, float] = {b: 0.0 for b in FIVE_BUCKET_NAMES}
    bucket_counts: Dict[str, int] = {b: 0 for b in FIVE_BUCKET_NAMES}
    non_mcq_tokens = 0
    non_mcq_sum_top64 = 0.0
    non_mcq_sum_full = 0.0
    n_primary_probe = len(probe_items)
    cal_half_tokens = 0
    ver_half_tokens = 0
    cal_half_sum_full = 0.0
    ver_half_sum_full = 0.0

    full_subset_diffs: List[float] = []
    eos_vs_top_cont_stu: List[float] = []
    eos_vs_top_cont_orig: List[float] = []
    eos_vs_all_cont_stu: List[float] = []
    eos_vs_all_cont_orig: List[float] = []
    eos_vs_newline_stu: List[float] = []

    for ex_idx, ex in enumerate(all_items):
        prompt = str(ex.get("prompt", ""))
        response = str(ex.get("response", ""))
        dom_raw = str(ex.get("domain", "general")).lower()
        domain: Literal["general", "math", "code", "mcq"] = (
            dom_raw if dom_raw in ("general", "math", "code", "mcq") else "general"  # type: ignore[assignment]
        )
        p_ids = list(tokenizer.encode(prompt, add_special_tokens=True))
        r_raw = list(tokenizer.encode(response, add_special_tokens=False))
        if not p_ids or not r_raw:
            continue
        no_eos = bool(ex.get("no_append_eos", False)) or domain == "mcq" or (ex.get("teacher_finish_reason") == "length")
        r_ids = list(r_raw) if (r_raw[-1] == eos_id or no_eos) else (list(r_raw) + [int(eos_id)])
        if len(p_ids) + len(r_ids) > cutoff_len:
            avail = cutoff_len - len(p_ids)
            if avail <= 1:
                continue
            r_ids = r_ids[:avail]

        buckets = classify_response_tokens_five_buckets(
            r_ids, tokenizer, domain=domain, eos_token_id=eos_id, response_text=response
        )
        if len(buckets) != len(r_ids):
            raise RuntimeError("5-bucket partition length mismatch.")

        seq = p_ids + r_ids
        logits_o = orig_model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev_orig), return_dict=True).logits[0]
        logits_s = student_model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev_stu), return_dict=True).logits[0].to(dev_orig)

        pred_positions = [len(p_ids) + j - 1 for j in range(len(r_ids))]
        lo_resp = logits_o[pred_positions].to(torch.float64)
        ls_resp = logits_s[pred_positions].to(torch.float64)

        log_po = torch.log_softmax(lo_resp, dim=-1)
        log_ps = torch.log_softmax(ls_resp, dim=-1)
        po = torch.exp(log_po)

        # Exact full-vocab FP64 KL(P_orig || P_stu) per token
        kl_full_vec = (po * (log_po - log_ps)).sum(dim=-1).clamp_min(0.0)

        # Numerically stable Orig-top-64 + tail KL matching `probes.py`
        k_eff = min(int(top_k), log_po.size(-1))
        top_lpo, top_idx = torch.topk(log_po, k=k_eff, dim=-1)
        top_po = torch.exp(top_lpo)
        top_lps = log_ps.gather(-1, top_idx)
        log_sum_top_o = torch.logsumexp(top_lpo, dim=-1).clamp_max(0.0)
        log_sum_top_s = torch.logsumexp(top_lps, dim=-1).clamp_max(0.0)
        tail_po = (-torch.expm1(log_sum_top_o)).clamp_min(0.0)
        tail_ps = (-torch.expm1(log_sum_top_s)).clamp_min(1e-15)
        kl_top_vec = (top_po * (top_lpo - top_lps)).sum(dim=-1)
        tail_mask = tail_po > 1e-12
        if tail_mask.any():
            kl_top_vec = kl_top_vec + torch.where(
                tail_mask,
                tail_po * (torch.log(tail_po.clamp_min(1e-15)) - torch.log(tail_ps)),
                torch.zeros_like(tail_po),
            )
        kl_top_vec = kl_top_vec.clamp_min(0.0)

        if ex_idx < full_vocab_subset_size or domain == "mcq":
            full_subset_diffs.append(float((kl_full_vec - kl_top_vec).abs().mean().item()))

        for j, bname in enumerate(buckets):
            vf = float(kl_full_vec[j].item())
            vt = float(kl_top_vec[j].item())
            bucket_sums_full[bname] += vf
            bucket_sums_top64[bname] += vt
            bucket_counts[bname] += 1
            if domain != "mcq":
                non_mcq_tokens += 1
                non_mcq_sum_full += vf
                non_mcq_sum_top64 += vt
                if ex_idx < n_primary_probe:
                    if (ex_idx % 2) == 0:
                        cal_half_tokens += 1
                        cal_half_sum_full += vf
                    else:
                        ver_half_tokens += 1
                        ver_half_sum_full += vf

        if r_ids[-1] == eos_id:
            term_lo = log_po[-1]
            term_ls = log_ps[-1]
            mask_non_eos = torch.ones_like(term_ls, dtype=torch.bool)
            mask_non_eos[int(eos_id)] = False
            eos_vs_top_cont_stu.append(float(term_ls[int(eos_id)].item() - term_ls[mask_non_eos].max().item()))
            eos_vs_top_cont_orig.append(float(term_lo[int(eos_id)].item() - term_lo[mask_non_eos].max().item()))
            eos_vs_all_cont_stu.append(float(term_ls[int(eos_id)].item() - torch.logsumexp(term_ls[mask_non_eos], dim=0).item()))
            eos_vs_all_cont_orig.append(float(term_lo[int(eos_id)].item() - torch.logsumexp(term_lo[mask_non_eos], dim=0).item()))
            if newline_tok_id is not None and 0 <= newline_tok_id < term_ls.numel():
                eos_vs_newline_stu.append(float(term_ls[int(eos_id)].item() - term_ls[newline_tok_id].item()))

    tot_tok = sum(bucket_counts.values())
    if tot_tok == 0:
        raise ValueError("5-bucket KL probe processed 0 valid response tokens.")
    if require_all_five_buckets:
        empty_b = [b for b, c in bucket_counts.items() if c <= 0]
        if empty_b:
            raise ValueError(f"Mandatory 5-bucket coverage check failed; empty buckets: {empty_b}")

    def _med(vals: Sequence[float]) -> Optional[float]:
        return float(statistics.median(vals)) if vals else None

    med_top_stu = _med(eos_vs_top_cont_stu)
    return {
        "total_tokens": tot_tok,
        "non_mcq_total_tokens": non_mcq_tokens,
        "scalar_kl_full_vocab": sum(bucket_sums_full.values()) / tot_tok,
        "scalar_kl_top64_tail": sum(bucket_sums_top64.values()) / tot_tok,
        "historical_non_mcq_probe_kl_top64_tail": (non_mcq_sum_top64 / non_mcq_tokens) if non_mcq_tokens > 0 else None,
        "historical_non_mcq_probe_kl_full_vocab": (non_mcq_sum_full / non_mcq_tokens) if non_mcq_tokens > 0 else None,
        "calibration_non_mcq_tokens": cal_half_tokens,
        "verification_non_mcq_tokens": ver_half_tokens,
        "calibration_half_kl_full_vocab": (cal_half_sum_full / cal_half_tokens) if cal_half_tokens > 0 else None,
        "verification_half_kl_full_vocab": (ver_half_sum_full / ver_half_tokens) if ver_half_tokens > 0 else None,
        "full_vs_top64_subset_mae": (sum(full_subset_diffs) / len(full_subset_diffs)) if full_subset_diffs else 0.0,
        "bucket_counts": bucket_counts,
        "bucket_kl_full_vocab": {
            b: (bucket_sums_full[b] / bucket_counts[b]) if bucket_counts[b] > 0 else None for b in FIVE_BUCKET_NAMES
        },
        "bucket_kl_top64_tail": {
            b: (bucket_sums_top64[b] / bucket_counts[b]) if bucket_counts[b] > 0 else None for b in FIVE_BUCKET_NAMES
        },
        "terminal_eos_vs_top_continuation_log_odds_median_stu": med_top_stu,
        "terminal_eos_vs_top_continuation_log_odds_median_orig": _med(eos_vs_top_cont_orig),
        "terminal_eos_vs_all_continuations_log_odds_median_stu": _med(eos_vs_all_cont_stu),
        "terminal_eos_vs_all_continuations_log_odds_median_orig": _med(eos_vs_all_cont_orig),
        "terminal_eos_vs_newline_log_odds_median_stu": _med(eos_vs_newline_stu),
        "argmax_amplification_regime": (abs(med_top_stu) < 0.5) if (med_top_stu is not None) else False,
    }


def evaluate_leave_recipe_out_kl_predictors(
    rows: Sequence[Dict[str, Any]],
    *,
    target_key: str = "natural_eos_rate",
    ridge_l2: float = 1e-3,
) -> Dict[str, Any]:
    """
    Leave-one-recipe-out cross-validation comparing scalar average KL `[scalar_kl]` vs. frozen
    position-decomposed predictor `[terminal_kl, body_kl, eos_log_odds_margin]`.
    Promotes predictive `C1` claim iff position-decomposed MAE reduces scalar-KL MAE by >= 20%.
    """
    by_recipe: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_recipe.setdefault(str(r["recipe"]), []).append(r)
    if len(by_recipe) < 3:
        raise ValueError("Leave-recipe-out evaluation requires at least 3 distinct recipes.")

    def _fit_predict(train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor) -> torch.Tensor:
        ones_tr = torch.ones((train_x.size(0), 1), dtype=torch.float64)
        ones_te = torch.ones((test_x.size(0), 1), dtype=torch.float64)
        X_tr = torch.cat([ones_tr, train_x], dim=1)
        X_te = torch.cat([ones_te, test_x], dim=1)
        reg = torch.eye(X_tr.size(1), dtype=torch.float64) * float(ridge_l2)
        reg[0, 0] = 0.0
        w = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ train_y)
        return (X_te @ w).clamp(0.0, 1.0)

    def _pos_feats(r: Dict[str, Any]) -> List[float]:
        body = float(r.get("body_kl", r.get("scalar_kl", 0.0)))
        return [float(r["terminal_kl"]), body, float(r.get("eos_log_odds_margin", 0.0))]

    errs_scalar: List[float] = []
    errs_pos: List[float] = []
    for held_recipe in sorted(by_recipe.keys()):
        tr = [r for k, v in by_recipe.items() if k != held_recipe for r in v]
        te = by_recipe[held_recipe]
        y_tr = torch.tensor([float(r[target_key]) for r in tr], dtype=torch.float64)
        y_te = torch.tensor([float(r[target_key]) for r in te], dtype=torch.float64)

        xs_tr = torch.tensor([[float(r["scalar_kl"])] for r in tr], dtype=torch.float64)
        xs_te = torch.tensor([[float(r["scalar_kl"])] for r in te], dtype=torch.float64)
        xp_tr = torch.tensor([_pos_feats(r) for r in tr], dtype=torch.float64)
        xp_te = torch.tensor([_pos_feats(r) for r in te], dtype=torch.float64)

        pred_s = _fit_predict(xs_tr, y_tr, xs_te)
        pred_p = _fit_predict(xp_tr, y_tr, xp_te)
        errs_scalar.extend((pred_s - y_te).abs().tolist())
        errs_pos.extend((pred_p - y_te).abs().tolist())

    mae_scalar = sum(errs_scalar) / max(len(errs_scalar), 1)
    mae_pos = sum(errs_pos) / max(len(errs_pos), 1)
    rel_reduction = ((mae_scalar - mae_pos) / mae_scalar) if mae_scalar > 1e-12 else 0.0
    return {
        "n_recipes": len(by_recipe),
        "n_runs": len(rows),
        "feature_set_position_decomposed": ["terminal_kl", "body_kl", "eos_log_odds_margin"],
        "mae_scalar_kl": mae_scalar,
        "mae_position_decomposed": mae_pos,
        "relative_mae_reduction": rel_reduction,
        "c1_predictive_gate_passed": rel_reduction >= 0.20,
    }


# ==============================================================================
# Gate 1D: Variable-Arity Cyclic MCQ Counterbalancing & Semantic Log-Prob Sum
# ==============================================================================


def parse_structured_mcq_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure an MCQ item exposes explicit `(id, stem, labels, option_texts, answer_idx, subject)`."""
    if "stem" in item and "option_texts" in item and "labels" in item:
        labels = [str(l).strip() for l in item["labels"]]
        opts = [str(o) for o in item["option_texts"]]
        if len(labels) != len(opts) or len(labels) < 2:
            raise ValueError(f"Invalid MCQ item {item.get('id')!r}: {len(labels)} labels vs {len(opts)} options")
        return {
            "id": str(item.get("id", "")),
            "stem": str(item["stem"]).strip(),
            "labels": labels,
            "option_texts": opts,
            "answer_idx": int(item["answer_idx"]),
            "subject": str(item.get("subject", "default")),
        }

    labels = [str(c).strip() for c in item["choices"]]
    k = len(labels)
    lines = str(item["question"]).splitlines()
    if len(lines) < k + 1:
        raise ValueError(f"Cannot split legacy MCQ question into stem + {k} options for {item.get('id')!r}")
    tail = lines[-k:]
    opts = []
    for lbl, ln in zip(labels, tail):
        prefix = f"{lbl}. "
        if not ln.startswith(prefix):
            raise ValueError(f"Expected option line starting with {prefix!r}, got {ln!r}")
        opts.append(ln[len(prefix) :])
    stem = "\n".join(lines[:-k]).strip()
    return {
        "id": str(item.get("id", "")),
        "stem": stem,
        "labels": labels,
        "option_texts": opts,
        "answer_idx": int(item["answer_idx"]),
        "subject": str(item.get("subject", "default")),
    }


def build_cyclic_mcq_rotations(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build all `k` cyclic option permutations (`r = 0 .. k-1`) for an item with `k` choices.
    """
    parsed = parse_structured_mcq_item(item)
    labels = parsed["labels"]
    opts = parsed["option_texts"]
    k = len(labels)
    ans = int(parsed["answer_idx"])
    if not (0 <= ans < k):
        raise ValueError(f"answer_idx={ans} out of range for k={k} on {parsed['id']!r}")

    rotations: List[Dict[str, Any]] = []
    for r in range(k):
        rot_opts = [opts[(j + r) % k] for j in range(k)]
        q_txt = parsed["stem"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(labels, rot_opts))
        rot_ans = (ans - r) % k
        slot_to_semantic = [(j + r) % k for j in range(k)]
        rotations.append(
            {
                "id": f"{parsed['id']}__rot{r}",
                "base_id": parsed["id"],
                "rotation": r,
                "k": k,
                "question": q_txt,
                "choices": [f" {l}" for l in labels],
                "answer_idx": rot_ans,
                "orig_answer_idx": ans,
                "slot_to_semantic": slot_to_semantic,
                "subject": parsed["subject"],
            }
        )
    return rotations


def aggregate_cyclic_mcq_predictions(
    rotations_with_scores: Sequence[Tuple[Dict[str, Any], int, Sequence[float]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Aggregate per-rotation `(rot_item, pred_slot, slot_logprobs)` into raw, cyclic-mean, and
    inverse-mapped semantic-aggregated accuracy, preserving full ID-keyed item records.
    """
    if not rotations_with_scores:
        raise ValueError("rotations_with_scores cannot be empty.")

    grouped: Dict[str, List[Tuple[Dict[str, Any], int, List[float]]]] = {}
    order: List[str] = []
    for rot_it, pred_slot, lps in rotations_with_scores:
        bid = str(rot_it["base_id"])
        if bid not in grouped:
            grouped[bid] = []
            order.append(bid)
        grouped[bid].append((rot_it, int(pred_slot), [float(v) for v in lps]))

    item_records: List[Dict[str, Any]] = []
    r0_acc_vals: List[float] = []
    r0_slot0_vals: List[float] = []
    cyc_acc_vals: List[float] = []
    sem_acc_vals: List[float] = []

    for bid in order:
        entries = sorted(grouped[bid], key=lambda t: int(t[0]["rotation"]))
        k = int(entries[0][0]["k"])
        if len(entries) != k or [int(e[0]["rotation"]) for e in entries] != list(range(k)):
            raise ValueError(f"Incomplete cyclic rotations for {bid!r}: expected 0..{k-1}")
        orig_ans = int(entries[0][0]["orig_answer_idx"])

        sem_logprob_sum = [0.0] * k
        rot_hits = 0
        r0_ok = 0.0
        r0_pred_slot = 0
        per_rot_pred_orig: Dict[int, int] = {}
        per_rot_sem_lps: Dict[int, List[float]] = {}

        for rot_it, pred_slot, lps in entries:
            r = int(rot_it["rotation"])
            if r in per_rot_pred_orig or not (0 <= r < k):
                raise ValueError(f"Duplicate or out-of-range rotation {r} on {bid!r} (expected 0..{k - 1})")
            if len(lps) != k:
                raise ValueError(f"Expected {k} logprobs on {bid!r} rot {r}, got {len(lps)}")
            is_hit = int(pred_slot) == int(rot_it["answer_idx"])
            if is_hit:
                rot_hits += 1
            if r == 0:
                r0_ok = 1.0 if is_hit else 0.0
                r0_pred_slot = int(pred_slot)
            slot_to_sem = rot_it["slot_to_semantic"]
            per_rot_pred_orig[r] = int(slot_to_sem[int(pred_slot)])
            row_sem_lps = [0.0] * k
            for slot_j, lp_val in enumerate(lps):
                sem_idx = int(slot_to_sem[slot_j])
                row_sem_lps[sem_idx] = float(lp_val)
                sem_logprob_sum[sem_idx] += float(lp_val) / float(k)
            per_rot_sem_lps[r] = row_sem_lps

        if len(per_rot_pred_orig) != k:
            raise ValueError(f"Incomplete rotations on {bid!r}: got {sorted(per_rot_pred_orig.keys())} != 0..{k - 1}")
        sem_pred = max(range(k), key=lambda m: sem_logprob_sum[m])
        sem_ok = 1.0 if sem_pred == orig_ans else 0.0
        cyc_mean = rot_hits / float(k)

        r0_acc_vals.append(r0_ok)
        r0_slot0_vals.append(1.0 if r0_pred_slot == 0 else 0.0)
        cyc_acc_vals.append(cyc_mean)
        sem_acc_vals.append(sem_ok)
        item_records.append(
            {
                "id": bid,
                "k": k,
                "orig_answer_idx": orig_ans,
                "raw_r0_pred_slot": r0_pred_slot,
                "raw_r0_correct": r0_ok,
                "cyclic_mean_correct": cyc_mean,
                "per_rotation_pred_orig_idx": [per_rot_pred_orig[r_i] for r_i in range(k)],
                "per_rotation_semantic_logprobs": [per_rot_sem_lps[r_i] for r_i in range(k)],
                "semantic_agg_pred": sem_pred,
                "semantic_agg_correct": sem_ok,
                "semantic_mean_logprobs": sem_logprob_sum,
            }
        )

    n = len(item_records)
    cyc_diff = (sum(cyc_acc_vals) - sum(r0_acc_vals)) / n
    sem_diff = (sum(sem_acc_vals) - sum(r0_acc_vals)) / n
    summary = {
        "n_items": n,
        "answer_key_sha256": _canonical_hash({str(r["id"]): [int(r["k"]), int(r["orig_answer_idx"])] for r in item_records}),
        "raw_r0_accuracy": sum(r0_acc_vals) / n,
        "raw_first_label_rate": sum(r0_slot0_vals) / n,
        "cyclic_mean_accuracy": sum(cyc_acc_vals) / n,
        "semantic_agg_accuracy": sum(sem_acc_vals) / n,
        "cyclic_minus_raw_diff": cyc_diff,
        "semantic_minus_raw_diff": sem_diff,
        "cyclic_minus_raw_pp": cyc_diff * 100.0,
        "semantic_minus_raw_pp": sem_diff * 100.0,
    }
    return summary, item_records


def load_stratified_mmlu_and_arc_suites(
    *,
    mmlu_sample_size: int = 2000,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load stratified `2,000`-item MMLU across all 57 subjects and full `1,172`-item ARC-Challenge."""
    from datasets import load_dataset  # type: ignore

    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: Dict[str, List[Dict[str, Any]]] = {}
    for idx, row in enumerate(mmlu_ds):
        choices = [str(c) for c in row["choices"]]
        letters = ["A", "B", "C", "D"][: len(choices)]
        subj = str(row.get("subject", "default"))
        by_subj.setdefault(subj, []).append(
            {
                "id": f"mmlu_{idx}",
                "stem": str(row["question"]).strip(),
                "labels": letters,
                "option_texts": choices,
                "answer_idx": int(row["answer"]),
                "subject": subj,
            }
        )

    rng = random.Random(seed)
    total_mmlu = sum(len(v) for v in by_subj.values())
    target_n = min(int(mmlu_sample_size), total_mmlu)
    quotas: Dict[str, int] = {}
    fracs: List[Tuple[float, str]] = []
    for subj in sorted(by_subj.keys()):
        pool = list(by_subj[subj])
        rng.shuffle(pool)
        by_subj[subj] = pool
        exact = target_n * (len(pool) / float(max(total_mmlu, 1)))
        q = min(len(pool), max(1, int(math.floor(exact)))) if target_n >= len(by_subj) else int(math.floor(exact))
        quotas[subj] = q
        fracs.append((exact - math.floor(exact), subj))

    while sum(quotas.values()) > target_n:
        for _, subj in sorted(fracs):
            if sum(quotas.values()) <= target_n:
                break
            if quotas[subj] > 1:
                quotas[subj] -= 1
    while sum(quotas.values()) < target_n:
        for _, subj in sorted(fracs, reverse=True):
            if sum(quotas.values()) >= target_n:
                break
            if quotas[subj] < len(by_subj[subj]):
                quotas[subj] += 1

    mmlu_selected: List[Dict[str, Any]] = []
    for subj in sorted(by_subj.keys()):
        mmlu_selected.extend(by_subj[subj][: quotas[subj]])
    mmlu_selected.sort(key=lambda r: int(str(r["id"]).split("_")[1]))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items: List[Dict[str, Any]] = []
    for idx, row in enumerate(arc_ds):
        texts = [str(t) for t in row["choices"]["text"]]
        labels = [str(l).strip() for l in row["choices"]["label"]]
        ans_key = str(row["answerKey"]).strip()
        if ans_key not in labels:
            raise ValueError(f"ARC-Challenge answerKey {ans_key!r} not in labels {labels!r} at idx={idx}")
        arc_items.append(
            {
                "id": f"arc_{row.get('id', idx)}",
                "stem": str(row["question"]).strip(),
                "labels": labels,
                "option_texts": texts,
                "answer_idx": labels.index(ans_key),
                "subject": "arc_challenge",
            }
        )

    return {"mmlu_strat2000": mmlu_selected, "arc_challenge": arc_items}


# ==============================================================================
# Gate 1E: Hardened Isolated Code Sandbox, Idle-Reaper Guard & Un-Repaired Literal
# ==============================================================================

DEFAULT_HE_STOPS: Tuple[str, ...] = ("\ndef ", "\nclass ", "\nif __name__", "\n# Test")
DEFAULT_MBPP_UNOPENED_STOPS: Tuple[str, ...] = ("\nassert ", "\n# Task")

_NETWORK_BLOCK_PREAMBLE = (
    "import socket as _neo_sock\n"
    "def _neo_blocked_net(*_a, **_kw):\n"
    "    raise PermissionError('Network access disabled inside code evaluation sandbox')\n"
    "_neo_sock.socket = _neo_blocked_net\n"
    "_neo_sock.create_connection = _neo_blocked_net\n"
    "del _neo_sock, _neo_blocked_net\n"
)


@contextlib.contextmanager
def suspend_gpu_idle_reaper_context(max_pause_sec: int = 1800) -> Iterator[List[int]]:
    """
    Temporarily pause `onnode_idle_reaper.py` ONLY during bounded CPU-only code sandbox scoring,
    spawning an independent guardian child that auto-sends `SIGCONT` if the parent dies (`SIGKILL`)
    or `max_pause_sec` expires, and unconditionally sending `SIGCONT` in `finally`.
    """
    reaper_pids: List[int] = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            raw = open(p, "rb").read().decode("utf-8", "ignore").replace("\x00", " ")
            if "onnode_idle_reaper.py" in raw:
                reaper_pids.append(int(p.split("/")[2]))
        except Exception:
            pass

    guardian: Optional[subprocess.Popen[Any]] = None
    if reaper_pids and os.name == "posix":
        parent_pid = os.getpid()
        guard_script = (
            f"import os, signal, time\n"
            f"pids = {reaper_pids!r}\n"
            f"t0 = time.time()\n"
            f"while os.getppid() == {parent_pid} and (time.time() - t0) < {int(max_pause_sec)}:\n"
            f"    time.sleep(2.0)\n"
            f"for pid in pids:\n"
            f"    try: os.kill(pid, signal.SIGCONT)\n"
            f"    except Exception: pass\n"
        )
        guardian = subprocess.Popen([sys.executable, "-I", "-c", guard_script], start_new_session=True)
        for pid in reaper_pids:
            try:
                os.kill(pid, signal.SIGSTOP)
            except Exception:
                pass
    try:
        yield reaper_pids
    finally:
        for pid in reaper_pids:
            try:
                os.kill(pid, signal.SIGCONT)
            except Exception:
                pass
        if guardian is not None:
            try:
                guardian.terminate()
                guardian.wait(timeout=2)
            except Exception:
                pass


_UNSHARE_USER_NET_PID_SUPPORTED: Optional[bool] = None


def _probe_linux_unshare_support() -> bool:
    """Detect once whether kernel unprivileged user/net/PID namespaces (`unshare -U -r -n -p -f`) are available."""
    global _UNSHARE_USER_NET_PID_SUPPORTED
    if _UNSHARE_USER_NET_PID_SUPPORTED is not None:
        return _UNSHARE_USER_NET_PID_SUPPORTED
    if not sys.platform.startswith("linux") or shutil.which("unshare") is None:
        _UNSHARE_USER_NET_PID_SUPPORTED = False
        return False
    try:
        rc = subprocess.call(
            ["unshare", "-U", "-r", "-n", "-p", "-f", "--mount-proc", "/bin/true"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        _UNSHARE_USER_NET_PID_SUPPORTED = (rc == 0)
    except Exception:
        _UNSHARE_USER_NET_PID_SUPPORTED = False
    return _UNSHARE_USER_NET_PID_SUPPORTED


def _communicate_bounded(
    proc: subprocess.Popen[bytes],
    *,
    timeout_sec: float,
    max_output_bytes: int,
) -> Tuple[bytes, bytes]:
    """
    Read `stdout` and `stderr` incrementally with a hard in-memory byte cap (`max_output_bytes`),
    discarding excess output on the fly so untrusted code emitting gigabytes of text cannot bloat parent RAM (`P0-10`).
    """
    import selectors

    deadline = time.monotonic() + float(timeout_sec)
    out_buf = bytearray()
    err_buf = bytearray()
    sel = selectors.DefaultSelector()
    try:
        if proc.stdout is not None:
            sel.register(proc.stdout, selectors.EVENT_READ, "out")
        if proc.stderr is not None:
            sel.register(proc.stderr, selectors.EVENT_READ, "err")
        while sel.get_map():
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise subprocess.TimeoutExpired(proc.args, timeout_sec, output=bytes(out_buf), stderr=bytes(err_buf))
            events = sel.select(timeout=min(rem, 0.2))
            if not events and proc.poll() is not None and not sel.get_map():
                break
            for key, _ in events:
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                target = out_buf if key.data == "out" else err_buf
                if len(target) < max_output_bytes:
                    take = min(len(chunk), max_output_bytes - len(target))
                    target.extend(chunk[:take])
        rem_wait = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=rem_wait)
        except subprocess.TimeoutExpired as exc_wait:
            exc_wait.output = bytes(out_buf)
            exc_wait.stderr = bytes(err_buf)
            raise
        return bytes(out_buf), bytes(err_buf)
    finally:
        sel.close()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass


def _execute_isolated_untrusted_python(
    candidate_code: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_sec: float = 6.0,
    max_output_bytes: int = 65536,
) -> Tuple[bool, str]:
    """
    Execute untrusted Python unit tests in a credential-free, network-disabled, GPU-hidden,
    fail-closed resource-capped (`CPU`, `AS`, `FSIZE`, `NOFILE`) separate process group
    (wrapped in Linux `unshare -U -r -n -p -f --mount-proc` namespaces when supported) with
    bounded streaming pipe capture and whole-process-group `SIGKILL` cleanup.
    """
    boot_sentinel = "__NEO_SANDBOX_BOOT_OK__"
    sentinel = "__NEO_ISOLATED_SANDBOX_PASS__"
    payload_src = (
        f"{candidate_code}\n\n"
        f"{test_code}\n\n"
        + (f"check({entry_point})\n" if ("def check(" in test_code and entry_point) else "")
        + f"print({sentinel!r})\n"
    )
    sys_tmp = "/tmp" if os.path.isdir("/tmp") else None
    with tempfile.TemporaryDirectory(prefix="neo_iso_sbx_", dir=sys_tmp) as tmpdir:
        os.chmod(tmpdir, 0o700)
        work_sub = Path(tmpdir) / "work"
        scratch_sub = Path(tmpdir) / "scratch"
        work_sub.mkdir(mode=0o500)
        scratch_sub.mkdir(mode=0o700)
        payload_p = Path(tmpdir) / "payload_item.py"
        payload_p.write_text(payload_src, encoding="utf-8")
        os.chmod(payload_p, 0o400)
        boot_harness = (
            f"{_NETWORK_BLOCK_PREAMBLE}\n"
            f"with open({str(payload_p)!r}, 'r', encoding='utf-8') as _neo_pf:\n"
            f"    _neo_src = _neo_pf.read()\n"
            f"print({boot_sentinel!r}, flush=True)\n"
            f"_neo_globals = {{'__name__': '__main__'}}\n"
            f"exec(compile(_neo_src, '<candidate>', 'exec'), _neo_globals)\n"
        )
        script_p = Path(tmpdir) / "eval_boot.py"
        script_p.write_text(boot_harness, encoding="utf-8")
        os.chmod(script_p, 0o400)
        clean_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(scratch_sub),
            "TMPDIR": str(scratch_sub),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }

        def _preexec_limits() -> None:
            try:
                import resource

                cpu_lim = max(int(math.ceil(timeout_sec)) + 1, 2)
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1))
                resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
                resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
                if sys.platform.startswith("linux"):
                    if hasattr(resource, "RLIMIT_AS"):
                        mem_bytes = 4 * 1024 * 1024 * 1024  # 4 GiB virtual address space cap (supports numpy/OpenBLAS)
                        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                    try:
                        import ctypes

                        libc = ctypes.CDLL("libc.so.6")
                        # PR_SET_NO_NEW_PRIVS = 38
                        if libc.prctl(38, 1, 0, 0, 0) != 0:
                            os._exit(125)
                    except SystemExit:
                        raise
                    except BaseException:
                        os._exit(125)
            except BaseException:
                # Fail closed immediately rather than running untrusted code without enforced limits!
                os._exit(125)

        py_cmd = [sys.executable, "-I", str(script_p)]
        use_unshare = _probe_linux_unshare_support()
        if os.environ.get("NEO_REQUIRE_UNSHARE_SANDBOX", "").strip() == "1" and not use_unshare:
            raise RuntimeError("NEO_REQUIRE_UNSHARE_SANDBOX=1 set, but Linux unshare user/net/PID namespaces are unavailable!")
        if use_unshare:
            full_cmd = ["unshare", "-U", "-r", "-n", "-p", "-f", "--mount-proc"] + py_cmd
        else:
            full_cmd = py_cmd

        proc = subprocess.Popen(
            full_cmd,
            cwd=str(work_sub),
            env=clean_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            preexec_fn=(_preexec_limits if os.name == "posix" else None),
        )
        try:
            out_b, err_b = _communicate_bounded(proc, timeout_sec=timeout_sec, max_output_bytes=max_output_bytes)
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            if proc.returncode == 125:
                # Infrastructure sandbox initialization failure MUST raise rather than masquerading as 0.0 model accuracy (`Astra P0-10`)!
                raise RuntimeError("Code evaluation sandbox failed closed during resource/privilege limit initialization (exit 125)!")
            out_s = out_b.decode("utf-8", "replace")
            err_s = err_b.decode("utf-8", "replace")
            if boot_sentinel not in out_s:
                # Launcher (`unshare`) or Python interpreter failed before positive sandbox startup acknowledgement!
                raise RuntimeError(
                    f"Code evaluation sandbox launcher/interpreter failed before boot acknowledgement "
                    f"(rc={proc.returncode}, stderr={err_s.strip()[:180]!r})!"
                )
            if proc.returncode == 0 and sentinel in out_s:
                return True, "passed"
            if proc.returncode == 0:
                return False, "missing_pass_sentinel"
            out_clean = out_s.replace(f"{boot_sentinel}\n", "").replace(boot_sentinel, "")
            lines = (err_s or out_clean).strip().splitlines()
            return False, (lines[-1][:180] if lines else f"returncode_{proc.returncode}")
        except subprocess.TimeoutExpired as exc_to:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
            part_out = (exc_to.output.decode("utf-8", "replace") if isinstance(exc_to.output, (bytes, bytearray)) else str(exc_to.output or ""))
            if boot_sentinel not in part_out:
                raise RuntimeError(
                    f"Code evaluation sandbox launcher/interpreter timed out ({timeout_sec}s) before boot acknowledgement!"
                ) from exc_to
            return False, f"timeout_{timeout_sec}s"
        except RuntimeError:
            raise
        except Exception as exc:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            raise RuntimeError(f"Code evaluation sandbox infrastructure error: {type(exc).__name__}: {exc}") from exc


def verify_sidecar_code_sandbox_preflight() -> Dict[str, Any]:
    """
    Fail-closed canary preflight for the isolated sidecar code sandbox (`Fable P0-3`):
      1. Positive canary (importing `math`, `collections`, and `numpy` when installed on the host interpreter)
         MUST execute under the full sandbox resource/thread caps and return `(True, 'passed')`;
      2. Negative canary (deliberately wrong implementation) MUST return `(False, ...)` without raising or
         masquerading as infrastructure failure.
    """
    import importlib.util

    has_numpy = importlib.util.find_spec("numpy") is not None
    np_snippet = (
        "    import numpy as np\n"
        "    arr = np.asarray(xs, dtype=np.int64)\n"
        "    return int(arr.sum()) + 1\n"
        if has_numpy
        else "    return int(sum(xs)) + 1\n"
    )
    pos_code = (
        "from typing import Dict, List, Optional, Tuple\n"
        "import collections, functools, heapq, itertools, math, re\n"
        "@functools.lru_cache(maxsize=64)\n"
        "def _fib_h(n: int) -> int:\n"
        "    return n if n <= 1 else _fib_h(n - 1) + _fib_h(n - 2)\n"
        "def _neo_sidecar_canary(xs: List[int]) -> int:\n"
        "    h = list(xs)\n"
        "    heapq.heapify(h)\n"
        "    assert re.match(r'^\\d+$', str(_fib_h(5))) is not None\n"
        + np_snippet
    )
    pos_test = "def check(candidate):\n    assert candidate([1, 2, 3]) == 7\n    assert candidate([10, -4]) == 7\n"
    ok_pos, st_pos = _execute_isolated_untrusted_python(pos_code, pos_test, "_neo_sidecar_canary", timeout_sec=6.0)
    if (not ok_pos) or st_pos != "passed":
        raise RuntimeError(
            f"Sidecar code sandbox positive canary failed closed (has_numpy={has_numpy}, ok={ok_pos}, status={st_pos!r})!"
        )

    neg_code = "def _neo_sidecar_canary(xs):\n    return -999\n"
    ok_neg, st_neg = _execute_isolated_untrusted_python(neg_code, pos_test, "_neo_sidecar_canary", timeout_sec=6.0)
    if ok_neg or st_neg == "passed" or str(st_neg).startswith("sandbox_error:"):
        raise RuntimeError(
            f"Sidecar code sandbox negative canary did not fail cleanly as expected (ok={ok_neg}, status={st_neg!r})!"
        )
    return {"positive_passed": True, "negative_rejected": True, "numpy_verified": has_numpy, "negative_status": st_neg}


_P0_SANDBOX_PATCH_LOCK = threading.Lock()


def install_hardened_p0_code_sandbox_wrapper() -> None:
    """
    Externally wrap `neo_modern.data_pipeline.execute_python_code_sandbox` in memory (keeping frozen
    `neo_modern/data_pipeline.py` 100% byte-identical on disk!) so:
      1. Every subprocess launch loads `payload_test.py` first and emits `__NEO_P0_SANDBOX_BOOT_OK__`
         BEFORE user code compilation/execution, catching interpreter script-open failures (`rc=2`)
         and pre-boot timeouts;
      2. ANY `sandbox_error:*` infrastructure failure (including on the second `extract_strategy='last_def'`
         call whose status tuple is discarded at `data_pipeline.py:2044`!) raises `RuntimeError` immediately
         instead of turning infrastructure failures into `0.0` model accuracy (`Astra Round-5 P0-10`).
    """
    import neo_modern.data_pipeline as dp

    if getattr(dp.execute_python_code_sandbox, "_neo_hardened_wrapper", False):
        return
    orig_fn = dp.execute_python_code_sandbox
    p0_boot_sentinel = "__NEO_P0_SANDBOX_BOOT_OK__"

    def _hardened_execute_python_code_sandbox(*args: Any, **kwargs: Any) -> Tuple[bool, str]:
        with _P0_SANDBOX_PATCH_LOCK:
            cur_run = dp.subprocess.run

            def _boot_checked_run(cmd: Any, *r_args: Any, **r_kwargs: Any) -> Any:
                injected_boot = False
                if isinstance(cmd, (list, tuple)) and len(cmd) >= 3:
                    cand_script = Path(str(cmd[-1]))
                    if cand_script.name == "run_test.py" and cand_script.is_file():
                        raw_payload = cand_script.read_text(encoding="utf-8")
                        payload_file = cand_script.parent / "payload_test.py"
                        payload_file.write_text(raw_payload, encoding="utf-8")
                        boot_loader = (
                            f"with open({str(payload_file)!r}, 'r', encoding='utf-8') as _pf:\n"
                            f"    _src = _pf.read()\n"
                            f"print({p0_boot_sentinel!r}, flush=True)\n"
                            f"_g = {{'__name__': '__main__'}}\n"
                            f"exec(compile(_src, {str(cand_script)!r}, 'exec'), _g)\n"
                        )
                        cand_script.write_text(boot_loader, encoding="utf-8")
                        injected_boot = True
                try:
                    proc = cur_run(cmd, *r_args, **r_kwargs)
                except subprocess.TimeoutExpired as exc_to:
                    raw_part = exc_to.stdout if exc_to.stdout is not None else exc_to.output
                    part_s = raw_part.decode("utf-8", "replace") if isinstance(raw_part, (bytes, bytearray)) else str(raw_part or "")
                    if injected_boot and p0_boot_sentinel not in part_s:
                        raise RuntimeError(
                            "Frozen P0 code sandbox interpreter timed out before boot acknowledgement!"
                        ) from exc_to
                    raise

                out_txt = str(getattr(proc, "stdout", "") or "")
                err_txt = str(getattr(proc, "stderr", "") or "")
                rc_val = getattr(proc, "returncode", None)
                if injected_boot:
                    if p0_boot_sentinel not in out_txt:
                        raise RuntimeError(
                            f"Frozen P0 code sandbox interpreter failed before boot acknowledgement "
                            f"(rc={rc_val}, stderr={err_txt.strip()[:180]!r})"
                        )
                    clean_out = out_txt.replace(f"{p0_boot_sentinel}\n", "").replace(p0_boot_sentinel, "")
                    return subprocess.CompletedProcess(getattr(proc, "args", cmd), rc_val, clean_out, getattr(proc, "stderr", ""))
                if rc_val not in (0, None) and ("can't open file" in err_txt.lower() or "no such file" in err_txt.lower()):
                    raise RuntimeError(
                        f"Frozen P0 code sandbox interpreter could not open script (rc={rc_val}, stderr={err_txt.strip()[:180]!r})"
                    )
                return proc

            dp.subprocess.run = _boot_checked_run  # type: ignore[assignment]
            try:
                ok, reason = orig_fn(*args, **kwargs)
            finally:
                dp.subprocess.run = cur_run  # type: ignore[assignment]

        if str(reason or "").startswith("sandbox_error:"):
            raise RuntimeError(f"Frozen P0 code evaluation sandbox infrastructure error ({reason!r})!")
        return ok, reason

    _hardened_execute_python_code_sandbox._neo_hardened_wrapper = True  # type: ignore[attr-defined]
    dp.execute_python_code_sandbox = _hardened_execute_python_code_sandbox  # type: ignore[assignment]


install_hardened_p0_code_sandbox_wrapper()


def apply_offline_stop_truncation(text: str, stop_sequences: Optional[Sequence[str]]) -> Tuple[str, Optional[str]]:
    """Apply stop-string truncation deterministically offline without regenerating tokens."""
    if not stop_sequences:
        return text, None
    best_idx: Optional[int] = None
    best_stop: Optional[str] = None
    for s in stop_sequences:
        pos = text.find(s)
        if pos != -1 and (best_idx is None or pos < best_idx):
            best_idx = pos
            best_stop = s
    if best_idx is None:
        return text, None
    return text[:best_idx], best_stop


def build_common_spec_code_prompt(
    benchmark: Literal["humaneval_plus", "mbpp_plus"],
    item: Dict[str, Any],
    *,
    protocol: EvalProtocol,
    tokenizer: Any = None,
) -> str:
    """
    Build symmetric `plain_fewshot` vs. `chat_template` code prompts: the exact same task payload
    (and identical MBPP+ demonstrations without pre-opened Markdown fence) is passed into both protocols.
    """
    if benchmark == "humaneval_plus":
        payload = str(item["question"])
        if protocol == "plain_fewshot":
            return payload
        return format_prompt_for_protocol(payload, "chat_template", tokenizer=tokenizer)
    if benchmark == "mbpp_plus":
        plain_payload = format_mbpp_prompt(
            str(item["question"]),
            test_code=str(item.get("test_code", "")),
            entry_point=str(item.get("entry_point", "")),
            protocol="plain_fewshot",
            open_fence=False,
        )
        if protocol == "plain_fewshot":
            return plain_payload
        return format_prompt_for_protocol(plain_payload, "chat_template", tokenizer=tokenizer)
    raise ValueError(f"Unknown code benchmark: {benchmark!r}")


def execute_literal_vs_fence_ast_code(
    benchmark: Literal["humaneval_plus", "mbpp_plus"],
    item: Dict[str, Any],
    completion: str,
    *,
    extraction_mode: Literal["literal_strict", "fence_ast_fair"],
    timeout_sec: float = 6.0,
) -> Tuple[bool, str, str, bool]:
    """
    Execute candidate code in the hardened isolated sandbox under either:
      - `literal_strict`: ZERO Markdown fence stripping AND ZERO automatic indentation repair!
        Leading spaces/tabs on `completion` are preserved verbatim (`lstrip("\\r\\n")` only); if a
        HumanEval continuation omits indentation, it truthfully fails with `IndentationError`.
      - `fence_ast_fair`: frozen, test-blind fence + AST target-function extraction.
    """
    from .data_pipeline import _extract_python_code

    prompt_prefix = str(item.get("question", "")) if benchmark == "humaneval_plus" else ""
    test_code = str(item.get("test_code", ""))
    entry = str(item.get("entry_point", "")).strip()
    if not entry and test_code:
        inferred_fn, _, _ = extract_mbpp_target_info(test_code)
        entry = inferred_fn or ""

    if extraction_mode == "literal_strict":
        raw_pres = completion.lstrip("\r\n").rstrip()
        if not raw_pres.strip():
            ok, status = False, "empty_or_unparseable_code"
        else:
            # Frozen rule: full function redefinition if top-level `def <entry>(` is present; otherwise raw continuation verbatim (NO auto-indent!)
            if entry and re.search(rf"^def\s+{re.escape(entry)}\s*\(", raw_pres, flags=re.MULTILINE):
                cand = raw_pres
            elif prompt_prefix.strip():
                cand = f"{prompt_prefix.rstrip()}\n{raw_pres}\n"
            else:
                cand = raw_pres
            ok, status = _execute_isolated_untrusted_python(cand, test_code, entry, timeout_sec=timeout_sec)
    elif extraction_mode == "fence_ast_fair":
        extracted = _extract_python_code(completion, entry_point=entry, strategy="last_def", pre_opened_fence=False)
        if not extracted:
            ok, status = False, "empty_or_unparseable_code"
        else:
            if entry and re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", extracted):
                cand = extracted
            elif prompt_prefix.strip() and entry and f"def {entry}" in prompt_prefix:
                body = (
                    extracted
                    if extracted[0] in (" ", "\t")
                    else "\n".join(("    " + ln) if ln.strip() else "" for ln in extracted.splitlines())
                )
                cand = f"{prompt_prefix.rstrip()}\n{body}\n"
            else:
                cand = extracted
            ok, status = _execute_isolated_untrusted_python(cand, test_code, entry, timeout_sec=timeout_sec)
    else:
        raise ValueError(f"Unknown extraction_mode: {extraction_mode!r}")

    tax = classify_code_error(completion, status, ok)
    official_syntax_err = ("syntaxerror" in status.lower()) or ("indentationerror" in status.lower())
    return ok, status, tax, official_syntax_err


def _code_grid_eval_worker(
    args_tuple: Tuple[str, Dict[str, Any], str, str, float],
) -> Tuple[bool, str, str, bool]:
    bmark, item_d, clipped_s, ext_m, t_sec = args_tuple
    return execute_literal_vs_fence_ast_code(
        bmark,  # type: ignore[arg-type]
        item_d,
        clipped_s,
        extraction_mode=ext_m,  # type: ignore[arg-type]
        timeout_sec=t_sec,
    )


def score_unstopped_code_generations_grid(
    benchmark: Literal["humaneval_plus", "mbpp_plus"],
    items: Sequence[Dict[str, Any]],
    unstopped_generations: Sequence[Dict[str, Any]],
    *,
    protocol_label: EvalProtocol,
    timeout_sec: float = 6.0,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    From ONE un-stopped (`stop=None`) generation pass, evaluate all 4 combinations of
    `{offline_default_stops, no_early_stops} x {literal_strict, fence_ast_fair}`, deduplicating
    identical `(item_idx, extraction_mode, clipped_text)` evaluations across stop modes and
    executing unique sandboxed checks in parallel (`P1-10`).
    """
    import concurrent.futures

    if len(items) == 0 or len(items) != len(unstopped_generations):
        raise ValueError("Items and unstopped_generations must be non-empty and identical in length.")

    default_stops = DEFAULT_HE_STOPS if benchmark == "humaneval_plus" else DEFAULT_MBPP_UNOPENED_STOPS
    cells: Dict[str, Dict[str, Any]] = {}
    unique_jobs: Dict[Tuple[int, str, str], Tuple[str, Dict[str, Any], str, str, float]] = {}
    cell_plan: Dict[str, Tuple[int, List[str], List[Tuple[str, Tuple[int, str, str]]]]] = {}

    for stop_mode, stops in (("offline_default_stops", default_stops), ("no_early_stops", None)):
        for ext_mode in ("literal_strict", "fence_ast_fair"):
            key = f"{protocol_label}__{stop_mode}__{ext_mode}"
            stop_hit_count = 0
            stop_hit_item_ids: List[str] = []
            entries: List[Tuple[str, Tuple[int, str, str]]] = []
            for idx_i, (it, gen) in enumerate(zip(items, unstopped_generations)):
                iid = str(it.get("id", ""))
                raw_txt = str(gen.get("text", ""))
                clipped, hit_s = apply_offline_stop_truncation(raw_txt, stops)
                if hit_s is not None:
                    stop_hit_count += 1
                    stop_hit_item_ids.append(iid)
                ckey = (idx_i, ext_mode, clipped)
                if ckey not in unique_jobs:
                    unique_jobs[ckey] = (benchmark, it, clipped, ext_mode, timeout_sec)
                entries.append((iid, ckey))
            cell_plan[key] = (stop_hit_count, sorted(stop_hit_item_ids), entries)

    unique_keys = list(unique_jobs.keys())
    unique_args = [unique_jobs[k] for k in unique_keys]
    workers = max_workers if max_workers is not None else min(8, max(1, (os.cpu_count() or 2)))

    results_cache: Dict[Tuple[int, str, str], Tuple[bool, str, str, bool]] = {}
    with suspend_gpu_idle_reaper_context():
        if workers > 1 and len(unique_args) >= 8:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for ck, res in zip(unique_keys, ex.map(_code_grid_eval_worker, unique_args)):
                    results_cache[ck] = res
        else:
            for ck, arg in zip(unique_keys, unique_args):
                results_cache[ck] = _code_grid_eval_worker(arg)

    n = len(items)
    for key, (stop_hit_count, stop_hit_ids_sorted, entries) in cell_plan.items():
        passes: List[float] = []
        item_ids: List[str] = []
        tax_counts: Dict[str, int] = {}
        official_syn_count = 0
        for iid, ckey in entries:
            ok, _status, tax, off_syn = results_cache[ckey]
            passes.append(1.0 if ok else 0.0)
            item_ids.append(iid)
            tax_counts[tax] = tax_counts.get(tax, 0) + 1
            if off_syn:
                official_syn_count += 1
        cells[key] = {
            "accuracy": sum(passes) / n,
            "n_items": n,
            "stop_hit_count": int(stop_hit_count),
            "stop_hit_item_ids": list(stop_hit_ids_sorted),
            "unique_sandbox_executions": len(unique_args),
            "offline_stop_hit_rate": stop_hit_count / n,
            "exclusive_taxonomy_counts": tax_counts,
            "exclusive_syntax_error_count": int(tax_counts.get("SyntaxError", 0)),
            "official_exec_syntax_or_indent_error_count": official_syn_count,
            "item_ids": item_ids,
            "per_item_scores": passes,
        }
    return cells


# ==============================================================================
# Gate 1F: Token-ID Budget Prefix Rescoring & Interface Recovery Ratio R
# ==============================================================================


def rescore_math_token_prefixes(
    items: Sequence[Dict[str, Any]],
    generations_with_token_ids: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    budgets: Sequence[int] = (256, 512, 1024, 2048),
    benchmark: Literal["math500", "gsm8k"] = "math500",
    apply_default_stops_after_decode: bool = True,
    allow_text_reencode: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """
    True truncated-prefix accuracy across token budgets `B` by slicing actual generated `token_ids[:B]`.
    Rejects missing `token_ids` unless `allow_text_reencode=True`, and counts a generation as naturally
    finished by `B` only when it terminated with `finish_reason == 'stop'` at `<= B` tokens.
    """
    if len(items) == 0 or len(items) != len(generations_with_token_ids):
        raise ValueError("Items and generations_with_token_ids must be non-empty and match in length.")
    extractor = (
        (lambda t: extract_boxed_answer(t) or extract_gsm8k_answer(t))
        if benchmark == "math500"
        else extract_gsm8k_answer
    )
    normalizer = normalize_math_answer if benchmark == "math500" else normalize_numeric_str
    stops = _MATH_NEXT_Q_DELIMS if benchmark == "math500" else _GSM8K_NEXT_Q_DELIMS

    curves: Dict[int, Dict[str, Any]] = {}
    n = len(items)
    item_ids = [str(it.get("id", "")) for it in items]
    for b in sorted(int(x) for x in budgets):
        scores: List[float] = []
        finished_by_b: List[float] = []
        for it, gen in zip(items, generations_with_token_ids):
            raw_tids = gen.get("token_ids")
            if raw_tids is None:
                if not allow_text_reencode:
                    raise ValueError(f"Missing `token_ids` on item {it.get('id')!r}; refusing approximate text re-encode.")
                tids = list(tokenizer.encode(str(gen.get("text", "")), add_special_tokens=False))
            else:
                tids = [int(x) for x in raw_tids]
            sub_ids = tids[:b]
            fin = str(gen.get("finish_reason") or "")
            was_done = (len(tids) <= b) and (fin == "stop")
            txt = tokenizer.decode(sub_ids, skip_special_tokens=True)
            if apply_default_stops_after_decode:
                txt, _ = apply_offline_stop_truncation(txt, stops)
            gold_norm = normalizer(str(it["answer"]).strip())
            pred_norm = normalizer(extractor(txt))
            ok = 1.0 if (gold_norm is not None and pred_norm == gold_norm) else 0.0
            scores.append(ok)
            finished_by_b.append(1.0 if was_done else 0.0)
        curves[b] = {
            "budget": b,
            "prefix_accuracy": sum(scores) / n,
            "finished_by_budget_rate": sum(finished_by_b) / n,
            "item_ids": item_ids,
            "per_item_scores": scores,
        }
    return curves


def compute_interface_recovery_ratio(
    raw_orig_scores: Sequence[float],
    raw_kd_scores: Sequence[float],
    fair_orig_scores: Sequence[float],
    fair_kd_scores: Sequence[float],
    *,
    ids_raw_orig: Optional[Sequence[Any]] = None,
    ids_raw_kd: Optional[Sequence[Any]] = None,
    ids_fair_orig: Optional[Sequence[Any]] = None,
    ids_fair_kd: Optional[Sequence[Any]] = None,
    min_meaningful_loss_pp: float = 0.02,
    is_code_domain: bool = False,
    num_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Compute pre-registered interface recovery ratio:
      R = ((A^fair_KD - A^fair_Orig) - (A^raw_KD - A^raw_Orig)) / (A^raw_Orig - A^raw_KD)
    verifying 4-way item ID alignment, guarding zero/negative denominators, and computing paired
    bootstrap CIs for BOTH the numerator (`recovered_pp`) and the ratio `R` itself.
    """
    if not (0.0 <= float(min_meaningful_loss_pp) <= 1.0):
        raise ValueError(
            f"min_meaningful_loss_pp must be expressed in [0.0, 1.0] accuracy-fraction units (e.g. 0.02 = 2.0 pp), got {min_meaningful_loss_pp}"
        )
    n = len(raw_orig_scores)
    if not (len(raw_kd_scores) == n and len(fair_orig_scores) == n and len(fair_kd_scores) == n) or n == 0:
        raise ValueError("All four paired score vectors must be non-empty and identical in length.")

    supplied_ids = [x for x in (ids_raw_orig, ids_raw_kd, ids_fair_orig, ids_fair_kd) if x is not None]
    canonical_ids: Optional[List[str]] = None
    if supplied_ids:
        if len(supplied_ids) != 4:
            raise ValueError("Provide all four `ids_*` sequences or none.")
        lists = [[str(v) for v in seq] for seq in supplied_ids]
        if any(len(lst) != n or len(set(lst)) != n for lst in lists) or not (lists[0] == lists[1] == lists[2] == lists[3]):
            raise ValueError("Mismatched or duplicate item IDs across the 4 paired recovery vectors.")
        canonical_ids = lists[0]

    ro = torch.tensor(raw_orig_scores, dtype=torch.float64)
    rk = torch.tensor(raw_kd_scores, dtype=torch.float64)
    fo = torch.tensor(fair_orig_scores, dtype=torch.float64)
    fk = torch.tensor(fair_kd_scores, dtype=torch.float64)
    if not (torch.isfinite(ro).all() and torch.isfinite(rk).all() and torch.isfinite(fo).all() and torch.isfinite(fk).all()):
        raise ValueError("Non-finite scores passed to compute_interface_recovery_ratio.")

    delta_vec = (fk - fo) - (rk - ro)
    loss_vec = ro - rk
    delta_sum = float(delta_vec.sum().item())
    loss_sum = float(loss_vec.sum().item())
    raw_loss = loss_sum / float(n)
    fair_gap_kd_minus_orig = float((fk - fo).sum().item()) / float(n)
    raw_gap_kd_minus_orig = -raw_loss
    recovered_pp = delta_sum / float(n)

    boot_num = paired_bootstrap_diff(
        delta_vec.tolist(),
        [0.0] * n,
        num_resamples=num_resamples,
        seed=seed,
        alpha=alpha,
        ids_a=canonical_ids,
        ids_b=canonical_ids,
    )

    if loss_sum <= 1e-12 or (loss_sum + 1e-12 < float(min_meaningful_loss_pp) * float(n)):
        return {
            "applicable": False,
            "reason": f"raw_loss ({raw_loss:.4f}) <= 0 or < min_meaningful_loss_pp ({min_meaningful_loss_pp:.4f})",
            "raw_orig_acc": float(ro.mean().item()),
            "raw_kd_acc": float(rk.mean().item()),
            "fair_orig_acc": float(fo.mean().item()),
            "fair_kd_acc": float(fk.mean().item()),
            "raw_loss_orig_minus_kd": raw_loss,
            "recovered_pp": recovered_pp,
            "recovery_ratio_R": None,
            "ratio_ci_low": None,
            "ratio_ci_high": None,
            "classification": "no_meaningful_raw_loss",
            "numerator_bootstrap": boot_num,
        }

    # Divide paired score sums directly (`Astra Round-6 P0-11` fix: prevents `3/12 -> 0.24999999999999994` float64 mean-division drift)
    ratio_r = delta_sum / loss_sum
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.randint(0, n, (num_resamples, n), generator=gen)
    b_num = delta_vec[idx].sum(dim=1)
    b_den = loss_vec[idx].sum(dim=1)
    valid_b = b_den > (1e-6 * float(n))
    if int(valid_b.sum().item()) >= max(20, num_resamples // 4):
        b_ratios = b_num[valid_b] / b_den[valid_b]
        r_ci_low: Optional[float] = float(torch.quantile(b_ratios, alpha / 2.0).item())
        r_ci_high: Optional[float] = float(torch.quantile(b_ratios, 1.0 - alpha / 2.0).item())
    else:
        r_ci_low, r_ci_high = None, None

    lower_pos = float(boot_num["ci_low"]) > 0.0
    fair_residual_loss = float((fo - fk).sum().item()) / float(n)

    if ratio_r >= 0.50 and lower_pos:
        if is_code_domain and recovered_pp >= 0.15 and fair_residual_loss <= 0.03:
            cls = "near_complete_contract_recovery"
        else:
            cls = "substantial_contract_contribution"
    elif ratio_r >= 0.25:
        cls = "mixed_contract_and_degradation"
    else:
        cls = "persistent_degradation_under_measured_interfaces"

    return {
        "applicable": True,
        "raw_orig_acc": float(ro.mean().item()),
        "raw_kd_acc": float(rk.mean().item()),
        "fair_orig_acc": float(fo.mean().item()),
        "fair_kd_acc": float(fk.mean().item()),
        "raw_loss_orig_minus_kd": raw_loss,
        "fair_residual_loss_orig_minus_kd": fair_residual_loss,
        "recovered_pp": recovered_pp,
        "recovery_ratio_R": ratio_r,
        "ratio_ci_low": r_ci_low,
        "ratio_ci_high": r_ci_high,
        "numerator_ci_low_above_zero": lower_pos,
        "classification": cls,
        "numerator_bootstrap": boot_num,
    }


# ==============================================================================
# Shared Single-Session vLLM Batch Runner & Full Three-Score Model Audit
# ==============================================================================


def _vllm_generate_multi_batches(
    model_path: str,
    batch_requests: Sequence[Dict[str, Any]],
    *,
    tokenizer: Any = None,
    peft_lora_dir: Optional[str | Path] = None,
    max_lora_rank: int = 64,
    gpu_memory_utilization: float = 0.85,
    family_hint_override: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Initialize `vLLM` ONCE for `(model_path, peft_lora_dir)` and evaluate multiple prompt batches
    with independent `(protocol, max_tokens, stop_sequences)` settings, eliminating repeated engine startup overhead.
    """
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    if not batch_requests:
        return {}
    tok = tokenizer or AutoTokenizer.from_pretrained(model_path)
    eos_id_set = resolve_model_eos_id_set(model_path, tok, family_hint_override=family_hint_override)
    max_tok_overall = max(int(req.get("max_tokens", 2048)) for req in batch_requests)
    max_single_req_toks = 0
    for req in batch_requests:
        req_max_t = int(req.get("max_tokens", 2048))
        is_chat = req.get("protocol", "plain_fewshot") == "chat_template"
        for p_txt in req["prompts"]:
            p_len = len(tok.encode(str(p_txt), add_special_tokens=(not is_chat)))
            if (p_len + req_max_t) > max_single_req_toks:
                max_single_req_toks = p_len + req_max_t
    cfg_max_pos: Optional[int] = None
    mp_local = Path(model_path)
    if mp_local.is_dir():
        cfg_file_local = mp_local / "config.json"
        if not cfg_file_local.is_file():
            raise ValueError(
                f"Local model directory {model_path!r} missing config.json; refusing unauthenticated max_position_embeddings (`Astra R16 §5.2` fail-closed)!"
            )
        loc_cfg = json.loads(cfg_file_local.read_text(encoding="utf-8"))
        if not isinstance(loc_cfg, dict) or type(loc_cfg.get("max_position_embeddings")) is not int or int(loc_cfg["max_position_embeddings"]) <= 0:
            raise ValueError(
                f"Local model {model_path!r} config.json lacks positive integer max_position_embeddings (`Astra R16 §5.2` fail-closed)!"
            )
        cfg_max_pos = int(loc_cfg["max_position_embeddings"])
    else:
        try:
            m_cfg = AutoConfig.from_pretrained(model_path)
            raw_mpos = getattr(m_cfg, "max_position_embeddings", None)
            if type(raw_mpos) is int and raw_mpos > 0:
                cfg_max_pos = int(raw_mpos)
        except Exception as exc_cfg:
            raise ValueError(
                f"Failed to resolve max_position_embeddings for {model_path!r} (`Astra R15-9` fail-closed): {exc_cfg}"
            ) from exc_cfg
    if cfg_max_pos is None or cfg_max_pos <= 0:
        raise ValueError(
            f"Model {model_path!r} configuration lacks positive integer max_position_embeddings (`Astra R15-9` fail-closed)!"
        )
    if max_single_req_toks > cfg_max_pos:
        raise ValueError(
            f"Single-request prompt + max_tokens ({max_single_req_toks}) exceeds model max_position_embeddings={cfg_max_pos} on {model_path!r} (`Opus R14-6 / Astra R15-9`)!"
        )
    needed_model_len = max(max_single_req_toks + 64, max_tok_overall + 1536, 4096)
    resolved_model_len = min(cfg_max_pos, max(needed_model_len, 8192))

    llm_kwargs: Dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": resolved_model_len,
    }
    lora_req = None
    if peft_lora_dir is not None:
        from vllm.lora.request import LoRARequest  # type: ignore

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max(int(max_lora_rank), 8)
        lora_req = LoRARequest("runtime_audit_adapter", 1, str(peft_lora_dir))

    llm = LLM(**llm_kwargs)
    outputs_by_tag: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for req in batch_requests:
            tag = str(req["tag"])
            prompts: Sequence[str] = req["prompts"]
            proto: EvalProtocol = req.get("protocol", "plain_fewshot")
            max_t = int(req.get("max_tokens", 2048))
            stops = req.get("stop_sequences")
            p_in: Any = (
                [{"prompt_token_ids": tok.encode(p, add_special_tokens=False)} for p in prompts]
                if proto == "chat_template"
                else list(prompts)
            )
            sp_kwargs: Dict[str, Any] = {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": max_t,
                "stop": list(stops) if stops else None,
            }
            try:
                import inspect as _insp_sp

                _sp_params = _insp_sp.signature(SamplingParams).parameters
                if "skip_special_tokens" in _sp_params or any(
                    p.kind == _insp_sp.Parameter.VAR_KEYWORD for p in _sp_params.values()
                ):
                    sp_kwargs["skip_special_tokens"] = True
                if "spaces_between_special_tokens" in _sp_params or any(
                    p.kind == _insp_sp.Parameter.VAR_KEYWORD for p in _sp_params.values()
                ):
                    sp_kwargs["spaces_between_special_tokens"] = False
                if "include_stop_str_in_output" in _sp_params or any(
                    p.kind == _insp_sp.Parameter.VAR_KEYWORD for p in _sp_params.values()
                ):
                    sp_kwargs["include_stop_str_in_output"] = False
            except Exception:
                pass
            sp = SamplingParams(**sp_kwargs)
            outs = llm.generate(p_in, sp, lora_request=lora_req) if lora_req is not None else llm.generate(p_in, sp)
            if len(outs) != len(prompts):
                raise RuntimeError(f"vLLM output count mismatch on batch {tag!r}: {len(outs)} != {len(prompts)}")
            recs: List[Dict[str, Any]] = []
            for out in outs:
                comp = out.outputs[0]
                tids = [int(x) for x in comp.token_ids]
                raw_fin = comp.finish_reason
                raw_sr = getattr(comp, "stop_reason", None)
                has_interior_eos = bool(len(tids) > 1 and eos_id_set and any(t in eos_id_set for t in tids[:-1]))
                raw_sr_is_clean_or_eos = (raw_sr is None) or (type(raw_sr) is int and eos_id_set and int(raw_sr) in eos_id_set)
                # Opus R14-1 & Astra R15-9 Fix: Normalize exact boundary token `max_t` (`2048`) native-EOS `"length"` -> `"stop"`
                # ONLY when `raw_stop_reason` is absent or native EOS (NEVER erasing an external/conflicting raw_stop_reason)!
                if (
                    raw_fin == "length"
                    and len(tids) == max_t
                    and len(tids) >= 1
                    and eos_id_set
                    and tids[-1] in eos_id_set
                    and not has_interior_eos
                    and raw_sr_is_clean_or_eos
                ):
                    eff_fin = "stop"
                    eff_sr = None
                else:
                    eff_fin = raw_fin
                    eff_sr = raw_sr
                comp_text_norm = (
                    _reconcile_vllm_incremental_utf8_holdback(comp.text, tids, eos_id_set, tok)
                    if type(raw_sr) is not str
                    else comp.text
                )
                verified_comp_text = _verify_decoded_text_matches_token_ids(
                    comp_text_norm,
                    tids,
                    eos_id_set,
                    tok,
                    f"vllm:{tag}",
                    allowed_stop_sequences=(list(stops) if stops else None),
                    raw_stop_reason=raw_sr,
                    finish_reason=eff_fin,
                )
                recs.append(
                    {
                        "text": verified_comp_text,
                        "token_ids": tids,
                        "num_tokens": len(tids),
                        "has_interior_eos": has_interior_eos,
                        "text_token_reconciled": True,
                        "finish_reason": eff_fin,
                        "raw_finish_reason": raw_fin,
                        "stop_reason": eff_sr,
                        "raw_stop_reason": raw_sr,
                    }
                )
            outputs_by_tag[tag] = recs
        return outputs_by_tag
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _vllm_generate_with_tokens(
    model_path: str,
    prompts: Sequence[str],
    *,
    protocol: EvalProtocol = "plain_fewshot",
    tokenizer: Any = None,
    max_tokens: int = 2048,
    stop_sequences: Optional[Sequence[str]] = None,
    peft_lora_dir: Optional[str | Path] = None,
    max_lora_rank: int = 64,
    gpu_memory_utilization: float = 0.85,
) -> List[Dict[str, Any]]:
    """Single-batch cold-start vLLM helper (used specifically for independent A/A cold-start repeats)."""
    res = _vllm_generate_multi_batches(
        model_path,
        [
            {
                "tag": "single",
                "prompts": prompts,
                "protocol": protocol,
                "max_tokens": max_tokens,
                "stop_sequences": stop_sequences,
            }
        ],
        tokenizer=tokenizer,
        peft_lora_dir=peft_lora_dir,
        max_lora_rank=max_lora_rank,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    return res["single"]


def _collect_hardware_and_stack_provenance() -> Dict[str, Any]:
    gpu_info: List[Dict[str, Any]] = []
    assigned_gpu: Optional[Dict[str, Any]] = None
    cuda_runtime_dev: Optional[Dict[str, Any]] = None
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if torch.cuda.is_available():
        try:
            p0 = torch.cuda.get_device_properties(0)
            r_u = getattr(p0, "uuid", None)
            c_uuid = (
                f"GPU-{r_u}"
                if r_u is not None and str(r_u).strip() and not str(r_u).startswith(("GPU-", "MIG-"))
                else (str(r_u).strip() if r_u is not None else "")
            )
            c_name = str(getattr(p0, "name", "") or "").strip()
            if c_name:
                cuda_runtime_dev = {"index": 0, "name": c_name, "uuid": c_uuid}
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            for ln in out.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 4:
                    gpu_info.append({"index": parts[0], "name": parts[1], "uuid": parts[2], "memory": parts[3]})
        except Exception:
            pass
        if cuda_runtime_dev and cuda_runtime_dev.get("uuid"):
            c_u = str(cuda_runtime_dev["uuid"])
            matched_smi = next((dict(g) for g in gpu_info if g.get("uuid") == c_u), None)
            if cvd:
                first_tok = cvd.split(",")[0].strip()
                cvd_smi = next((dict(g) for g in gpu_info if g["index"] == first_tok or g["uuid"] == first_tok), None)
                if cvd_smi is not None and cvd_smi.get("uuid") and cvd_smi["uuid"] != c_u:
                    raise RuntimeError(
                        f"CUDA runtime device UUID ({c_u}, name={cuda_runtime_dev['name']!r}) conflicts with "
                        f"nvidia-smi CUDA_VISIBLE_DEVICES={cvd!r} mapping ({cvd_smi}); refusing ambiguous GPU provenance (`Astra R10-4`)!"
                    )
            assigned_gpu = matched_smi if matched_smi is not None else {"name": cuda_runtime_dev["name"], "uuid": c_u}
        elif gpu_info:
            if cvd:
                first_tok = cvd.split(",")[0].strip()
                for g in gpu_info:
                    if g["index"] == first_tok or g["uuid"] == first_tok:
                        assigned_gpu = dict(g)
                        break
            if assigned_gpu is None:
                assigned_gpu = dict(gpu_info[0])
    stack: Dict[str, str] = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)}
    for pkg in ("transformers", "vllm", "safetensors", "peft"):
        try:
            import importlib.metadata as _im

            stack[pkg] = str(_im.version(pkg))
        except Exception:
            stack[pkg] = "unavailable"
    return {
        "gpus": gpu_info,
        "assigned_physical_gpu": assigned_gpu,
        "cuda_runtime_device": cuda_runtime_dev,
        "software_stack": stack,
        "cuda_visible_devices": cvd or "all",
    }


def run_three_score_model_audit(
    model_path: str,
    *,
    run_id: str,
    out_dir: str | Path,
    orig_model_path: Optional[str] = None,
    probe_jsonl: Optional[str | Path] = None,
    heldout_math_questions_jsonl: Optional[str | Path] = None,
    heldout_math_answers_jsonl: Optional[str | Path] = None,
    peft_lora_dir: Optional[str | Path] = None,
    bundle_dir_for_runtime: Optional[str | Path] = None,
    output_root_for_blind_check: Optional[str | Path] = None,
    blind_freeze_json: Optional[str | Path] = None,
    max_lora_rank: int = 64,
    include_code_grid: bool = True,
    include_mcq_cyclic: bool = True,
    include_real_512_spotcheck: bool = False,
    mmlu_sample_size: int = 2000,
) -> Dict[str, Any]:
    """
    Execute the complete standalone Contract-Audit & Three-Score (`P0`, `Contract-Fair`, `Self-Terminated`)
    evaluation suite using a single shared vLLM engine session per model and persisting all ID-keyed paired vectors.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    frozen_hashes = verify_frozen_stage2_files_untouched(log_banner=True)
    enforce_blind_cohort_barrier_if_applicable(
        run_id=run_id,
        model_path=model_path,
        peft_lora_dir=peft_lora_dir,
        bundle_dir_for_runtime=bundle_dir_for_runtime,
        output_root=output_root_for_blind_check,
        blind_freeze_json=blind_freeze_json,
    )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token = tok.eos_token

    if include_code_grid:
        verify_sidecar_code_sandbox_preflight()

    bench_names = ["gsm8k", "math500"] + (["humaneval_plus", "mbpp_plus"] if include_code_grid else [])
    suites = load_benchmark_suites_from_hf(names=bench_names)

    probe_raw_bytes: Optional[bytes] = (
        Path(probe_jsonl).read_bytes()
        if (probe_jsonl and Path(probe_jsonl).is_file())
        else None
    )
    probe_sha = hashlib.sha256(probe_raw_bytes).hexdigest() if probe_raw_bytes is not None else None
    held_q_raw_bytes: Optional[bytes] = (
        Path(heldout_math_questions_jsonl).read_bytes()
        if (heldout_math_questions_jsonl and Path(heldout_math_questions_jsonl).is_file())
        else None
    )
    held_a_raw_bytes: Optional[bytes] = (
        Path(heldout_math_answers_jsonl).read_bytes()
        if (heldout_math_answers_jsonl and Path(heldout_math_answers_jsonl).is_file())
        else None
    )
    held_q_sha = hashlib.sha256(held_q_raw_bytes).hexdigest() if held_q_raw_bytes is not None else None
    held_a_sha = hashlib.sha256(held_a_raw_bytes).hexdigest() if held_a_raw_bytes is not None else None

    result: Dict[str, Any] = {
        "audit_version": CONTRACT_AUDIT_VERSION,
        "run_id": run_id,
        "model_path": str(model_path),
        "peft_lora_dir": str(peft_lora_dir) if peft_lora_dir else None,
        "bundle_dir_for_runtime": str(bundle_dir_for_runtime) if bundle_dir_for_runtime else None,
        "weights_sha256": compute_model_dir_weights_sha256(bundle_dir_for_runtime or peft_lora_dir or model_path),
        "frozen_stage2_hashes": frozen_hashes,
        "hardware_and_stack": _collect_hardware_and_stack_provenance(),
        "protocol_hash": compute_contract_audit_protocol_hash(
            "three_score_audit",
            extra_config={
                "mmlu_sample_size": mmlu_sample_size,
                "include_code_grid": include_code_grid,
                "include_mcq_cyclic": include_mcq_cyclic,
                "include_real_512_spotcheck": include_real_512_spotcheck,
                "peft_runtime": bool(peft_lora_dir),
                "has_chat_template": bool(getattr(tok, "chat_template", None)),
                "probe_sha256": probe_sha,
                "heldout_q_sha256": held_q_sha,
            },
        ),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gates": {},
    }

    # Assemble all vLLM generation batches into ONE shared engine session
    gsm_prompts, _ = build_true_stop_disabled_prompts("gsm8k", suites["gsm8k"], tokenizer=tok)
    math_prompts, _ = build_true_stop_disabled_prompts("math500", suites["math500"], tokenizer=tok)
    strong_math_prompts, _ = build_true_stop_disabled_prompts(
        "math500", suites["math500"], tokenizer=tok, use_concise_boxed_math=True
    )
    vllm_reqs: List[Dict[str, Any]] = [
        {"tag": "gsm8k_nostop", "prompts": gsm_prompts, "protocol": "plain_fewshot", "max_tokens": 2048, "stop_sequences": None},
        {"tag": "math500_nostop", "prompts": math_prompts, "protocol": "plain_fewshot", "max_tokens": 2048, "stop_sequences": None},
        {
            "tag": "math500_strong_boxed",
            "prompts": strong_math_prompts,
            "protocol": "plain_fewshot",
            "max_tokens": 2048,
            "stop_sequences": ["\nProblem:", "\n\nProblem:"],
        },
    ]
    if include_real_512_spotcheck:
        vllm_reqs.append(
            {
                "tag": "math500_real512",
                "prompts": math_prompts,
                "protocol": "plain_fewshot",
                "max_tokens": 512,
                "stop_sequences": ["\nProblem:", "\n\nProblem:"],
            }
        )

    held_items: List[Dict[str, Any]] = []
    if heldout_math_questions_jsonl and heldout_math_answers_jsonl:
        if held_q_raw_bytes is None or held_a_raw_bytes is None:
            raise FileNotFoundError(
                f"Missing MATH-Heldout-1600 files: questions={heldout_math_questions_jsonl!r}, answers={heldout_math_answers_jsonl!r}"
            )
        q_rows = [json.loads(ln) for ln in held_q_raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        a_rows = {
            str(r["id"]): str(r["answer"])
            for r in (json.loads(ln) for ln in held_a_raw_bytes.decode("utf-8").splitlines() if ln.strip())
        }
        if len(q_rows) != 1600 or set(a_rows.keys()) != {str(q["id"]) for q in q_rows}:
            raise ValueError(f"MATH-Heldout-1600 integrity check failed: {len(q_rows)} questions vs {len(a_rows)} answers")
        held_items = [{"id": str(q["id"]), "question": str(q["question"]), "answer": a_rows[str(q["id"])]} for q in q_rows]
        hp0, _ = build_true_stop_disabled_prompts("math500", held_items, tokenizer=tok, use_concise_boxed_math=False)
        hfair, _ = build_true_stop_disabled_prompts("math500", held_items, tokenizer=tok, use_concise_boxed_math=True)
        vllm_reqs.append({"tag": "held1600_p0", "prompts": hp0, "protocol": "plain_fewshot", "max_tokens": 2048, "stop_sequences": None})
        vllm_reqs.append({"tag": "held1600_fair", "prompts": hfair, "protocol": "plain_fewshot", "max_tokens": 2048, "stop_sequences": None})

    code_protos: List[EvalProtocol] = ["plain_fewshot"]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        code_protos.append("chat_template")
    if include_code_grid:
        for bname in ("humaneval_plus", "mbpp_plus"):
            for proto in code_protos:
                cp = [build_common_spec_code_prompt(bname, it, protocol=proto, tokenizer=tok) for it in suites[bname]]  # type: ignore[arg-type]
                vllm_reqs.append({"tag": f"code__{bname}__{proto}", "prompts": cp, "protocol": proto, "max_tokens": 1024, "stop_sequences": None})

    gen_map = _vllm_generate_multi_batches(
        model_path,
        vllm_reqs,
        tokenizer=tok,
        peft_lora_dir=peft_lora_dir,
        max_lora_rank=max_lora_rank,
        family_hint_override=orig_model_path,
    )

    # Score Gate 1B & 1F (authenticating exact student EOS set & token_ids-vs-decoded-text parity)
    model_eos_ids = resolve_model_eos_id_set(model_path, tok, family_hint_override=orig_model_path)
    gsm_term_sum, gsm_term_recs = score_termination_intervention_records(
        "gsm8k", suites["gsm8k"], gen_map["gsm8k_nostop"], eos_id_set=model_eos_ids, tokenizer=tok
    )
    result["gates"]["gsm8k_termination_1b"] = gsm_term_sum

    math_term_sum, math_term_recs = score_termination_intervention_records(
        "math500", suites["math500"], gen_map["math500_nostop"], eos_id_set=model_eos_ids, tokenizer=tok
    )
    math_prefix_curves = rescore_math_token_prefixes(suites["math500"], gen_map["math500_nostop"], tok, benchmark="math500")
    result["gates"]["math500_termination_1b"] = math_term_sum
    result["gates"]["math500_prefix_budgets_1f"] = {
        str(k): {kk: vv for kk, vv in v.items() if kk not in ("per_item_scores", "item_ids")}
        for k, v in math_prefix_curves.items()
    }
    (out_p / f"audit_math500_prefix_paired_{run_id}.json").write_text(
        json.dumps({str(k): v for k, v in math_prefix_curves.items()}), encoding="utf-8"
    )

    strong_scored = score_math_p0_compatible_records(suites["math500"], gen_map["math500_strong_boxed"])
    result["gates"]["math500_strong_boxed_prompt_1f"] = {
        "n_items": len(strong_scored),
        "p0_fallback_accuracy": sum(r["correct"] for r in strong_scored) / len(strong_scored),
        "strict_boxed_accuracy": sum(r["strict_boxed_correct"] for r in strong_scored) / len(strong_scored),
    }

    if include_real_512_spotcheck:
        r512_scored = score_math_p0_compatible_records(suites["math500"], gen_map["math500_real512"])
        r512_acc = sum(r["correct"] for r in r512_scored) / len(r512_scored)
        pref512_scores = math_prefix_curves[512]["per_item_scores"]
        pref512_acc = float(math_prefix_curves[512]["prefix_accuracy"])
        disagreements = sum(1 for a, b in zip([r["correct"] for r in r512_scored], pref512_scores) if (a >= 0.5) != (b >= 0.5))
        within_1pp = abs(r512_acc - pref512_acc) <= 0.01 + 1e-12
        result["gates"]["math500_real512_validation_1f"] = {
            "real_max_tokens_512_acc": r512_acc,
            "prefix_truncated_512_acc": pref512_acc,
            "abs_diff": abs(r512_acc - pref512_acc),
            "item_disagreements": disagreements,
            "within_1pp_gate": within_1pp,
        }

    if held_items:
        held_p0_sum, held_p0_recs = score_termination_intervention_records(
            "math500", held_items, gen_map["held1600_p0"], eos_id_set=model_eos_ids, tokenizer=tok
        )
        held_fair_sum, held_fair_recs = score_termination_intervention_records(
            "math500", held_items, gen_map["held1600_fair"], eos_id_set=model_eos_ids, tokenizer=tok
        )
        if held_p0_sum["gold_map_sha256"] != held_fair_sum["gold_map_sha256"]:
            raise RuntimeError("Internal Heldout-1600 gold_map_sha256 contradiction between plain-4shot and contract-fair (`Astra R15-1`)!")
        result["gates"]["math_heldout_1600"] = {
            "questions_sha256": held_q_sha,
            "answers_sha256": held_a_sha,
            "gold_map_sha256": held_fair_sum["gold_map_sha256"],
            "plain_4shot_eos_only": held_p0_sum,
            "contract_fair_concise_boxed_eos_only": held_fair_sum,
        }
        (out_p / f"audit_heldout1600_paired_{run_id}.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "questions_sha256": held_q_sha,
                    "answers_sha256": held_a_sha,
                    "gold_map_sha256": held_fair_sum["gold_map_sha256"],
                    "ids": [r["id"] for r in held_fair_recs],
                    "fair_first_answer_correct": [r["first_answer_correct"] for r in held_fair_recs],
                    "fair_full_output_correct": [r["full_output_correct"] for r in held_fair_recs],
                    "fair_continued_into_new_question": [r["continued_into_new_question"] for r in held_fair_recs],
                    "fair_natural_eos_before_next_question": [r["natural_eos_before_next_question"] for r in held_fair_recs],
                    "fair_self_terminated_correct": [r["self_terminated_correct"] for r in held_fair_recs],
                    "p0_first_answer_correct": [r["first_answer_correct"] for r in held_p0_recs],
                }
            ),
            encoding="utf-8",
        )

    # Gate 1E: Isolated CPU Code Grid (with raw generations persisted FIRST and idle reaper safely guarded)
    if include_code_grid:
        raw_code_dump = {k: v for k, v in gen_map.items() if k.startswith("code__")}
        (out_p / f"audit_code_raw_generations_{run_id}.json").write_text(json.dumps(raw_code_dump), encoding="utf-8")
        code_res: Dict[str, Any] = {}
        code_paired: Dict[str, Any] = {}
        for bname in ("humaneval_plus", "mbpp_plus"):
            b_cells: Dict[str, Any] = {}
            b_paired: Dict[str, Any] = {}
            for proto in code_protos:
                grid = score_unstopped_code_generations_grid(
                    bname, suites[bname], gen_map[f"code__{bname}__{proto}"], protocol_label=proto  # type: ignore[arg-type]
                )
                for gk, gv in grid.items():
                    b_cells[gk] = {kk: vv for kk, vv in gv.items() if kk not in ("per_item_scores", "item_ids")}
                    b_paired[gk] = {"item_ids": gv["item_ids"], "per_item_scores": gv["per_item_scores"]}
            if "chat_template" not in code_protos:
                b_cells["chat_template__unavailable"] = {"reason": "tokenizer_has_no_chat_template"}
            code_res[bname] = b_cells
            code_paired[bname] = b_paired
        result["gates"]["code_contract_grid_1e"] = code_res
        (out_p / f"audit_code_grid_paired_{run_id}.json").write_text(json.dumps(code_paired), encoding="utf-8")

    # Gate 1D + Gate 1C (PyTorch forward pass)
    if include_mcq_cyclic or (orig_model_path and probe_jsonl):
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            for _vram_wait in range(6):
                free_b, _ = torch.cuda.mem_get_info()
                if free_b >= 8 * (1024**3):
                    break
                time.sleep(1.5)
                gc.collect()
                torch.cuda.empty_cache()
            final_free_b, _ = torch.cuda.mem_get_info()
            if final_free_b < 6 * (1024**3):
                raise RuntimeError(
                    f"Insufficient free GPU VRAM ({final_free_b / (1024**3):.2f} GiB < 6.0 GiB) after vLLM engine teardown (`Fable P1-10`)!"
                )
        if bundle_dir_for_runtime is not None and (Path(bundle_dir_for_runtime) / "adapter_meta.json").is_file():
            stu_mod, _, _ = load_runtime_unmerged_bundle_model(bundle_dir_for_runtime, device=dev)
        elif peft_lora_dir is not None:
            from peft import PeftModel  # type: ignore

            base_m = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
            stu_mod = PeftModel.from_pretrained(base_m, str(peft_lora_dir)).to(dev)
            stu_mod.eval()
        else:
            stu_mod = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(dev)
            stu_mod.eval()

        try:
            if include_mcq_cyclic:
                mcq_suites = load_stratified_mmlu_and_arc_suites(mmlu_sample_size=mmlu_sample_size, seed=42)
                mcq_out: Dict[str, Any] = {}
                mcq_paired_out: Dict[str, Any] = {}
                for m_name, m_items in mcq_suites.items():
                    all_rots = [rot for it in m_items for rot in build_cyclic_mcq_rotations(it)]
                    preds = score_mcq_loglikelihood_batch(stu_mod, tok, all_rots, batch_size=32, auto_format=True)
                    triples = [(rot, pred_idx, lps) for rot, (pred_idx, lps) in zip(all_rots, preds)]
                    m_sum, m_recs = aggregate_cyclic_mcq_predictions(triples)
                    mcq_out[m_name] = m_sum
                    mcq_paired_out[m_name] = m_recs
                result["gates"]["mcq_cyclic_counterbalancing_1d"] = mcq_out
                (out_p / f"audit_mcq_paired_{run_id}.json").write_text(json.dumps(mcq_paired_out), encoding="utf-8")

            if orig_model_path and probe_raw_bytes is not None:
                p_items = [json.loads(ln) for ln in probe_raw_bytes.decode("utf-8").splitlines() if ln.strip()]
                mcq_cal_items = build_mcq_calibration_probe_items(num_items=64, seed=42)
                orig_mod = AutoModelForCausalLM.from_pretrained(orig_model_path, torch_dtype=torch.bfloat16).to(dev)
                orig_mod.eval()
                try:
                    result["gates"]["five_bucket_position_kl_1c"] = compute_five_bucket_position_kl(
                        orig_mod,
                        stu_mod,
                        p_items,
                        tok,
                        mcq_probe_items=mcq_cal_items,
                        require_all_five_buckets=True,
                    )
                finally:
                    del orig_mod
        finally:
            del stu_mod
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    result["three_scores_summary"] = {
        "gsm8k_first_answer_acc": gsm_term_sum["first_answer_accuracy"],
        "gsm8k_self_terminated_acc": gsm_term_sum["self_terminated_accuracy"],
        "gsm8k_natural_eos_before_delim": gsm_term_sum["natural_eos_before_next_question_rate"],
        "math500_first_answer_acc": math_term_sum["first_answer_accuracy"],
        "math500_strong_boxed_acc": result["gates"]["math500_strong_boxed_prompt_1f"]["strict_boxed_accuracy"],
        "math500_self_terminated_acc": math_term_sum["self_terminated_accuracy"],
        "mmlu_raw_r0_acc": (
            result["gates"].get("mcq_cyclic_counterbalancing_1d", {}).get("mmlu_strat2000", {}).get("raw_r0_accuracy")
        ),
        "mmlu_contract_fair_semantic_acc": (
            result["gates"].get("mcq_cyclic_counterbalancing_1d", {}).get("mmlu_strat2000", {}).get("semantic_agg_accuracy")
        ),
        "arc_raw_r0_acc": (
            result["gates"].get("mcq_cyclic_counterbalancing_1d", {}).get("arc_challenge", {}).get("raw_r0_accuracy")
        ),
        "arc_contract_fair_semantic_acc": (
            result["gates"].get("mcq_cyclic_counterbalancing_1d", {}).get("arc_challenge", {}).get("semantic_agg_accuracy")
        ),
    }

    (out_p / f"audit_metrics_{run_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_p / f"audit_gsm8k_paired_{run_id}.json").write_text(json.dumps(gsm_term_recs), encoding="utf-8")
    (out_p / f"audit_math500_paired_{run_id}.json").write_text(json.dumps(math_term_recs), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Interface-Contract & Execution Audit Sidecar")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--orig_model_path", default=None)
    ap.add_argument("--probe_jsonl", default=None)
    ap.add_argument("--heldout_math_questions_jsonl", default=None)
    ap.add_argument("--heldout_math_answers_jsonl", default=None)
    ap.add_argument("--peft_lora_dir", default=None)
    ap.add_argument("--bundle_dir_for_runtime", default=None)
    ap.add_argument("--output_root_for_blind_check", default=None)
    ap.add_argument("--blind_freeze_json", default=None)
    ap.add_argument("--max_lora_rank", type=int, default=64)
    ap.add_argument("--skip_code_grid", action="store_true")
    ap.add_argument("--skip_mcq_cyclic", action="store_true")
    ap.add_argument("--include_real_512_spotcheck", action="store_true")
    ap.add_argument("--mmlu_sample_size", type=int, default=2000)
    args = ap.parse_args()

    res = run_three_score_model_audit(
        args.model_path,
        run_id=args.run_id,
        out_dir=args.out_dir,
        orig_model_path=args.orig_model_path,
        probe_jsonl=args.probe_jsonl,
        heldout_math_questions_jsonl=args.heldout_math_questions_jsonl,
        heldout_math_answers_jsonl=args.heldout_math_answers_jsonl,
        peft_lora_dir=args.peft_lora_dir,
        bundle_dir_for_runtime=args.bundle_dir_for_runtime,
        output_root_for_blind_check=args.output_root_for_blind_check,
        blind_freeze_json=args.blind_freeze_json,
        max_lora_rank=args.max_lora_rank,
        include_code_grid=not args.skip_code_grid,
        include_mcq_cyclic=not args.skip_mcq_cyclic,
        include_real_512_spotcheck=args.include_real_512_spotcheck,
        mmlu_sample_size=args.mmlu_sample_size,
    )
    print(json.dumps(res["three_scores_summary"], indent=2))


if __name__ == "__main__":
    main()
