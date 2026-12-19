"""Colab `96GB` (`~84 GiB` Saturated) Dual-vLLM Parallel Evaluator & Complete `Demo-0..4` Executable Suite.

Closes all Round-2 `Opus 5.5 @ xhigh` and `Astra @ ultra` pre-run findings:
  1. `Demo-0`: Recognizes locked `contract_audit_eval.py:1279-1285` real schema (`final_natural_eos`,
     `natural_eos_before_next_question`) and defaults to the locked `2048`-token GSM8K budget (`Opus R2-P0 #2` & `Astra R2-P0 #1`).
  2. `Demo-1`: Uses locked `neo_modern.probes.compute_weight_delta_spectrum` (`W_0 + Delta_W` top-16 vs all `W_0`
     singular vectors) via `scope10.py` (`Opus R2-P1 #3` & `Astra R2-P1 #4`).
  3. `Demo-3`: Reuses locked `_format_teacher_chat_prompt` (`enable_thinking=False`) + `encode(..., add_special_tokens=False)`
     (`Opus R2-P1 #4`), binds `DEMO3_ARM_DONE.json` cache to full `(student, teacher, dataset_sha256, max_steps, lr, rank)`
     provenance, and runs unified held-out content CE + stop-hazard drift evaluation across all 11 trained arms (`Astra R2-P1 #9`).
  4. `Demo-4`: Uses a family-agnostic local EOS collector (`collect_model_eos_ids_permissive`) so `Olmo-3`,
     `SmolLM3`, and local `Qwen3-4B` paths never hit Stage-2's `OLMo-2 == {100257}` family assertion (`Opus R2-P1 #5` &
     `Astra R2-P0 #3`), computes interior `FKL/RKL` strictly on response tokens (excluding prompt!), logs terminal
     `FKL/RKL`, and fails closed if zero valid items were evaluated (`Astra R2-P1 #10`).
  5. `Dual-vLLM`: Provides real checkpoint evaluation driver `run_dual_vllm_checkpoint_eval_queue` (`--action dual_vllm_eval`)
     passing `primary_vllm_util=0.42` (`Addendum 4B` pre-registered `0.42 -> 0.36 -> solo 0.72`) directly into vLLM
     `NEO_ORCH_VLLM_UTIL` + short `VLLM_RPC_BASE_PATH`, with precise vLLM OOM patterns (`Astra R2-P1 #8`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .batch04_8xh200_lane_runner import (
    prepare_short_vllm_rpc_base_path,
    write_strict_acceptance_json,
)
from .contract_audit_eval import (
    _resolve_canonical_decode_and_utf8_tail,
    build_true_stop_disabled_prompts,
    export_peft_adapter_dir_from_bundle,
    extract_boxed_answer,
    extract_gsm8k_answer,
    load_benchmark_suites_from_hf,
    normalize_math_answer,
    resolve_model_eos_id_set,
    score_termination_intervention_records,
)
from .hcd import (
    HcdArmObjective,
    HcdStopMode,
    build_vocab_stop_partition,
    compute_exact_stop_continue_logprobs,
    compute_hcd_or_control_loss,
    cpd_hazard_swap_logprobs,
    evaluate_above_lora_scaling_pareto_curve,
    resolve_union_stop_ids,
    summarize_2x2_cpd_factorial,
    verify_hcd_arm_config_file,
    verify_teacher_stop_logit_perturbation_invariance,
)
from .losses import _compute_token_divergence, remap_teacher_eos_logits
from .step3_scale_crossfamily_fleet import (
    _extract_train_done_spec_hash,
    assert_not_dev_shm_path,
    parse_outer_cuda_visible_devices,
    verify_step3_preregistration_binding,
)
from .tools.scope10 import (
    SCOPE10_DIVERGENCES,
    _should_audit_base_intruder_layer,
    analyze_lora_state_dict_spectrum,
    compute_gate_closed_mass,
    compute_logit_gradient_matrix_for_divergence,
    load_safetensors_or_pt_state,
    summarize_scope10_gradient_accumulators,
)
from .train_kd import _format_teacher_chat_prompt


OOM_ERROR_SUBSTRINGS: Tuple[str, ...] = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "Failed to allocate memory",
    "Free memory on device",
    "EngineCore encountered an issue",
    "Engine core initialization failed",
    "No available memory for the cache blocks",
    "Increase gpu_memory_utilization",
    "decrease gpu_memory_utilization",
    "Error in memory profiling",
    "hipErrorOutOfMemory",
)

KNOWN_STOP_TOKEN_STRINGS: Tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "</s>",
    "<end_of_turn>",
)


def is_probable_vram_oom(stderr_or_stdout: str) -> bool:
    """Detect PyTorch CUDA and vLLM v0/v1 KV-cache memory profiling OOM signatures (without false hits on 'KV cache')."""
    low = stderr_or_stdout.lower()
    return any(pat.lower() in low for pat in OOM_ERROR_SUBSTRINGS)


def collect_model_eos_ids_permissive(model_path: str | Path, tokenizer: Any = None) -> Set[int]:
    """
    Path-independent, family-agnostic EOS/stop token ID collector (`Opus R3-P1 #2` fix):
      1. Takes the exact union of `config.eos_token_id`, `generation_config.eos_token_id` (reading local JSONs
         when `model_path` is a directory, or loading `AutoConfig` / `GenerationConfig` when `model_path` is a Hub ID),
         and `tokenizer.eos_token_id`.
      2. Never inspects path substrings like `endswith("-base")` (immune to trailing slashes or HF snapshot hashes),
         and probes `chat_template` stop symbols ONLY as a last resort if `ids` is still empty.
    """
    ids: Set[int] = set()
    raw_s = str(model_path).rstrip("/\\")
    p = Path(raw_s) if raw_s else Path(str(model_path))

    def _collect_raw_eos(raw_val: Any) -> None:
        if isinstance(raw_val, int) and raw_val >= 0:
            ids.add(int(raw_val))
        elif isinstance(raw_val, (list, tuple, set)):
            ids.update(int(x) for x in raw_val if isinstance(x, int) and x >= 0)

    if p.is_dir():
        for fn in ("config.json", "generation_config.json"):
            fp = p / fn
            if fp.is_file():
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    _collect_raw_eos(doc.get("eos_token_id"))
                except Exception:
                    pass
    else:
        try:
            from transformers import AutoConfig, GenerationConfig

            try:
                cfg = AutoConfig.from_pretrained(raw_s)
                _collect_raw_eos(getattr(cfg, "eos_token_id", None))
            except Exception:
                pass
            try:
                gcfg = GenerationConfig.from_pretrained(raw_s)
                _collect_raw_eos(getattr(gcfg, "eos_token_id", None))
            except Exception:
                pass
        except ImportError:
            pass

    if tokenizer is not None:
        _collect_raw_eos(getattr(tokenizer, "eos_token_id", None))
        if not ids and hasattr(tokenizer, "convert_tokens_to_ids"):
            unk_id = getattr(tokenizer, "unk_token_id", None)
            vocab_dict = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            chat_tmpl = str(getattr(tokenizer, "chat_template", "") or "")
            for sym in KNOWN_STOP_TOKEN_STRINGS:
                if sym in chat_tmpl and sym in vocab_dict:
                    tid = tokenizer.convert_tokens_to_ids(sym)
                    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                        ids.add(int(tid))

    if not ids:
        raise ValueError(f"Could not resolve any valid EOS token ID for {model_path}!")
    return ids


def invoke_three_score_with_patched_vllm_util(
    *,
    vllm_util: float,
    model_path: str,
    run_id: str,
    out_dir: str | Path,
    orig_model_path: Optional[str] = None,
    probe_jsonl: Optional[str | Path] = None,
    heldout_math_questions_jsonl: Optional[str | Path] = None,
    heldout_math_answers_jsonl: Optional[str | Path] = None,
    include_code_grid: bool = True,
    include_mcq_cyclic: bool = True,
) -> Dict[str, Any]:
    """
    Invoke locked `contract_audit_eval.run_three_score_model_audit` with its exact locked signature while:
      1. Patching `contract_audit_eval._vllm_generate_multi_batches` in-process to enforce `gpu_memory_utilization=vllm_util`.
      2. Capturing full per-item `plain_4shot_eos_only` (`held1600_p0`) vectors (`p0_first_answer_correct`,
         `p0_self_terminated_correct`, `p0_natural_eos_before_next_question`) into
         `audit_heldout1600_p0_paired_<run_id>.json` without modifying locked `contract_audit_eval.py` (`Astra R2 P0-01`)!
    """
    import functools

    from . import contract_audit_eval as cae

    u_val = float(vllm_util)
    if not (0.05 <= u_val <= 0.98):
        raise ValueError(f"vllm_util out of valid range [0.05, 0.98]: {vllm_util!r}")

    expected_held_ids: Optional[List[str]] = None
    hq_sha_cap = ""
    ha_sha_cap = ""
    if heldout_math_questions_jsonl is not None and Path(heldout_math_questions_jsonl).is_file():
        hq_b = Path(heldout_math_questions_jsonl).read_bytes()
        hq_sha_cap = hashlib.sha256(hq_b).hexdigest()
        expected_held_ids = [
            str(json.loads(ln)["id"]) for ln in hq_b.decode("utf-8").splitlines() if ln.strip()
        ]
    if heldout_math_answers_jsonl is not None and Path(heldout_math_answers_jsonl).is_file():
        ha_sha_cap = hashlib.sha256(Path(heldout_math_answers_jsonl).read_bytes()).hexdigest()

    captured_p0_holder: Dict[str, Any] = {}
    observed_gen_budgets: Dict[str, int] = {}
    orig_fn = cae._vllm_generate_multi_batches
    orig_score_term = cae.score_termination_intervention_records

    def _patched_vllm_gen(m_p: Any, reqs: Any, *g_args: Any, **g_kw: Any) -> Any:
        if isinstance(reqs, (list, tuple)):
            for rq in reqs:
                if isinstance(rq, Mapping) and "tag" in rq and "max_tokens" in rq:
                    observed_gen_budgets[str(rq["tag"])] = int(rq["max_tokens"])
        if observed_gen_budgets.get("gsm8k_nostop", 2048) != 2048:
            raise RuntimeError(f"Three-Score GSM8K budget drift: {observed_gen_budgets}")
        if expected_held_ids is not None and (
            observed_gen_budgets.get("held1600_p0", 2048) != 2048
            or observed_gen_budgets.get("held1600_fair", 2048) != 2048
        ):
            raise RuntimeError(f"Three-Score Heldout-1600 budget drift: {observed_gen_budgets}")
        g_kw["gpu_memory_utilization"] = u_val
        return orig_fn(m_p, reqs, *g_args, **g_kw)

    def _capturing_score_term(benchmark: str, items: Any, generations: Any, *s_args: Any, **s_kw: Any) -> Any:
        s_sum, s_recs = orig_score_term(benchmark, items, generations, *s_args, **s_kw)
        if (
            benchmark == "math500"
            and expected_held_ids is not None
            and "p0_recs" not in captured_p0_holder
            and isinstance(s_recs, list)
            and len(s_recs) == len(expected_held_ids)
            and [str(r.get("id")) for r in s_recs] == expected_held_ids
        ):
            captured_p0_holder["p0_sum"] = s_sum
            captured_p0_holder["p0_recs"] = s_recs
        return s_sum, s_recs

    cae._vllm_generate_multi_batches = _patched_vllm_gen  # type: ignore[assignment]
    cae.score_termination_intervention_records = _capturing_score_term  # type: ignore[assignment]
    try:
        doc = cae.run_three_score_model_audit(
            model_path,
            run_id=run_id,
            out_dir=out_dir,
            orig_model_path=orig_model_path,
            probe_jsonl=probe_jsonl,
            heldout_math_questions_jsonl=heldout_math_questions_jsonl,
            heldout_math_answers_jsonl=heldout_math_answers_jsonl,
            include_code_grid=include_code_grid,
            include_mcq_cyclic=include_mcq_cyclic,
        )
    finally:
        cae._vllm_generate_multi_batches = orig_fn
        cae.score_termination_intervention_records = orig_score_term  # type: ignore[assignment]

    if "p0_recs" in captured_p0_holder:
        p0_recs = captured_p0_holder["p0_recs"]
        p0_sum = captured_p0_holder["p0_sum"]
        write_strict_acceptance_json(
            Path(out_dir) / f"audit_heldout1600_p0_paired_{run_id}.json",
            {
                "run_id": run_id,
                "questions_sha256": hq_sha_cap,
                "answers_sha256": ha_sha_cap,
                "gold_map_sha256": str(p0_sum.get("gold_map_sha256") or ""),
                "observed_generation_budgets": {
                    k: int(observed_gen_budgets[k])
                    for k in ("gsm8k_nostop", "held1600_p0", "held1600_fair")
                    if k in observed_gen_budgets
                },
                "ids": [str(r["id"]) for r in p0_recs],
                "p0_first_answer_correct": [bool(r["first_answer_correct"]) for r in p0_recs],
                "p0_self_terminated_correct": [bool(r["self_terminated_correct"]) for r in p0_recs],
                "p0_natural_eos_before_next_question": [bool(r["natural_eos_before_next_question"]) for r in p0_recs],
            },
        )
    return doc


def _strict_binary_indicator(v: Any) -> Optional[bool]:
    """
    Accept `bool` OR exact binary numeric `0 / 0.0 / 1 / 1.0` emitted by locked
    `contract_audit_eval.py:1260-1262` (`first_answer_correct`, `self_terminated_correct`),
    rejecting `0.5`, `2`, `NaN`, `Inf`, `None`, and strings (`Opus R4 P0` & `Astra R4 P0-01` fix!).
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        fv = float(v)
        if not math.isfinite(fv):
            return None
        if fv == 0.0:
            return False
        if fv == 1.0:
            return True
    return None


def verify_audit_eval_with_p0_paired(
    eval_dir: Path,
    *,
    run_id: str,
    prov_path: Path,
    expected_hq_sha: str,
    expected_ha_sha: str,
    expected_held_ids: Sequence[str],
    expected_audit_weights_sha256: str,
    expected_merged_weights_sha256: Optional[str] = None,
    expected_adapter_weights_sha256: Optional[str] = None,
    expected_spec_hash: Optional[str] = None,
    expected_probe_sha256: Optional[str] = None,
    expected_eval_schema: Optional[str] = None,
    include_code_grid: bool = True,
    include_mcq_cyclic: bool = True,
    mmlu_sample_size: int = 2000,
) -> bool:
    """
    Unified cryptographic & item-by-item logical verifier for Three-Score + Heldout-1600 evaluation caches
    shared across `Gate G2` and `Batch-04` (`Opus R3 P0-B & P2-1`, `Astra R3 P0-02 & P1-02`):
      - Checks `adoc['audit_version'] == CONTRACT_AUDIT_VERSION` and exact recomputed `protocol_hash`!
      - Checks `adoc['weights_sha256'] == expected_audit_weights_sha256`, `merged_weights_sha256`, and 4 file SHAs.
      - Requires explicit `observed_generation_budgets == {'gsm8k_nostop': 2048, 'held1600_p0': 2048, 'held1600_fair': 2048}`.
      - Enforces strict `bool` vectors, unique/ordered IDs (`1,319` GSM8K + `1,600` Heldout-MATH), item-by-item
        logical identity `ST == (FA and natural_eos_before_next_question)`, and exact mean match to summaries!
    """
    from .contract_audit_eval import CONTRACT_AUDIT_VERSION, compute_contract_audit_protocol_hash

    aud_p = eval_dir / f"audit_metrics_{run_id}.json"
    gsm_pair_p = eval_dir / f"audit_gsm8k_paired_{run_id}.json"
    held_pair_p = eval_dir / f"audit_heldout1600_paired_{run_id}.json"
    held_p0_pair_p = eval_dir / f"audit_heldout1600_p0_paired_{run_id}.json"
    if not all(fp.is_file() for fp in (aud_p, gsm_pair_p, held_pair_p, held_p0_pair_p, prov_path)):
        return False
    try:
        pdoc = json.loads(prov_path.read_text(encoding="utf-8"))
        if not isinstance(pdoc, dict) or pdoc.get("run_id") != run_id or pdoc.get("vllm_v1_multiprocessing") != "0":
            return False
        if expected_eval_schema is not None:
            if pdoc.get("batch04_eval_schema") != expected_eval_schema:
                return False
            if pdoc.get("weights_sha256") != expected_audit_weights_sha256:
                return False
        elif "weights_sha256" in pdoc and pdoc.get("weights_sha256") != expected_audit_weights_sha256:
            return False
        if expected_adapter_weights_sha256 is not None and pdoc.get("adapter_weights_sha256") != expected_adapter_weights_sha256:
            return False
        if expected_spec_hash is not None and pdoc.get("spec_hash") != expected_spec_hash:
            return False
        if pdoc.get("hq_sha256", expected_hq_sha) != expected_hq_sha or pdoc.get("ha_sha256", expected_ha_sha) != expected_ha_sha:
            return False
        got_m_sha = str(pdoc.get("merged_weights_sha256") or "")
        if len(got_m_sha) != 64 or any(c not in "0123456789abcdef" for c in got_m_sha):
            return False
        if expected_merged_weights_sha256 is not None:
            exp_m_s = str(expected_merged_weights_sha256)
            if len(exp_m_s) != 64 or any(c not in "0123456789abcdef" for c in exp_m_s) or got_m_sha != exp_m_s:
                return False
        if (
            pdoc.get("metrics_sha256") != hashlib.sha256(aud_p.read_bytes()).hexdigest()
            or pdoc.get("gsm8k_paired_sha256") != hashlib.sha256(gsm_pair_p.read_bytes()).hexdigest()
            or pdoc.get("heldout1600_paired_sha256") != hashlib.sha256(held_pair_p.read_bytes()).hexdigest()
            or pdoc.get("heldout1600_p0_paired_sha256") != hashlib.sha256(held_p0_pair_p.read_bytes()).hexdigest()
        ):
            return False

        adoc = json.loads(aud_p.read_text(encoding="utf-8"))
        if (
            not isinstance(adoc, dict)
            or adoc.get("run_id") != run_id
            or adoc.get("audit_version") != CONTRACT_AUDIT_VERSION
            or adoc.get("weights_sha256") != expected_audit_weights_sha256
        ):
            return False

        valid_proto_hashes = {
            compute_contract_audit_protocol_hash(
                "three_score_audit",
                extra_config={
                    "mmlu_sample_size": int(mmlu_sample_size),
                    "include_code_grid": bool(include_code_grid),
                    "include_mcq_cyclic": bool(include_mcq_cyclic),
                    "include_real_512_spotcheck": False,
                    "peft_runtime": False,
                    "has_chat_template": has_ct,
                    "probe_sha256": expected_probe_sha256,
                    "heldout_q_sha256": expected_hq_sha,
                },
            )
            for has_ct in (False, True)
        }
        if str(adoc.get("protocol_hash") or "") not in valid_proto_hashes:
            return False

        gates = adoc.get("gates") or {}
        gsm = gates.get("gsm8k_termination_1b") or {}
        mh = gates.get("math_heldout_1600") or {}
        mh_p0 = mh.get("plain_4shot_eos_only") or {}
        mh_fair = mh.get("contract_fair_concise_boxed_eos_only") or {}
        if (
            int(gsm.get("n_items", 0)) != 1319
            or mh.get("questions_sha256") != expected_hq_sha
            or mh.get("answers_sha256") != expected_ha_sha
            or int(mh_p0.get("n_items", 0)) != 1600
            or int(mh_fair.get("n_items", 0)) != 1600
            or "first_answer_accuracy" not in mh_fair
            or "self_terminated_accuracy" not in mh_fair
        ):
            return False

        hp0 = json.loads(held_p0_pair_p.read_text(encoding="utf-8"))
        hfair = json.loads(held_pair_p.read_text(encoding="utf-8"))
        if not isinstance(hp0, dict) or not isinstance(hfair, dict):
            return False
        exp_hids = [str(x) for x in expected_held_ids]
        req_budgets = {"gsm8k_nostop": 2048, "held1600_p0": 2048, "held1600_fair": 2048}
        # Both sidecar AND p0 paired file MUST independently record exact 2048 budgets (`Astra R4 P1-02` fix!)
        if pdoc.get("observed_generation_budgets") != req_budgets or hp0.get("observed_generation_budgets") != req_budgets:
            return False

        gsm_recs = json.loads(gsm_pair_p.read_text(encoding="utf-8"))
        if not isinstance(gsm_recs, list) or len(gsm_recs) != 1319:
            return False
        gsm_ids: List[str] = []
        gsm_fa_hits = gsm_eos_hits = gsm_st_hits = 0
        for r in gsm_recs:
            if not isinstance(r, Mapping):
                return False
            gid = str(r.get("id", "")).strip()
            fa_b = _strict_binary_indicator(r.get("first_answer_correct"))
            eos_raw = r.get("natural_eos_before_next_question")
            eos_b = eos_raw if isinstance(eos_raw, bool) else None
            st_b = _strict_binary_indicator(r.get("self_terminated_correct"))
            if not gid or fa_b is None or eos_b is None or st_b is None:
                return False
            if st_b is not (fa_b and eos_b):
                return False
            gsm_ids.append(gid)
            gsm_fa_hits += int(fa_b)
            gsm_eos_hits += int(eos_b)
            gsm_st_hits += int(st_b)
        if gsm_ids != [f"gsm8k_{i}" for i in range(1319)]:
            return False
        if not (
            math.isclose(gsm_fa_hits / 1319.0, float(gsm["first_answer_accuracy"]), abs_tol=1e-9)
            and math.isclose(gsm_eos_hits / 1319.0, float(gsm["natural_eos_before_next_question_rate"]), abs_tol=1e-9)
            and math.isclose(gsm_st_hits / 1319.0, float(gsm["self_terminated_accuracy"]), abs_tol=1e-9)
        ):
            return False

        hfair_fa_norm = [_strict_binary_indicator(x) for x in (hfair.get("p0_first_answer_correct") or ())]
        if (
            len(exp_hids) != 1600
            or len(set(exp_hids)) != 1600
            or hp0.get("run_id") != run_id
            or hfair.get("run_id") != run_id
            or hp0.get("ids") != exp_hids
            or hfair.get("ids") != exp_hids
            or hp0.get("questions_sha256") != expected_hq_sha
            or hfair.get("questions_sha256") != expected_hq_sha
            or hp0.get("answers_sha256") != expected_ha_sha
            or hfair.get("answers_sha256") != expected_ha_sha
            or hp0.get("gold_map_sha256") != mh.get("gold_map_sha256")
            or hfair.get("gold_map_sha256") != mh.get("gold_map_sha256")
            or len(hfair_fa_norm) != 1600
            or any(x is None for x in hfair_fa_norm)
            or hp0.get("p0_first_answer_correct") != [bool(x) for x in hfair_fa_norm]
        ):
            return False

        fa_vec = hp0.get("p0_first_answer_correct")
        eos_vec = hp0.get("p0_natural_eos_before_next_question")
        st_vec = hp0.get("p0_self_terminated_correct")
        if not all(isinstance(v, list) and len(v) == 1600 for v in (fa_vec, eos_vec, st_vec)):
            return False
        p0_fa_hits = p0_eos_hits = p0_st_hits = 0
        for fa_b, eos_b, st_b in zip(fa_vec, eos_vec, st_vec):
            if not all(isinstance(v, bool) for v in (fa_b, eos_b, st_b)):
                return False
            if st_b is not (fa_b and eos_b):
                return False
            p0_fa_hits += int(fa_b)
            p0_eos_hits += int(eos_b)
            p0_st_hits += int(st_b)

        # Also validate all 1,600 `fair` vectors & recompute `mh_fair` summaries (`Astra R5 P1-02 ①` fix!)
        f_fa_raw = hfair.get("fair_first_answer_correct")
        f_eos_raw = hfair.get("fair_natural_eos_before_next_question")
        f_st_raw = hfair.get("fair_self_terminated_correct")
        if not all(isinstance(v, list) and len(v) == 1600 for v in (f_fa_raw, f_eos_raw, f_st_raw)):
            return False
        fair_fa_hits = fair_eos_hits = fair_st_hits = 0
        for f_fa_v, f_eos_v, f_st_v in zip(f_fa_raw, f_eos_raw, f_st_raw):
            f_fa_b = _strict_binary_indicator(f_fa_v)
            f_eos_b = f_eos_v if isinstance(f_eos_v, bool) else None
            f_st_b = _strict_binary_indicator(f_st_v)
            if f_fa_b is None or f_eos_b is None or f_st_b is None:
                return False
            if f_st_b is not (f_fa_b and f_eos_b):
                return False
            fair_fa_hits += int(f_fa_b)
            fair_eos_hits += int(f_eos_b)
            fair_st_hits += int(f_st_b)
        fair_fa_acc = float(mh_fair["first_answer_accuracy"])
        fair_st_acc = float(mh_fair["self_terminated_accuracy"])
        fair_eos_rate = float(
            mh_fair["natural_eos_before_next_question_rate"]
            if "natural_eos_before_next_question_rate" in mh_fair
            else mh_fair["final_natural_eos_rate"]
        )
        if not (
            math.isfinite(fair_fa_acc)
            and math.isfinite(fair_st_acc)
            and math.isfinite(fair_eos_rate)
            and 0.0 <= fair_st_acc <= fair_fa_acc <= 1.0
            and 0.0 <= fair_eos_rate <= 1.0
            and math.isclose(fair_fa_hits / 1600.0, fair_fa_acc, abs_tol=1e-9)
            and math.isclose(fair_eos_hits / 1600.0, fair_eos_rate, abs_tol=1e-9)
            and math.isclose(fair_st_hits / 1600.0, fair_st_acc, abs_tol=1e-9)
        ):
            return False

        return (
            math.isclose(p0_fa_hits / 1600.0, float(mh_p0["first_answer_accuracy"]), abs_tol=1e-9)
            and math.isclose(p0_eos_hits / 1600.0, float(mh_p0["natural_eos_before_next_question_rate"]), abs_tol=1e-9)
            and math.isclose(p0_st_hits / 1600.0, float(mh_p0["self_terminated_accuracy"]), abs_tol=1e-9)
        )
    except Exception:
        return False


def _validate_worker_env_and_log_against_outer_boundary(
    env: Mapping[str, str],
    log_path: Path,
    outer_env: Optional[Mapping[str, str]] = None,
) -> None:
    """Fail closed if builder writes logs to `/dev/shm` or escapes outer `CUDA_VISIBLE_DEVICES`."""
    assert_not_dev_shm_path(log_path, "dual_vllm worker log_path")
    for path_k in ("TMPDIR", "HF_HOME", "NEO_MERGED_ROOT", "VLLM_RPC_BASE_PATH"):
        if path_k in env and str(env[path_k]).strip():
            assert_not_dev_shm_path(env[path_k], f"worker env[{path_k}]")

    ref_env = os.environ if outer_env is None else outer_env
    if "CUDA_VISIBLE_DEVICES" in ref_env:
        allowed = set(parse_outer_cuda_visible_devices(ref_env["CUDA_VISIBLE_DEVICES"]))
        if "CUDA_VISIBLE_DEVICES" not in env or not str(env["CUDA_VISIBLE_DEVICES"]).strip():
            raise ValueError("Worker builder dropped outer CUDA_VISIBLE_DEVICES restriction!")
        got = set(parse_outer_cuda_visible_devices(env["CUDA_VISIBLE_DEVICES"]))
        if not got.issubset(allowed):
            raise ValueError(f"Worker CUDA_VISIBLE_DEVICES={got} escapes outer boundary {allowed}!")


def run_dual_vllm_worker_pool(
    tasks: Sequence[Dict[str, Any]],
    worker_cmd_builder: Callable[[Dict[str, Any], float], Tuple[List[str], Dict[str, str], Path]],
    *,
    max_parallel_workers: int = 2,
    primary_vllm_util: float = 0.42,
    backoff_vllm_util: float = 0.36,
    solo_fallback_vllm_util: float = 0.72,
    launch_stagger_sec: float = 1.5,
    subprocess_timeout_sec: int = 3600,
    outer_env: Optional[Mapping[str, str]] = None,
    runner_fn: Optional[Callable[[List[str], Dict[str, str], Path], int]] = None,
) -> List[Dict[str, Any]]:
    """
    Execute a queue of isolated OS `vLLM` evaluation subprocesses at `2` concurrent streams
    (`primary_vllm_util=0.42` matching `Addendum 4B` pre-registration -> `0.42 -> 0.36 -> solo 0.72` backoff).
    """
    if max_parallel_workers < 1:
        raise ValueError(f"max_parallel_workers must be >= 1, got {max_parallel_workers}")
    if subprocess_timeout_sec <= 0:
        raise ValueError(f"subprocess_timeout_sec must be > 0, got {subprocess_timeout_sec}")

    rw_lock = threading.Condition()
    active_parallel = 0
    solo_active = False
    waiting_solo = 0
    last_launch_ts = 0.0

    def _default_runner(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as lf:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=subprocess_timeout_sec,
            )
        return int(proc.returncode)

    exec_fn = runner_fn if runner_fn is not None else _default_runner

    def _acquire_parallel() -> None:
        nonlocal active_parallel, last_launch_ts
        with rw_lock:
            while solo_active or waiting_solo > 0 or active_parallel >= max_parallel_workers:
                rw_lock.wait()
            active_parallel += 1
            now = time.monotonic()
            wait_stagger = max(0.0, (last_launch_ts + float(launch_stagger_sec)) - now)
            last_launch_ts = now + wait_stagger
        if wait_stagger > 0.0 and runner_fn is None:
            time.sleep(wait_stagger)

    def _release_parallel() -> None:
        nonlocal active_parallel
        with rw_lock:
            active_parallel -= 1
            rw_lock.notify_all()

    def _acquire_solo() -> None:
        nonlocal solo_active, waiting_solo
        with rw_lock:
            waiting_solo += 1
            try:
                while solo_active or active_parallel > 0:
                    rw_lock.wait()
                solo_active = True
            finally:
                waiting_solo -= 1

    def _release_solo() -> None:
        nonlocal solo_active
        with rw_lock:
            solo_active = False
            rw_lock.notify_all()

    def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        tid = str(task.get("task_id", "unknown"))
        for stage_name, util, is_solo in (
            ("dual_primary", float(primary_vllm_util), False),
            ("dual_backoff", float(backoff_vllm_util), False),
            ("solo_fallback", float(solo_fallback_vllm_util), True),
        ):
            if max_parallel_workers == 1 and not is_solo:
                continue
            if is_solo:
                _acquire_solo()
            else:
                _acquire_parallel()
            try:
                cmd, env, log_p = worker_cmd_builder(task, util)
                _validate_worker_env_and_log_against_outer_boundary(env, log_p, outer_env=outer_env)
                t0 = time.time()
                rc = exec_fn(cmd, env, log_p)
                dt = time.time() - t0
                if rc == 0:
                    return {
                        "task_id": tid,
                        "status": "ok",
                        "stage": stage_name,
                        "vllm_util": util,
                        "elapsed_sec": round(dt, 2),
                    }
                tail_txt = ""
                if log_p.is_file():
                    tail_txt = log_p.read_text(encoding="utf-8", errors="replace")[-8000:]
                if not is_solo and is_probable_vram_oom(tail_txt):
                    continue
                raise RuntimeError(f"Worker {tid} failed (rc={rc}, stage={stage_name}):\n{tail_txt[-1500:]}")
            finally:
                if is_solo:
                    _release_solo()
                else:
                    _release_parallel()
        raise RuntimeError(f"Unreachable worker termination for {tid}")

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel_workers) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for f in futs:
            results.append(f.result())
    return results


def run_dual_vllm_checkpoint_eval_queue(
    *,
    work_dir: Path,
    eval_jobs: Sequence[Mapping[str, Any]],
    heldout_questions_jsonl: Path,
    heldout_answers_jsonl: Path,
    primary_vllm_util: float = 0.42,
    subprocess_timeout_sec: int = 14400,
) -> List[Dict[str, Any]]:
    """
    Real Dual-vLLM checkpoint evaluation driver (`Astra R2-P1 #8` fix):
    Evaluates multiple independent checkpoints (`[{"task_id": rid, "model_path": ..., "out_dir": ...}, ...]`)
    at 2 concurrent vLLM instances per `96GB` GPU, binding `util` (`0.42 -> 0.36 -> 0.72`) directly into
    `NEO_ORCH_VLLM_UTIL` / `NEO_EVAL_MAX_UTIL` and `run_three_score_model_audit(..., gpu_memory_utilization=util)`.
    """
    w_dir = assert_not_dev_shm_path(work_dir, "dual_vllm_eval work_dir")
    hq = assert_not_dev_shm_path(heldout_questions_jsonl, "heldout_questions_jsonl")
    ha = assert_not_dev_shm_path(heldout_answers_jsonl, "heldout_answers_jsonl")

    def _builder(idx_job: Dict[str, Any], util: float) -> Tuple[List[str], Dict[str, str], Path]:
        rid = str(idx_job["task_id"])
        slot_num = int(idx_job.get("seq_idx", 0)) % 2
        rpc_dir = prepare_short_vllm_rpc_base_path(slot_num)
        out_d = assert_not_dev_shm_path(idx_job["out_dir"], f"out_dir[{rid}]")
        req_p = w_dir / "tmp" / f"dual_eval_req_{rid}_{int(util * 100)}.json"
        req_p.parent.mkdir(parents=True, exist_ok=True)
        req_p.write_text(
            json.dumps(
                {
                    "run_id": rid,
                    "model_path": str(idx_job["model_path"]),
                    "out_dir": str(out_d),
                    "orig_model_path": str(idx_job["orig_model_path"]) if idx_job.get("orig_model_path") else None,
                    "probe_jsonl": str(idx_job["probe_jsonl"]) if idx_job.get("probe_jsonl") else None,
                    "hq": str(hq),
                    "ha": str(ha),
                    "vllm_util": float(util),
                    "g2_prov_template": idx_job.get("g2_prov_template"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env.update(
            {
                "TMPDIR": str(assert_not_dev_shm_path(w_dir / "tmp", "TMPDIR")),
                "VLLM_RPC_BASE_PATH": str(rpc_dir),
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "NEO_ORCH_VLLM_UTIL": f"{util:.2f}",
                "NEO_EVAL_MAX_UTIL": f"{util:.2f}",
            }
        )
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "neo_modern.colab_demos_and_dual_vllm",
            "--_internal_dual_eval_worker",
            str(req_p),
        ]
        return cmd, env, (w_dir / "logs" / f"dual_vllm_eval_{rid}.log")

    indexed_tasks = [{**dict(j), "seq_idx": i} for i, j in enumerate(eval_jobs)]
    return run_dual_vllm_worker_pool(
        indexed_tasks,
        _builder,
        primary_vllm_util=primary_vllm_util,
        subprocess_timeout_sec=int(subprocess_timeout_sec),
    )


# ==============================================================================
# Demo-0: Split-Half Stop-Margin Carry-Over Calibration Check (Real Locked Schema!)
# ==============================================================================


def _normalize_demo0_audit_doc(raw: Any, default_max_tokens: int = 2048) -> Dict[str, Any]:
    """
    Normalize locked `contract_audit_eval.py:1272-1295` `audit_gsm8k_paired_<rid>.json` list-of-dicts
    (recognizing `final_natural_eos` and `natural_eos_before_next_question`, with locked `2048` budget!)
    as well as `{ "max_new_tokens": ..., "items": [...] }` (`Opus R2-P0 #2` & `Astra R2-P0 #1` fix!).
    """
    if isinstance(raw, Mapping) and "items" in raw:
        items_in = list(raw["items"])
        budget = int(raw.get("max_new_tokens", default_max_tokens))
    elif isinstance(raw, list):
        items_in = raw
        budget = int(default_max_tokens)
    else:
        raise ValueError(f"Unsupported Demo-0 audit record format: {type(raw).__name__}")

    norm_items: List[Dict[str, Any]] = []
    for idx, rec in enumerate(items_in):
        if not isinstance(rec, Mapping):
            raise ValueError(f"Demo-0 item[{idx}] is not a dict!")
        if "final_natural_eos" in rec:
            ended = bool(rec["final_natural_eos"])
        elif "natural_eos_before_next_question" in rec:
            ended = bool(rec["natural_eos_before_next_question"])
        elif "ended_with_eos" in rec:
            ended = bool(rec["ended_with_eos"])
        elif "natural_eos" in rec:
            ended = bool(rec["natural_eos"])
        elif "hit_eos" in rec:
            ended = bool(rec["hit_eos"])
        else:
            raise ValueError(f"Demo-0 item[{idx}] missing final_natural_eos / ended_with_eos key: {list(rec.keys())}")

        tok_n = rec.get("num_tokens", rec.get("non_eos_num_tokens", rec.get("output_tokens")))
        if tok_n is None:
            tok_n = 128 if ended else budget
        norm_items.append({"id": str(rec.get("id", idx)), "num_tokens": int(tok_n), "ended_with_eos": ended})
    return {"max_new_tokens": budget, "items": norm_items}


def run_demo0_stop_margin_carryover(
    audit_records_by_arm: Mapping[str, Any],
    *,
    orig_arm_id: str,
    default_max_tokens: int = 2048,
) -> Dict[str, Any]:
    """Split-half GSM8K carry-over test (`odd` fit -> `even` prediction) across locked 2048-token audit records."""
    if orig_arm_id not in audit_records_by_arm:
        raise ValueError(f"orig_arm_id {orig_arm_id!r} missing from audit_records_by_arm")
    norm_by_arm = {k: _normalize_demo0_audit_doc(v, default_max_tokens=default_max_tokens) for k, v in audit_records_by_arm.items()}
    orig_doc = norm_by_arm[orig_arm_id]
    orig_items = orig_doc["items"]
    max_budget = int(orig_doc["max_new_tokens"])
    if len(orig_items) < 4:
        raise ValueError("Need at least 4 paired items for split-half Demo-0 carry-over check.")

    orig_logit_h: List[float] = []
    for row in orig_items:
        tok_l = max(float(row["num_tokens"]), 2.0)
        ended = bool(row["ended_with_eos"])
        h_est = min(max((1.0 if ended else 0.05) / tok_l, 1e-5), 0.5)
        orig_logit_h.append(math.log(h_est / (1.0 - h_est)))

    def _pred_eos_prob(logit_h0: float, delta: float) -> float:
        z = min(max(logit_h0 + delta, -25.0), 25.0)
        h = 1.0 / (1.0 + math.exp(-z))
        log_surv = float(max_budget) * math.log1p(-min(h, 1.0 - 1e-12))
        return 1.0 - math.exp(max(log_surv, -60.0))

    arm_reports: Dict[str, Any] = {}
    abs_errors: List[float] = []
    for arm_id, doc in norm_by_arm.items():
        items = doc["items"]
        if len(items) != len(orig_items):
            raise ValueError(f"Item count mismatch on {arm_id}: {len(items)} vs {len(orig_items)}")
        odd_idx = [i for i in range(len(items)) if i % 2 == 1]
        even_idx = [i for i in range(len(items)) if i % 2 == 0]

        obs_odd = sum(1.0 if bool(items[i]["ended_with_eos"]) else 0.0 for i in odd_idx) / float(len(odd_idx))
        obs_even = sum(1.0 if bool(items[i]["ended_with_eos"]) else 0.0 for i in even_idx) / float(len(even_idx))

        lo, hi = -15.0, 15.0
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            p_odd = sum(_pred_eos_prob(orig_logit_h[i], mid) for i in odd_idx) / float(len(odd_idx))
            if p_odd < obs_odd:
                lo = mid
            else:
                hi = mid
        delta_hat = 0.5 * (lo + hi)
        pred_even = sum(_pred_eos_prob(orig_logit_h[i], delta_hat) for i in even_idx) / float(len(even_idx))
        err_pp = abs(100.0 * pred_even - 100.0 * obs_even)
        abs_errors.append(err_pp)
        arm_reports[arm_id] = {
            "fitted_delta_logit_hazard_odd": delta_hat,
            "observed_odd_eos_pct": 100.0 * obs_odd,
            "observed_even_eos_pct": 100.0 * obs_even,
            "predicted_even_eos_pct": 100.0 * pred_even,
            "abs_error_pp": err_pp,
            "within_5pp": bool(err_pp <= 5.0),
        }

    return {
        "demo": "Demo-0_stop_margin_split_half_carryover",
        "orig_arm_id": orig_arm_id,
        "max_new_tokens_budget": max_budget,
        "mean_abs_error_pp": sum(abs_errors) / float(len(abs_errors)),
        "all_arms_within_5pp": all(e <= 5.0 for e in abs_errors),
        "arms": arm_reports,
    }


# ==============================================================================
# Demo-1: Weights-Only SVD + Locked `probes.py` Intruder Count Across `Batch 2D.1`
# ==============================================================================


def _load_selected_base_projection_weights(base_model_dir: Path) -> Dict[str, torch.Tensor]:
    from safetensors import safe_open

    out: Dict[str, torch.Tensor] = {}
    for sf in sorted(base_model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight"):
                    mod_pref = k[: -len(".weight")]
                    if _should_audit_base_intruder_layer(mod_pref):
                        t = f.get_tensor(k)
                        out[k] = t
                        out[mod_pref] = t
    return out


def _compute_model_metadata_files_sha256(model_path: str | Path) -> str:
    """Recursively hash ALL local non-weight config/tokenizer/template files (`<= 32 MiB`, including `chat_template.jinja`, subdirectories, etc.)."""
    p = Path(str(model_path).rstrip("/\\"))
    if not p.is_dir():
        return ""
    weight_exts = (".safetensors", ".bin", ".pt", ".pth", ".ot", ".msgpack", ".h5", ".gguf", ".onnx")
    h = hashlib.sha256()
    rel_entries: List[Tuple[str, Path]] = []
    for fp in p.rglob("*"):
        if not fp.is_file():
            continue
        rel = fp.relative_to(p).as_posix()
        if rel.startswith(".git/") or fp.name.endswith(weight_exts) or fp.stat().st_size > 32 * 1024 * 1024:
            continue
        rel_entries.append((rel, fp))
    for rel, fp in sorted(rel_entries, key=lambda x: x[0]):
        h.update(rel.encode("utf-8") + b"\0" + fp.read_bytes() + b"\0")
    return h.hexdigest()
def _infer_lr_from_run_id(run_id: str) -> Optional[float]:
    m = re.search(r"_lr([0-9]+(?:p[0-9]+)?e-[0-9]+)", run_id)
    if m is None:
        return None
    try:
        return float(m.group(1).replace("p", "."))
    except ValueError:
        return None


def run_demo1_2d1_svd_intruder_spectrum(
    adapter_paths_by_run_id: Mapping[str, Path],
    *,
    base_model_dir: Optional[Path] = None,
    macro_score_by_run_id: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Compute exact QR-SVD invariants, `Addendum 4` `(u_1, u_{1/2})`, and locked `probes.py` intruder counts."""
    base_w_map = _load_selected_base_projection_weights(base_model_dir) if base_model_dir is not None else None
    u0_cache: Dict[str, torch.Tensor] = {}
    by_run: Dict[str, Any] = {}
    for rid, ap in sorted(adapter_paths_by_run_id.items()):
        sd = load_safetensors_or_pt_state(ap)
        base_dir = ap if ap.is_dir() else ap.parent
        alpha: Optional[float] = None
        lr_val: Optional[float] = _infer_lr_from_run_id(rid)
        for meta_fn in ("adapter_config.json", "adapter_meta.json", "train_manifest.json"):
            mp = base_dir / meta_fn
            if mp.is_file():
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                if alpha is None and "lora_alpha" in mdoc:
                    alpha = float(mdoc["lora_alpha"])
                if lr_val is None and "learning_rate" in mdoc:
                    lr_val = float(mdoc["learning_rate"])
        spec_summary = analyze_lora_state_dict_spectrum(
            sd,
            lora_alpha=alpha,
            learning_rate=lr_val,
            base_weights_by_module=base_w_map,
            cached_base_u0_by_module=u0_cache if base_w_map is not None else None,
        )
        spec_summary.pop("per_layer", None)
        if macro_score_by_run_id and rid in macro_score_by_run_id:
            spec_summary["core6_macro_pct"] = float(macro_score_by_run_id[rid])
        by_run[rid] = spec_summary
    return {
        "demo": "Demo-1_2d1_weights_svd_and_intruder_spectrum",
        "intruder_audited_against_base": bool(base_w_map is not None and len(base_w_map) > 0),
        "num_adapters": len(by_run),
        "runs": by_run,
    }


# ==============================================================================
# Demo-2: Executable 10-Step `SCOPE-10` Predictor (`fkl, jsd, skl, rkl, seqkd` + `G_beta`)
# ==============================================================================


@torch.no_grad()
def run_demo2_scope10_predictor(
    *,
    student_model_path: str | Path,
    teacher_model_path: str | Path,
    probe_jsonl: Path,
    num_batches: int = 10,
    batch_size: int = 2,
    probe_rank: int = 16,
    target_high_rank: int = 64,
    max_seq_len: int = 1024,
) -> Dict[str, Any]:
    """Run 10-step zero-tuning `SCOPE-10` readout-gradient spectrum & `G_beta` audit on real models."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(ln) for ln in probe_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = rows[: max(1, int(num_batches) * int(batch_size))]
    if not rows:
        raise ValueError(f"Empty probe_jsonl in Demo-2 SCOPE-10: {probe_jsonl}")

    tok = AutoTokenizer.from_pretrained(str(student_model_path), local_files_only=Path(student_model_path).exists())
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    stu = AutoModelForCausalLM.from_pretrained(
        str(student_model_path), torch_dtype=dt, local_files_only=Path(student_model_path).exists()
    ).to(dev).eval()
    tea = AutoModelForCausalLM.from_pretrained(
        str(teacher_model_path), torch_dtype=dt, local_files_only=Path(teacher_model_path).exists()
    ).to(dev).eval()

    v_min = min(int(stu.config.vocab_size), int(tea.config.vocab_size))
    grad_acc: Dict[str, torch.Tensor] = {}
    g_beta_vals: List[float] = []

    for b_idx in range(0, len(rows), max(1, int(batch_size))):
        chunk = rows[b_idx : b_idx + max(1, int(batch_size))]
        input_ids_list: List[List[int]] = []
        labels_list: List[List[int]] = []
        for r in chunk:
            p_ids = list(tok.encode(str(r.get("prompt", "")), add_special_tokens=True))
            r_ids = list(tok.encode(str(r.get("response", "")), add_special_tokens=False))
            if tok.eos_token_id is not None and (not r_ids or r_ids[-1] != tok.eos_token_id):
                r_ids = r_ids + [int(tok.eos_token_id)]
            full = (p_ids + r_ids)[: int(max_seq_len)]
            lbl = ([-100] * min(len(p_ids), len(full))) + full[min(len(p_ids), len(full)) :]
            input_ids_list.append(full)
            labels_list.append(lbl)

        max_l = max(len(x) for x in input_ids_list)
        pad_id = int(tok.pad_token_id or 0)
        in_t = torch.tensor([x + [pad_id] * (max_l - len(x)) for x in input_ids_list], dtype=torch.long, device=dev)
        att_t = torch.tensor([[1] * len(x) + [0] * (max_l - len(x)) for x in input_ids_list], dtype=torch.long, device=dev)
        lbl_t = torch.tensor([x + [-100] * (max_l - len(x)) for x in labels_list], dtype=torch.long, device=dev)

        out_s = stu(input_ids=in_t, attention_mask=att_t, output_hidden_states=True, return_dict=True)
        out_t = tea(input_ids=in_t, attention_mask=att_t, output_hidden_states=False, return_dict=True)
        h_last = out_s.hidden_states[-1]
        zs = out_s.logits[..., :v_min]
        zt = out_t.logits[..., :v_min]

        vm = lbl_t[:, 1:].ne(-100)
        if bool(vm.any().item()):
            g_beta_vals.append(compute_gate_closed_mass(zt[:, :-1, :], zs[:, :-1, :], skew_beta=0.1, valid_mask=vm))

        for div_name in SCOPE10_DIVERGENCES:
            g_mat = compute_logit_gradient_matrix_for_divergence(h_last, zs, zt, lbl_t, divergence=div_name)
            grad_acc[div_name] = (grad_acc[div_name] + g_mat.detach().cpu()) if div_name in grad_acc else g_mat.detach().cpu()

    mean_g_beta = (sum(g_beta_vals) / float(len(g_beta_vals))) if g_beta_vals else 0.0
    summary = summarize_scope10_gradient_accumulators(
        {d: [m] for d, m in grad_acc.items()},
        probe_rank=probe_rank,
        target_high_rank=target_high_rank,
        gate_closed_mass_beta01=mean_g_beta,
    )
    summary["demo"] = "Demo-2_SCOPE10_zero_tuning_predictor"
    summary["student_model"] = str(student_model_path)
    summary["teacher_model"] = str(teacher_model_path)
    summary["num_evaluated_batches"] = len(g_beta_vals)
    return summary


# ==============================================================================
# Zero-Training Dual-Model KV-Cached `CPD` Autoregressive Decoder
# ==============================================================================


def _supports_logits_to_keep(model: torch.nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "logits_to_keep" in sig.parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def generate_cpd_hazard_swap_completions(
    *,
    content_model: torch.nn.Module,
    hazard_model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    stop_token_ids: Sequence[int],
    max_new_tokens: int = 512,
    batch_size: int = 16,
    stop_strings: Sequence[str] = (),
    add_special_tokens: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Hardened KV-cached greedy autoregressive `CPD` decoder."""
    content_model.eval()
    hazard_model.eval()
    dev_c = next(content_model.parameters()).device
    dev_h = next(hazard_model.parameters()).device
    stop_set = {int(x) for x in stop_token_ids}
    if not stop_set:
        raise ValueError("stop_token_ids must be non-empty")

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    had_pad_attr = hasattr(tokenizer, "pad_token_id")
    orig_pad_id = getattr(tokenizer, "pad_token_id", None)
    tokenizer.padding_side = "left"
    if orig_pad_id is None:
        tokenizer.pad_token_id = min(stop_set)

    keep_kw_c = {"logits_to_keep": 1} if _supports_logits_to_keep(content_model) else {}
    keep_kw_h = {"logits_to_keep": 1} if _supports_logits_to_keep(hazard_model) else {}

    outputs: List[Dict[str, Any]] = []
    global_max_kl_c = 0.0
    global_max_norm_err = 0.0
    global_max_haz_err = 0.0
    total_steps = 0
    is_self_swap = content_model is hazard_model
    inline_self_swap_checked_tokens = 0

    try:
        for b_start in range(0, len(prompts), max(1, int(batch_size))):
            b_prompts = list(prompts[b_start : b_start + max(1, int(batch_size))])
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
            full_ids_c = enc["input_ids"].to(dev_c)
            attn_c = enc["attention_mask"].to(dev_c)
            full_ids_h = enc["input_ids"].to(dev_h)
            attn_h = enc["attention_mask"].to(dev_h)

            bsz = full_ids_c.size(0)
            finished = torch.zeros((bsz,), dtype=torch.bool, device=dev_c)
            ended_eos = torch.zeros((bsz,), dtype=torch.bool, device=dev_c)
            terminal_eos_ids: List[Optional[int]] = [None for _ in range(bsz)]
            hit_ext_stop: List[Optional[str]] = [None for _ in range(bsz)]
            gen_tokens: List[List[int]] = [[] for _ in range(bsz)]

            past_c = None
            past_h = None
            cur_ids_c = full_ids_c
            cur_ids_h = full_ids_h

            for _ in range(int(max_new_tokens)):
                out_c = content_model(
                    input_ids=cur_ids_c,
                    attention_mask=attn_c,
                    past_key_values=past_c,
                    use_cache=True,
                    return_dict=True,
                    **keep_kw_c,
                )
                out_h = hazard_model(
                    input_ids=cur_ids_h,
                    attention_mask=attn_h,
                    past_key_values=past_h,
                    use_cache=True,
                    return_dict=True,
                    **keep_kw_h,
                )
                past_c = getattr(out_c, "past_key_values", None)
                past_h = getattr(out_h, "past_key_values", None)

                z_c = out_c.logits[:, -1, :]
                z_h = out_h.logits[:, -1, :].to(dev_c)
                log_q_cpd, diag = cpd_hazard_swap_logprobs(z_c, z_h, stop_token_ids)
                global_max_kl_c = max(global_max_kl_c, diag["cpd_max_kl_content"])
                global_max_norm_err = max(global_max_norm_err, diag["cpd_max_prob_norm_error"])
                global_max_haz_err = max(global_max_haz_err, diag["cpd_max_hazard_adoption_error"])
                total_steps += 1

                next_tok = torch.argmax(log_q_cpd, dim=-1)
                if is_self_swap or bool(torch.equal(z_c.float(), z_h.float())):
                    raw_argmax = torch.argmax(z_c.float(), dim=-1)
                    if not bool(torch.equal(next_tok, raw_argmax)):
                        raise RuntimeError("CPD self-swap argmax diverged from raw model argmax (`Astra P1-05/06`)!")
                    if is_self_swap:
                        inline_self_swap_checked_tokens += int((~finished).sum().item())
                for r in range(bsz):
                    if bool(finished[r].item()):
                        continue
                    tid = int(next_tok[r].item())
                    if tid in stop_set:
                        finished[r] = True
                        ended_eos[r] = True
                        terminal_eos_ids[r] = tid
                    else:
                        gen_tokens[r].append(tid)
                        if stop_strings:
                            txt_so_far = tokenizer.decode(gen_tokens[r], skip_special_tokens=False)
                            for ss in stop_strings:
                                if ss and ss in txt_so_far:
                                    finished[r] = True
                                    hit_ext_stop[r] = ss
                                    break

                if bool(finished.all().item()):
                    break

                full_ids_c = torch.cat([full_ids_c, next_tok.unsqueeze(-1)], dim=-1)
                full_ids_h = torch.cat([full_ids_h, next_tok.to(dev_h).unsqueeze(-1)], dim=-1)
                attn_c = torch.cat([attn_c, (~finished).long().unsqueeze(-1)], dim=-1)
                attn_h = torch.cat([attn_h, (~finished).to(dev_h).long().unsqueeze(-1)], dim=-1)
                cur_ids_c = next_tok.unsqueeze(-1) if past_c is not None else full_ids_c
                cur_ids_h = next_tok.to(dev_h).unsqueeze(-1) if past_h is not None else full_ids_h

            for r in range(bsz):
                txt = tokenizer.decode(gen_tokens[r], skip_special_tokens=False)
                for ss in stop_strings:
                    if ss in txt:
                        txt = txt.split(ss)[0]
                is_eos = bool(ended_eos[r].item())
                eos_tid = terminal_eos_ids[r]
                full_tids = list(gen_tokens[r]) + ([int(eos_tid)] if (is_eos and eos_tid is not None) else [])
                try:
                    canon_txt, _ = _resolve_canonical_decode_and_utf8_tail(gen_tokens[r], tokenizer)
                except Exception:
                    canon_txt = tokenizer.decode(gen_tokens[r], skip_special_tokens=True)
                fin_reason = "stop" if (is_eos or hit_ext_stop[r] is not None) else "length"
                stop_r_val: Any = int(eos_tid) if (is_eos and eos_tid is not None) else hit_ext_stop[r]
                outputs.append(
                    {
                        "text": canon_txt if not stop_strings else txt,
                        "raw_decoded_text": txt,
                        "token_ids": full_tids,
                        "final_token_id": full_tids[-1] if full_tids else None,
                        "finish_reason": fin_reason,
                        "stop_reason": stop_r_val,
                        "ended_with_eos": is_eos,
                        "emitted_think_close_tag": ("</think>" in txt),
                        "num_tokens": len(full_tids),
                    }
                )
    finally:
        tokenizer.padding_side = orig_pad_side
        if had_pad_attr:
            tokenizer.pad_token_id = orig_pad_id

    total_generated_tokens = sum(int(o["num_tokens"]) for o in outputs)
    if is_self_swap and inline_self_swap_checked_tokens != total_generated_tokens:
        raise RuntimeError(
            f"CPD self-swap checked token count ({inline_self_swap_checked_tokens}) != total_generated_tokens ({total_generated_tokens})!"
        )
    return outputs, {
        "cpd_max_kl_content": global_max_kl_c,
        "cpd_max_prob_norm_error": global_max_norm_err,
        "cpd_max_hazard_adoption_error": global_max_haz_err,
        "decode_steps": int(total_steps),
        "total_generated_tokens": int(total_generated_tokens),
        "inline_self_swap_checked_prompts": int(len(prompts) if is_self_swap else 0),
        "inline_self_swap_checked_tokens": int(inline_self_swap_checked_tokens),
        "inline_self_swap_mismatches": 0,
    }


# ==============================================================================
# Demo-3: Executable 11-Arm `HCD` + Competitor Dual-Stream Trainer & `2x2 CPD`
# ==============================================================================


@dataclass(frozen=True)
class Demo3HcdArmSpec:
    """Specification of one arm in the pre-registered `Demo-3` 11-Arm HCD & Competitor Matrix."""

    arm_code: str
    run_id: str
    plain_description: str
    arm_mode: HcdArmObjective
    content_objective: Literal["fkl", "rkl", "skl", "jsd"]
    stop_mode: HcdStopMode
    mu_stop: float
    remap_teacher_eos: bool
    teacher_chat_prefix_align: bool
    kl_orig_coef: float = 0.5


def build_demo3_hcd_11arm_specs(*, model_tag: str = "qwen3_1p7b", seed: int = 31001) -> List[Demo3HcdArmSpec]:
    """Build the 11 trained arms of `Demo-3` (`Addendum 4 v1.3` + `Addendum 4B`)."""
    return [
        Demo3HcdArmSpec(
            arm_code="A1_Kbare_merged",
            run_id=f"d3_{model_tag}_A1_kbare_merged_skl_r8_s{seed}",
            plain_description="Bare prompt SKL with merged teacher->student EOS (2609.20511 Fix 3)",
            arm_mode="standard_kd",
            content_objective="skl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A2_HCD_SKL_keep",
            run_id=f"d3_{model_tag}_A2_hcd_skl_keep_r8_s{seed}",
            plain_description="HCD-SKL (content SKL on C + Orig stop-hazard anchor)",
            arm_mode="hcd",
            content_objective="skl",
            stop_mode="keep",
            mu_stop=1.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A3_HCD_FKL_keep",
            run_id=f"d3_{model_tag}_A3_hcd_fkl_keep_r8_s{seed}",
            plain_description="HCD-FKL (content FKL on C + Orig stop-hazard anchor)",
            arm_mode="hcd",
            content_objective="fkl",
            stop_mode="keep",
            mu_stop=1.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A4_HCD_RKL_keep",
            run_id=f"d3_{model_tag}_A4_hcd_rkl_keep_r8_s{seed}",
            plain_description="HCD-RKL (content RKL on C + Orig stop-hazard anchor)",
            arm_mode="hcd",
            content_objective="rkl",
            stop_mode="keep",
            mu_stop=1.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A5_HCD_SKL_label",
            run_id=f"d3_{model_tag}_A5_hcd_skl_label_r8_s{seed}",
            plain_description="HCD-SKL (label BCE stop supervision without Orig logit pass)",
            arm_mode="hcd",
            content_objective="skl",
            stop_mode="label",
            mu_stop=1.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A6_HCD_SKL_free",
            run_id=f"d3_{model_tag}_A6_hcd_skl_free_r8_s{seed}",
            plain_description="HCD-SKL ablation with mu_stop=0 (pure content distillation)",
            arm_mode="hcd",
            content_objective="skl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A7_ChatPrefix_Aligned",
            run_id=f"d3_{model_tag}_A7_chat_prefix_align_skl_r8_s{seed}",
            plain_description="Teacher chat-prefix context alignment control with 1-to-1 teacher_labels alignment",
            arm_mode="standard_kd",
            content_objective="skl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=True,
        ),
        Demo3HcdArmSpec(
            arm_code="A8_Kbare_unmerged",
            run_id=f"d3_{model_tag}_A8_kbare_unmerged_skl_r8_s{seed}",
            plain_description="Bare prompt SKL WITHOUT merging teacher EOS (raw unmerged baseline)",
            arm_mode="standard_kd",
            content_objective="skl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=False,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A9_C2_Top10_Stop_Anchor",
            run_id=f"d3_{model_tag}_A9_c2_top10_stop_anchor_r8_s{seed}",
            plain_description="C2 (2611.32131)-style selective full-vocab KL(q||q0) on top-10% entropy & stop",
            arm_mode="c2_top10_stop_anchor",
            content_objective="skl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
            kl_orig_coef=0.5,
        ),
        Demo3HcdArmSpec(
            arm_code="A10_GKD_JSD0p1",
            run_id=f"d3_{model_tag}_A10_gkd_jsd0p1_r8_s{seed}",
            plain_description="GKD-JSD(0.1) one-step fixed-mixture JSD(0.1) on bare prompt (Addendum 4C Erratum E3)",
            arm_mode="jsd_0p1",
            content_objective="jsd",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
        ),
        Demo3HcdArmSpec(
            arm_code="A11_SimpleOPD_Reimpl_KL0p5",
            run_id=f"d3_{model_tag}_A11_simpleopd_reimpl_kl0p5_r8_s{seed}",
            plain_description="Off-policy SimpleOPD (2608.14277) re-implementation: stop-token mask + 0.5*KL(q||q0)",
            arm_mode="simpleopd_mask_kl",
            content_objective="rkl",
            stop_mode="free",
            mu_stop=0.0,
            remap_teacher_eos=True,
            teacher_chat_prefix_align=False,
            kl_orig_coef=0.5,
        ),
    ]


def train_single_demo3_hcd_arm(
    *,
    arm: Demo3HcdArmSpec,
    student_model_path: str | Path,
    teacher_model_path: str | Path,
    dataset_jsonl: Path,
    out_dir: Path,
    max_steps: int = 64,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 8,
    learning_rate: float = 2e-5,
    lora_rank: int = 8,
    kd_ratio: float = 0.5,
    max_seq_len: int = 1536,
    seed: int = 31001,
) -> Dict[str, Any]:
    """
    Executable single-arm PEFT LoRA trainer for `Demo-3`:
      - Reuses locked `_format_teacher_chat_prompt(prompt, tea_tok)` + `encode(..., add_special_tokens=False)`
        (`Opus R2-P1 #4` fix: guarantees `enable_thinking=False` and `list[int]` across Transformers 4.x/5.x).
      - Cryptographically binds `DEMO3_ARM_DONE.json` cache to `(student, teacher, dataset_sha256, steps, lr, rank, seed)`
        and evaluates held-out content CE + stop log-odds drift `delta_bar_b` on unseen rows (`Astra R2-P1 #9` fix).
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .eval_harness import compute_model_dir_weights_sha256

    assert_not_dev_shm_path(out_dir, "Demo-3 arm out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_bytes = dataset_jsonl.read_bytes()
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()
    stu_w_sha = compute_model_dir_weights_sha256(Path(student_model_path)) if Path(student_model_path).is_dir() else ""
    tea_w_sha = compute_model_dir_weights_sha256(Path(teacher_model_path)) if Path(teacher_model_path).is_dir() else ""
    stu_meta_sha = _compute_model_metadata_files_sha256(student_model_path)
    tea_meta_sha = _compute_model_metadata_files_sha256(teacher_model_path)
    stu_eos_pre = sorted(collect_model_eos_ids_permissive(student_model_path)) if Path(student_model_path).is_dir() else []
    tea_eos_pre = sorted(collect_model_eos_ids_permissive(teacher_model_path)) if Path(teacher_model_path).is_dir() else []
    cache_sig = {
        "arm_spec": asdict(arm),
        "student_model_path": str(student_model_path),
        "student_weights_sha256": stu_w_sha,
        "student_metadata_sha256": stu_meta_sha,
        "student_dir_eos_ids": stu_eos_pre,
        "teacher_model_path": str(teacher_model_path),
        "teacher_weights_sha256": tea_w_sha,
        "teacher_metadata_sha256": tea_meta_sha,
        "teacher_dir_eos_ids": tea_eos_pre,
        "dataset_sha256": ds_sha,
        "max_steps": int(max_steps),
        "per_device_batch_size": int(per_device_batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "learning_rate": float(learning_rate),
        "lora_rank": int(lora_rank),
        "kd_ratio": float(kd_ratio),
        "max_seq_len": int(max_seq_len),
        "seed": int(seed),
    }

    done_p = out_dir / "DEMO3_ARM_DONE.json"
    peft_save_dir = out_dir / "peft_adapter"
    peft_w_file = peft_save_dir / "adapter_model.safetensors"
    if done_p.is_file() and (peft_save_dir / "adapter_config.json").is_file() and peft_w_file.is_file() and peft_w_file.stat().st_size > 0:
        cached = json.loads(done_p.read_text(encoding="utf-8"))
        if (
            cached.get("cache_provenance") == cache_sig
            and cached.get("adapter_weights_sha256") == compute_model_dir_weights_sha256(peft_w_file)
        ):
            return cached

    torch.manual_seed(int(seed))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    stu_tok = AutoTokenizer.from_pretrained(str(student_model_path), local_files_only=Path(student_model_path).exists())
    tea_tok = AutoTokenizer.from_pretrained(str(teacher_model_path), local_files_only=Path(teacher_model_path).exists())
    if stu_tok.pad_token_id is None:
        stu_tok.pad_token_id = stu_tok.eos_token_id

    stu_eos_set = collect_model_eos_ids_permissive(student_model_path, stu_tok)
    tea_eos_set = collect_model_eos_ids_permissive(teacher_model_path, tea_tok)
    stu_primary_eos = min(stu_eos_set)
    foreign_tea_eos = sorted(tea_eos_set - stu_eos_set)
    tea_primary_eos = foreign_tea_eos[0] if foreign_tea_eos else min(tea_eos_set)
    union_stops = resolve_union_stop_ids(stu_eos_set, tea_eos_set)

    rows = [json.loads(ln) for ln in ds_bytes.decode("utf-8").splitlines() if ln.strip()]
    needed_examples = int(max_steps) * int(per_device_batch_size) * int(grad_accum_steps)
    heldout_count = 32
    tokenized_pairs: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        if len(tokenized_pairs) >= (needed_examples + heldout_count):
            break
        prompt_s = str(row.get("prompt", ""))
        resp_s = str(row.get("response", ""))
        if not prompt_s or not resp_s:
            continue
        s_p_ids = list(stu_tok.encode(prompt_s, add_special_tokens=True))
        resp_ids = list(stu_tok.encode(resp_s, add_special_tokens=False))
        if not resp_ids:
            continue
        if resp_ids[-1] not in union_stops:
            resp_ids = resp_ids + [stu_primary_eos]
        else:
            resp_ids[-1] = stu_primary_eos

        # ALWAYS compute chat-prefixed teacher prompt length for joint filtering (`Astra R3-P1 #2` fix!)
        # so `A1..A11` (both bare and `A7` chat-aligned) share the EXACT SAME `train_pool` & `heldout_pool` IDs!
        chat_prompt_txt = _format_teacher_chat_prompt(prompt_s, tea_tok)
        chat_t_p_ids = list(tea_tok.encode(chat_prompt_txt, add_special_tokens=False))
        if (
            len(s_p_ids) + len(resp_ids) > int(max_seq_len)
            or len(chat_t_p_ids) + len(resp_ids) > int(max_seq_len)
        ):
            continue

        t_p_ids = chat_t_p_ids if arm.teacher_chat_prefix_align else list(s_p_ids)
        row_uid = str(row.get("id", f"row_{row_idx}"))
        tokenized_pairs.append(
            {
                "uid": row_uid,
                "s_ids": s_p_ids + resp_ids,
                "s_lbl": ([-100] * len(s_p_ids)) + resp_ids,
                "t_ids": t_p_ids + resp_ids,
                "t_lbl": ([-100] * len(t_p_ids)) + resp_ids,
            }
        )

    if len(tokenized_pairs) < 4:
        raise RuntimeError(f"Insufficient valid tokenized examples <= {max_seq_len} in {dataset_jsonl} for {arm.run_id}!")
    if len(tokenized_pairs) > needed_examples + 4:
        train_pool = tokenized_pairs[:needed_examples]
        heldout_pool = tokenized_pairs[needed_examples:]
    else:
        split_k = max(2, len(tokenized_pairs) - max(2, len(tokenized_pairs) // 5))
        train_pool = tokenized_pairs[:split_k]
        heldout_pool = tokenized_pairs[split_k:]

    base_stu = AutoModelForCausalLM.from_pretrained(
        str(student_model_path), torch_dtype=dt, local_files_only=Path(student_model_path).exists()
    ).to(dev)
    lora_cfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=2 * int(lora_rank),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    stu_peft = get_peft_model(base_stu, lora_cfg)
    stu_peft.train()

    tea_mdl = AutoModelForCausalLM.from_pretrained(
        str(teacher_model_path), torch_dtype=dt, local_files_only=Path(teacher_model_path).exists()
    ).to(dev).eval()

    needs_orig = (arm.arm_mode == "hcd" and arm.stop_mode in ("keep", "mix")) or (
        arm.arm_mode in ("simpleopd_mask_kl", "c2_top10_stop_anchor")
    )
    v_min = min(int(base_stu.config.vocab_size), int(tea_mdl.config.vocab_size))
    opt = torch.optim.AdamW([p for p in stu_peft.parameters() if p.requires_grad], lr=float(learning_rate))
    pad_id = int(stu_tok.pad_token_id or 0)

    stop_set_d3 = set(int(x) for x in union_stops)
    cursor = 0
    last_metrics: Dict[str, float] = {}
    for _ in range(int(max_steps)):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        # Pre-sample all micro-batches in this step and compute exact step-wide valid & content token denominators (`Astra` math note 2!)
        step_mbs: List[List[Dict[str, Any]]] = []
        step_valid_toks = 0
        step_cont_toks = 0
        for _ in range(int(grad_accum_steps)):
            mb = [train_pool[(cursor + j) % len(train_pool)] for j in range(int(per_device_batch_size))]
            cursor += int(per_device_batch_size)
            step_mbs.append(mb)
            for ex_m in mb:
                y_sh = [tok_y for tok_y in ex_m["s_lbl"][1:] if tok_y != -100]
                step_valid_toks += len(y_sh)
                step_cont_toks += sum(1 for tok_y in y_sh if tok_y not in stop_set_d3)

        eff_cont_denom = step_cont_toks if arm.arm_mode == "hcd" else step_valid_toks
        for mb in step_mbs:
            s_max = max(len(x["s_ids"]) for x in mb)
            t_max = max(len(x["t_ids"]) for x in mb)
            s_in = torch.tensor([x["s_ids"] + [pad_id] * (s_max - len(x["s_ids"])) for x in mb], dtype=torch.long, device=dev)
            s_at = torch.tensor([[1] * len(x["s_ids"]) + [0] * (s_max - len(x["s_ids"])) for x in mb], dtype=torch.long, device=dev)
            s_lb = torch.tensor([x["s_lbl"] + [-100] * (s_max - len(x["s_lbl"])) for x in mb], dtype=torch.long, device=dev)

            t_in = torch.tensor([x["t_ids"] + [pad_id] * (t_max - len(x["t_ids"])) for x in mb], dtype=torch.long, device=dev)
            t_at = torch.tensor([[1] * len(x["t_ids"]) + [0] * (t_max - len(x["t_ids"])) for x in mb], dtype=torch.long, device=dev)
            t_lb = torch.tensor([x["t_lbl"] + [-100] * (t_max - len(x["t_lbl"])) for x in mb], dtype=torch.long, device=dev)

            with torch.no_grad():
                t_logits = tea_mdl(input_ids=t_in, attention_mask=t_at, return_dict=True).logits[..., :v_min]
                if arm.remap_teacher_eos and tea_primary_eos != stu_primary_eos:
                    t_logits = remap_teacher_eos_logits(t_logits, stu_primary_eos, tea_primary_eos)
                o_logits = None
                if needs_orig:
                    stu_peft.eval()
                    with stu_peft.disable_adapter():
                        o_logits = stu_peft(input_ids=s_in, attention_mask=s_at, return_dict=True).logits[..., :v_min].detach()
                    stu_peft.train()

            s_logits = stu_peft(input_ids=s_in, attention_mask=s_at, return_dict=True).logits[..., :v_min]
            out_l = compute_hcd_or_control_loss(
                s_logits,
                s_lb,
                t_logits,
                stop_token_ids=union_stops,
                teacher_labels=t_lb if arm.teacher_chat_prefix_align else None,
                orig_student_logits=o_logits,
                arm_mode=arm.arm_mode,
                content_objective=arm.content_objective,
                stop_mode=arm.stop_mode,
                mu_stop=arm.mu_stop,
                kd_ratio=float(kd_ratio),
                kl_orig_coef=arm.kl_orig_coef,
                total_valid_tokens_in_step=float(max(step_valid_toks, 1)),
                total_content_tokens_in_step=float(max(eff_cont_denom, 1)),
            )
            out_l.loss.backward()
            step_loss += float(out_l.loss.detach().item())
            last_metrics = {
                "loss": step_loss,
                "content_loss": float(out_l.content_loss.item()),
                "stop_loss": float(out_l.stop_loss.item()),
                "mean_student_stop_hazard": out_l.mean_student_stop_hazard,
                "mean_teacher_stop_hazard": out_l.mean_teacher_stop_hazard,
                "mean_orig_stop_hazard": out_l.mean_orig_stop_hazard,
            }
        torch.nn.utils.clip_grad_norm_(stu_peft.parameters(), 1.0)
        opt.step()

    # Post-training unified held-out content CE & stop log-odds drift `delta_bar_b` evaluation (`Astra R2-P1 #9`)
    stu_peft.eval()
    partition = build_vocab_stop_partition(v_min, union_stops, device=dev)
    heldout_ce_list: List[float] = []
    heldout_orig_ce_list: List[float] = []
    delta_b_list: List[float] = []
    with torch.no_grad():
        for ex in heldout_pool:
            in_1 = torch.tensor([ex["s_ids"]], dtype=torch.long, device=dev)
            lb_1 = torch.tensor([ex["s_lbl"]], dtype=torch.long, device=dev)
            vm = lb_1[0, 1:].ne(-100)
            if not bool(vm.any().item()):
                continue
            z_trained = stu_peft(input_ids=in_1, return_dict=True).logits[0, :-1, :v_min][vm].float()
            with stu_peft.disable_adapter():
                z_orig = stu_peft(input_ids=in_1, return_dict=True).logits[0, :-1, :v_min][vm].float()
            y_val = lb_1[0, 1:][vm].long()
            not_stop_y = ~partition.is_stop_vocab_mask[y_val]

            log_hs, log_1m_hs, _, log_qs_c = compute_exact_stop_continue_logprobs(z_trained, partition)
            log_h0, log_1m_h0, _, log_q0_c = compute_exact_stop_continue_logprobs(z_orig, partition)
            b_s = log_hs - log_1m_hs
            b_0 = log_h0 - log_1m_h0
            delta_b_list.append(float((b_s - b_0).mean().item()))

            if bool(not_stop_y.any().item()):
                y_cont_ids = y_val[not_stop_y]
                local_c_targets = torch.searchsorted(partition.content_idx, y_cont_ids)
                heldout_ce_list.append(float(F.nll_loss(log_qs_c[not_stop_y], local_c_targets, reduction="mean").item()))
                heldout_orig_ce_list.append(float(F.nll_loss(log_q0_c[not_stop_y], local_c_targets, reduction="mean").item()))

    stu_peft.save_pretrained(str(peft_save_dir))
    train_split_sha = hashlib.sha256(json.dumps([x["uid"] for x in train_pool]).encode("utf-8")).hexdigest()
    heldout_split_sha = hashlib.sha256(json.dumps([x["uid"] for x in heldout_pool]).encode("utf-8")).hexdigest()
    adapter_w_sha = compute_model_dir_weights_sha256(peft_w_file) if peft_w_file.is_file() else ""
    summary = {
        "arm_code": arm.arm_code,
        "run_id": arm.run_id,
        "completed_steps": int(max_steps),
        "peft_adapter_dir": str(peft_save_dir),
        "adapter_weights_sha256": adapter_w_sha,
        "train_pool_ids_sha256": train_split_sha,
        "heldout_pool_ids_sha256": heldout_split_sha,
        "union_stop_ids": list(union_stops),
        "final_step_metrics": last_metrics,
        "heldout_eval": {
            "num_heldout_sequences": len(delta_b_list),
            "mean_stop_log_odds_shift_delta_bar_b_nats": (
                sum(delta_b_list) / float(len(delta_b_list)) if delta_b_list else 0.0
            ),
            "heldout_content_nll_trained": (
                sum(heldout_ce_list) / float(len(heldout_ce_list)) if heldout_ce_list else 0.0
            ),
            "heldout_content_nll_orig": (
                sum(heldout_orig_ce_list) / float(len(heldout_orig_ce_list)) if heldout_orig_ce_list else 0.0
            ),
        },
        "cache_provenance": cache_sig,
    }
    write_strict_acceptance_json(done_p, summary)
    return summary


def run_demo3_hcd_11arm_and_cpd(
    *,
    work_dir: Path,
    student_model_path: str | Path,
    teacher_model_path: str | Path,
    dataset_jsonl: Path,
    eval_prompts_jsonl: Optional[Path] = None,
    max_steps: int = 64,
    max_parallel_streams: int = 2,
) -> Dict[str, Any]:
    """Pack all 11 `Demo-3` HCD & competitor arms across 2 concurrent GPU training streams."""
    w_dir = assert_not_dev_shm_path(work_dir, "Demo-3 work_dir")
    arms = build_demo3_hcd_11arm_specs()
    tasks = [{"task_id": a.run_id, "arm": asdict(a)} for a in arms]

    def _cmd_builder(task: Dict[str, Any], _util: float) -> Tuple[List[str], Dict[str, str], Path]:
        rid = str(task["task_id"])
        arm_out = w_dir / "demo3_runs" / rid
        req_p = w_dir / "tmp" / f"demo3_req_{rid}.json"
        req_p.parent.mkdir(parents=True, exist_ok=True)
        req_p.write_text(
            json.dumps(
                {
                    "arm": task["arm"],
                    "student_model_path": str(student_model_path),
                    "teacher_model_path": str(teacher_model_path),
                    "dataset_jsonl": str(dataset_jsonl),
                    "out_dir": str(arm_out),
                    "max_steps": int(max_steps),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["TMPDIR"] = str(assert_not_dev_shm_path(w_dir / "tmp", "TMPDIR"))
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "neo_modern.colab_demos_and_dual_vllm",
            "--_internal_demo3_train_worker",
            str(req_p),
        ]
        return cmd, env, (w_dir / "logs" / f"demo3_train_{rid}.log")

    pool_res = run_dual_vllm_worker_pool(
        tasks,
        _cmd_builder,
        max_parallel_workers=max_parallel_streams,
    )
    arm_summaries = {
        a.arm_code: json.loads((w_dir / "demo3_runs" / a.run_id / "DEMO3_ARM_DONE.json").read_text(encoding="utf-8"))
        for a in arms
    }
    train_shas = {c: s.get("train_pool_ids_sha256") for c, s in arm_summaries.items()}
    held_shas = {c: s.get("heldout_pool_ids_sha256") for c, s in arm_summaries.items()}
    if len(set(train_shas.values())) != 1 or len(set(held_shas.values())) != 1:
        raise RuntimeError(f"Demo-3 cross-arm train/heldout split mismatch (`Astra R3-P1 #2`): {held_shas}")

    report: Dict[str, Any] = {
        "demo": "Demo-3_HCD_11arm_and_CPD",
        "max_steps": int(max_steps),
        "stream_executions": pool_res,
        "arms": arm_summaries,
    }
    if eval_prompts_jsonl is not None and eval_prompts_jsonl.is_file():
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        prompts = [
            str(json.loads(ln)["prompt"])
            for ln in eval_prompts_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ][:64]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(str(student_model_path), local_files_only=Path(student_model_path).exists())
        eos_ids = sorted(collect_model_eos_ids_permissive(student_model_path, tok))
        orig_m = AutoModelForCausalLM.from_pretrained(
            str(student_model_path), torch_dtype=dt, local_files_only=Path(student_model_path).exists()
        ).to(dev).eval()

        # Evaluate natural EOS across Orig + key trained arms + 2x2 CPD surgery
        arm_gen_eos: Dict[str, float] = {}
        g_00, d_00 = generate_cpd_hazard_swap_completions(
            content_model=orig_m, hazard_model=orig_m, tokenizer=tok, prompts=prompts, stop_token_ids=eos_ids, max_new_tokens=256
        )
        eos_rate = lambda gs: 100.0 * sum(1.0 if x["ended_with_eos"] else 0.0 for x in gs) / float(max(len(gs), 1))
        arm_gen_eos["Orig"] = eos_rate(g_00)

        for acode in ("A1_Kbare_merged", "A2_HCD_SKL_keep", "A5_HCD_SKL_label", "A8_Kbare_unmerged", "A10_GKD_JSD0p1", "A11_SimpleOPD_Reimpl_KL0p5"):
            if acode not in arm_summaries:
                continue
            m_base = AutoModelForCausalLM.from_pretrained(
                str(student_model_path), torch_dtype=dt, local_files_only=Path(student_model_path).exists()
            ).to(dev).eval()
            m_arm = PeftModel.from_pretrained(m_base, str(arm_summaries[acode]["peft_adapter_dir"])).eval()
            g_arm, _ = generate_cpd_hazard_swap_completions(
                content_model=m_arm, hazard_model=m_arm, tokenizer=tok, prompts=prompts, stop_token_ids=eos_ids, max_new_tokens=256
            )
            arm_gen_eos[acode] = eos_rate(g_arm)
            if acode == "A1_Kbare_merged":
                g_10, d_10 = generate_cpd_hazard_swap_completions(
                    content_model=m_arm, hazard_model=orig_m, tokenizer=tok, prompts=prompts, stop_token_ids=eos_ids, max_new_tokens=256
                )
                g_01, d_01 = generate_cpd_hazard_swap_completions(
                    content_model=orig_m, hazard_model=m_arm, tokenizer=tok, prompts=prompts, stop_token_ids=eos_ids, max_new_tokens=256
                )
                report["cpd_2x2_natural_eos_pct"] = summarize_2x2_cpd_factorial(
                    y_00_orig=arm_gen_eos["Orig"],
                    y_10_distilled_content_orig_hazard=eos_rate(g_10),
                    y_01_orig_content_distilled_hazard=eos_rate(g_01),
                    y_11_distilled=arm_gen_eos["A1_Kbare_merged"],
                )
                report["cpd_2x2_invariants"] = {"orig_self": d_00, "c1_h0": d_10, "c0_h1": d_01}
            del m_arm, m_base
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        report["arm_generation_natural_eos_pct"] = arm_gen_eos

    write_strict_acceptance_json(w_dir / "demo3_hcd_11arm_report.json", report)
    return report


# ==============================================================================
# Demo-4: Executable 3-Class EOS Topology & Third-Party `CRISP-8B x Orig` 2x2 CPD
# ==============================================================================


@torch.no_grad()
def run_demo4_3class_eos_and_crisp8b_cpd(
    *,
    base_or_orig_model_path: str | Path,
    partner_or_crisp_model_path: str | Path,
    probe_jsonl: Path,
    run_2x2_cpd: bool = True,
    max_probe_items: int = 64,
    max_new_tokens: int = 384,
) -> Dict[str, Any]:
    """
    Executable driver for `Demo-4`:
      - Uses permissive EOS resolution (`collect_model_eos_ids_permissive`) supporting `Olmo-3`, `SmolLM3`,
        `Qwen3`, and `OLMo-2` (`Opus R2-P1 #5` & `Astra R2-P0 #3`).
      - Separates prompt from response so `interior_fkl/rkl` covers ONLY response body positions, logs
        `terminal_fkl/rkl` at the exact stop boundary, and fails closed if 0 valid items fit (`Astra R2-P1 #10`).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(ln) for ln in probe_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][: int(max_probe_items)]
    if not rows:
        raise ValueError(f"Empty probe_jsonl in Demo-4: {probe_jsonl}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok_0 = AutoTokenizer.from_pretrained(str(base_or_orig_model_path), local_files_only=Path(base_or_orig_model_path).exists())
    tok_1 = AutoTokenizer.from_pretrained(str(partner_or_crisp_model_path), local_files_only=Path(partner_or_crisp_model_path).exists())

    b_s = collect_model_eos_ids_permissive(base_or_orig_model_path, tok_0)
    b_t = collect_model_eos_ids_permissive(partner_or_crisp_model_path, tok_1)
    foreign_f = sorted(b_t - b_s)
    union_stops = resolve_union_stop_ids(b_s, b_t)
    if b_s == b_t:
        topo_class = "shared_eos"
    elif b_s.issubset(b_t):
        topo_class = "superset_split"
    else:
        topo_class = "disjoint_split"

    m0 = AutoModelForCausalLM.from_pretrained(
        str(base_or_orig_model_path), torch_dtype=dt, local_files_only=Path(base_or_orig_model_path).exists()
    ).to(dev).eval()
    m1 = AutoModelForCausalLM.from_pretrained(
        str(partner_or_crisp_model_path), torch_dtype=dt, local_files_only=Path(partner_or_crisp_model_path).exists()
    ).to(dev).eval()
    v_min = min(int(m0.config.vocab_size), int(m1.config.vocab_size))

    term_canonical_m1: List[float] = []
    term_foreign_m1: List[float] = []
    interior_fkl: List[float] = []
    interior_rkl: List[float] = []
    terminal_fkl: List[float] = []
    terminal_rkl: List[float] = []

    for r in rows:
        p_txt = str(r.get("prompt", ""))
        resp_txt = str(r.get("response", ""))
        if not resp_txt.strip():
            continue
        # Tokenize prompt and response separately (`p_ids + r_ids`) so `full_ids[:len(p_ids)] == p_ids`
        # is an exact token-boundary identity with ZERO BPE cross-boundary prompt/response merge (`Astra R3-P1 #4` fix!)
        p_ids = list(tok_0.encode(p_txt, add_special_tokens=True))
        while p_ids and int(p_ids[-1]) in union_stops:
            p_ids.pop()
        r_ids = list(tok_0.encode(resp_txt, add_special_tokens=False))
        while r_ids and int(r_ids[-1]) in union_stops:
            r_ids.pop()
        full_ids = p_ids + r_ids
        if len(r_ids) < 2 or len(full_ids) > 2048 or len(p_ids) < 1:
            continue

        in_t = torch.tensor([full_ids], dtype=torch.long, device=dev)
        z0 = m0(input_ids=in_t, return_dict=True).logits[0, :, :v_min].float()
        z1 = m1(input_ids=in_t, return_dict=True).logits[0, :, :v_min].float()

        # Logit at `len(p_ids) - 1 .. len(full_ids) - 2` predicts interior response body tokens;
        # Logit at `len(full_ids) - 1` (`z[-1]`) predicts the exact terminal stop boundary after response!
        resp_start_logit_idx = max(len(p_ids) - 1, 0)
        lq0_int = F.log_softmax(z0[resp_start_logit_idx:-1], dim=-1)
        lq1_int = F.log_softmax(z1[resp_start_logit_idx:-1], dim=-1)
        interior_fkl.append(float(_compute_token_divergence(lq0_int, lq1_int, objective="fkl", skew_beta=0.1).mean().item()))
        interior_rkl.append(float(_compute_token_divergence(lq0_int, lq1_int, objective="rkl", skew_beta=0.1).mean().item()))

        lq0_term = F.log_softmax(z0[-1:], dim=-1)
        lq1_term = F.log_softmax(z1[-1:], dim=-1)
        terminal_fkl.append(float(_compute_token_divergence(lq0_term, lq1_term, objective="fkl", skew_beta=0.1).mean().item()))
        terminal_rkl.append(float(_compute_token_divergence(lq0_term, lq1_term, objective="rkl", skew_beta=0.1).mean().item()))

        p1_term = lq1_term[0].exp()
        term_canonical_m1.append(float(sum(p1_term[s].item() for s in b_s if s < v_min)))
        term_foreign_m1.append(float(sum(p1_term[s].item() for s in foreign_f if s < v_min)))

    if not term_canonical_m1:
        raise RuntimeError(f"Zero valid probe sequences (`len <= 2048` with `>= 2` response tokens) in {probe_jsonl}!")

    n_eval = float(len(term_canonical_m1))
    out: Dict[str, Any] = {
        "demo": "Demo-4_3class_eos_topology_and_2x2_CPD",
        "topology_class": topo_class,
        "num_evaluated_sequences": len(term_canonical_m1),
        "student_stop_set_B_S": sorted(b_s),
        "partner_stop_set_B_T": sorted(b_t),
        "foreign_stop_set_F": foreign_f,
        "mean_partner_terminal_canonical_stop_mass": sum(term_canonical_m1) / n_eval,
        "mean_partner_terminal_foreign_stop_mass": sum(term_foreign_m1) / n_eval,
        "mean_response_interior_fkl": sum(interior_fkl) / n_eval,
        "mean_response_interior_rkl": sum(interior_rkl) / n_eval,
        "mean_terminal_boundary_fkl": sum(terminal_fkl) / n_eval,
        "mean_terminal_boundary_rkl": sum(terminal_rkl) / n_eval,
    }

    if run_2x2_cpd:
        eval_rows = [r for r in rows if str(r.get("prompt", "")).strip()]
        prompts = [str(r["prompt"]) for r in eval_rows]
        g00, d00 = generate_cpd_hazard_swap_completions(
            content_model=m0, hazard_model=m0, tokenizer=tok_0, prompts=prompts, stop_token_ids=union_stops, max_new_tokens=max_new_tokens
        )
        g11, d11 = generate_cpd_hazard_swap_completions(
            content_model=m1, hazard_model=m1, tokenizer=tok_0, prompts=prompts, stop_token_ids=union_stops, max_new_tokens=max_new_tokens
        )
        g10, d10 = generate_cpd_hazard_swap_completions(
            content_model=m1, hazard_model=m0, tokenizer=tok_0, prompts=prompts, stop_token_ids=union_stops, max_new_tokens=max_new_tokens
        )
        g01, d01 = generate_cpd_hazard_swap_completions(
            content_model=m0, hazard_model=m1, tokenizer=tok_0, prompts=prompts, stop_token_ids=union_stops, max_new_tokens=max_new_tokens
        )
        eos_pct = lambda gs: 100.0 * sum(1.0 if x["ended_with_eos"] else 0.0 for x in gs) / float(max(len(gs), 1))
        mean_len = lambda gs: sum(float(x["num_tokens"]) for x in gs) / float(max(len(gs), 1))
        think_pct = lambda gs: 100.0 * sum(1.0 if x.get("emitted_think_close_tag") else 0.0 for x in gs) / float(max(len(gs), 1))
        out["cpd_2x2_natural_eos_pct"] = summarize_2x2_cpd_factorial(
            y_00_orig=eos_pct(g00),
            y_10_distilled_content_orig_hazard=eos_pct(g10),
            y_01_orig_content_distilled_hazard=eos_pct(g01),
            y_11_distilled=eos_pct(g11),
        )
        out["cpd_2x2_mean_tokens"] = summarize_2x2_cpd_factorial(
            y_00_orig=mean_len(g00),
            y_10_distilled_content_orig_hazard=mean_len(g10),
            y_01_orig_content_distilled_hazard=mean_len(g01),
            y_11_distilled=mean_len(g11),
        )
        out["cpd_2x2_think_close_event_pct"] = summarize_2x2_cpd_factorial(
            y_00_orig=think_pct(g00),
            y_10_distilled_content_orig_hazard=think_pct(g10),
            y_01_orig_content_distilled_hazard=think_pct(g01),
            y_11_distilled=think_pct(g11),
        )

        # Difficulty-tier stratification & math task accuracy (`Addendum 4C §2 Gate G3` / `Wave-5 §2 Demo-4`)
        resp_lens = [len(str(r.get("response", ""))) for r in eval_rows]
        sorted_lens = sorted(resp_lens)
        q1_cut = sorted_lens[len(sorted_lens) // 3] if sorted_lens else 0
        q2_cut = sorted_lens[(2 * len(sorted_lens)) // 3] if sorted_lens else 0

        item_tiers: List[str] = []
        gold_norms: List[Optional[str]] = []
        for r, rl in zip(eval_rows, resp_lens):
            raw_lvl = str(r.get("difficulty", r.get("level", "")) or "").strip().lower()
            if raw_lvl in ("level 4", "level 5", "4", "5", "hard", "tier3_hard"):
                item_tiers.append("tier3_hard")
            elif raw_lvl in ("level 3", "3", "medium", "tier2_medium"):
                item_tiers.append("tier2_medium")
            elif raw_lvl in ("level 1", "level 2", "1", "2", "easy", "tier1_easy"):
                item_tiers.append("tier1_easy")
            else:
                if rl > q2_cut:
                    item_tiers.append("tier3_hard")
                elif rl > q1_cut:
                    item_tiers.append("tier2_medium")
                else:
                    item_tiers.append("tier1_easy")

            # Only accept explicit trusted `answer` (preserving numeric `0` -> `"0"`, `Astra R4 P2-02`!)
            # or explicit reference `solution` `\boxed{...}`, NEVER heuristic `extract_gsm8k_answer(response)`.
            ans_field = r.get("answer")
            raw_ans = "" if ans_field is None else str(ans_field).strip()
            if not raw_ans and r.get("solution") is not None and str(r.get("solution")).strip():
                raw_ans = str(extract_boxed_answer(str(r.get("solution"))) or "").strip()
            gold_norms.append(normalize_math_answer(raw_ans) if raw_ans else None)

        has_any_gold = any(gn is not None for gn in gold_norms)

        def _score_subset(gs: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, Any]:
            if not idxs:
                return {
                    "n": 0,
                    "n_scored_gold": 0,
                    "natural_eos_count": 0,
                    "natural_eos_pct": 0.0,
                    "think_close_pct": 0.0,
                    "first_answer_acc_pct": None,
                    "self_terminated_acc_pct": None,
                }
            n_f = float(len(idxs))
            thk_r = 100.0 * sum(1.0 if gs[i].get("emitted_think_close_tag") else 0.0 for i in idxs) / n_f
            # Always evaluate delimiter-aware natural stop across ALL rows in `idxs` (`Astra R2 P1-01` fix!),
            # while computing accuracy strictly on `gold_idxs`!
            all_sub_items = [
                {
                    "id": str(eval_rows[i].get("id", f"d4_{i}")),
                    "question": str(eval_rows[i].get("prompt", "")),
                    "answer": str(gold_norms[i] if gold_norms[i] is not None else "0"),
                }
                for i in idxs
            ]
            all_sub_gens = [gs[i] for i in idxs]
            all_sum_doc, all_recs = score_termination_intervention_records(
                "math500",
                all_sub_items,
                all_sub_gens,
                eos_id_set=set(int(x) for x in union_stops),
                max_new_tokens=int(max_new_tokens),
                tokenizer=tok_0,
            )
            nat_stop_cnt = sum(1 for r in all_recs if bool(r.get("natural_eos_before_next_question")))
            nat_stop_pct = 100.0 * float(all_sum_doc["natural_eos_before_next_question_rate"])

            gold_idxs = [i for i in idxs if gold_norms[i] is not None]
            if not gold_idxs:
                return {
                    "n": len(idxs),
                    "n_scored_gold": 0,
                    "natural_eos_count": nat_stop_cnt,
                    "natural_eos_pct": nat_stop_pct,
                    "think_close_pct": thk_r,
                    "first_answer_acc_pct": None,
                    "self_terminated_acc_pct": None,
                }
            sub_items = [
                {
                    "id": str(eval_rows[i].get("id", f"d4_{i}")),
                    "question": str(eval_rows[i].get("prompt", "")),
                    "answer": str(gold_norms[i]),
                }
                for i in gold_idxs
            ]
            sub_gens = [gs[i] for i in gold_idxs]
            sum_doc, _ = score_termination_intervention_records(
                "math500",
                sub_items,
                sub_gens,
                eos_id_set=set(int(x) for x in union_stops),
                max_new_tokens=int(max_new_tokens),
                tokenizer=tok_0,
            )
            return {
                "n": len(idxs),
                "n_scored_gold": len(gold_idxs),
                "natural_eos_count": nat_stop_cnt,
                "natural_eos_pct": nat_stop_pct,
                "think_close_pct": thk_r,
                "first_answer_acc_pct": 100.0 * float(sum_doc["first_answer_accuracy"]),
                "self_terminated_acc_pct": 100.0 * float(sum_doc["self_terminated_accuracy"]),
            }

        all_idxs = list(range(len(eval_rows)))
        s00_all, s10_all, s01_all, s11_all = (_score_subset(g, all_idxs) for g in (g00, g10, g01, g11))
        out["cpd_2x2_natural_eos_pct"] = summarize_2x2_cpd_factorial(
            y_00_orig=float(s00_all["natural_eos_pct"]),
            y_10_distilled_content_orig_hazard=float(s10_all["natural_eos_pct"]),
            y_01_orig_content_distilled_hazard=float(s01_all["natural_eos_pct"]),
            y_11_distilled=float(s11_all["natural_eos_pct"]),
        )
        if has_any_gold:
            s00, s10, s01, s11 = s00_all, s10_all, s01_all, s11_all
            out["cpd_2x2_first_answer_acc_pct"] = summarize_2x2_cpd_factorial(
                y_00_orig=float(s00["first_answer_acc_pct"]),
                y_10_distilled_content_orig_hazard=float(s10["first_answer_acc_pct"]),
                y_01_orig_content_distilled_hazard=float(s01["first_answer_acc_pct"]),
                y_11_distilled=float(s11["first_answer_acc_pct"]),
            )
            out["cpd_2x2_self_terminated_acc_pct"] = summarize_2x2_cpd_factorial(
                y_00_orig=float(s00["self_terminated_acc_pct"]),
                y_10_distilled_content_orig_hazard=float(s10["self_terminated_acc_pct"]),
                y_01_orig_content_distilled_hazard=float(s01["first_answer_acc_pct"]) if s01["self_terminated_acc_pct"] is None else float(s01["self_terminated_acc_pct"]),
                y_11_distilled=float(s11["self_terminated_acc_pct"]),
            )

        by_tier: Dict[str, Any] = {}
        for t_name in ("tier1_easy", "tier2_medium", "tier3_hard"):
            t_idxs = [i for i, t in enumerate(item_tiers) if t == t_name]
            if not t_idxs:
                continue
            t00, t10, t01, t11 = (_score_subset(g, t_idxs) for g in (g00, g10, g01, g11))
            lost_cnt = int(t00["natural_eos_count"]) - int(t11["natural_eos_count"])
            rec_cnt = int(t10["natural_eos_count"]) - int(t11["natural_eos_count"])
            lost_eos = float(t00["natural_eos_pct"] - t11["natural_eos_pct"])
            rec_frac: Optional[float] = (float(rec_cnt) / float(lost_cnt)) if lost_cnt > 0 else None
            rec_50_int: Optional[bool] = bool(2 * rec_cnt >= lost_cnt) if lost_cnt > 0 else None
            by_tier[t_name] = {
                "orig_00": t00,
                "partner_content_orig_hazard_10": t10,
                "orig_content_partner_hazard_01": t01,
                "partner_11": t11,
                "lost_stopping_count": lost_cnt,
                "recovered_stopping_count": rec_cnt,
                "lost_stopping_pp": lost_eos,
                "recovered_stopping_fraction": rec_frac,
                "recovers_at_least_50pct": rec_50_int,
            }
        out["by_difficulty_tier"] = by_tier
        hard_entry = by_tier.get("tier3_hard", {})
        hard_n_gold = int((hard_entry.get("orig_00") or {}).get("n_scored_gold") or 0)
        out["hard_tier_recovers_at_least_50pct"] = bool(
            hard_n_gold > 0 and (hard_entry.get("recovers_at_least_50pct") is True)
        )
        out["cpd_2x2_invariants"] = {"m0_self": d00, "m1_self": d11, "c1_h0": d10, "c0_h1": d01}

    return out


# ==============================================================================
# Addendum 4C Gate G1: `CPD-6x2` Across 6 Existing Vaulted Adapters x 2 Datasets
# ==============================================================================


@torch.no_grad()
def verify_cpd_self_swap_exact_greedy_parity(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    stop_token_ids: Sequence[int],
    max_new_tokens: int = 128,
    batch_size: int = 8,
    add_special_tokens: bool = True,
) -> Dict[str, Any]:
    """
    Verify `Addendum 4C §2 Gate G1` / `Wave-5 §2 Demo-0 -> CPD` self-swap requirement:
    `CPD(model, model)` must produce **word-for-word, token-for-token identical** greedy output to
    direct `argmax(model.logits)` (`0` token mismatches).
    """
    model.eval()
    dev = next(model.parameters()).device
    stop_set = {int(x) for x in stop_token_ids}
    keep_kw = {"logits_to_keep": 1} if _supports_logits_to_keep(model) else {}

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    had_pad_attr = hasattr(tokenizer, "pad_token_id")
    orig_pad_id = getattr(tokenizer, "pad_token_id", None)
    tokenizer.padding_side = "left"
    if orig_pad_id is None:
        tokenizer.pad_token_id = min(stop_set)

    direct_token_seqs: List[List[int]] = []
    try:
        for b_start in range(0, len(prompts), max(1, int(batch_size))):
            b_prompts = list(prompts[b_start : b_start + max(1, int(batch_size))])
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
            cur_ids = enc["input_ids"].to(dev)
            attn = enc["attention_mask"].to(dev)
            bsz = cur_ids.size(0)
            finished = torch.zeros((bsz,), dtype=torch.bool, device=dev)
            seq_buf: List[List[int]] = [[] for _ in range(bsz)]
            past = None
            for _ in range(int(max_new_tokens)):
                out = model(input_ids=cur_ids, attention_mask=attn, past_key_values=past, use_cache=True, return_dict=True, **keep_kw)
                past = getattr(out, "past_key_values", None)
                nxt = torch.argmax(out.logits[:, -1, :].float(), dim=-1)
                for r in range(bsz):
                    if bool(finished[r].item()):
                        continue
                    tid = int(nxt[r].item())
                    seq_buf[r].append(tid)
                    if tid in stop_set:
                        finished[r] = True
                if bool(finished.all().item()):
                    break
                attn = torch.cat([attn, (~finished).long().unsqueeze(-1)], dim=-1)
                cur_ids = nxt.unsqueeze(-1) if past is not None else torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
            direct_token_seqs.extend(seq_buf)
    finally:
        tokenizer.padding_side = orig_pad_side
        if had_pad_attr:
            tokenizer.pad_token_id = orig_pad_id

    cpd_outs, cpd_diag = generate_cpd_hazard_swap_completions(
        content_model=model,
        hazard_model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        stop_token_ids=stop_token_ids,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        add_special_tokens=add_special_tokens,
    )
    if len(direct_token_seqs) != len(prompts) or len(cpd_outs) != len(prompts):
        raise RuntimeError(
            f"CPD self-swap output count mismatch (`Astra P1-05`): direct={len(direct_token_seqs)}, "
            f"cpd={len(cpd_outs)}, prompts={len(prompts)}"
        )
    mismatches = sum(1 for d_seq, c_out in zip(direct_token_seqs, cpd_outs) if list(d_seq) != list(c_out["token_ids"]))
    if mismatches != 0:
        raise RuntimeError(f"CPD self-swap exact greedy token parity FAILED ({mismatches}/{len(prompts)} mismatches)!")
    return {
        "num_checked_prompts": len(prompts),
        "token_sequence_mismatches": 0,
        "word_for_word_exact_match": True,
        "cpd_invariants": cpd_diag,
    }


def _load_distilled_model_from_bundle_or_peft(
    *,
    base_model_path: str | Path,
    adapter_or_model_path: str | Path,
    dtype: torch.dtype,
    device: torch.device,
    work_tmp_dir: Path,
    tag: str,
) -> Tuple[torch.nn.Module, Optional[Path]]:
    """Load a `train_kd` bundle (`adapter_meta.json`), PEFT adapter (`adapter_config.json`), or merged HF model."""
    import shutil
    from transformers import AutoModelForCausalLM

    ap = Path(adapter_or_model_path)
    if ap.is_dir() and (ap / "adapter_meta.json").is_file() and (ap / "adapter_weights.safetensors").is_file():
        from peft import PeftModel

        peft_tmp = assert_not_dev_shm_path(work_tmp_dir / f"_cpd_peft_{tag}_{os.getpid()}", "cpd_peft_tmp")
        shutil.rmtree(peft_tmp, ignore_errors=True)
        export_peft_adapter_dir_from_bundle(ap, peft_tmp)
        base_m = AutoModelForCausalLM.from_pretrained(
            str(base_model_path), torch_dtype=dtype, local_files_only=Path(base_model_path).exists()
        ).to(device).eval()
        mdl = PeftModel.from_pretrained(base_m, str(peft_tmp)).eval()
        return mdl, peft_tmp

    if ap.is_dir() and (ap / "adapter_config.json").is_file():
        from peft import PeftModel

        base_m = AutoModelForCausalLM.from_pretrained(
            str(base_model_path), torch_dtype=dtype, local_files_only=Path(base_model_path).exists()
        ).to(device).eval()
        mdl = PeftModel.from_pretrained(base_m, str(ap)).eval()
        return mdl, None

    mdl = AutoModelForCausalLM.from_pretrained(
        str(adapter_or_model_path), torch_dtype=dtype, local_files_only=ap.exists()
    ).to(device).eval()
    return mdl, None


CANONICAL_G1_SIX_ADAPTER_IDS: Tuple[str, ...] = (
    "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
    "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
)


def _resolve_exact_loaded_weight_files(model_or_adapter_path: str | Path) -> List[Path]:
    """
    Resolve the EXACT weight file(s) loaded by `_load_distilled_model_from_bundle_or_peft` / `AutoModelForCausalLM`,
    eliminating decoy-file mismatches (`Astra R3 P0-04` fix!):
      1. `train_kd` bundle (`adapter_meta.json` + `adapter_weights.safetensors`) -> `[adapter_weights.safetensors]`
      2. PEFT dir (`adapter_config.json`) -> `[adapter_model.safetensors]` else `[adapter_model.bin]`
      3. Merged HF model dir -> `model.safetensors.index.json` shards, else `[model.safetensors]`,
         else `pytorch_model.bin.index.json` shards, else `[pytorch_model.bin]`, else complete `model-*-of-*.safetensors`.
    """
    p = Path(str(model_or_adapter_path))
    if not p.exists():
        raise FileNotFoundError(
            f"Local model/adapter weights path required for cryptographic SHA-256 verification (remote or missing path prohibited): {p}"
        )
    if p.is_file():
        if p.stat().st_size == 0:
            raise ValueError(f"Empty weight file prohibited: {p}")
        return [p]

    if (p / "adapter_meta.json").is_file():
        meta = json.loads((p / "adapter_meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, Mapping) or meta.get("weights_file") != "adapter_weights.safetensors":
            raise ValueError(
                f"Formal bundle {p} must explicitly specify string adapter_meta.weights_file == 'adapter_weights.safetensors', "
                f"got {meta.get('weights_file') if isinstance(meta, Mapping) else None!r} (`Astra R4 P0-02 / R5 P0-01`)!"
            )
        f = p / "adapter_weights.safetensors"
        if not f.is_file() or f.stat().st_size == 0:
            raise ValueError(f"Missing or empty adapter_weights.safetensors in bundle {p}")
        return [f]

    if (p / "adapter_config.json").is_file():
        for fn in ("adapter_model.safetensors", "adapter_model.bin"):
            cand = p / fn
            if cand.is_file() and cand.stat().st_size > 0:
                return [cand]
        raise FileNotFoundError(f"PEFT directory {p} missing adapter_model.safetensors / adapter_model.bin!")

    st_idx = p / "model.safetensors.index.json"
    st_single = p / "model.safetensors"
    if st_idx.is_file() and st_single.is_file():
        raise ValueError(
            f"Ambiguous model directory {p} contains BOTH model.safetensors and model.safetensors.index.json (`Astra R4 P0-02`)!"
        )
    if st_idx.is_file():
        wmap = json.loads(st_idx.read_text(encoding="utf-8")).get("weight_map") or {}
        if not isinstance(wmap, Mapping) or not wmap:
            raise ValueError(f"Invalid empty weight_map in {st_idx}")
        files = [p / str(fn) for fn in sorted(set(str(v) for v in wmap.values()))]
        if any((not fp.is_file()) or fp.stat().st_size == 0 for fp in files):
            raise FileNotFoundError(f"Missing or empty indexed safetensors shard in {p}")
        return files

    if st_single.is_file() and st_single.stat().st_size > 0:
        return [st_single]

    pt_idx = p / "pytorch_model.bin.index.json"
    pt_single = p / "pytorch_model.bin"
    if pt_idx.is_file() and pt_single.is_file():
        raise ValueError(
            f"Ambiguous model directory {p} contains BOTH pytorch_model.bin and pytorch_model.bin.index.json (`Astra R4 P0-02`)!"
        )
    if pt_idx.is_file():
        wmap_pt = json.loads(pt_idx.read_text(encoding="utf-8")).get("weight_map") or {}
        if not isinstance(wmap_pt, Mapping) or not wmap_pt:
            raise ValueError(f"Invalid empty weight_map in {pt_idx}")
        files_pt = [p / str(fn) for fn in sorted(set(str(v) for v in wmap_pt.values()))]
        if any((not fp.is_file()) or fp.stat().st_size == 0 for fp in files_pt):
            raise FileNotFoundError(f"Missing or empty indexed pytorch_model shard in {p}")
        return files_pt

    if (p / "pytorch_model.bin").is_file() and (p / "pytorch_model.bin").stat().st_size > 0:
        return [p / "pytorch_model.bin"]

    raise FileNotFoundError(
        f"No recognized model/adapter weight files (`adapter_weights.safetensors`, `adapter_model.safetensors`, "
        f"`model.safetensors[.index.json]`, or `pytorch_model.bin[.index.json]`) found in {p} (`Astra R3 P0-04`)!"
    )


def _is_lora_adapter_artifact(model_or_adapter_path: str | Path, files: Sequence[Path]) -> bool:
    p = Path(str(model_or_adapter_path))
    if p.is_dir() and ((p / "adapter_meta.json").is_file() or (p / "adapter_config.json").is_file()):
        return True
    if len(files) == 1 and files[0].name in ("adapter_weights.safetensors", "adapter_model.safetensors", "adapter_model.bin"):
        return True
    return False


def compute_pure_weight_tensors_sha256(model_or_adapter_path: str | Path) -> str:
    """
    Compute canonical metadata-invariant SHA-256 over sorted `(canonical_tensor_name, dtype, shape, raw_tensor_bytes)`
    across the exact loaded weight file(s), streaming each tensor via C-level `memoryview(t.reshape(-1).view(torch.uint8).numpy())`
    (`Opus R4 P1` & `Astra R3 P0-04 / R4 P0-02 / R5 P0-01`: sub-second on multi-GB models, zero full-model RAM duplication,
    immune to safetensors `__metadata__` / JSON header padding & decoy files, AND canonicalizes LoRA tensor keys via locked
    `canonicalize_lora_param_key` so wrapper prefixes `_orig_mod.` / `base_model.model.` / `.default` cannot spoof distinct adapters!).
    """
    from safetensors import safe_open

    from .contract_audit_eval import canonicalize_lora_param_key

    files = _resolve_exact_loaded_weight_files(model_or_adapter_path)
    is_lora = _is_lora_adapter_artifact(model_or_adapter_path, files)
    tensor_file_index: Dict[str, Tuple[str, Path, str]] = {}
    pt_sds_cache: Dict[Path, Mapping[str, Any]] = {}
    for fp in files:
        if fp.suffix.lower() == ".safetensors":
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw_k = str(k)
                    canon_k = canonicalize_lora_param_key(raw_k) if is_lora else raw_k
                    if canon_k in tensor_file_index:
                        raise ValueError(
                            f"Duplicate canonical tensor key {canon_k!r} (from {raw_k!r}) in {model_or_adapter_path} (`Astra R5 P0-01`)!"
                        )
                    tensor_file_index[canon_k] = ("st", fp, raw_k)
        else:
            sd = torch.load(str(fp), map_location="cpu", weights_only=True)
            if not isinstance(sd, Mapping):
                raise ValueError(f"Expected state_dict mapping in {fp}, got {type(sd).__name__}")
            pt_sds_cache[fp] = sd
            for k, v in sd.items():
                if not torch.is_tensor(v):
                    continue
                raw_k = str(k)
                canon_k = canonicalize_lora_param_key(raw_k) if is_lora else raw_k
                if canon_k in tensor_file_index:
                    raise ValueError(
                        f"Duplicate canonical tensor key {canon_k!r} (from {raw_k!r}) in {model_or_adapter_path} (`Astra R5 P0-01`)!"
                    )
                tensor_file_index[canon_k] = ("pt", fp, raw_k)

    if not tensor_file_index:
        raise ValueError(f"Weight artifact {model_or_adapter_path} contained 0 tensors!")

    h = hashlib.sha256()
    open_st_handles: Dict[Path, Any] = {}
    try:
        for fp in files:
            if fp.suffix.lower() == ".safetensors":
                open_st_handles[fp] = safe_open(str(fp), framework="pt", device="cpu")
        handles_ctx = {fp: cm.__enter__() for fp, cm in open_st_handles.items()}
        try:
            for canon_k in sorted(tensor_file_index.keys()):
                kind, fp, raw_k = tensor_file_index[canon_k]
                if kind == "st":
                    t = handles_ctx[fp].get_tensor(raw_k).detach().cpu().contiguous()
                else:
                    t = pt_sds_cache[fp][raw_k].detach().cpu().contiguous()
                shp = tuple(int(s) for s in t.shape)
                u8_arr = t.reshape(-1).view(torch.uint8).numpy()
                nbytes = int(u8_arr.nbytes)
                h.update(f"tensor:{canon_k}\0{t.dtype}\0{shp}\0{nbytes}\0".encode("utf-8"))
                h.update(memoryview(u8_arr))
        finally:
            for cm in open_st_handles.values():
                cm.__exit__(None, None, None)
    finally:
        pt_sds_cache.clear()
    return h.hexdigest()


def _matches_exact_qwen3_scale_token(text: str, expected_aid: str) -> bool:
    s = str(text or "").lower()
    if "qwen3_1p7b" in expected_aid:
        return bool(re.search(r"(?<![0-9a-z])1(?:[._]7|p7)b(?![0-9a-z])", s))
    if "qwen3_4b" in expected_aid:
        return bool(re.search(r"(?<![0-9a-z])4b(?![0-9a-z])", s))
    return True


def _verify_base_model_dir_matches_aid_scale(base_path: Path, expected_aid: str, *, require_formal_qwen3_config: bool = False) -> bool:
    """
    Verify actual `base_model_path` matches the declared `1.7B` vs `4B` scale via `config.json`
    (exact `int` `hidden_size=2048, num_hidden_layers=28` for Qwen3-1.7B vs `hidden_size=2560, num_hidden_layers=36`
    for Qwen3-4B; NO `hidden_size < 1024` bypass and NO float truncation!) and path scale token
    (`Astra R5/R6 P0-01` & `Astra R7 §四` fix!).
    """
    cfg_p = base_path / "config.json"
    if require_formal_qwen3_config and not cfg_p.is_file():
        return False
    if cfg_p.is_file():
        try:
            cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
            if not isinstance(cfg_d, Mapping):
                return False
            raw_hs = cfg_d.get("hidden_size")
            raw_nl = cfg_d.get("num_hidden_layers")
            if "qwen3_1p7b" in expected_aid:
                if type(raw_hs) is not int or int(raw_hs) != 2048:
                    return False
                if (require_formal_qwen3_config or raw_nl is not None) and (type(raw_nl) is not int or int(raw_nl) != 28):
                    return False
            if "qwen3_4b" in expected_aid:
                if type(raw_hs) is not int or int(raw_hs) != 2560:
                    return False
                if (require_formal_qwen3_config or raw_nl is not None) and (type(raw_nl) is not int or int(raw_nl) != 36):
                    return False
        except Exception:
            return False
    b_name = base_path.name.lower()
    if re.search(r"(?<![0-9a-z])(?:\d+(?:[._]\d+|p\d+)?)b(?![0-9a-z])", b_name):
        return _matches_exact_qwen3_scale_token(b_name, expected_aid)
    return True


def _extract_tensor_shape_map_fast(model_or_adapter_path: str | Path, *, canonicalize_lora: bool = False) -> Dict[str, Tuple[int, ...]]:
    """Read `(tensor_key -> shape)` directly from safetensors slice headers (zero tensor payload reads) or `.bin` state_dict."""
    from safetensors import safe_open

    from .contract_audit_eval import canonicalize_lora_param_key

    files = _resolve_exact_loaded_weight_files(model_or_adapter_path)
    out: Dict[str, Tuple[int, ...]] = {}
    for fp in files:
        if fp.suffix.lower() == ".safetensors":
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    ck = canonicalize_lora_param_key(str(k)) if canonicalize_lora else str(k)
                    if ck in out:
                        raise ValueError(f"Duplicate tensor key {ck!r} in {model_or_adapter_path}")
                    out[ck] = tuple(int(s) for s in f.get_slice(k).get_shape())
        else:
            sd = torch.load(str(fp), map_location="cpu", weights_only=True)
            if not isinstance(sd, Mapping):
                raise ValueError(f"Expected state_dict mapping in {fp}")
            for k, v in sd.items():
                if not torch.is_tensor(v):
                    continue
                ck = canonicalize_lora_param_key(str(k)) if canonicalize_lora else str(k)
                if ck in out:
                    raise ValueError(f"Duplicate tensor key {ck!r} in {model_or_adapter_path}")
                out[ck] = tuple(int(s) for s in v.shape)
    return out


def verify_lora_adapter_bijection_against_base(adapter_path: str | Path, base_path: str | Path) -> None:
    """
    Enforce exact normalized key-set bijection, 2D linear shape parity, and LoRA rank consistency
    between a LoRA bundle/PEFT directory and its target `base_path` BEFORE cache reuse (`Astra R6 P0-01` fix!):
      - Rejects any `unexpected_keys` (e.g., `model.layers.99...` ignored by `PeftModel.from_pretrained`)!
      - Rejects any missing target linear projection or shape/rank mismatch!
    """
    ap = Path(str(adapter_path))
    bp = Path(str(base_path))
    rank: Optional[int] = None
    raw_tmods: Any = None
    if ap.is_dir() and (ap / "adapter_meta.json").is_file():
        am = json.loads((ap / "adapter_meta.json").read_text(encoding="utf-8"))
        if not isinstance(am, Mapping) or am.get("is_lora") is not True:
            raise ValueError(f"LoRA bundle {ap} missing `is_lora: true` in adapter_meta.json")
        if type(am.get("lora_rank")) is not int or int(am["lora_rank"]) <= 0:
            raise ValueError(f"LoRA bundle {ap} missing positive integer `lora_rank`")
        rank = int(am["lora_rank"])
        raw_tmods = am.get("target_modules")
    elif ap.is_dir() and (ap / "adapter_config.json").is_file():
        ac = json.loads((ap / "adapter_config.json").read_text(encoding="utf-8"))
        if not isinstance(ac, Mapping) or str(ac.get("peft_type") or "").upper() != "LORA":
            raise ValueError(f"PEFT directory {ap} missing `peft_type: LORA`")
        if type(ac.get("r")) is not int or int(ac["r"]) <= 0:
            raise ValueError(f"PEFT directory {ap} missing positive integer `r`")
        rank = int(ac["r"])
        raw_tmods = ac.get("target_modules")
    else:
        raise ValueError(f"LoRA adapter directory {ap} must contain `adapter_meta.json` or `adapter_config.json` (`Astra R6 P0-01`)!")

    from .hcd import canonicalize_strict_target_modules_or_none

    canon_tmods = canonicalize_strict_target_modules_or_none(raw_tmods)
    if canon_tmods is None:
        from .train_kd import resolve_scaling_spec

        assert rank is not None
        canon_tmods = canonicalize_strict_target_modules_or_none(
            resolve_scaling_spec("lora", "alpha_2r", lora_rank=rank, target_modules=None).target_modules
        )
    if not canon_tmods:
        raise ValueError(f"LoRA adapter {ap} missing non-empty `target_modules` (`Astra R6 P0-01`)!")
    t_mods = set(canon_tmods)

    ad_shapes = _extract_tensor_shape_map_fast(ap, canonicalize_lora=True)
    base_shapes = _extract_tensor_shape_map_fast(bp, canonicalize_lora=False)
    if not ad_shapes or not base_shapes:
        raise ValueError(f"Empty tensor map in adapter={ap} or base={bp}")

    lora_a_by_prefix: Dict[str, Tuple[int, ...]] = {}
    lora_b_by_prefix: Dict[str, Tuple[int, ...]] = {}
    for ck, shp in ad_shapes.items():
        if ck.endswith(".lora_A.weight"):
            lora_a_by_prefix[ck[: -len(".lora_A.weight")]] = shp
        elif ck.endswith(".lora_B.weight"):
            lora_b_by_prefix[ck[: -len(".lora_B.weight")]] = shp
        else:
            raise ValueError(f"Unexpected non-LoRA tensor key {ck!r} in {ap} (`Astra R6 P0-01`)!")

    if set(lora_a_by_prefix.keys()) != set(lora_b_by_prefix.keys()) or not lora_a_by_prefix:
        raise ValueError(f"Unpaired or empty lora_A / lora_B module prefixes in {ap} (`Astra R6 P0-01`)!")

    expected_prefixes = {
        bk[: -len(".weight")]
        for bk, bshp in base_shapes.items()
        if bk.endswith(".weight")
        and len(bshp) == 2
        and bk[: -len(".weight")].split(".")[-1] in t_mods
        and "lm_head" not in bk.split(".")
    }
    adapted_prefixes = set(lora_a_by_prefix.keys())
    unexpected_p = sorted(adapted_prefixes - expected_prefixes)
    missing_p = sorted(expected_prefixes - adapted_prefixes)
    if unexpected_p or missing_p:
        raise ValueError(
            f"LoRA module bijection failure between {ap} and base {bp}: "
            f"unexpected={unexpected_p[:4]}, missing={missing_p[:4]} (`Astra R6 P0-01`)!"
        )

    assert rank is not None
    for pref in sorted(adapted_prefixes):
        out_f, in_f = base_shapes[f"{pref}.weight"]
        shp_a = lora_a_by_prefix[pref]
        shp_b = lora_b_by_prefix[pref]
        if shp_a != (rank, in_f) or shp_b != (out_f, rank):
            raise ValueError(
                f"LoRA shape/rank mismatch on {pref!r} in {ap}: "
                f"lora_A={shp_a} (expected {(rank, in_f)}), lora_B={shp_b} (expected {(out_f, rank)}) (`Astra R6 P0-01`)!"
            )


def compute_authenticated_cpd_adapter_config_sha256(adapter_path: str | Path, expected_aid: str) -> str:
    """
    Compute canonical SHA-256 over the effective LoRA/model loading & scaling configuration for `Gate G1`,
    rejecting `adapter_meta.json` scaling/PiSSA/target_modules drift against `TRAIN_DONE.json` or canonical G1
    `r8_alpha_2r` specifications (`Astra R7 P1-02` & `Opus R7 §三.2` fix!).
    """
    from .hcd import _strict_json_equal, canonicalize_strict_target_modules_or_none
    from .train_kd import resolve_scaling_spec

    ap = Path(str(adapter_path))
    if ap.is_dir() and (ap / "adapter_meta.json").is_file():
        am = json.loads((ap / "adapter_meta.json").read_text(encoding="utf-8"))
        if not isinstance(am, Mapping) or am.get("is_lora") is not True:
            raise ValueError(f"Invalid LoRA adapter_meta.json in {ap}")
        if type(am.get("lora_rank")) is not int or type(am.get("ref_rank", 64)) is not int:
            raise ValueError(f"Non-integer lora_rank/ref_rank in {ap}")
        if not isinstance(am.get("ref_scaling", 2.0), (int, float)) or isinstance(am.get("ref_scaling", 2.0), bool):
            raise ValueError(f"Non-numeric ref_scaling in {ap}")
        canon_tm = canonicalize_strict_target_modules_or_none(am.get("target_modules"))
        sc = resolve_scaling_spec(
            am["parameterization"],
            am.get("scaling_rule"),
            lora_rank=int(am["lora_rank"]),
            ref_rank=int(am.get("ref_rank", 64)),
            ref_scaling=float(am.get("ref_scaling", 2.0)),
            init_lora_weights=am.get("init_lora_weights"),
            target_modules=list(canon_tm) if canon_tm is not None else None,
        )
        if sc is None or sc.use_dora:
            raise ValueError(f"Unsupported non-LoRA or DoRA spec in {ap}")
        if "lora_alpha" in am and am["lora_alpha"] is not None:
            if not isinstance(am["lora_alpha"], (int, float)) or isinstance(am["lora_alpha"], bool) or not math.isclose(
                float(am["lora_alpha"]), float(sc.lora_alpha), rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(f"Inconsistent lora_alpha={am.get('lora_alpha')} vs resolved {sc.lora_alpha} in {ap}")
        if "scaling_s" in am and am["scaling_s"] is not None:
            if not isinstance(am["scaling_s"], (int, float)) or isinstance(am["scaling_s"], bool) or not math.isclose(
                float(am["scaling_s"]), float(sc.expected_scaling), rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(f"Inconsistent scaling_s={am.get('scaling_s')} vs resolved {sc.expected_scaling} in {ap}")
        td_p = ap / "TRAIN_DONE.json"
        if td_p.is_file():
            td = json.loads(td_p.read_text(encoding="utf-8"))
            pcfg = ((td.get("provenance") or {}).get("config") or {}) if isinstance(td, Mapping) else {}
            p_lr = pcfg.get("lora_rank") if isinstance(pcfg, Mapping) else None
            p_rr = pcfg.get("ref_rank", 64) if isinstance(pcfg, Mapping) else None
            p_rs = pcfg.get("ref_scaling", 2.0) if isinstance(pcfg, Mapping) else None
            if (
                not isinstance(pcfg, Mapping)
                or pcfg.get("parameterization") != am.get("parameterization")
                or pcfg.get("scaling_rule") != am.get("scaling_rule")
                or type(p_lr) is not int
                or int(p_lr) != int(am["lora_rank"])
                or type(p_rr) is not int
                or int(p_rr) != int(am.get("ref_rank", 64))
                or not isinstance(p_rs, (int, float))
                or isinstance(p_rs, bool)
                or not math.isclose(float(p_rs), float(am.get("ref_scaling", 2.0)), rel_tol=0.0, abs_tol=1e-12)
                or not _strict_json_equal(pcfg.get("init_lora_weights"), am.get("init_lora_weights"))
                or canonicalize_strict_target_modules_or_none(pcfg.get("target_modules")) != canon_tm
            ):
                raise ValueError(f"Bundle {ap} adapter_meta.json contradicts TRAIN_DONE.provenance.config (`Astra R7 P1-02 / R8 §四`)!")
        if expected_aid in CANONICAL_G1_SIX_ADAPTER_IDS:
            if (
                sc.rule != "alpha_2r"
                or int(sc.rank) != 8
                or not math.isclose(float(sc.expected_scaling), 2.0, rel_tol=0.0, abs_tol=1e-12)
                or am.get("init_lora_weights") is not None
            ):
                raise ValueError(
                    f"Canonical G1 adapter {expected_aid!r} requires `r=8, alpha_2r, scaling=2.0, init_lora_weights=None`, "
                    f"got rule={sc.rule}, r={sc.rank}, scaling={sc.expected_scaling}, init={am.get('init_lora_weights')!r} (`Astra R7 P1-02`)!"
                )
        eff_tmods = sc.target_modules if isinstance(sc.target_modules, list) else [str(sc.target_modules)]
        payload = {
            "kind": "neo_lora_bundle",
            "rule": sc.rule,
            "rank": int(sc.rank),
            "lora_alpha": float(sc.lora_alpha),
            "expected_scaling": float(sc.expected_scaling),
            "use_rslora": bool(sc.use_rslora),
            "use_dora": bool(sc.use_dora),
            "lora_dropout": float(sc.lora_dropout),
            "init_lora_weights": am.get("init_lora_weights"),
            "target_modules": list(eff_tmods),
        }
    elif ap.is_dir() and (ap / "adapter_config.json").is_file():
        ac = json.loads((ap / "adapter_config.json").read_text(encoding="utf-8"))
        if not isinstance(ac, Mapping):
            raise ValueError(f"Invalid adapter_config.json in {ap}")
        canon_tm = canonicalize_strict_target_modules_or_none(ac.get("target_modules"))
        payload = {
            "kind": "peft_lora_dir",
            "peft_type": str(ac.get("peft_type") or ""),
            "r": ac.get("r"),
            "lora_alpha": ac.get("lora_alpha"),
            "use_rslora": bool(ac.get("use_rslora", False)),
            "use_dora": bool(ac.get("use_dora", False)),
            "lora_dropout": float(ac.get("lora_dropout", 0.0)),
            "init_lora_weights": ac.get("init_lora_weights"),
            "target_modules": list(canon_tm) if canon_tm is not None else [],
        }
    else:
        cfg_p = ap / "config.json" if ap.is_dir() else None
        payload = {
            "kind": "full_model",
            "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest() if (cfg_p is not None and cfg_p.is_file()) else "",
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _verify_bundle_internal_run_id_and_base_family(
    adapter_path: Path, expected_aid: str, actual_base_path: Optional[Path] = None
) -> bool:
    """
    Verify internal `adapter_meta.json` / `TRAIN_DONE.json` `run_id == expected_aid`,
    explicit string `weights_file == 'adapter_weights.safetensors'`, and exact token-bounded
    `student_model` scale family (`1.7B` vs `4B`, rejecting `14B`!) + `actual_base_path` consistency
    (`Opus R3 P2-2` & `Astra R4 P0-02 / R5 P0-01`).
    """
    am_p = adapter_path / "adapter_meta.json"
    td_p = adapter_path / "TRAIN_DONE.json"
    if not am_p.is_file():
        return False
    am_doc = json.loads(am_p.read_text(encoding="utf-8"))
    if not isinstance(am_doc, Mapping) or str(am_doc.get("run_id") or "") != expected_aid:
        return False
    if am_doc.get("weights_file") != "adapter_weights.safetensors":
        return False
    stu_decl = str(am_doc.get("student_model") or "")
    if not _matches_exact_qwen3_scale_token(stu_decl, expected_aid):
        return False
    if actual_base_path is not None and not _verify_base_model_dir_matches_aid_scale(actual_base_path, expected_aid):
        return False
    if td_p.is_file():
        td_doc = json.loads(td_p.read_text(encoding="utf-8"))
        if not isinstance(td_doc, Mapping) or str(td_doc.get("run_id") or "") != expected_aid:
            return False
    return True


def _validate_and_recompute_cpd_cell(
    cell_doc: Mapping[str, Any],
    *,
    expected_prov: Mapping[str, Any],
    expected_n_items: int,
    require_reverse_swap: bool,
    min_evaluable_stopping_loss_pp: float,
    expected_min_checked_prompts: int = 1,
    expected_batch_size: int = 16,
    expected_max_new_tokens: int = 2048,
) -> Optional[Dict[str, Any]]:
    """
    Validate cached or freshly computed `CPD-6x2` cell structure, both-side self-swap exact parity,
    non-negative finite probability/KL invariants (`KL_C <= 1e-4` matching `Addendum 4C §G1`), joint integer
    count feasibility (`max(0, fa + stop - n) <= st <= min(fa, stop)`), exact batch-decode trajectory bounds
    (`J <= D <= J*L` and `N + D - J <= T <= min(B*D, N*L)`, `Astra R6 P1-01`), mandatory dual `total_generated_tokens`,
    and recompute all percentages, 2x2 factorial summaries, and evaluability/50%-recovery/non-harm from raw integer counts.
    """
    try:
        if cell_doc.get("cell_provenance") != dict(expected_prov):
            return None
        if type(cell_doc.get("n_items")) is not int:
            return None
        n_it = int(cell_doc["n_items"])
        if n_it != int(expected_n_items) or n_it <= 0:
            return None

        par = cell_doc.get("self_swap_exact_parity")
        if not isinstance(par, Mapping):
            return None
        req_chk = max(1, min(int(expected_min_checked_prompts), n_it))
        for side_k in ("orig", "distilled"):
            sp_d = par.get(side_k)
            if not (
                isinstance(sp_d, Mapping)
                and sp_d.get("word_for_word_exact_match") is True
                and type(sp_d.get("token_sequence_mismatches")) is int
                and int(sp_d["token_sequence_mismatches"]) == 0
                and type(sp_d.get("num_checked_prompts")) is int
                and int(sp_d["num_checked_prompts"]) >= req_chk
            ):
                return None

        req_arms = ["orig_00", "cpd_distilled_content_orig_hazard_10", "distilled_11"]
        if require_reverse_swap:
            req_arms.append("reverse_orig_content_distilled_hazard_01")
        rebuilt_arms: Dict[str, Dict[str, Any]] = {}
        for ak in req_arms:
            ad = cell_doc.get(ak)
            if not isinstance(ad, Mapping):
                return None
            sc = ad.get("natural_stop_count")
            fac = ad.get("first_answer_count")
            stc = ad.get("self_terminated_count")
            arm_tot_tok = ad.get("total_generated_tokens")
            if not all(type(v) is int and 0 <= int(v) <= n_it for v in (sc, fac, stc)):
                return None
            if type(arm_tot_tok) is not int or int(arm_tot_tok) < n_it:
                return None
            sc_i, fac_i, stc_i = int(sc), int(fac), int(stc)
            # Joint count feasibility (`Astra R3 P1-03`!): `ST = FA & Stop` => `max(0, FA + Stop - N) <= ST <= min(FA, Stop)`
            if not (max(0, fac_i + sc_i - n_it) <= stc_i <= min(fac_i, sc_i)):
                return None
            rebuilt_arms[ak] = {
                "natural_stop_count": sc_i,
                "first_answer_count": fac_i,
                "self_terminated_count": stc_i,
                "total_generated_tokens": int(arm_tot_tok),
                "natural_stop_pct": 100.0 * float(sc_i) / float(n_it),
                "first_answer_pct": 100.0 * float(fac_i) / float(n_it),
                "self_terminated_pct": 100.0 * float(stc_i) / float(n_it),
            }

        inv = cell_doc.get("invariants")
        if not isinstance(inv, Mapping):
            return None
        arm_for_inv = {
            "orig_00": "orig_00",
            "dist_11": "distilled_11",
            "c1_h0": "cpd_distilled_content_orig_hazard_10",
            "c0_h1": "reverse_orig_content_distilled_hazard_01",
        }
        prov_bsz = expected_prov.get("batch_size")
        bsz_raw = int(prov_bsz) if (type(prov_bsz) is int and int(prov_bsz) > 0) else int(expected_batch_size)
        bsz_eff = min(max(1, bsz_raw), n_it)
        n_batches = (n_it + bsz_eff - 1) // bsz_eff
        tail_bsz = n_it - (n_batches - 1) * bsz_eff
        max_tok_prov = expected_prov.get("max_new_tokens")
        max_tok_cap = int(max_tok_prov) if (type(max_tok_prov) is int and int(max_tok_prov) > 0) else int(expected_max_new_tokens)
        if max_tok_cap <= 0:
            return None
        req_inv = ["orig_00", "dist_11", "c1_h0"] + (["c0_h1"] if require_reverse_swap else [])
        for ik in req_inv:
            id_d = inv.get(ik)
            if not isinstance(id_d, Mapping):
                return None
            kl_c = float(id_d.get("cpd_max_kl_content", float("nan")))
            p_err = float(id_d.get("cpd_max_prob_norm_error", float("nan")))
            h_err = float(id_d.get("cpd_max_hazard_adoption_error", float("nan")))
            d_steps_raw = id_d.get("decode_steps")
            tot_tok_raw = id_d.get("total_generated_tokens")
            if type(d_steps_raw) is not int or type(tot_tok_raw) is not int:
                return None
            d_steps_i = int(d_steps_raw)
            tot_tok_i = int(tot_tok_raw)
            # Exact tail-aware batch-loop feasibility (`Astra R6 P1-01` & `Astra R7 P1-03`):
            # `J <= D <= J*L` and `N + D - J <= T <= min(N*L, B*D - (B - R)*max(1, D - (J - 1)*L))`!
            min_tail_steps = max(1, d_steps_i - (n_batches - 1) * max_tok_cap)
            max_feasible_tok = min(n_it * max_tok_cap, bsz_eff * d_steps_i - (bsz_eff - tail_bsz) * min_tail_steps)
            if not (
                math.isfinite(kl_c)
                and math.isfinite(p_err)
                and math.isfinite(h_err)
                and n_batches <= d_steps_i <= n_batches * max_tok_cap
                and (n_it + d_steps_i - n_batches) <= tot_tok_i <= max_feasible_tok
                and 0.0 <= kl_c <= 1e-4
                and 0.0 <= p_err <= 1e-4
                and 0.0 <= h_err <= 1e-4
            ):
                return None
            ak_match = arm_for_inv[ik]
            if rebuilt_arms[ak_match]["total_generated_tokens"] != tot_tok_i:
                return None
            if ik in ("orig_00", "dist_11"):
                # Require exact `int` full-trajectory (`n_it` prompts & `tot_tok_i` tokens) inline self-swap coverage (`Astra R5/R6 P1-01`)
                chk_p = id_d.get("inline_self_swap_checked_prompts")
                chk_t = id_d.get("inline_self_swap_checked_tokens")
                chk_m = id_d.get("inline_self_swap_mismatches")
                if (
                    type(chk_p) is not int
                    or type(chk_t) is not int
                    or type(chk_m) is not int
                    or int(chk_p) != n_it
                    or int(chk_t) != tot_tok_i
                    or int(chk_m) != 0
                ):
                    return None

        c00 = rebuilt_arms["orig_00"]["natural_stop_count"]
        c10 = rebuilt_arms["cpd_distilled_content_orig_hazard_10"]["natural_stop_count"]
        c11 = rebuilt_arms["distilled_11"]["natural_stop_count"]
        lost_cnt = c00 - c11
        rec_cnt = c10 - c11

        min_pp = float(min_evaluable_stopping_loss_pp)
        if math.isclose(min_pp, 1.0, abs_tol=1e-12):
            is_eval = bool(100 * lost_cnt >= n_it)
        else:
            is_eval = bool(100.0 * float(lost_cnt) >= min_pp * float(n_it) - 1e-9)

        rec_frac: Optional[float] = (float(rec_cnt) / float(lost_cnt)) if (is_eval and lost_cnt > 0) else (1.0 if (is_eval and lost_cnt == 0 and rec_cnt >= 0) else None)
        rec_50: Optional[bool] = bool(2 * rec_cnt >= lost_cnt) if is_eval else None
        na_non_harm = bool(100 * (c11 - c10) <= n_it)

        recomputed = dict(cell_doc)
        for ak, av in rebuilt_arms.items():
            recomputed[ak] = av
        if require_reverse_swap and "reverse_orig_content_distilled_hazard_01" in rebuilt_arms:
            recomputed["factorial_2x2_natural_stop_pct"] = summarize_2x2_cpd_factorial(
                y_00_orig=rebuilt_arms["orig_00"]["natural_stop_pct"],
                y_10_distilled_content_orig_hazard=rebuilt_arms["cpd_distilled_content_orig_hazard_10"]["natural_stop_pct"],
                y_01_orig_content_distilled_hazard=rebuilt_arms["reverse_orig_content_distilled_hazard_01"]["natural_stop_pct"],
                y_11_distilled=rebuilt_arms["distilled_11"]["natural_stop_pct"],
            )
            recomputed["factorial_2x2_self_terminated_pct"] = summarize_2x2_cpd_factorial(
                y_00_orig=rebuilt_arms["orig_00"]["self_terminated_pct"],
                y_10_distilled_content_orig_hazard=rebuilt_arms["cpd_distilled_content_orig_hazard_10"]["self_terminated_pct"],
                y_01_orig_content_distilled_hazard=rebuilt_arms["reverse_orig_content_distilled_hazard_01"]["self_terminated_pct"],
                y_11_distilled=rebuilt_arms["distilled_11"]["self_terminated_pct"],
            )
        recomputed["cell_status"] = "EVALUABLE" if is_eval else "NOT_APPLICABLE"
        recomputed["lost_stopping_count"] = lost_cnt
        recomputed["recovered_stopping_count"] = rec_cnt
        recomputed["lost_stopping_pp"] = 100.0 * float(lost_cnt) / float(n_it)
        recomputed["recovered_stopping_pp"] = 100.0 * float(rec_cnt) / float(n_it)
        recomputed["recovered_stopping_fraction"] = rec_frac
        recomputed["recovers_at_least_50pct"] = rec_50
        recomputed["not_applicable_non_harm_ok"] = na_non_harm
        return recomputed
    except Exception:
        return None


@torch.no_grad()
def run_cpd_6x2_existing_adapters(
    *,
    work_dir: Path,
    adapter_specs: Sequence[Mapping[str, Any]],
    default_base_model_path: str | Path,
    gsm8k_items: Sequence[Mapping[str, Any]],
    heldout_math_items: Sequence[Mapping[str, Any]],
    max_new_tokens: int = 2048,
    batch_size: int = 16,
    self_swap_check_count: int = 8,
    run_reverse_swap: bool = True,
    min_evaluable_stopping_loss_pp: float = 1.0,
) -> Dict[str, Any]:
    """
    Execute `Addendum 4C §2 Gate G1` + `Addendum 4C.1 §3` (`CPD-6x2`, replacing tautological `Demo-0`):
      - Rejects duplicate `adapter_id` or duplicate adapter weights SHA-256 (`Astra P0-06`).
      - Verifies step-by-step exact self-swap greedy argmax across 100% of full `Orig` and `Distilled` trajectories
        (via `generate_cpd_hazard_swap_completions` inline assertion) PLUS standalone `verify_cpd_self_swap_exact_greedy_parity`
        on both `Orig` and `Distilled` (`Astra P1-05`).
      - Persists per-`(adapter_id, dataset)` checkpoint JSON atomically so Colab disconnects resume cleanly (`Opus P2-2`).
      - Marks cells with `< min_evaluable_stopping_loss_pp` (`1.0 pp`) stopping loss as `NOT_APPLICABLE`
        (`recovered_stopping_fraction = None`), never counting zero loss as recovered (`Opus P1-5` & `Astra P0-06`),
        and binds `gate_g1_go` strictly to the formal `6 x (1319 + 1600) @ 2048` 4-cell factorial protocol!
    """
    import shutil
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .eval_harness import compute_model_dir_weights_sha256

    if not adapter_specs:
        raise ValueError("adapter_specs must contain at least 1 adapter entry for CPD evaluation.")
    if not gsm8k_items or not heldout_math_items:
        raise ValueError("Both gsm8k_items and heldout_math_items must be non-empty for CPD-6x2.")

    gsm_ids = [str(it.get("id", "")).strip() for it in gsm8k_items]
    held_ids = [str(it.get("id", "")).strip() for it in heldout_math_items]
    if any(not x for x in gsm_ids) or len(set(gsm_ids)) != len(gsm_ids):
        raise ValueError("Duplicate or empty item `id` in gsm8k_items prohibited in CPD-6x2 (`Astra R2 P0-03`)!")
    if any(not x for x in held_ids) or len(set(held_ids)) != len(held_ids):
        raise ValueError("Duplicate or empty item `id` in heldout_math_items prohibited in CPD-6x2 (`Astra R2 P0-03`)!")

    seen_aids: Set[str] = set()
    seen_w_shas: Set[str] = set()
    adapter_w_shas: Dict[str, str] = {}
    adapter_cfg_shas: Dict[str, str] = {}
    base_w_shas_by_aid: Dict[str, str] = {}
    base_sha_memo: Dict[Path, str] = {}
    bundle_run_id_verified_by_aid: Dict[str, bool] = {}
    formal_qwen3_cfg_verified_by_aid: Dict[str, bool] = {}
    pending_lora_bijections: List[Tuple[Path, Path]] = []
    for sp in adapter_specs:
        aid = str(sp["adapter_id"]).strip()
        if not aid or aid in seen_aids:
            raise ValueError(f"Duplicate or empty adapter_id {aid!r} prohibited in CPD-6x2 (`Astra P0-06`)!")
        seen_aids.add(aid)
        ap = Path(str(sp["adapter_path"]))
        bp = Path(str(sp.get("base_model_path") or default_base_model_path))
        if not _verify_base_model_dir_matches_aid_scale(bp, aid):
            raise ValueError(
                f"Base model path {bp} scale/config does not match adapter_id={aid!r} (`Astra R5/R6 P0-01`)!"
            )
        formal_qwen3_cfg_verified_by_aid[aid] = _verify_base_model_dir_matches_aid_scale(
            bp, aid, require_formal_qwen3_config=True
        )
        if ap.is_dir() and ((ap / "adapter_meta.json").is_file() or (ap / "TRAIN_DONE.json").is_file()):
            if not _verify_bundle_internal_run_id_and_base_family(ap, aid, actual_base_path=bp):
                raise ValueError(
                    f"Adapter directory {ap} internal `run_id` / `weights_file` / `student_model` family in adapter_meta.json "
                    f"does not match adapter_id={aid!r} (`Opus R3 P2-2` & `Astra R4 P0-02 / R5 P0-01`)!"
                )
            bundle_run_id_verified_by_aid[aid] = True
        else:
            bundle_run_id_verified_by_aid[aid] = False
        ap_files = _resolve_exact_loaded_weight_files(ap)
        w_sha = compute_pure_weight_tensors_sha256(ap)
        if w_sha in seen_w_shas:
            raise ValueError(
                f"Duplicate pure adapter weight tensors SHA-256 ({w_sha}) across distinct adapter_ids prohibited (`Astra R2 P0-03 / R3 P0-04`)!"
            )
        seen_w_shas.add(w_sha)
        adapter_w_shas[aid] = w_sha
        if _is_lora_adapter_artifact(ap, ap_files):
            pending_lora_bijections.append((ap, bp))
        bp_key = bp.resolve(strict=False)
        if bp_key not in base_sha_memo:
            base_sha_memo[bp_key] = compute_pure_weight_tensors_sha256(bp)
        base_w_shas_by_aid[aid] = base_sha_memo[bp_key]

    # Enforce strict LoRA key/shape/rank bijection AND scaling/config authentication BEFORE any cell cache reuse (`Astra R6/R7`)!
    for ap_b, bp_b in pending_lora_bijections:
        verify_lora_adapter_bijection_against_base(ap_b, bp_b)
    for sp in adapter_specs:
        aid_c = str(sp["adapter_id"]).strip()
        adapter_cfg_shas[aid_c] = compute_authenticated_cpd_adapter_config_sha256(sp["adapter_path"], aid_c)

    w_dir = assert_not_dev_shm_path(work_dir, "CPD-6x2 work_dir")
    tmp_d = assert_not_dev_shm_path(w_dir / "tmp", "CPD-6x2 tmp_dir")
    cells_d = assert_not_dev_shm_path(w_dir / "cpd_6x2_cells", "CPD-6x2 cells_dir")
    tmp_d.mkdir(parents=True, exist_ok=True)
    cells_d.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    datasets_cfg: Tuple[Tuple[str, Literal["gsm8k", "math500"], List[Dict[str, Any]]], ...] = (
        ("gsm8k", "gsm8k", [dict(x) for x in gsm8k_items]),
        ("math_heldout_1600", "math500", [dict(x) for x in heldout_math_items]),
    )
    ds_digests = {
        ds_k: hashlib.sha256(json.dumps(ds_list, sort_keys=True).encode("utf-8")).hexdigest()
        for ds_k, _, ds_list in datasets_cfg
    }

    orig_baseline_cache: Dict[Tuple[str, str, Tuple[int, ...]], Dict[str, Any]] = {}
    adapter_reports: Dict[str, Any] = {}

    for idx_a, spec in enumerate(adapter_specs):
        aid = str(spec["adapter_id"]).strip()
        a_path = str(spec["adapter_path"])
        b_path = str(spec.get("base_model_path") or default_base_model_path)
        b_w_sha = base_w_shas_by_aid[aid]

        tok = AutoTokenizer.from_pretrained(b_path, local_files_only=Path(b_path).exists())
        base_eos_set = collect_model_eos_ids_permissive(b_path, tok)
        ad_eos_set = (
            collect_model_eos_ids_permissive(a_path, tok)
            if Path(a_path).is_dir() and (Path(a_path) / "config.json").is_file()
            else base_eos_set
        )
        union_stops = resolve_union_stop_ids(base_eos_set, ad_eos_set)
        union_stop_set = set(int(x) for x in union_stops)

        orig_m: Optional[torch.nn.Module] = None
        dist_m: Optional[torch.nn.Module] = None
        peft_cleanup: Optional[Path] = None

        try:
            per_ds: Dict[str, Any] = {}
            for ds_key, bench_kind, ds_items in datasets_cfg:
                cell_prov = {
                    "adapter_id": aid,
                    "adapter_weights_sha256": adapter_w_shas[aid],
                    "adapter_config_sha256": adapter_cfg_shas[aid],
                    "base_weights_sha256": b_w_sha,
                    "dataset_key": ds_key,
                    "dataset_sha256": ds_digests[ds_key],
                    "union_stop_ids": list(union_stops),
                    "max_new_tokens": int(max_new_tokens),
                    "batch_size": int(batch_size),
                    "run_reverse_swap": bool(run_reverse_swap),
                    "min_evaluable_stopping_loss_pp": float(min_evaluable_stopping_loss_pp),
                }
                cell_p = cells_d / f"cpd_cell_{aid}__{ds_key}.json"
                if cell_p.is_file():
                    cached_raw = json.loads(cell_p.read_text(encoding="utf-8"))
                    validated_cached = _validate_and_recompute_cpd_cell(
                        cached_raw,
                        expected_prov=cell_prov,
                        expected_n_items=len(ds_items),
                        require_reverse_swap=bool(run_reverse_swap),
                        min_evaluable_stopping_loss_pp=float(min_evaluable_stopping_loss_pp),
                        expected_min_checked_prompts=int(self_swap_check_count),
                    )
                    if validated_cached is not None:
                        per_ds[ds_key] = validated_cached
                        continue

                if orig_m is None or dist_m is None:
                    orig_m = AutoModelForCausalLM.from_pretrained(
                        b_path, torch_dtype=dt, local_files_only=Path(b_path).exists()
                    ).to(dev).eval()
                    dist_m, peft_cleanup = _load_distilled_model_from_bundle_or_peft(
                        base_model_path=b_path,
                        adapter_or_model_path=a_path,
                        dtype=dt,
                        device=dev,
                        work_tmp_dir=tmp_d,
                        tag=f"{idx_a}_{aid}",
                    )

                prompts, _ = build_true_stop_disabled_prompts(bench_kind, ds_items, tokenizer=tok, use_concise_boxed_math=False)
                n_chk = min(max(1, int(self_swap_check_count)), len(prompts))
                parity_dist = verify_cpd_self_swap_exact_greedy_parity(
                    model=dist_m,
                    tokenizer=tok,
                    prompts=prompts[:n_chk],
                    stop_token_ids=union_stops,
                    max_new_tokens=min(int(max_new_tokens), 128),
                    batch_size=min(int(batch_size), n_chk),
                    add_special_tokens=False,
                )
                parity_orig = verify_cpd_self_swap_exact_greedy_parity(
                    model=orig_m,
                    tokenizer=tok,
                    prompts=prompts[:n_chk],
                    stop_token_ids=union_stops,
                    max_new_tokens=min(int(max_new_tokens), 128),
                    batch_size=min(int(batch_size), n_chk),
                    add_special_tokens=False,
                )

                cache_k = (b_path, ds_key, tuple(union_stops))
                if cache_k not in orig_baseline_cache:
                    g00, d00 = generate_cpd_hazard_swap_completions(
                        content_model=orig_m,
                        hazard_model=orig_m,
                        tokenizer=tok,
                        prompts=prompts,
                        stop_token_ids=union_stops,
                        max_new_tokens=int(max_new_tokens),
                        batch_size=int(batch_size),
                        add_special_tokens=False,
                    )
                    s00, r00 = score_termination_intervention_records(
                        bench_kind, ds_items, g00, eos_id_set=union_stop_set, max_new_tokens=int(max_new_tokens), tokenizer=tok
                    )
                    orig_baseline_cache[cache_k] = {
                        "summary": s00,
                        "recs": r00,
                        "diag": d00,
                        "tot_tok": sum(int(o["num_tokens"]) for o in g00),
                    }

                s00 = orig_baseline_cache[cache_k]["summary"]
                r00 = orig_baseline_cache[cache_k]["recs"]
                d00 = orig_baseline_cache[cache_k]["diag"]
                t00 = int(orig_baseline_cache[cache_k]["tot_tok"])

                g11, d11 = generate_cpd_hazard_swap_completions(
                    content_model=dist_m,
                    hazard_model=dist_m,
                    tokenizer=tok,
                    prompts=prompts,
                    stop_token_ids=union_stops,
                    max_new_tokens=int(max_new_tokens),
                    batch_size=int(batch_size),
                    add_special_tokens=False,
                )
                s11, r11 = score_termination_intervention_records(
                    bench_kind, ds_items, g11, eos_id_set=union_stop_set, max_new_tokens=int(max_new_tokens), tokenizer=tok
                )

                g10, d10 = generate_cpd_hazard_swap_completions(
                    content_model=dist_m,
                    hazard_model=orig_m,
                    tokenizer=tok,
                    prompts=prompts,
                    stop_token_ids=union_stops,
                    max_new_tokens=int(max_new_tokens),
                    batch_size=int(batch_size),
                    add_special_tokens=False,
                )
                s10, r10 = score_termination_intervention_records(
                    bench_kind, ds_items, g10, eos_id_set=union_stop_set, max_new_tokens=int(max_new_tokens), tokenizer=tok
                )

                s01: Optional[Dict[str, Any]] = None
                r01: Optional[List[Dict[str, Any]]] = None
                d01: Optional[Dict[str, float]] = None
                if run_reverse_swap:
                    g01, d01 = generate_cpd_hazard_swap_completions(
                        content_model=orig_m,
                        hazard_model=dist_m,
                        tokenizer=tok,
                        prompts=prompts,
                        stop_token_ids=union_stops,
                        max_new_tokens=int(max_new_tokens),
                        batch_size=int(batch_size),
                        add_special_tokens=False,
                    )
                    s01, r01 = score_termination_intervention_records(
                        bench_kind, ds_items, g01, eos_id_set=union_stop_set, max_new_tokens=int(max_new_tokens), tokenizer=tok
                    )

                def _arm_metrics_dict(s_doc: Mapping[str, Any], recs_l: Sequence[Mapping[str, Any]], tot_tok: int) -> Dict[str, Any]:
                    st_key = "natural_eos_before_next_question" if (recs_l and "natural_eos_before_next_question" in recs_l[0]) else "final_natural_eos"
                    return {
                        "natural_stop_count": sum(1 for r in recs_l if bool(r.get(st_key))),
                        "first_answer_count": sum(1 for r in recs_l if bool(r.get("first_answer_correct"))),
                        "self_terminated_count": sum(1 for r in recs_l if bool(r.get("self_terminated_correct"))),
                        "total_generated_tokens": int(tot_tok),
                        "natural_stop_pct": 100.0 * float(s_doc.get("natural_eos_before_next_question_rate", s_doc.get("final_natural_eos_rate", 0.0))),
                        "first_answer_pct": 100.0 * float(s_doc["first_answer_accuracy"]),
                        "self_terminated_pct": 100.0 * float(s_doc["self_terminated_accuracy"]),
                    }

                m00 = _arm_metrics_dict(s00, r00, t00)
                m10 = _arm_metrics_dict(s10, r10, sum(int(o["num_tokens"]) for o in g10))
                m11 = _arm_metrics_dict(s11, r11, sum(int(o["num_tokens"]) for o in g11))

                ds_entry_raw: Dict[str, Any] = {
                    "cell_provenance": cell_prov,
                    "n_items": len(ds_items),
                    "self_swap_exact_parity": {"orig": parity_orig, "distilled": parity_dist},
                    "orig_00": m00,
                    "cpd_distilled_content_orig_hazard_10": m10,
                    "distilled_11": m11,
                    "invariants": {"orig_00": d00, "dist_11": d11, "c1_h0": d10},
                }
                if s01 is not None and r01 is not None and d01 is not None:
                    m01 = _arm_metrics_dict(s01, r01, sum(int(o["num_tokens"]) for o in g01))
                    ds_entry_raw["reverse_orig_content_distilled_hazard_01"] = m01
                    ds_entry_raw["factorial_2x2_natural_stop_pct"] = summarize_2x2_cpd_factorial(
                        y_00_orig=float(m00["natural_stop_pct"]),
                        y_10_distilled_content_orig_hazard=float(m10["natural_stop_pct"]),
                        y_01_orig_content_distilled_hazard=float(m01["natural_stop_pct"]),
                        y_11_distilled=float(m11["natural_stop_pct"]),
                    )
                    ds_entry_raw["factorial_2x2_self_terminated_pct"] = summarize_2x2_cpd_factorial(
                        y_00_orig=float(m00["self_terminated_pct"]),
                        y_10_distilled_content_orig_hazard=float(m10["self_terminated_pct"]),
                        y_01_orig_content_distilled_hazard=float(m01["self_terminated_pct"]),
                        y_11_distilled=float(m11["self_terminated_pct"]),
                    )
                    ds_entry_raw["invariants"]["c0_h1"] = d01
                ds_entry = _validate_and_recompute_cpd_cell(
                    ds_entry_raw,
                    expected_prov=cell_prov,
                    expected_n_items=len(ds_items),
                    require_reverse_swap=bool(run_reverse_swap),
                    min_evaluable_stopping_loss_pp=float(min_evaluable_stopping_loss_pp),
                    expected_min_checked_prompts=int(self_swap_check_count),
                )
                if ds_entry is None:
                    raise RuntimeError(f"CPD-6x2 post-cell validation failed on ({aid}, {ds_key})!")
                write_strict_acceptance_json(cell_p, ds_entry)
                per_ds[ds_key] = ds_entry

            adapter_reports[aid] = {
                "base_model_path": b_path,
                "adapter_path": a_path,
                "adapter_weights_sha256": adapter_w_shas[aid],
                "union_stop_ids": list(union_stops),
                "datasets": per_ds,
            }
        finally:
            del dist_m, orig_m
            if peft_cleanup is not None:
                shutil.rmtree(peft_cleanup, ignore_errors=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    base_shas_1p7b = {sha for aid, sha in base_w_shas_by_aid.items() if "qwen3_1p7b" in aid}
    base_shas_4b = {sha for aid, sha in base_w_shas_by_aid.items() if "qwen3_4b" in aid}
    formal_6x2 = (
        len(adapter_specs) == 6
        and seen_aids == set(CANONICAL_G1_SIX_ADAPTER_IDS)
        and all(bundle_run_id_verified_by_aid.values())
        and all(formal_qwen3_cfg_verified_by_aid.values())
        and len(base_shas_1p7b) == 1
        and len(base_shas_4b) == 1
        and (base_shas_1p7b != base_shas_4b)
        and len(seen_w_shas) == 6
        and len(set(gsm_ids)) == 1319
        and len(set(held_ids)) == 1600
        and int(max_new_tokens) == 2048
        and bool(run_reverse_swap)
        and math.isclose(float(min_evaluable_stopping_loss_pp), 1.0, abs_tol=1e-12)
    )
    heldout_evaluable = sum(1 for a in adapter_reports.values() if a["datasets"]["math_heldout_1600"]["cell_status"] == "EVALUABLE")
    heldout_passed = sum(1 for a in adapter_reports.values() if a["datasets"]["math_heldout_1600"]["recovers_at_least_50pct"] is True)
    gsm8k_evaluable = sum(1 for a in adapter_reports.values() if a["datasets"]["gsm8k"]["cell_status"] == "EVALUABLE")
    gsm8k_passed = sum(1 for a in adapter_reports.values() if a["datasets"]["gsm8k"]["recovers_at_least_50pct"] is True)
    both_evaluable_and_passed = sum(
        1
        for a in adapter_reports.values()
        if (
            a["datasets"]["gsm8k"]["recovers_at_least_50pct"] is True
            and a["datasets"]["math_heldout_1600"]["recovers_at_least_50pct"] is True
        )
    )
    all_na_non_harm_ok = all(
        (ds_d["cell_status"] == "EVALUABLE") or bool(ds_d["not_applicable_non_harm_ok"])
        for a in adapter_reports.values()
        for ds_d in a["datasets"].values()
    )
    gsm_req = max(2, int(math.ceil((2.0 / 3.0) * gsm8k_evaluable)))
    gate_g1_go = bool(
        formal_6x2
        and heldout_passed >= 4
        and gsm8k_evaluable >= 2
        and gsm8k_passed >= gsm_req
        and all_na_non_harm_ok
    )

    report = {
        "gate": "Addendum_4C1_Gate_G1_CPD_6x2",
        "max_new_tokens": int(max_new_tokens),
        "min_evaluable_stopping_loss_pp": float(min_evaluable_stopping_loss_pp),
        "num_adapters_evaluated": len(adapter_specs),
        "formal_6x2_protocol_complete": formal_6x2,
        "heldout1600_evaluable_adapters": heldout_evaluable,
        "heldout1600_recovering_50pct_adapters": heldout_passed,
        "gsm8k_evaluable_adapters": gsm8k_evaluable,
        "gsm8k_recovering_50pct_adapters": gsm8k_passed,
        "adapters_evaluable_and_recovering_50pct_on_both": both_evaluable_and_passed,
        "all_not_applicable_cells_non_harm": all_na_non_harm_ok,
        "gate_g1_go": gate_g1_go,
        "adapters": adapter_reports,
    }
    write_strict_acceptance_json(w_dir / "cpd_6x2_gate_g1_report.json", report)
    return report


# ==============================================================================
# Addendum 4C Gate G2: Full-Protocol `625-Step 1.7B HCD` Gatekeeper (`k=0.5, 3 seeds`)
# ==============================================================================

# All 6 measured `Step 2 shard_0` (`s31001`) zero-training `K_chat` LoRA-scaling doses `(lambda, first_ans_pct, self_term_pct)`
# on `MATH-Heldout-1600` (`plain_4shot_eos_only`, `2,048` tokens), including `lambda = 0.75` (`Opus P1-3` & `Astra P1-04` fix!).
DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT: Tuple[Tuple[float, float, float], ...] = (
    (0.00, 44.8750, 42.7500),
    (0.25, 46.8750, 43.6250),
    (0.50, 50.5625, 35.6250),
    (0.75, 58.7500, 23.3125),
    (1.00, 62.8125, 27.8750),
    (1.25, 62.5000, 29.5000),
)


def build_hcd_625_full_protocol_specs(
    *,
    model_tag: str = "qwen3_1p7b",
    seeds: Sequence[int] = (31001, 31002, 31003),
    include_competitors_and_simpleopd_sweep: bool = False,
) -> List[Demo3HcdArmSpec]:
    """
    Build `Addendum 4C §2 Gate G2` 625-step (`kd_ratio=0.5`) confirmatory specs:
      - Core 3-seed gatekeeper: `HCD-SKL-chat` (`prefix_align=True, stop_mode='keep'`) and
        `HCD-SKL-bare` (`prefix_align=False, stop_mode='keep'`) across all `seeds` (`31001..31003`).
      - Optional Phase-2 competitor & SimpleOPD `{0.1, 0.25, 0.5, 1.0}` reference-KL sweep (`Wave-5 §1.1, §1.2`).
    """
    if len({int(s) for s in seeds}) != len(seeds) or len(seeds) < 1:
        raise ValueError(f"Duplicate or empty seeds prohibited in build_hcd_625_full_protocol_specs (`Astra P0-03`): {seeds!r}")
    specs: List[Demo3HcdArmSpec] = []
    for sd in seeds:
        specs.append(
            Demo3HcdArmSpec(
                arm_code="HCD_SKL_chat_keep",
                run_id=f"g2_{model_tag}_hcd_skl_chat_keep_k0p5_r8_lr2e-05_s{sd}",
                plain_description="625-step HCD-SKL with chat-aligned teacher content + Orig stop-hazard anchor (k=0.5)",
                arm_mode="hcd",
                content_objective="skl",
                stop_mode="keep",
                mu_stop=1.0,
                remap_teacher_eos=True,
                teacher_chat_prefix_align=True,
            )
        )
        specs.append(
            Demo3HcdArmSpec(
                arm_code="HCD_SKL_bare_keep",
                run_id=f"g2_{model_tag}_hcd_skl_bare_keep_k0p5_r8_lr2e-05_s{sd}",
                plain_description="625-step HCD-SKL with bare-prompt teacher content + Orig stop-hazard anchor (k=0.5)",
                arm_mode="hcd",
                content_objective="skl",
                stop_mode="keep",
                mu_stop=1.0,
                remap_teacher_eos=True,
                teacher_chat_prefix_align=False,
            )
        )

    if include_competitors_and_simpleopd_sweep:
        sd0 = int(seeds[0])
        specs.extend(
            [
                Demo3HcdArmSpec(
                    arm_code="HCD_RKL_chat_keep",
                    run_id=f"g2_{model_tag}_hcd_rkl_chat_keep_k0p5_r8_lr2e-05_s{sd0}",
                    plain_description="625-step HCD-RKL matched to off-policy SimpleOPD RKL content objective (Wave-5 §1.1)",
                    arm_mode="hcd",
                    content_objective="rkl",
                    stop_mode="keep",
                    mu_stop=1.0,
                    remap_teacher_eos=True,
                    teacher_chat_prefix_align=True,
                ),
                Demo3HcdArmSpec(
                    arm_code="GKD_JSD0p1_chat",
                    run_id=f"g2_{model_tag}_gkd_jsd0p1_chat_k0p5_r8_lr2e-05_s{sd0}",
                    plain_description="625-step GKD-JSD(0.1) fixed-mixture JSD baseline (Addendum 4C Erratum E3)",
                    arm_mode="jsd_0p1",
                    content_objective="jsd",
                    stop_mode="free",
                    mu_stop=0.0,
                    remap_teacher_eos=True,
                    teacher_chat_prefix_align=True,
                ),
                Demo3HcdArmSpec(
                    arm_code="Standard_FKL_chat",
                    run_id=f"g2_{model_tag}_standard_fkl_chat_k0p5_r8_lr2e-05_s{sd0}",
                    plain_description="625-step pure FKL full-vocab control (k=0.5)",
                    arm_mode="standard_kd",
                    content_objective="fkl",
                    stop_mode="free",
                    mu_stop=0.0,
                    remap_teacher_eos=True,
                    teacher_chat_prefix_align=True,
                ),
                Demo3HcdArmSpec(
                    arm_code="Standard_RKL_chat",
                    run_id=f"g2_{model_tag}_standard_rkl_chat_k0p5_r8_lr2e-05_s{sd0}",
                    plain_description="625-step pure RKL full-vocab control (k=0.5)",
                    arm_mode="standard_kd",
                    content_objective="rkl",
                    stop_mode="free",
                    mu_stop=0.0,
                    remap_teacher_eos=True,
                    teacher_chat_prefix_align=True,
                ),
            ]
        )
        for coef in (0.1, 0.25, 0.5, 1.0):
            c_tag = str(coef).replace(".", "p")
            specs.append(
                Demo3HcdArmSpec(
                    arm_code=f"SimpleOPD_Reimpl_KL{c_tag}",
                    run_id=f"g2_{model_tag}_simpleopd_reimpl_kl{c_tag}_k0p5_r8_lr2e-05_s{sd0}",
                    plain_description=f"625-step off-policy SimpleOPD re-implementation with kl_orig_coef={coef}",
                    arm_mode="simpleopd_mask_kl",
                    content_objective="rkl",
                    stop_mode="free",
                    mu_stop=0.0,
                    remap_teacher_eos=True,
                    teacher_chat_prefix_align=True,
                    kl_orig_coef=coef,
                )
            )
    return specs


def run_hcd_625_full_gatekeeper(
    *,
    work_dir: Path,
    student_model_path: str | Path,
    teacher_model_path: str | Path,
    dataset_jsonl: Path,
    probe_jsonl: Path,
    heldout_questions_jsonl: Path,
    heldout_answers_jsonl: Path,
    dataset_tag: str = "qwen3_8b_step2_teacher_t",
    probe_tag: str = "qwen3_probe",
    max_steps: int = 625,
    kd_ratio: float = 0.5,
    per_device_batch_size: int = 4,
    grad_accum_steps: int = 4,
    lora_rank: int = 8,
    learning_rate: float = 2e-5,
    seeds: Sequence[int] = (31001, 31002, 31003),
    include_competitors_and_simpleopd_sweep: bool = False,
    max_parallel_streams: int = 2,
    lora_scaling_pareto_points: Sequence[Tuple[float, ...]] = DEFAULT_STEP2_KCHAT_LORA_SCALING_PARETO_PCT,
    train_timeout_sec: int = 21600,
    eval_timeout_sec: int = 14400,
) -> Dict[str, Any]:
    """
    Execute `Addendum 4C §2 Gate G2` (`Opus §2 Demo-3 GO` & `§5 Step 2`):
      1. Runs automated `+/- 4.0 nat` teacher stop-logit perturbation invariance check (`<= 1e-5`).
      2. Trains 625-step (`kd_ratio=0.5`, `eff_bsz=16`, cosine warmup) `HCD` arms via locked `train_kd.py`
         (`python -m neo_modern.hcd -- ...`) at 2 concurrent streams on Colab `96GB`.
      3. Merges bundles and evaluates **full `1,319 GSM8K` + `1,600 Heldout-MATH` (`2,048` tokens)** via
         `run_dual_vllm_checkpoint_eval_queue` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
      4. Compares 3-seed `Heldout-1600` (`plain_4shot_eos_only`) self-terminated & first-answer accuracy against
         `>= 32.9%` (`K_chat + 5.0 pp`), `>= 60.5%`, and the zero-training `K_chat` LoRA-scaling Pareto curve.
    """
    import shutil

    from .eval_harness import compute_model_dir_weights_sha256
    from .hcd import (
        _collect_eos_ids_from_local_or_hub,
        compute_tokenizer_files_sha256,
        ensure_transformers_pretrained_config_dtype_property,
        verify_bundle_adapter_meta_for_merge,
    )
    from .orchestrator import ExperimentSpec, compute_spec_hash
    from .train_kd import merge_saved_bundle_to_export_dir

    ensure_transformers_pretrained_config_dtype_property()
    w_dir = assert_not_dev_shm_path(work_dir, "Gate G2 work_dir")
    ds_p = assert_not_dev_shm_path(dataset_jsonl, "dataset_jsonl")
    pr_p = assert_not_dev_shm_path(probe_jsonl, "probe_jsonl")
    hq_p = assert_not_dev_shm_path(heldout_questions_jsonl, "heldout_questions_jsonl")
    ha_p = assert_not_dev_shm_path(heldout_answers_jsonl, "heldout_answers_jsonl")

    stu_w_sha = compute_model_dir_weights_sha256(Path(student_model_path))
    tea_w_sha = compute_model_dir_weights_sha256(Path(teacher_model_path))
    stu_tok_sha = compute_tokenizer_files_sha256(Path(student_model_path))
    tea_tok_sha = compute_tokenizer_files_sha256(Path(teacher_model_path))
    exp_union_stops = resolve_union_stop_ids(
        _collect_eos_ids_from_local_or_hub(str(student_model_path)),
        _collect_eos_ids_from_local_or_hub(str(teacher_model_path)),
    )
    expected_held_ids = [
        str(json.loads(ln)["id"]) for ln in hq_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    invariance_rep = verify_teacher_stop_logit_perturbation_invariance(delta_nats=4.0, kd_ratio=float(kd_ratio))

    arm_specs = build_hcd_625_full_protocol_specs(
        seeds=seeds,
        include_competitors_and_simpleopd_sweep=include_competitors_and_simpleopd_sweep,
    )
    runs_root = w_dir / "g2_runs_625"
    eval_root = w_dir / "g2_audit_results"
    merged_root = w_dir / "g2_merged_tmp"
    for d in (runs_root, eval_root, merged_root):
        d.mkdir(parents=True, exist_ok=True)

    train_tasks: List[Dict[str, Any]] = []
    for arm in arm_specs:
        m_seed = re.search(r"_s([0-9]+)$", arm.run_id)
        sd_val = int(m_seed.group(1)) if m_seed else int(seeds[0])
        exp_sp = ExperimentSpec(
            run_id=arm.run_id,
            tier="tier1",
            stage="stage2_hcd_gate_g2",
            batch_group="G2_HCD_625",
            dataset_tag=dataset_tag,
            probe_tag=probe_tag,
            teacher_model=str(teacher_model_path),
            student_model=str(student_model_path),
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=int(lora_rank),
            ref_rank=64,
            ref_scaling=2.0,
            learning_rate=float(learning_rate),
            objective="skl" if arm.content_objective == "jsd" else arm.content_objective,
            kd_ratio=float(kd_ratio),
            skew_beta=0.1,
            cutoff_len=4096,
            seed=sd_val,
            max_steps=int(max_steps),
            num_epochs=1.0,
            eos_kd_mode="masked",
            teacher_chat_prefix_align=bool(arm.teacher_chat_prefix_align),
            remap_teacher_eos=bool(arm.remap_teacher_eos),
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
        )
        exp_sp.spec_hash = compute_spec_hash(exp_sp)
        train_tasks.append({"task_id": arm.run_id, "arm": asdict(arm), "spec_hash": exp_sp.spec_hash, "seed": sd_val})

    ds_sha = hashlib.sha256(ds_p.read_bytes()).hexdigest()
    pr_sha = hashlib.sha256(pr_p.read_bytes()).hexdigest()
    hq_sha = hashlib.sha256(hq_p.read_bytes()).hexdigest()
    ha_sha = hashlib.sha256(ha_p.read_bytes()).hexdigest()
    spec_hash_by_rid = {str(t["task_id"]): str(t["spec_hash"]) for t in train_tasks}

    seed_by_rid = {str(t["task_id"]): int(t["seed"]) for t in train_tasks}
    eff_bsz_expected = int(per_device_batch_size) * int(grad_accum_steps)
    min_samples_expected = int(max_steps) * eff_bsz_expected

    def _is_valid_g2_train_bundle(rdir: Path, rid: str, arm_d: Mapping[str, Any], exp_sh: str) -> bool:
        td_p = rdir / "TRAIN_DONE.json"
        w_p = rdir / "adapter_weights.safetensors"
        hcd_cfg_p = rdir / "hcd_arm_config.json"
        if not (td_p.is_file() and w_p.is_file() and hcd_cfg_p.is_file()):
            return False
        try:
            td_doc = json.loads(td_p.read_text(encoding="utf-8"))
            act_w_sha = compute_model_dir_weights_sha256(w_p)
            return (
                td_doc.get("run_id") == rid
                and int(td_doc.get("completed_steps", 0)) == int(max_steps)
                and _extract_train_done_spec_hash(td_doc) == exp_sh
                and td_doc.get("dataset_sha256") == ds_sha
                and td_doc.get("probe_sha256") == pr_sha
                and act_w_sha == str(td_doc.get("weights_sha256") or "")
                and verify_hcd_arm_config_file(
                    hcd_cfg_p,
                    expected_run_id=rid,
                    expected_spec_hash=exp_sh,
                    expected_weights_sha256=act_w_sha,
                    expected_arm_mode=str(arm_d["arm_mode"]),
                    expected_content_objective=str(arm_d["content_objective"]),
                    expected_stop_mode=str(arm_d["stop_mode"]),
                    expected_mu_stop=float(arm_d["mu_stop"]),
                    expected_kl_orig_coef=float(arm_d["kl_orig_coef"]),
                    expected_kd_ratio=float(kd_ratio),
                    expected_prefix_align=bool(arm_d.get("teacher_chat_prefix_align")),
                    expected_union_stop_ids=exp_union_stops,
                    expected_max_steps=int(max_steps),
                    expected_per_device_batch_size=int(per_device_batch_size),
                    expected_grad_accum_steps=int(grad_accum_steps),
                    expected_effective_batch_size=eff_bsz_expected,
                    expected_min_samples_consumed=min_samples_expected,
                    expected_lora_rank=int(lora_rank),
                    expected_learning_rate=float(learning_rate),
                    expected_seed=seed_by_rid[rid],
                    expected_student_weights_sha256=stu_w_sha,
                    expected_teacher_weights_sha256=tea_w_sha,
                    expected_student_tokenizer_sha256=stu_tok_sha,
                    expected_teacher_tokenizer_sha256=tea_tok_sha,
                    expected_dataset_sha256=ds_sha,
                    expected_probe_sha256=pr_sha,
                )
                and verify_bundle_adapter_meta_for_merge(
                    rdir,
                    expected_run_id=rid,
                    expected_student_model=str(student_model_path),
                    expected_lora_rank=int(lora_rank),
                    expected_base_student_weights_sha256=stu_w_sha,
                    expected_spec_hash=exp_sh,
                    expected_parameterization="lora",
                    expected_scaling_rule="alpha_2r",
                    expected_ref_rank=64,
                    expected_ref_scaling=2.0,
                    expected_init_lora_weights=None,
                    expected_target_modules=None,
                    require_train_done=True,
                )
            )
        except Exception:
            return False

    def _train_cmd_builder(task: Dict[str, Any], _util: float) -> Tuple[List[str], Dict[str, str], Path]:
        rid = str(task["task_id"])
        arm_d = dict(task["arm"])
        rdir = runs_root / rid
        if _is_valid_g2_train_bundle(rdir, rid, arm_d, str(task["spec_hash"])):
            return [sys.executable, "-c", "pass"], dict(os.environ), (w_dir / "logs" / f"g2_train_cached_{rid}.log")

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "neo_modern.hcd",
            "--arm_mode",
            str(arm_d["arm_mode"]),
            "--content_objective",
            str(arm_d["content_objective"]),
            "--stop_mode",
            str(arm_d["stop_mode"]),
            "--mu_stop",
            str(arm_d["mu_stop"]),
            "--kl_orig_coef",
            str(arm_d["kl_orig_coef"]),
            "--",
            "--student_model",
            str(student_model_path),
            "--teacher_model",
            str(teacher_model_path),
            "--dataset_jsonl",
            str(ds_p),
            "--probe_jsonl",
            str(pr_p),
            "--require_probe",
            "--output_dir",
            str(rdir),
            "--run_id",
            rid,
            "--spec_hash",
            str(task["spec_hash"]),
            "--dataset_tag",
            dataset_tag,
            "--probe_tag",
            probe_tag,
            "--parameterization",
            "lora",
            "--scaling_rule",
            "alpha_2r",
            "--lora_rank",
            str(lora_rank),
            "--ref_rank",
            "64",
            "--ref_scaling",
            "2.0",
            "--learning_rate",
            str(learning_rate),
            "--objective",
            ("skl" if arm_d["content_objective"] == "jsd" else str(arm_d["content_objective"])),
            "--kd_ratio",
            str(kd_ratio),
            "--skew_beta",
            "0.1",
            "--eos_kd_mode",
            "masked",
            "--cutoff_len",
            "4096",
            "--truncation_policy",
            "drop",
            "--per_device_batch_size",
            str(per_device_batch_size),
            "--grad_accum_steps",
            str(grad_accum_steps),
            "--max_steps",
            str(max_steps),
            "--num_epochs",
            "1.0",
            "--seed",
            str(task["seed"]),
            "--eval_probe_every",
            "50",
            "--save_every_steps",
            "150",
            "--resume_from_checkpoint",
            "auto",
            "--disallow_oom_mb_backoff",
        ]
        if arm_d.get("teacher_chat_prefix_align"):
            cmd.append("--teacher_chat_prefix_align")
        if not arm_d.get("remap_teacher_eos", True):
            cmd.append("--no_remap_teacher_eos")

        env = dict(os.environ)
        env.update(
            {
                "TMPDIR": str(assert_not_dev_shm_path(w_dir / "tmp", "TMPDIR")),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "NEO_EXPECTED_DATASET_SHA256": ds_sha,
                "NEO_EXPECTED_PROBE_SHA256": pr_sha,
            }
        )
        return cmd, env, (w_dir / "logs" / f"g2_train_{rid}.log")

    train_exec = run_dual_vllm_worker_pool(
        train_tasks,
        _train_cmd_builder,
        max_parallel_workers=max_parallel_streams,
        subprocess_timeout_sec=int(train_timeout_sec),
    )

    def _verify_g2_merge_meta(rdir: Path, rid: str, exp_spec_hash: str) -> bool:
        return verify_bundle_adapter_meta_for_merge(
            rdir,
            expected_run_id=rid,
            expected_student_model=str(student_model_path),
            expected_lora_rank=int(lora_rank),
            expected_base_student_weights_sha256=stu_w_sha,
            expected_spec_hash=exp_spec_hash,
            expected_parameterization="lora",
            expected_scaling_rule="alpha_2r",
            expected_ref_rank=64,
            expected_ref_scaling=2.0,
            expected_init_lora_weights=None,
            expected_target_modules=None,
            require_train_done=True,
        )

    def _resolve_authenticated_g2_merged_sha(rdir: Path, rid: str, exp_adapter_w_sha: str, exp_spec_hash: str) -> Optional[str]:
        g2_dig_p = rdir / "g2_bundle_digests.json"
        am_p_g2 = rdir / "adapter_meta.json"
        if not (g2_dig_p.is_file() and am_p_g2.is_file() and _verify_g2_merge_meta(rdir, rid, exp_spec_hash)):
            return None
        try:
            am_sha_now = hashlib.sha256(am_p_g2.read_bytes()).hexdigest()
            gdig = json.loads(g2_dig_p.read_text(encoding="utf-8"))
            if (
                isinstance(gdig, Mapping)
                and gdig.get("run_id") == rid
                and gdig.get("adapter_meta_sha256") == am_sha_now
                and gdig.get("adapter_file_weights_sha256") == exp_adapter_w_sha
                and gdig.get("base_student_weights_sha256") == stu_w_sha
            ):
                cand = str(gdig.get("merged_bf16_lam1_weights_sha256") or "")
                if len(cand) == 64 and all(c in "0123456789abcdef" for c in cand):
                    return cand
        except Exception:
            return None
        return None

    def _is_valid_g2_audit_eval(rdir: Path, rid: str, exp_adapter_w_sha: str, exp_spec_hash: str) -> bool:
        prov_p = eval_root / f"g2_eval_provenance_{rid}.json"
        exp_merged_sha = _resolve_authenticated_g2_merged_sha(rdir, rid, exp_adapter_w_sha, exp_spec_hash)
        if not (prov_p.is_file() and exp_merged_sha is not None):
            return False
        return verify_audit_eval_with_p0_paired(
            eval_root,
            run_id=rid,
            prov_path=prov_p,
            expected_hq_sha=hq_sha,
            expected_ha_sha=ha_sha,
            expected_held_ids=expected_held_ids,
            expected_audit_weights_sha256=exp_merged_sha,
            expected_merged_weights_sha256=exp_merged_sha,
            expected_adapter_weights_sha256=exp_adapter_w_sha,
            expected_spec_hash=exp_spec_hash,
            expected_probe_sha256=pr_sha,
        )

    eval_jobs: List[Dict[str, Any]] = []
    merged_dirs_to_clean: List[Path] = []
    for arm in arm_specs:
        rdir = runs_root / arm.run_id
        exp_sh = spec_hash_by_rid[arm.run_id]
        if not _is_valid_g2_train_bundle(rdir, arm.run_id, asdict(arm), exp_sh):
            raise RuntimeError(f"Post-train Gate G2 bundle/HCD provenance verification failed on {arm.run_id}!")
        ad_w_sha = compute_model_dir_weights_sha256(rdir / "adapter_weights.safetensors")
        if _is_valid_g2_audit_eval(rdir, arm.run_id, ad_w_sha, exp_sh):
            continue
        for stale_p in eval_root.glob(f"audit_*_{arm.run_id}.json"):
            stale_p.unlink(missing_ok=True)
        (eval_root / f"g2_eval_provenance_{arm.run_id}.json").unlink(missing_ok=True)

        if not _verify_g2_merge_meta(rdir, arm.run_id, exp_sh):
            raise RuntimeError(f"Gate G2 pre-merge `adapter_meta.json` configuration verification failed on {arm.run_id} (`Astra R6 P1-02`)!")
        m_dst = assert_not_dev_shm_path(merged_root / f"_merged_{arm.run_id}", "g2_merged_dst")
        shutil.rmtree(m_dst, ignore_errors=True)
        exp_list = merge_saved_bundle_to_export_dir(rdir, m_dst, wise_ft_lambdas="1.0", bf16=True)
        m_dir = Path(exp_list[0][1])
        merged_w_sha = compute_model_dir_weights_sha256(m_dir)
        write_strict_acceptance_json(
            rdir / "g2_bundle_digests.json",
            {
                "run_id": arm.run_id,
                "adapter_meta_sha256": hashlib.sha256((rdir / "adapter_meta.json").read_bytes()).hexdigest(),
                "adapter_file_weights_sha256": ad_w_sha,
                "base_student_weights_sha256": stu_w_sha,
                "merged_bf16_lam1_weights_sha256": merged_w_sha,
            },
        )
        merged_dirs_to_clean.append(m_dst)
        eval_jobs.append(
            {
                "task_id": arm.run_id,
                "model_path": str(m_dir),
                "out_dir": str(eval_root),
                "orig_model_path": str(student_model_path),
                "probe_jsonl": str(pr_p),
                "g2_prov_template": {
                    "run_id": arm.run_id,
                    "adapter_weights_sha256": ad_w_sha,
                    "merged_weights_sha256": merged_w_sha,
                    "spec_hash": exp_sh,
                    "hq_sha256": hq_sha,
                    "ha_sha256": ha_sha,
                    "vllm_v1_multiprocessing": "0",
                },
            }
        )

    try:
        eval_exec = (
            run_dual_vllm_checkpoint_eval_queue(
                work_dir=w_dir,
                eval_jobs=eval_jobs,
                heldout_questions_jsonl=hq_p,
                heldout_answers_jsonl=ha_p,
                subprocess_timeout_sec=int(eval_timeout_sec),
            )
            if eval_jobs
            else []
        )
    finally:
        for md in merged_dirs_to_clean:
            shutil.rmtree(md, ignore_errors=True)

    by_run_metrics: Dict[str, Any] = {}
    by_code_buckets: Dict[str, List[Dict[str, float]]] = {}
    all_evals_full_1319_1600 = True
    for arm in arm_specs:
        rdir = runs_root / arm.run_id
        ad_w_sha = compute_model_dir_weights_sha256(rdir / "adapter_weights.safetensors")
        if not _is_valid_g2_audit_eval(rdir, arm.run_id, ad_w_sha, spec_hash_by_rid[arm.run_id]):
            all_evals_full_1319_1600 = False
            raise RuntimeError(
                f"Gate G2 post-eval verification failed on {arm.run_id} (requires 1,319 GSM8K + 1,600 Heldout-MATH & verified provenance)!"
            )
        doc = json.loads((eval_root / f"audit_metrics_{arm.run_id}.json").read_text(encoding="utf-8"))
        gates = doc["gates"]
        gsm = gates["gsm8k_termination_1b"]
        mh_p0 = gates["math_heldout_1600"]["plain_4shot_eos_only"]
        mh_fair = gates["math_heldout_1600"]["contract_fair_concise_boxed_eos_only"]
        rec = {
            "arm_code": arm.arm_code,
            "gsm8k_first_answer_pct": 100.0 * float(gsm["first_answer_accuracy"]),
            "gsm8k_self_terminated_pct": 100.0 * float(gsm["self_terminated_accuracy"]),
            "gsm8k_natural_stop_pct": 100.0 * float(
                gsm["natural_eos_before_next_question_rate"]
                if "natural_eos_before_next_question_rate" in gsm
                else gsm["final_natural_eos_rate"]
            ),
            "heldout1600_plain_first_answer_pct": 100.0 * float(mh_p0["first_answer_accuracy"]),
            "heldout1600_plain_self_terminated_pct": 100.0 * float(mh_p0["self_terminated_accuracy"]),
            "heldout1600_plain_natural_stop_pct": 100.0 * float(
                mh_p0["natural_eos_before_next_question_rate"]
                if "natural_eos_before_next_question_rate" in mh_p0
                else mh_p0["final_natural_eos_rate"]
            ),
            "heldout1600_fair_first_answer_pct": 100.0 * float(mh_fair["first_answer_accuracy"]),
            "heldout1600_fair_self_terminated_pct": 100.0 * float(mh_fair["self_terminated_accuracy"]),
        }
        by_run_metrics[arm.run_id] = rec
        by_code_buckets.setdefault(arm.arm_code, []).append(rec)

    uniq_seeds = sorted({int(s) for s in seeds})
    full_protocol_ok = (
        int(max_steps) == 625
        and math.isclose(float(kd_ratio), 0.5, abs_tol=1e-9)
        and (int(per_device_batch_size) * int(grad_accum_steps) == 16)
        and int(lora_rank) == 8
        and math.isclose(float(learning_rate), 2e-5, rel_tol=1e-6, abs_tol=1e-12)
        and uniq_seeds == [31001, 31002, 31003]
        and len(seeds) == 3
        and all_evals_full_1319_1600
    )

    arm_group_verdicts: Dict[str, Any] = {}
    for code, rows_c in by_code_buckets.items():
        n_c = float(len(rows_c))
        mean_fa = sum(r["heldout1600_plain_first_answer_pct"] for r in rows_c) / n_c
        mean_st = sum(r["heldout1600_plain_self_terminated_pct"] for r in rows_c) / n_c
        mean_stop = sum(r["heldout1600_plain_natural_stop_pct"] for r in rows_c) / n_c
        mean_gsm_st = sum(r["gsm8k_self_terminated_pct"] for r in rows_c) / n_c
        pareto_eval = evaluate_above_lora_scaling_pareto_curve(
            hcd_first_answer_pct=mean_fa,
            hcd_self_terminated_pct=mean_st,
            lora_scaling_points=lora_scaling_pareto_points,
            require_five_lambda_grid=True,
            require_canonical_six_doses=True,
        )
        arm_group_verdicts[code] = {
            "num_seeds": len(rows_c),
            "mean_gsm8k_self_terminated_pct": mean_gsm_st,
            "mean_heldout1600_plain_first_answer_pct": mean_fa,
            "mean_heldout1600_plain_self_terminated_pct": mean_st,
            "mean_heldout1600_plain_natural_stop_pct": mean_stop,
            "pareto_and_go_evaluation": pareto_eval,
        }

    # Per `Addendum 4C.2 §3`: `HCD_SKL_chat_keep` is the sole primary decision arm for `gate_g2_method_paper_go`
    # (matching `Batch-04` `align=1`), while `HCD_SKL_bare_keep` is reported separately as `bare_keep_ablation_go`!
    primary_chat = arm_group_verdicts.get("HCD_SKL_chat_keep", {}).get("pareto_and_go_evaluation", {})
    primary_bare = arm_group_verdicts.get("HCD_SKL_bare_keep", {}).get("pareto_and_go_evaluation", {})
    gate_g2_go = bool(
        full_protocol_ok
        and invariance_rep["invariance_gate_passed"]
        and bool(primary_chat.get("method_paper_go"))
    )
    bare_ablation_go = bool(
        full_protocol_ok
        and invariance_rep["invariance_gate_passed"]
        and bool(primary_bare.get("method_paper_go"))
    )

    report = {
        "gate": "Addendum_4C2_Gate_G2_1p7B_625step_HCD",
        "primary_decision_arm": "HCD_SKL_chat_keep",
        "max_steps": int(max_steps),
        "kd_ratio": float(kd_ratio),
        "seeds": [int(s) for s in seeds],
        "full_protocol_completed": full_protocol_ok,
        "teacher_stop_logit_pm4nat_invariance": invariance_rep,
        "kchat_lora_scaling_pareto_points_pct": [list(pt) for pt in lora_scaling_pareto_points],
        "train_executions": train_exec,
        "eval_executions": eval_exec,
        "per_run_metrics": by_run_metrics,
        "arm_group_summaries": arm_group_verdicts,
        "bare_keep_ablation_go": bare_ablation_go,
        "gate_g2_method_paper_go": gate_g2_go,
    }
    write_strict_acceptance_json(w_dir / "hcd_625_gate_g2_report.json", report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab 96GB Dual-vLLM & Demo-0..4 Suite")
    p.add_argument(
        "--action",
        choices=[
            "verify_invariants",
            "print_demo3_plan",
            "print_hcd_625_plan",
            "dual_vllm_eval",
            "cpd_6x2_existing_adapters",
            "hcd_625_gatekeeper",
            "demo0_carryover",
            "demo1_svd",
            "demo2_scope10",
            "demo3_hcd",
            "demo4_topology_crisp",
        ],
        default="verify_invariants",
    )
    p.add_argument("--work_dir", default="/var/tmp/neo_colab_demos")
    p.add_argument("--out_json", default="")
    p.add_argument("--jobs_json", default="")
    p.add_argument("--cpd_manifest_json", default="")
    p.add_argument("--gsm8k_jsonl", default="")
    p.add_argument("--heldout_q_jsonl", default="")
    p.add_argument("--heldout_a_jsonl", default="")
    p.add_argument("--audit_dir", default="")
    p.add_argument("--orig_run_id", default="orig_qwen3_1p7b_base")
    p.add_argument("--adapters_root", default="")
    p.add_argument("--base_model_dir", default="")
    p.add_argument("--student_model", default="")
    p.add_argument("--teacher_model", default="")
    p.add_argument("--dataset_jsonl", default="")
    p.add_argument("--probe_jsonl", default="")
    p.add_argument("--dataset_tag", default="qwen3_8b_step2_teacher_t")
    p.add_argument("--probe_tag", default="qwen3_probe")
    p.add_argument("--max_steps", type=int, default=64, help="Steps for Demo-3 (default 64)")
    p.add_argument("--g2_max_steps", type=int, default=625, help="Steps for Gate G2 full-protocol HCD (default 625; never overwrites explicit value)")
    p.add_argument("--kd_ratio", type=float, default=0.5)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_limit", type=int, default=0)
    p.add_argument("--seeds", default="31001,31002,31003")
    p.add_argument("--include_competitors", action="store_true")
    p.add_argument("--max_parallel_streams", type=int, default=2)
    p.add_argument("--_internal_demo3_train_worker", default="", help=argparse.SUPPRESS)
    p.add_argument("--_internal_dual_eval_worker", default="", help=argparse.SUPPRESS)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args._internal_demo3_train_worker:
        verify_step3_preregistration_binding()
        req_p = assert_not_dev_shm_path(args._internal_demo3_train_worker, "--_internal_demo3_train_worker")
        kw = json.loads(req_p.read_text(encoding="utf-8"))
        arm = Demo3HcdArmSpec(**kw["arm"])
        train_single_demo3_hcd_arm(
            arm=arm,
            student_model_path=kw["student_model_path"],
            teacher_model_path=kw["teacher_model_path"],
            dataset_jsonl=Path(kw["dataset_jsonl"]),
            out_dir=Path(kw["out_dir"]),
            max_steps=int(kw.get("max_steps", 64)),
        )
        return 0

    if args._internal_dual_eval_worker:
        verify_step3_preregistration_binding()
        req_p = assert_not_dev_shm_path(args._internal_dual_eval_worker, "--_internal_dual_eval_worker")
        kw = json.loads(req_p.read_text(encoding="utf-8"))
        out_dir = assert_not_dev_shm_path(kw["out_dir"], "dual_eval out_dir")
        doc = invoke_three_score_with_patched_vllm_util(
            vllm_util=float(kw["vllm_util"]),
            model_path=str(kw["model_path"]),
            run_id=str(kw["run_id"]),
            out_dir=out_dir,
            orig_model_path=kw.get("orig_model_path"),
            probe_jsonl=Path(kw["probe_jsonl"]) if kw.get("probe_jsonl") else None,
            heldout_math_questions_jsonl=Path(kw["hq"]),
            heldout_math_answers_jsonl=Path(kw["ha"]),
            include_code_grid=True,
            include_mcq_cyclic=True,
        )
        rid_w = str(kw["run_id"])
        aud_out_p = out_dir / f"audit_metrics_{rid_w}.json"
        write_strict_acceptance_json(aud_out_p, doc)
        g2_tmpl = kw.get("g2_prov_template")
        if isinstance(g2_tmpl, Mapping):
            if str(doc.get("weights_sha256") or "") != str(g2_tmpl.get("merged_weights_sha256") or ""):
                raise RuntimeError(
                    f"Gate G2 merged weights SHA-256 mismatch on {rid_w}: audit={doc.get('weights_sha256')} != expected={g2_tmpl.get('merged_weights_sha256')}"
                )
            prov_doc = dict(g2_tmpl)
            hp0_doc = json.loads((out_dir / f"audit_heldout1600_p0_paired_{rid_w}.json").read_text(encoding="utf-8"))
            prov_doc["observed_generation_budgets"] = hp0_doc.get("observed_generation_budgets")
            prov_doc["metrics_sha256"] = hashlib.sha256(aud_out_p.read_bytes()).hexdigest()
            for pk, pfn in (
                ("gsm8k_paired_sha256", f"audit_gsm8k_paired_{rid_w}.json"),
                ("heldout1600_paired_sha256", f"audit_heldout1600_paired_{rid_w}.json"),
                ("heldout1600_p0_paired_sha256", f"audit_heldout1600_p0_paired_{rid_w}.json"),
            ):
                pfp = out_dir / pfn
                if not pfp.is_file():
                    raise RuntimeError(f"Missing mandatory paired audit file {pfp} for {rid_w} (`Astra R2 P0-01`)!")
                prov_doc[pk] = hashlib.sha256(pfp.read_bytes()).hexdigest()
            write_strict_acceptance_json(out_dir / f"g2_eval_provenance_{rid_w}.json", prov_doc)
        return 0

    w_dir = assert_not_dev_shm_path(args.work_dir, "--work_dir")
    out_p_opt = assert_not_dev_shm_path(args.out_json, "--out_json") if args.out_json else None
    verify_step3_preregistration_binding()

    if args.action == "print_demo3_plan":
        arms = [asdict(a) for a in build_demo3_hcd_11arm_specs()]
        print(json.dumps({"num_arms": len(arms), "arms": arms}, indent=2, allow_nan=False))
        return 0

    if args.action == "print_hcd_625_plan":
        seed_list = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
        arms = [
            asdict(a)
            for a in build_hcd_625_full_protocol_specs(
                seeds=seed_list,
                include_competitors_and_simpleopd_sweep=bool(args.include_competitors),
            )
        ]
        inv = verify_teacher_stop_logit_perturbation_invariance(delta_nats=4.0, kd_ratio=float(args.kd_ratio))
        print(json.dumps({"num_runs": len(arms), "invariance_preflight": inv, "runs": arms}, indent=2, allow_nan=False))
        return 0

    if args.action == "cpd_6x2_existing_adapters":
        if args.cpd_manifest_json:
            man_p = assert_not_dev_shm_path(args.cpd_manifest_json, "--cpd_manifest_json")
            adapter_specs = json.loads(man_p.read_text(encoding="utf-8"))
        else:
            root = assert_not_dev_shm_path(args.adapters_root, "--adapters_root")
            adapter_specs = [
                {"adapter_id": p.name, "adapter_path": str(p)}
                for p in sorted(root.glob("*"))
                if p.is_dir() and ((p / "adapter_weights.safetensors").is_file() or (p / "adapter_model.safetensors").is_file())
            ]
        if args.gsm8k_jsonl:
            gp = assert_not_dev_shm_path(args.gsm8k_jsonl, "--gsm8k_jsonl")
            gsm_items = [json.loads(ln) for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            gsm_items = list(load_benchmark_suites_from_hf()["gsm8k"])

        hq = assert_not_dev_shm_path(args.heldout_q_jsonl, "--heldout_q_jsonl")
        ha = assert_not_dev_shm_path(args.heldout_a_jsonl, "--heldout_a_jsonl")
        q_rows = [json.loads(ln) for ln in hq.read_text(encoding="utf-8").splitlines() if ln.strip()]
        a_map = {
            str(r["id"]): str(r["answer"])
            for r in (json.loads(ln) for ln in ha.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        held_items = [{"id": str(q["id"]), "question": str(q["question"]), "answer": a_map[str(q["id"])]} for q in q_rows]
        if int(args.eval_limit) > 0:
            gsm_items = gsm_items[: int(args.eval_limit)]
            held_items = held_items[: int(args.eval_limit)]

        rep = run_cpd_6x2_existing_adapters(
            work_dir=w_dir,
            adapter_specs=adapter_specs,
            default_base_model_path=args.base_model_dir or args.student_model,
            gsm8k_items=gsm_items,
            heldout_math_items=held_items,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
        )
        dst = out_p_opt or (w_dir / "cpd_6x2_gate_g1_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "gate_g1_go": rep["gate_g1_go"], "out_json": str(dst)}))
        return 0

    if args.action == "hcd_625_gatekeeper":
        seed_list = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
        rep = run_hcd_625_full_gatekeeper(
            work_dir=w_dir,
            student_model_path=args.student_model,
            teacher_model_path=args.teacher_model,
            dataset_jsonl=assert_not_dev_shm_path(args.dataset_jsonl, "--dataset_jsonl"),
            probe_jsonl=assert_not_dev_shm_path(args.probe_jsonl, "--probe_jsonl"),
            heldout_questions_jsonl=assert_not_dev_shm_path(args.heldout_q_jsonl, "--heldout_q_jsonl"),
            heldout_answers_jsonl=assert_not_dev_shm_path(args.heldout_a_jsonl, "--heldout_a_jsonl"),
            dataset_tag=args.dataset_tag,
            probe_tag=args.probe_tag,
            max_steps=int(args.g2_max_steps),
            kd_ratio=float(args.kd_ratio),
            seeds=seed_list,
            include_competitors_and_simpleopd_sweep=bool(args.include_competitors),
            max_parallel_streams=int(args.max_parallel_streams),
        )
        dst = out_p_opt or (w_dir / "hcd_625_gate_g2_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "gate_g2_method_paper_go": rep["gate_g2_method_paper_go"], "out_json": str(dst)}))
        return 0

    if args.action == "dual_vllm_eval":
        jobs_p = assert_not_dev_shm_path(args.jobs_json, "--jobs_json")
        jobs = json.loads(jobs_p.read_text(encoding="utf-8"))
        res = run_dual_vllm_checkpoint_eval_queue(
            work_dir=w_dir,
            eval_jobs=jobs,
            heldout_questions_jsonl=assert_not_dev_shm_path(args.heldout_q_jsonl, "--heldout_q_jsonl"),
            heldout_answers_jsonl=assert_not_dev_shm_path(args.heldout_a_jsonl, "--heldout_a_jsonl"),
        )
        dst = out_p_opt or (w_dir / "dual_vllm_eval_summary.json")
        write_strict_acceptance_json(dst, {"status": "ok", "results": res})
        print(json.dumps({"status": "ok", "num_evaluated": len(res), "out_json": str(dst)}))
        return 0

    if args.action == "demo0_carryover":
        aud_dir = assert_not_dev_shm_path(args.audit_dir, "--audit_dir")
        recs: Dict[str, Any] = {}
        for fp in sorted(aud_dir.glob("audit_gsm8k_paired_*.json")):
            rid = fp.name[len("audit_gsm8k_paired_") : -len(".json")]
            recs[rid] = json.loads(fp.read_text(encoding="utf-8"))
        rep = run_demo0_stop_margin_carryover(recs, orig_arm_id=args.orig_run_id)
        dst = out_p_opt or (w_dir / "demo0_carryover_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "out_json": str(dst)}))
        return 0

    if args.action == "demo1_svd":
        root = assert_not_dev_shm_path(args.adapters_root, "--adapters_root")
        base_d = assert_not_dev_shm_path(args.base_model_dir, "--base_model_dir") if args.base_model_dir else None
        found: Dict[str, Path] = {}
        for p in sorted(root.glob("*")):
            if p.is_dir() and ((p / "adapter_weights.safetensors").is_file() or (p / "adapter_model.safetensors").is_file()):
                found[p.name] = p
        rep = run_demo1_2d1_svd_intruder_spectrum(found, base_model_dir=base_d)
        dst = out_p_opt or (w_dir / "demo1_2d1_svd_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "num_adapters": rep["num_adapters"], "out_json": str(dst)}))
        return 0

    if args.action == "demo2_scope10":
        pr_p = assert_not_dev_shm_path(args.probe_jsonl, "--probe_jsonl")
        rep = run_demo2_scope10_predictor(
            student_model_path=args.student_model,
            teacher_model_path=args.teacher_model,
            probe_jsonl=pr_p,
        )
        dst = out_p_opt or (w_dir / "demo2_scope10_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "out_json": str(dst)}))
        return 0

    if args.action == "demo3_hcd":
        ds_p = assert_not_dev_shm_path(args.dataset_jsonl, "--dataset_jsonl")
        pr_p = assert_not_dev_shm_path(args.probe_jsonl, "--probe_jsonl") if args.probe_jsonl else None
        rep = run_demo3_hcd_11arm_and_cpd(
            work_dir=w_dir,
            student_model_path=args.student_model,
            teacher_model_path=args.teacher_model,
            dataset_jsonl=ds_p,
            eval_prompts_jsonl=pr_p,
            max_steps=args.max_steps,
            max_parallel_streams=args.max_parallel_streams,
        )
        if out_p_opt is not None:
            write_strict_acceptance_json(out_p_opt, rep)
        print(json.dumps({"status": "ok", "num_arms": len(rep["arms"])}))
        return 0

    if args.action == "demo4_topology_crisp":
        pr_p = assert_not_dev_shm_path(args.probe_jsonl, "--probe_jsonl")
        rep = run_demo4_3class_eos_and_crisp8b_cpd(
            base_or_orig_model_path=args.student_model,
            partner_or_crisp_model_path=args.teacher_model,
            probe_jsonl=pr_p,
            max_new_tokens=int(args.max_new_tokens),
        )
        dst = out_p_opt or (w_dir / "demo4_topology_crisp_report.json")
        write_strict_acceptance_json(dst, rep)
        print(json.dumps({"status": "ok", "topology_class": rep["topology_class"], "out_json": str(dst)}))
        return 0

    print(json.dumps({"status": "locked_13_files_verified", "work_dir": str(w_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
