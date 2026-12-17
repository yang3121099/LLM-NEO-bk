#!/usr/bin/env python3
"""Hardened Cloud Campaign Runner for Post-External-Review `Step 1` & `Step 2` (`625`-Step Paired Matrix).

Closes all `Astra-6.3 @ ultra` Pre-Run `L`-Gate (`P0-02..P0-15`, `P1-12..P1-13`) and Claude Gate (`P1-1..P1-5`) items.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import gc
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neo_modern.contract_audit_eval import (
    CONTRACT_AUDIT_VERSION,
    FROZEN_DATA_PIPELINE_SHA256,
    FROZEN_EVAL_HARNESS_SHA256,
    _collect_hardware_and_stack_provenance,
    _vllm_generate_with_tokens,
    build_true_stop_disabled_prompts,
    compare_pytorch_merged_vs_fp32_runtime_probe,
    compute_five_bucket_position_kl,
    compute_interface_recovery_ratio,
    evaluate_leave_recipe_out_kl_predictors,
    export_peft_adapter_dir_from_bundle,
    install_hardened_p0_code_sandbox_wrapper,
    load_runtime_unmerged_bundle_model,
    resolve_model_eos_id_set,
    run_three_score_model_audit,
    score_math_p0_compatible_records,
    score_termination_intervention_records,
    summarize_paired_execution_repeatability,
    verify_frozen_stage2_files_untouched,
    verify_sidecar_code_sandbox_preflight,
)
from neo_modern.data_pipeline import (
    DEFAULT_SEED_SOURCES,
    _canonical_hash,
    _extract_prompt_from_hf_row,
    _format_non_thinking_prompt,
    _strip_empty_think_prefix,
    deduplicate_against_benchmarks,
    load_benchmark_suites_from_hf,
    validate_dataset_identity,
    verify_zero_benchmark_contamination,
)
from neo_modern.eval_harness import MATH_FEWSHOT_PREFIX, compute_model_dir_weights_sha256
from neo_modern.orchestrator import (
    CORE6_BENCHMARK_NAMES,
    _expected_benchmarks_for_spec,
    _expected_core6_eval_hash_for_spec,
    _expected_eval_hash_for_spec,
    _strict_verify_metrics_and_paired,
    detect_hardware_profile,
    is_run_completed,
    is_train_completed,
    validate_wave3_datacenter_hardware,
)
from neo_modern.stage2_specs import build_stage2_manifest
from neo_modern.step2_supervision_matrix import (
    FROZEN_TEACHER_DECODING_CONFIG,
    MATH_SEED_SOURCE_NAMES,
    R_GENERATOR_ID,
    STEP2_CORE_SEEDS,
    STEP2_EXTENSION_SEED,
    STEP2_FACTORIAL_SEEDS,
    STEP2_REQUIRED_EXAMPLES,
    STEP2_TARGET_STEPS,
    _prompt_norm_sha256,
    build_dual_stream_gpu_schedule,
    build_math_heldout_1600,
    build_non_math_replacement_corpus,
    build_step2_extension_31004_specs,
    build_step2_specs,
    compute_two_by_two_prefix_eos_factorial,
    enforce_exact_joint_valid_pair_count,
    evaluate_step2_outcome_tree,
    exact_kl_relative_error_and_within_tol,
    filter_benchmark_contaminated_pairs,
    filter_benchmark_contaminated_rows,
    is_hidden_math_text,
    parse_seed_source_and_index,
    recover_source_response_corpus,
    solve_kl_matched_lambda,
    stratify_reserve_prompts_by_domain,
    verify_teacher_decoding_parity,
    verify_teacher_student_subword_parity,
    write_verified_step2_corpus_with_meta,
)
from neo_modern.tools.wave3_decisive_verification import (
    CANONICAL_QWEN3_DATASET_SHA256,
    CANONICAL_QWEN3_PROBE_SHA256,
    build_wave3_specs,
    expected_training_hash_for_wave3_spec,
)
from neo_modern.train_kd import merge_saved_bundle_to_export_dir

PRIVATE_HF_REPO = "yang31210999/gemini-icml2027-ops"
PRIVATE_HF_SUBDIR = "llm_neo_stage2_2027"
STEP1_AUDIT_HF_DIR = f"{PRIVATE_HF_SUBDIR}/step1_contract_audit_v1_1"
STEP2_AUDIT_HF_DIR = f"{PRIVATE_HF_SUBDIR}/step2_audit_v1_1"

install_hardened_p0_code_sandbox_wrapper()

_INPROC_EXT31004_CAS_LOCK = threading.Lock()
_INPROC_EXT31004_CLAIMED_REVS: Set[Tuple[int, str]] = set()

# Complete Step-1 Anchor Registry (distinguishing mandatory vaulted bundles from pre-vault historical optional IDs)
STEP1_GATE1A_ANCHOR_IDS: Tuple[str, ...] = (
    "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma1_lr2p5e-06_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma05_lr7p07e-06_mb4_s42",
    "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
)

STEP1_FULL_AUDIT_ANCHOR_IDS: Tuple[str, ...] = (
    "s2a_qwen3_1p7b_selfkd_origtraj_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42",
    "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
    "s2a_qwen3_1p7b_pakd_align1_standard_r64_lr0p0002_s42",
    "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma1_lr2p5e-06_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma05_lr7p07e-06_mb4_s42",
    "w3_h3_armX_traj8b_prob1p7b_skl_r8_lr2e-05_mb4_s42",
    "w3_h3_armY_traj1p7b_prob8b_skl_r8_lr2e-05_mb4_s42",
)

HISTORICAL_PRE_VAULT_OPTIONAL_IDS: Set[str] = {
    "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
    "s2a_qwen3_1p7b_pakd_align1_standard_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
    "s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42",
    "s2a_qwen3_1p7b_selfkd_origtraj_r64_lr0p0002_s42",
    "w3_h3_armY_traj1p7b_prob8b_skl_r8_lr2e-05_mb4_s42",
}

# Pre-`probe_sha256` clean Stage-2A bundle explicitly pinned in `HISTORICAL_G1_G4_COHORT` (`Fable P1-3`)
PINNED_PRE_PROBE_SHA_STAGE2_BUNDLES: Dict[str, Tuple[str, str]] = {
    "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42": (
        "e1e83d458a0dd31c294171be9c6f661f6b24b0987eee2d2ffea9401b8c82e4ee",
        "40159b38b8848d5a",
    ),
}

MANDATORY_GATE1A_VAULTED_IDS: Set[str] = {
    "w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma1_lr2p5e-06_mb4_s42",
    "w3_g3_qwen3_1p7b_skl_r64_gamma05_lr7p07e-06_mb4_s42",
}

CANONICAL_OLMO2_DATASET_META_SHA256 = "e682502083739c7761e5e355f06109e7a54558cd9d06b5b3bbca1a6b063ec8c5"
CANONICAL_OLMO2_PROBE_META_SHA256 = "68aa6b37d54e4833c3d6b0388b0ae0a3fd8a847193a916099f7c2a7f760ccd8d"

CANONICAL_QWEN3_CALIBRATION_PROBE_IDS: Tuple[str, ...] = (
    "magpie_align_8619", "numinamath_cot_2514", "openhermes_2_5_8769", "numinamath_cot_8202",
    "magpie_align_5844", "magicoder_oss_538", "numinamath_cot_5995", "magpie_align_1573",
    "kodcode_1938", "math_train_654", "openhermes_2_5_8586", "magicoder_oss_10167",
    "magicoder_oss_4953", "numinamath_cot_8927", "gsm8k_train_1644", "slimorca_9419",
    "math_train_443", "magpie_align_2515", "magpie_align_9048", "math_train_3953",
    "slimorca_10133", "math_train_6554", "slimorca_7613", "magicoder_oss_3310",
    "math_train_4679", "numinamath_cot_1291", "kodcode_7449", "slimorca_5823",
    "magicoder_oss_4314", "magicoder_oss_3056", "gsm8k_train_2352", "kodcode_8572",
)
CANONICAL_QWEN3_VERIFICATION_PROBE_IDS: Tuple[str, ...] = (
    "magicoder_oss_7755", "magpie_align_4609", "math_train_2309", "slimorca_7309",
    "slimorca_9397", "openhermes_2_5_8021", "numinamath_cot_1643", "gsm8k_train_6679",
    "magpie_align_10015", "magpie_align_2841", "openhermes_2_5_4112", "numinamath_cot_7874",
    "numinamath_cot_409", "math_train_4276", "magicoder_oss_3000", "magicoder_oss_6232",
    "openhermes_2_5_11271", "slimorca_3509", "magpie_align_767", "math_train_762",
    "magicoder_oss_2351", "kodcode_1678", "numinamath_cot_4945", "openhermes_2_5_261",
    "magicoder_oss_9924", "slimorca_10595", "slimorca_1871", "math_train_450",
    "magpie_align_10553", "kodcode_7533", "openhermes_2_5_2918", "numinamath_cot_1059",
)

_INVALID_GPU_PLACEHOLDER_TOKENS: Set[str] = {
    "", "n/a", "na", "none", "null", "unknown", "unavailable", "cpu", "mock", "dummy", "fake", "placeholder", "tbd", "-",
}

CANONICAL_GSM8K_ITEM_IDS: Set[str] = {f"gsm8k_{i}" for i in range(1319)}
VALID_GSM8K_HIT_DELIMITERS: Tuple[str, ...] = ("\n\nQuestion:", "\nQuestion:")


def _validate_nonplaceholder_gpu_identity(name: Any, uuid_val: Any, ctx: str) -> Tuple[str, str]:
    """Fail closed on empty, placeholder, or all-zero GPU names/UUIDs (`Astra R9-4` & `Astra R10-4`)."""
    s_name = str(name or "").strip() if not isinstance(name, bool) else ""
    s_uuid = str(uuid_val or "").strip() if not isinstance(uuid_val, bool) else ""
    uuid_body = re.sub(r"^(?:gpu-|mig-)", "", s_uuid, flags=re.IGNORECASE)
    uuid_alnum = re.sub(r"[^0-9a-zA-Z]", "", uuid_body)
    if (
        s_name.lower() in _INVALID_GPU_PLACEHOLDER_TOKENS
        or s_uuid.lower() in _INVALID_GPU_PLACEHOLDER_TOKENS
        or len(s_name) < 3
        or len(s_uuid) < 5
        or len(uuid_alnum) < 4
        or set(uuid_alnum) <= {"0"}
        or not any(ch.isdigit() or ch in "abcdefABCDEF" for ch in uuid_alnum)
    ):
        raise RuntimeError(
            f"Missing, placeholder, or all-zero physical GPU identity on {ctx} (name={s_name!r}, uuid={s_uuid!r}; `Astra R9-4/R10-4` fail-closed)!"
        )
    return (s_name, s_uuid)


def _extract_gpu_pair_from_provenance_doc(doc: Any, ctx: str, *, require_device_records: bool = False) -> Tuple[str, str]:
    """
    Extract `(name, uuid)` from a GPU provenance document and enforce agreement across `assigned_physical_gpu`,
    `cuda_runtime_device` (when present), and `gpus`/`gpu_devices` device lists (`Astra R10-4`).
    """
    if not isinstance(doc, dict):
        raise RuntimeError(f"Invalid non-object GPU provenance document on {ctx}!")
    agpu = doc.get("assigned_physical_gpu")
    dev_list = doc.get("gpus") if isinstance(doc.get("gpus"), list) else (doc.get("gpu_devices") if isinstance(doc.get("gpu_devices"), list) else None)
    if not isinstance(agpu, dict):
        agpu = dev_list[0] if (isinstance(dev_list, list) and len(dev_list) == 1) else None
    if not isinstance(agpu, dict):
        raise RuntimeError(f"Missing `assigned_physical_gpu` in GPU provenance on {ctx}!")
    a_pair = _validate_nonplaceholder_gpu_identity(agpu.get("name"), agpu.get("uuid"), ctx)

    c_rt = doc.get("cuda_runtime_device")
    if c_rt is not None:
        if not isinstance(c_rt, dict):
            raise RuntimeError(f"Invalid non-dict `cuda_runtime_device` on {ctx} (`Astra R10-4`)!")
        c_pair = _validate_nonplaceholder_gpu_identity(c_rt.get("name"), c_rt.get("uuid"), f"{ctx}:cuda_runtime_device")
        if c_pair != a_pair:
            raise RuntimeError(f"CUDA runtime device {c_pair} contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R10-4`)!")

    if require_device_records and (not isinstance(dev_list, list) or len(dev_list) == 0):
        raise RuntimeError(f"Missing mandatory non-empty `gpus`/`gpu_devices` record on {ctx} (`Astra R10-4`)!")

    if isinstance(dev_list, list) and len(dev_list) > 0:
        dev_pairs: List[Tuple[str, Tuple[str, str]]] = []
        for d_i, d_item in enumerate(dev_list):
            if not isinstance(d_item, dict):
                raise RuntimeError(f"Non-object device entry[{d_i}] in `gpus`/`gpu_devices` on {ctx}!")
            dp = _validate_nonplaceholder_gpu_identity(d_item.get("name"), d_item.get("uuid"), f"{ctx}:device[{d_i}]")
            dev_pairs.append((str(d_item.get("index", d_i)).strip(), dp))
        if len(dev_pairs) == 1:
            if dev_pairs[0][1] != a_pair:
                raise RuntimeError(
                    f"Device record {dev_pairs[0][1]} contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R10-4`)!"
                )
        else:
            cvd_raw = str(doc.get("cuda_visible_devices") or "").strip()
            sel_tok = cvd_raw.split(",")[0].strip() if (cvd_raw and cvd_raw.lower() != "all") else None
            if sel_tok is not None:
                matched_sel = [dp for idx_s, dp in dev_pairs if idx_s == sel_tok or dp[1] == sel_tok]
                if matched_sel and matched_sel[0] != a_pair:
                    raise RuntimeError(
                        f"Selected device {matched_sel[0]} (cuda_visible_devices={cvd_raw!r}) contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R10-4`)!"
                    )
            if all(dp != a_pair for _, dp in dev_pairs):
                raise RuntimeError(
                    f"assigned_physical_gpu {a_pair} does not match ANY device in `gpus`/`gpu_devices` {[dp for _, dp in dev_pairs]} on {ctx} (`Astra R10-4`)!"
                )
    return a_pair


def _verify_host_provenance_history_strict(
    hist: Any,
    expected_pair: Tuple[str, str],
    ctx: str,
    *,
    require_device_records: bool = True,
    max_step_bound: int = STEP2_TARGET_STEPS,
) -> None:
    """Require non-empty, step-0 anchored, monotonic `host_provenance_history` where every segment agrees on GPU (`Astra R10-4`)."""
    if not isinstance(hist, list) or len(hist) == 0:
        raise RuntimeError(f"Missing or empty `host_provenance_history` on {ctx} (`Astra R10-4`)!")
    prev_step = -1
    for s_idx, seg in enumerate(hist):
        if not isinstance(seg, dict):
            raise RuntimeError(f"Non-object segment[{s_idx}] in `host_provenance_history` on {ctx} (`Astra R10-4`)!")
        if not isinstance(seg.get("assigned_physical_gpu"), dict):
            raise RuntimeError(f"Segment[{s_idx}] in `host_provenance_history` lacks mandatory `assigned_physical_gpu` on {ctx} (`Astra R10-4`)!")
        seg_pair = _extract_gpu_pair_from_provenance_doc(
            seg,
            f"{ctx}:history[{s_idx}]",
            require_device_records=require_device_records,
        )
        if seg_pair != expected_pair:
            raise RuntimeError(
                f"Cross-GPU or contradictory `host_provenance_history` segment[{s_idx}] on {ctx}: {seg_pair} != {expected_pair} (`Astra R10-4`)!"
            )
        raw_st = seg.get("resumed_from_step", seg.get("segment_start_step", (0 if s_idx == 0 else None)))
        if type(raw_st) is not int:
            raise RuntimeError(
                f"Incomplete step provenance on `host_provenance_history` segment[{s_idx}] of {ctx}: missing integer `resumed_from_step`/`segment_start_step` (`Astra R10-4`)!"
            )
        if s_idx == 0:
            if raw_st != 0:
                raise RuntimeError(f"Initial `host_provenance_history` segment[0] starts at step {raw_st} != 0 on {ctx} (`Astra R10-4`)!")
        else:
            if not (prev_step < raw_st < max_step_bound):
                raise RuntimeError(
                    f"Non-monotonic or out-of-bounds `host_provenance_history` segment[{s_idx}] step={raw_st} (prev={prev_step}, max={max_step_bound}) on {ctx} (`Astra R10-4`)!"
                )
        prev_step = raw_st


def _verify_full_local_bundle_gpu_agreement(
    rdir_chk: Path,
    rid_chk: str,
    *,
    expected_gpu_pair: Optional[Tuple[str, str]] = None,
    require_complete_three_files: bool = True,
) -> Optional[Tuple[str, str]]:
    """
    Reconcile `training_gpu_provenance.json`, `train_manifest.json`, and `TRAIN_DONE.json` (`provenance`)
    across a local bundle directory (`Astra R10-4`): catches substituted sidecars on `skipped_completed` bundles!
    """
    tgp_p = rdir_chk / "training_gpu_provenance.json"
    tman_p = rdir_chk / "train_manifest.json"
    td_p = rdir_chk / "TRAIN_DONE.json"
    if require_complete_three_files:
        for req_p in (tgp_p, tman_p, td_p):
            if not req_p.is_file():
                raise RuntimeError(f"Trained bundle {rdir_chk} missing mandatory GPU provenance record {req_p.name} (`Astra R10-4`)!")

    observed_pairs: List[Tuple[str, Tuple[str, str]]] = []
    if tgp_p.is_file():
        tgp_doc = json.loads(tgp_p.read_text(encoding="utf-8"))
        if str(tgp_doc.get("run_id") or rid_chk) != rid_chk:
            raise RuntimeError(f"run_id mismatch in {tgp_p}: {tgp_doc.get('run_id')!r} != {rid_chk!r}!")
        p_tgp = _extract_gpu_pair_from_provenance_doc(tgp_doc, f"training_gpu_provenance:{rid_chk}", require_device_records=require_complete_three_files)
        if require_complete_three_files or "host_provenance_history" in tgp_doc:
            _verify_host_provenance_history_strict(
                tgp_doc.get("host_provenance_history"),
                p_tgp,
                f"training_gpu_provenance:{rid_chk}",
                require_device_records=require_complete_three_files,
            )
        observed_pairs.append(("training_gpu_provenance.json", p_tgp))

    if tman_p.is_file():
        tman_doc = json.loads(tman_p.read_text(encoding="utf-8"))
        if str(tman_doc.get("run_id") or rid_chk) != rid_chk:
            raise RuntimeError(f"run_id mismatch in {tman_p}: {tman_doc.get('run_id')!r} != {rid_chk!r}!")
        if require_complete_three_files or tman_doc.get("assigned_physical_gpu") is not None or tman_doc.get("gpu_devices"):
            p_man = _extract_gpu_pair_from_provenance_doc(tman_doc, f"train_manifest:{rid_chk}", require_device_records=require_complete_three_files)
            _verify_host_provenance_history_strict(
                tman_doc.get("host_provenance_history"),
                p_man,
                f"train_manifest:{rid_chk}",
                require_device_records=require_complete_three_files,
            )
            observed_pairs.append(("train_manifest.json", p_man))

    if td_p.is_file():
        td_doc = json.loads(td_p.read_text(encoding="utf-8"))
        if str(td_doc.get("run_id") or rid_chk) != rid_chk:
            raise RuntimeError(f"run_id mismatch in {td_p}: {td_doc.get('run_id')!r} != {rid_chk!r}!")
        td_prov = td_doc.get("provenance")
        if require_complete_three_files:
            if not isinstance(td_prov, dict):
                raise RuntimeError(f"TRAIN_DONE.json on {rid_chk} missing mandatory `provenance` object (`Astra R10-4`)!")
            p_td = _extract_gpu_pair_from_provenance_doc(td_prov, f"TRAIN_DONE.provenance:{rid_chk}", require_device_records=True)
            _verify_host_provenance_history_strict(
                td_prov.get("host_provenance_history"),
                p_td,
                f"TRAIN_DONE.provenance:{rid_chk}",
                require_device_records=True,
            )
            observed_pairs.append(("TRAIN_DONE.json", p_td))
        elif isinstance(td_prov, dict) and (td_prov.get("assigned_physical_gpu") is not None or td_prov.get("gpu_devices")):
            p_td = _extract_gpu_pair_from_provenance_doc(td_prov, f"TRAIN_DONE.provenance:{rid_chk}", require_device_records=False)
            if "host_provenance_history" in td_prov:
                _verify_host_provenance_history_strict(
                    td_prov.get("host_provenance_history"),
                    p_td,
                    f"TRAIN_DONE.provenance:{rid_chk}",
                    require_device_records=False,
                )
            observed_pairs.append(("TRAIN_DONE.json", p_td))

    if not observed_pairs:
        return None
    distinct_pairs = {pair for _, pair in observed_pairs}
    if len(distinct_pairs) > 1:
        raise RuntimeError(
            f"Internal GPU provenance contradiction across bundle files on {rid_chk}: {observed_pairs} (`Astra R10-4` fail-closed)!"
        )
    agreed_pair = next(iter(distinct_pairs))
    if expected_gpu_pair is not None and agreed_pair != expected_gpu_pair:
        raise RuntimeError(
            f"Training GPU provenance mismatch on {rid_chk} (`Astra R9-4/R10-4`): bundle trained on {agreed_pair} != active GPU {expected_gpu_pair}!"
        )
    return agreed_pair


def verify_gsm8k_paired_and_audit_metrics_strict(
    gsm_rows: Any,
    am_doc: Any,
    *,
    expected_run_id: str,
    reference_ids: Optional[Sequence[str]] = None,
    ctx: str = "GSM8K paired audit",
) -> Tuple[List[str], List[float], List[float], List[float], Dict[str, int]]:
    """
    Shared strict underlying GSM8K termination verifier (`Astra R10-1` & `Astra R10-2`):
      - Enforces exact 1,319 canonical GSM8K item IDs (`gsm8k_0..gsm8k_1318`);
      - Rejects missing fields and non-boolean types (NEVER coercing strings like `"false"` via `bool()`);
      - Enforces `hit_delimiter in (None, "\\n\\nQuestion:", "\\nQuestion:")` AND `continued_into_new_question is (hit_delimiter is not None)`;
      - Enforces `not (final_natural_eos and cap_exhausted)`;
      - Enforces `natural_eos_before_next_question is (final_natural_eos and not continued_into_new_question)`;
      - Enforces `(self_terminated_correct == 1.0) is ((first_answer_correct == 1.0) and natural_eos_before_next_question)`;
      - Cross-checks BOTH `three_scores_summary` AND mandatory `gates.gsm8k_termination_1b` in `audit_metrics_<run_id>.json`!
    """
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: invalid or mismatched run_id in audit_metrics_{expected_run_id}.json!")
    am_ts = am_doc.get("three_scores_summary")
    if not isinstance(am_ts, dict):
        raise RuntimeError(f"{ctx}: audit_metrics_{expected_run_id}.json missing mandatory `three_scores_summary`!")
    gsm_gate = (am_doc.get("gates") or {}).get("gsm8k_termination_1b")
    if not isinstance(gsm_gate, dict):
        raise RuntimeError(f"{ctx}: audit_metrics_{expected_run_id}.json missing mandatory `gates.gsm8k_termination_1b` (`Astra R10-1/R10-2`)!")
    if (
        str(gsm_gate.get("benchmark") or "") != "gsm8k"
        or str(gsm_gate.get("protocol") or "") != "eos_only_no_external_stops"
        or isinstance(gsm_gate.get("n_items"), bool)
        or not isinstance(gsm_gate.get("n_items"), int)
        or int(gsm_gate["n_items"]) != 1319
    ):
        raise RuntimeError(f"{ctx}: invalid `gates.gsm8k_termination_1b` header in audit_metrics_{expected_run_id}.json: {gsm_gate!r}!")

    if not isinstance(gsm_rows, list) or len(gsm_rows) != 1319:
        raise RuntimeError(f"{ctx}: expected 1319 paired GSM8K rows in audit_gsm8k_paired_{expected_run_id}.json!")

    raw_ids: List[str] = []
    raw_st: List[float] = []
    raw_fa: List[float] = []
    raw_nat: List[float] = []
    seen_ids: Set[str] = set()
    counts = {"nat": 0, "fa": 0, "st": 0, "cont": 0, "final_nat": 0, "cap": 0}

    for idx_r, r in enumerate(gsm_rows):
        if not isinstance(r, dict):
            raise RuntimeError(f"{ctx}: GSM8K row {idx_r} is not a dict!")
        raw_id = r.get("id")
        if raw_id is None or isinstance(raw_id, bool) or not isinstance(raw_id, str) or not raw_id.strip():
            raise RuntimeError(f"{ctx}: missing or non-string GSM8K item ID {raw_id!r} at row {idx_r}!")
        sid = raw_id.strip()
        if sid in seen_ids:
            raise RuntimeError(f"{ctx}: duplicate GSM8K item ID {sid!r}!")
        seen_ids.add(sid)

        for req_fk in (
            "first_answer_correct",
            "self_terminated_correct",
            "natural_eos_before_next_question",
            "final_natural_eos",
            "continued_into_new_question",
            "hit_delimiter",
            "cap_exhausted",
        ):
            if req_fk not in r:
                raise RuntimeError(f"{ctx}: row {sid!r} missing mandatory termination field {req_fk!r} (`Astra R10-1/R10-2`)!")

        fa_v = r["first_answer_correct"]
        st_v = r["self_terminated_correct"]
        if isinstance(fa_v, bool) or not isinstance(fa_v, (int, float)) or not math.isfinite(float(fa_v)) or float(fa_v) not in (0.0, 1.0):
            raise RuntimeError(f"{ctx}: non-binary first_answer_correct={fa_v!r} on {sid!r}!")
        if isinstance(st_v, bool) or not isinstance(st_v, (int, float)) or not math.isfinite(float(st_v)) or float(st_v) not in (0.0, 1.0):
            raise RuntimeError(f"{ctx}: non-binary self_terminated_correct={st_v!r} on {sid!r}!")

        ne_v = r["natural_eos_before_next_question"]
        fn_v = r["final_natural_eos"]
        cn_v = r["continued_into_new_question"]
        ce_v = r["cap_exhausted"]
        hd_v = r["hit_delimiter"]
        if type(ne_v) is not bool or type(fn_v) is not bool or type(cn_v) is not bool or type(ce_v) is not bool:
            raise RuntimeError(
                f"{ctx}: strictly typed boolean termination fields required on {sid!r} (got nat={ne_v!r}, final={fn_v!r}, cont={cn_v!r}, cap={ce_v!r}; `Astra R10-2`)!"
            )
        if hd_v is not None and (type(hd_v) is not str or hd_v not in VALID_GSM8K_HIT_DELIMITERS):
            raise RuntimeError(f"{ctx}: invalid hit_delimiter={hd_v!r} on {sid!r} (`Astra R10-1`)!")
        if cn_v is not (hd_v is not None):
            raise RuntimeError(
                f"{ctx}: contradictory continued_into_new_question={cn_v!r} vs hit_delimiter={hd_v!r} on {sid!r} (`Astra R10-1`)!"
            )
        if fn_v and ce_v:
            raise RuntimeError(
                f"{ctx}: impossible simultaneous final_natural_eos=True and cap_exhausted=True on {sid!r} (`Astra R10-1/R10-2`)!"
            )
        exp_nat_b = fn_v and (not cn_v)
        if ne_v is not exp_nat_b:
            raise RuntimeError(
                f"{ctx}: contradictory underlying EOS fields on {sid!r}: natural_eos_before_next_question={ne_v} "
                f"!= (final_natural_eos={fn_v} AND NOT continued_into_new_question={cn_v}) (`Astra R9-1/R10-2`)!"
            )
        exp_st_f = 1.0 if (float(fa_v) == 1.0 and ne_v) else 0.0
        if float(st_v) != exp_st_f:
            raise RuntimeError(
                f"{ctx}: contradictory self_terminated_correct={st_v} != (first_ans={fa_v} AND nat_eos={ne_v}) on {sid!r}!"
            )

        if ne_v:
            counts["nat"] += 1
        if float(fa_v) == 1.0:
            counts["fa"] += 1
        if float(st_v) == 1.0:
            counts["st"] += 1
        if cn_v:
            counts["cont"] += 1
        if fn_v:
            counts["final_nat"] += 1
        if ce_v:
            counts["cap"] += 1
        raw_ids.append(sid)
        raw_st.append(float(st_v))
        raw_fa.append(float(fa_v))
        raw_nat.append(1.0 if ne_v else 0.0)

    if seen_ids != CANONICAL_GSM8K_ITEM_IDS:
        missing_g = sorted(CANONICAL_GSM8K_ITEM_IDS - seen_ids)[:5]
        extra_g = sorted(seen_ids - CANONICAL_GSM8K_ITEM_IDS)[:5]
        raise RuntimeError(
            f"{ctx}: GSM8K item IDs do not match canonical 1,319 `gsm8k_0..gsm8k_1318` IDs (missing={missing_g}, extra={extra_g}; `Astra R10-1`)!"
        )

    aligned_ids, st_vec = _align_and_validate_paired_vector_by_id(
        raw_ids, raw_st, reference_ids=reference_ids, expected_count=1319, label=ctx
    )
    _, nat_vec = _align_and_validate_paired_vector_by_id(
        raw_ids, raw_nat, reference_ids=aligned_ids, expected_count=1319, label=f"{ctx}_nateos"
    )
    _, fa_vec = _align_and_validate_paired_vector_by_id(
        raw_ids, raw_fa, reference_ids=aligned_ids, expected_count=1319, label=f"{ctx}_firstans"
    )

    for sum_k, cnt_v in (
        ("gsm8k_natural_eos_before_delim", counts["nat"]),
        ("gsm8k_first_answer_acc", counts["fa"]),
        ("gsm8k_self_terminated_acc", counts["st"]),
    ):
        obs_s = _require_finite_float_in(am_ts, sum_k, 0.0, 1.0, f"{ctx} three_scores_summary")
        if abs(obs_s - (cnt_v / 1319.0)) > 1e-6:
            raise RuntimeError(f"{ctx}: three_scores_summary {sum_k}={obs_s:.6f} contradicts paired GSM8K ({cnt_v}/1319)!")

    for gate_k, cnt_v in (
        ("first_answer_accuracy", counts["fa"]),
        ("self_terminated_accuracy", counts["st"]),
        ("natural_eos_before_next_question_rate", counts["nat"]),
        ("continued_into_new_question_rate", counts["cont"]),
        ("final_natural_eos_rate", counts["final_nat"]),
        ("cap_exhaustion_rate", counts["cap"]),
    ):
        obs_g = _require_finite_float_in(gsm_gate, gate_k, 0.0, 1.0, f"{ctx} gates.gsm8k_termination_1b")
        if abs(obs_g - (cnt_v / 1319.0)) > 1e-6:
            raise RuntimeError(
                f"{ctx}: gates.gsm8k_termination_1b.{gate_k}={obs_g:.6f} contradicts paired GSM8K ({cnt_v}/1319; `Astra R10-1`)!"
            )

    return aligned_ids, st_vec, nat_vec, fa_vec, counts


def verify_olmo2_orig_precondition_strict(
    olmo_pre_doc: Any,
    olmo_am_doc: Any,
    olmo_gsm_rows: Any,
    *,
    ctx: str = "OLMo-2 Orig precondition",
) -> bool:
    """
    Shared strict 3-file verifier across `Step 1`, `prepare_step2_assets`, `step2_shard`, and `step2_analyze`
    (`Astra R9-1` & `Astra R10-1`): validates finite `threshold == 0.80`, `precondition_sha256`, `audit_protocol_hash`,
    canonical 1,319 `gsm8k_0..gsm8k_1318` IDs, `hit_delimiter` / `cap_exhausted` / `gates.gsm8k_termination_1b`
    consistency, and exact rational `Fraction(nat_cnt, 1319) >= Fraction(4, 5)` inclusion decision!
    """
    if not isinstance(olmo_pre_doc, dict) or str(olmo_pre_doc.get("model") or "") != "allenai/OLMo-2-0425-1B":
        raise RuntimeError(f"{ctx}: invalid model identity in olmo2_orig_precondition.json: {olmo_pre_doc!r}")
    pre_sha = str(olmo_pre_doc.get("precondition_sha256") or "").strip()
    if re.fullmatch(r"[0-9a-f]{64}", pre_sha) is None:
        raise RuntimeError(f"{ctx}: invalid or missing 64-hex precondition_sha256!")
    pre_body = {k: v for k, v in olmo_pre_doc.items() if k != "precondition_sha256"}
    if _canonical_hash(pre_body) != pre_sha:
        raise RuntimeError(f"{ctx}: olmo2_orig_precondition.json failed SHA-256 authentication!")
    thresh = olmo_pre_doc.get("threshold")
    if (
        isinstance(thresh, bool)
        or not isinstance(thresh, (int, float))
        or not math.isfinite(float(thresh))
        or Fraction(str(float(thresh))) != Fraction(4, 5)
    ):
        raise RuntimeError(f"{ctx}: non-finite or invalid threshold={thresh!r} != 0.80 (`Astra R10-1`)!")
    pre_proto = str(olmo_pre_doc.get("audit_protocol_hash") or "").strip()
    if not pre_proto:
        raise RuntimeError(f"{ctx}: missing audit_protocol_hash in olmo2_orig_precondition.json!")

    if not isinstance(olmo_am_doc, dict) or str(olmo_am_doc.get("run_id") or "") != "orig_olmo2_0425_1b":
        raise RuntimeError(f"{ctx}: invalid run_id in audit_metrics_orig_olmo2_0425_1b.json!")
    am_proto = str(olmo_am_doc.get("protocol_hash") or "").strip()
    if not am_proto or am_proto != pre_proto:
        raise RuntimeError(f"{ctx}: audit_protocol_hash ({pre_proto!r}) != audit_metrics protocol_hash ({am_proto!r})!")

    _, _, _, _, counts = verify_gsm8k_paired_and_audit_metrics_strict(
        olmo_gsm_rows,
        olmo_am_doc,
        expected_run_id="orig_olmo2_0425_1b",
        ctx=ctx,
    )
    nat_cnt = counts["nat"]
    fa_cnt = counts["fa"]
    st_cnt = counts["st"]
    for k_sum, exp_m in (
        ("gsm8k_natural_eos_before_delim", nat_cnt / 1319.0),
        ("gsm8k_first_answer_acc", fa_cnt / 1319.0),
        ("gsm8k_self_terminated_acc", st_cnt / 1319.0),
    ):
        obs_v = olmo_pre_doc.get(k_sum)
        if isinstance(obs_v, bool) or not isinstance(obs_v, (int, float)) or not math.isfinite(float(obs_v)):
            raise RuntimeError(f"{ctx}: non-finite {k_sum}={obs_v!r} in precondition!")
        if abs(float(obs_v) - exp_m) > 1e-6:
            raise RuntimeError(f"{ctx}: precondition {k_sum}={obs_v} contradicts paired GSM8K mean {exp_m:.6f}!")

    recomp_enabled = Fraction(nat_cnt, 1319) >= Fraction(4, 5)
    if type(olmo_pre_doc.get("olmo2_replication_enabled")) is not bool or olmo_pre_doc["olmo2_replication_enabled"] is not recomp_enabled:
        raise RuntimeError(
            f"{ctx}: olmo2_replication_enabled={olmo_pre_doc.get('olmo2_replication_enabled')!r} "
            f"contradicts exact rational threshold ({nat_cnt}/1319 >= 0.80 -> {recomp_enabled})!"
        )
    return recomp_enabled


def _startup_preflight_banner(require_datacenter_gpu: bool = True) -> Dict[str, Any]:
    """Verify frozen Stage-2 SHA-256s and datacenter GPU allowlist before any campaign action."""
    frozen = verify_frozen_stage2_files_untouched(log_banner=True)
    hw_stack = _collect_hardware_and_stack_provenance()
    if require_datacenter_gpu and torch.cuda.is_available():
        prof = detect_hardware_profile(strict_arch_check=True)
        validate_wave3_datacenter_hardware(prof, context_label="post_review_campaign")
    print(f"[post-review-campaign] Hardware provenance: {json.dumps(hw_stack)}", flush=True)
    return {"frozen_hashes": frozen, "hardware": hw_stack}


def _get_private_hf_api() -> Tuple[Any, str]:
    from huggingface_hub import HfApi

    tok = ""
    for cand in (
        os.environ.get("HF_TOKEN", ""),
        os.environ.get("HUGGING_FACE_HUB_TOKEN", ""),
        Path("/var/tmp/neo_jp/.hf_token_stage2").read_text().strip()
        if Path("/var/tmp/neo_jp/.hf_token_stage2").is_file()
        else "",
        Path("/root/.hf_token_stage2").read_text().strip() if Path("/root/.hf_token_stage2").is_file() else "",
    ):
        if cand.strip():
            tok = cand.strip()
            break
    if not tok:
        raise RuntimeError("Missing HF_TOKEN for Private HF sync.")
    api = HfApi(token=tok)
    info = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model")
    if not bool(getattr(info, "private", False)):
        raise PermissionError(f"Refusing non-private HF repo {PRIVATE_HF_REPO}!")
    try:
        setattr(api, "_neo_inspected_repo_info", info)
    except Exception:
        pass
    return api, tok


def _resolve_assigned_physical_gpu_index() -> int:
    """Resolve physical `nvidia-smi` GPU index honoring `CUDA_VISIBLE_DEVICES`."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return 0
    first = cvd.split(",")[0].strip()
    if first.isdigit():
        return int(first)
    # UUID mapping fallback
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).strip()
    for ln in out.splitlines():
        idx_s, uuid_s = [p.strip() for p in ln.split(",", 1)]
        if uuid_s == first:
            return int(idx_s)
    return 0


def _gpu_free_gib(phys_gpu: Optional[int] = None) -> float:
    gid = _resolve_assigned_physical_gpu_index() if phys_gpu is None else int(phys_gpu)
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gid), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out) / 1024.0


def _gpu_total_gib(phys_gpu: Optional[int] = None) -> float:
    if not torch.cuda.is_available():
        return 80.0
    gid = _resolve_assigned_physical_gpu_index() if phys_gpu is None else int(phys_gpu)
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gid), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out) / 1024.0


def _run_vllm_batch_in_isolated_subprocess(
    work_dir: Path,
    model_path: str,
    prompts: Sequence[str],
    *,
    stop_sequences: Optional[Sequence[str]] = None,
    peft_lora_dir: Optional[str | Path] = None,
    max_lora_rank: int = 64,
    max_tokens: int = 2048,
) -> List[Dict[str, Any]]:
    """Execute a single cold-start vLLM batch inside an isolated child process so 100% of EngineCore VRAM exits cleanly (`P1-1`)."""
    req_f = work_dir / f"_vllm_iso_req_{os.getpid()}_{time.time_ns()}.json"
    out_f = work_dir / f"_vllm_iso_out_{os.getpid()}_{time.time_ns()}.json"
    req_f.write_text(
        json.dumps(
            {
                "model_path": str(model_path),
                "prompts": list(prompts),
                "stop_sequences": list(stop_sequences) if stop_sequences else None,
                "peft_lora_dir": str(peft_lora_dir) if peft_lora_dir else None,
                "max_lora_rank": int(max_lora_rank),
                "max_tokens": int(max_tokens),
            }
        ),
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [sys.executable, __file__, "--_internal_gate1a_vllm_worker", "--worker_in", str(req_f), "--worker_out", str(out_f)],
            check=True,
            cwd=str(REPO_ROOT),
        )
        return json.loads(out_f.read_text(encoding="utf-8"))
    finally:
        req_f.unlink(missing_ok=True)
        out_f.unlink(missing_ok=True)


def _internal_gate1a_vllm_worker(req_json: Path, out_json: Path) -> None:
    os.environ["HF_TOKEN"] = ""
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    payload = json.loads(req_json.read_text(encoding="utf-8"))
    recs = _vllm_generate_with_tokens(
        payload["model_path"],
        payload["prompts"],
        max_tokens=int(payload.get("max_tokens", 2048)),
        stop_sequences=payload.get("stop_sequences"),
        peft_lora_dir=payload.get("peft_lora_dir"),
        max_lora_rank=int(payload.get("max_lora_rank", 64)),
    )
    out_json.write_text(json.dumps(recs), encoding="utf-8")


def _run_three_score_audit_in_subprocess(
    model_path: str,
    *,
    run_id: str,
    out_dir: Path,
    orig_model_path: Optional[str] = None,
    probe_jsonl: Optional[Path] = None,
    heldout_math_questions_jsonl: Optional[str | Path] = None,
    heldout_math_answers_jsonl: Optional[str | Path] = None,
    include_code_grid: bool = True,
    include_mcq_cyclic: bool = True,
    include_real_512_spotcheck: bool = False,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run each model's single-vLLM-session Three-Score audit in a fresh OS subprocess (`P1-1` zero VRAM leak)."""
    cmd = [
        sys.executable,
        "-m",
        "neo_modern.contract_audit_eval",
        "--model_path",
        str(model_path),
        "--run_id",
        str(run_id),
        "--out_dir",
        str(out_dir),
    ]
    if orig_model_path:
        cmd.extend(["--orig_model_path", str(orig_model_path)])
    if probe_jsonl:
        cmd.extend(["--probe_jsonl", str(probe_jsonl)])
    if heldout_math_questions_jsonl and heldout_math_answers_jsonl:
        cmd.extend(
            [
                "--heldout_math_questions_jsonl",
                str(heldout_math_questions_jsonl),
                "--heldout_math_answers_jsonl",
                str(heldout_math_answers_jsonl),
            ]
        )
    if not include_code_grid:
        cmd.append("--skip_code_grid")
    if not include_mcq_cyclic:
        cmd.append("--skip_mcq_cyclic")
    if include_real_512_spotcheck:
        cmd.append("--include_real_512_spotcheck")

    run_env = dict(env or os.environ)
    run_env["PYTHONPATH"] = str(REPO_ROOT)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=run_env, check=True)
    return json.loads((out_dir / f"audit_metrics_{run_id}.json").read_text(encoding="utf-8"))


@contextlib.contextmanager
def _exclusive_solo_eval_lock(lock_path: Path) -> Iterator[None]:
    """Hard OS file-level mutex guaranteeing solo GPU execution during evaluation phases."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        lf.write(f"pid={os.getpid()} ts={time.time()}\n")
        lf.flush()
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _safe_extract_archive(archive_path: str | Path, dest_dir: Path) -> None:
    """
    Format-aware (`gzip` vs `zstd` magic-byte detection regardless of suffix) and path-traversal-safe
    archive extractor (`P1-12` fix).
    """
    ap = Path(archive_path)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with open(ap, "rb") as fh:
        magic = fh.read(4)

    def _validate_tar_members(tf: tarfile.TarFile) -> None:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink archive member {member.name!r} in {ap}")
            target = (dest_resolved / member.name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Refusing path-traversal archive member {member.name!r} in {ap}")

    if magic[:2] == b"\x1f\x8b":
        with tarfile.open(ap, "r:gz") as tf:
            _validate_tar_members(tf)
            tf.extractall(path=str(dest_resolved))
    elif magic == b"\x28\xb5\x2f\xfd":
        tmp_tar = dest_resolved / "_decompressed_bundle.tar"
        try:
            try:
                import zstandard as zstd  # type: ignore

                dctx = zstd.ZstdDecompressor()
                with open(ap, "rb") as ifh, open(tmp_tar, "wb") as ofh:
                    dctx.copy_stream(ifh, ofh)
            except ImportError:
                subprocess.run(["zstd", "-d", "-f", str(ap), "-o", str(tmp_tar)], check=True)
            with tarfile.open(tmp_tar, "r:") as tf:
                _validate_tar_members(tf)
                tf.extractall(path=str(dest_resolved))
        finally:
            tmp_tar.unlink(missing_ok=True)
    else:
        with tarfile.open(ap, "r:*") as tf:
            _validate_tar_members(tf)
            tf.extractall(path=str(dest_resolved))


_REGISTERED_SPEC_CACHE: Optional[Dict[str, Tuple[Any, str]]] = None


def _lookup_registered_spec(run_id: str) -> Optional[Tuple[Any, str]]:
    """Lookup official `(ExperimentSpec, source_family)` across Stage-2, Wave-3, and Step-2 registries (`P0-02`)."""
    global _REGISTERED_SPEC_CACHE
    if _REGISTERED_SPEC_CACHE is None:
        cache: Dict[str, Tuple[Any, str]] = {}
        for sp in build_stage2_manifest():
            cache[sp.run_id] = (sp, "stage2")
        for sp in build_wave3_specs():
            cache[sp.run_id] = (sp, "wave3")
        for sp in build_step2_specs():
            cache[sp.run_id] = (sp, "step2")
        for sp in build_step2_extension_31004_specs():
            cache[sp.run_id] = (sp, "step2_ext")
        _REGISTERED_SPEC_CACHE = cache
    return _REGISTERED_SPEC_CACHE.get(run_id)


def _pull_vaulted_bundle(
    run_id: str,
    dest_root: Path,
    api: Any,
    tok: str,
    remote_files: Optional[Set[str]] = None,
) -> Path:
    """Download and verify a vaulted LoRA bundle (`vaulted_step1_adapters` or `runs/<run_id>`)."""
    from huggingface_hub import hf_hub_download

    def _validate_bundle_meta_strict(bdir_check: Path) -> None:
        meta_obj = json.loads((bdir_check / "adapter_meta.json").read_text(encoding="utf-8"))
        if str(meta_obj.get("run_id") or "") != str(run_id):
            raise ValueError(f"Bundle run_id mismatch in {bdir_check}: {meta_obj.get('run_id')!r} != {run_id!r}")
        w_sha_expected = str(meta_obj.get("weights_sha256") or "").strip()
        if re.fullmatch(r"[0-9a-f]{64}", w_sha_expected) is None:
            raise ValueError(f"Bundle {bdir_check} lacks mandatory lowercase 64-hex weights_sha256 in adapter_meta.json!")
        sh_actual = str(meta_obj.get("spec_hash") or "").strip()
        if not sh_actual:
            raise ValueError(f"Bundle {bdir_check} lacks mandatory pinned spec_hash in adapter_meta.json!")

        reg_hit = _lookup_registered_spec(run_id)
        if reg_hit is not None:
            reg_sp, fam = reg_hit
            if reg_sp.spec_hash and sh_actual != str(reg_sp.spec_hash):
                raise ValueError(
                    f"Bundle {bdir_check} spec_hash={sh_actual!r} != registered {fam} spec_hash={reg_sp.spec_hash!r}!"
                )
            if fam in ("stage2", "wave3") and reg_sp.probe_tag == "qwen3_probe":
                p_sha = str(meta_obj.get("probe_sha256") or "").strip()
                pinned_hist = PINNED_PRE_PROBE_SHA_STAGE2_BUNDLES.get(str(run_id)) if fam == "stage2" else None
                if (
                    not p_sha
                    and pinned_hist is not None
                    and w_sha_expected == pinned_hist[0]
                    and str(meta_obj.get("training_hash") or "").strip() == pinned_hist[1]
                ):
                    pass
                elif (not p_sha) or p_sha != CANONICAL_QWEN3_PROBE_SHA256:
                    raise ValueError(
                        f"Bundle {bdir_check} missing or mismatched probe_sha256={p_sha!r} != canonical {CANONICAL_QWEN3_PROBE_SHA256}!"
                    )
            if fam == "wave3" and reg_sp.dataset_tag == "qwen3_8b_10k":
                th_act = str(meta_obj.get("training_hash") or "").strip()
                th_exp = expected_training_hash_for_wave3_spec(reg_sp, dataset_sha256=CANONICAL_QWEN3_DATASET_SHA256)
                if (not th_act) or th_act != th_exp:
                    raise ValueError(f"Wave-3 bundle {bdir_check} missing or mismatched training_hash={th_act!r} != expected {th_exp}!")
                ds_act = str(meta_obj.get("dataset_sha256") or "").strip()
                if (not ds_act) or ds_act != CANONICAL_QWEN3_DATASET_SHA256:
                    raise ValueError(
                        f"Wave-3 bundle {bdir_check} missing or mismatched dataset_sha256={ds_act!r} != canonical {CANONICAL_QWEN3_DATASET_SHA256}!"
                    )

        if (bdir_check / "train_manifest.json").is_file():
            tman = json.loads((bdir_check / "train_manifest.json").read_text(encoding="utf-8"))
            for xk in ("run_id", "spec_hash", "weights_sha256", "probe_sha256", "training_hash", "dataset_sha256"):
                tm_v = str(tman.get(xk) or "").strip()
                am_v = str(meta_obj.get(xk) or "").strip()
                if (xk in tman or am_v) and tm_v != am_v:
                    raise ValueError(
                        f"Bundle train_manifest.json {xk}={tm_v!r} contradicts adapter_meta.json {xk}={am_v!r} in {bdir_check}!"
                    )
        if (bdir_check / "TRAIN_DONE.json").is_file():
            td_doc = json.loads((bdir_check / "TRAIN_DONE.json").read_text(encoding="utf-8"))
            td_prov = td_doc.get("provenance") if isinstance(td_doc.get("provenance"), dict) else {}
            for xk in ("run_id", "spec_hash", "weights_sha256", "probe_sha256", "training_hash", "dataset_sha256"):
                td_v = str(td_doc.get(xk) or td_prov.get(xk) or "").strip()
                am_v = str(meta_obj.get(xk) or "").strip()
                if td_v and td_v != am_v:
                    raise ValueError(
                        f"Bundle TRAIN_DONE.json {xk}={td_v!r} contradicts adapter_meta.json {xk}={am_v!r} in {bdir_check}!"
                    )

        actual_w_sha = compute_model_dir_weights_sha256(bdir_check / "adapter_weights.safetensors")
        if actual_w_sha != w_sha_expected:
            raise ValueError(f"Bundle weights SHA-256 mismatch for {run_id}: {actual_w_sha} != {w_sha_expected}")

    bdir = dest_root / run_id
    if (bdir / "adapter_meta.json").is_file() and (bdir / "adapter_weights.safetensors").is_file():
        _validate_bundle_meta_strict(bdir)
        return bdir

    rset = remote_files if remote_files is not None else set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model"))
    v_tar = f"{PRIVATE_HF_SUBDIR}/vaulted_step1_adapters/{run_id}/adapter_bundle.tar.gz"
    v_sha = f"{PRIVATE_HF_SUBDIR}/vaulted_step1_adapters/{run_id}/vault_sha256.json"
    r_zst = f"{PRIVATE_HF_SUBDIR}/runs/{run_id}/train_done_adapter.tar.zst"

    if v_tar in rset:
        bdir.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=v_tar, token=tok)
        _safe_extract_archive(dl, bdir)
        if v_sha in rset:
            sdl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=v_sha, token=tok)
            v_obj = json.loads(Path(sdl).read_text(encoding="utf-8"))
            actual_w = hashlib.sha256((bdir / "adapter_weights.safetensors").read_bytes()).hexdigest()
            if v_obj.get("adapter_weights_sha256") and actual_w != v_obj["adapter_weights_sha256"]:
                raise ValueError(f"Vault SHA-256 mismatch for {run_id}: {actual_w} != {v_obj['adapter_weights_sha256']}")
    elif r_zst in rset:
        bdir.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=r_zst, token=tok)
        _safe_extract_archive(dl, bdir)
        if not (bdir / "adapter_meta.json").is_file():
            meta_r = f"{PRIVATE_HF_SUBDIR}/runs/{run_id}/adapter_meta.json"
            if meta_r in rset:
                mdl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=meta_r, token=tok)
                (bdir / "adapter_meta.json").write_bytes(Path(mdl).read_bytes())
    else:
        raise FileNotFoundError(f"Vaulted adapter bundle not found on Private HF for {run_id!r}")

    if not ((bdir / "adapter_meta.json").is_file() and (bdir / "adapter_weights.safetensors").is_file()):
        raise RuntimeError(f"Extracted bundle {bdir} missing adapter_meta.json or adapter_weights.safetensors")
    _validate_bundle_meta_strict(bdir)
    return bdir


# ==============================================================================
# Isolated Child Subprocess Worker for vLLM Arm-N Trajectory Generation
# ==============================================================================


def _internal_vllm_arm_n_worker(in_jsonl: Path, out_jsonl: Path, model_name: str) -> None:
    """Run in a dedicated child subprocess so 100% of vLLM CUDA allocations exit cleanly (`Claude P1-1`)."""
    os.environ["HF_TOKEN"] = ""
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    cfg = FROZEN_TEACHER_DECODING_CONFIG
    rows = [json.loads(ln) for ln in in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(model_name)
    filtered_rows: List[Dict[str, Any]] = []
    prompts: List[str] = []
    for r in rows:
        fmt = _format_non_thinking_prompt(str(r["prompt"]), tok)
        if len(tok.encode(fmt, add_special_tokens=False)) <= int(cfg["max_prompt_tokens"]):
            filtered_rows.append(r)
            prompts.append(fmt)

    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.86,
        max_model_len=int(cfg["cutoff_len"]),
        enforce_eager=True,
    )
    sp = SamplingParams(
        temperature=float(cfg["temperature"]),
        top_p=float(cfg["top_p"]),
        max_tokens=int(cfg["max_new_tokens"]),
        seed=int(cfg["seed"]),
    )
    outs = llm.generate(prompts, sp)
    t_eos_set = resolve_model_eos_id_set(model_name, tok)
    recs = []
    for row, out in zip(filtered_rows, outs):
        comp = out.outputs[0]
        raw_sr = getattr(comp, "stop_reason", None)
        # Normalize secondary native EOS token ID hits to `teacher_stop_reason=None` so `train_kd.py` recognizes native EOS!
        norm_sr = None if (raw_sr is None or (isinstance(raw_sr, int) and int(raw_sr) in t_eos_set)) else raw_sr
        recs.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source": row.get("source") or f"teacher:{model_name}",
                "task_category": row.get("task_category", ""),
                "prompt": row["prompt"],
                "response": _strip_empty_think_prefix(comp.text).strip(),
                "teacher_finish_reason": comp.finish_reason,
                "teacher_stop_reason": norm_sr,
                "teacher_num_tokens": len(comp.token_ids),
            }
        )
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in recs) + "\n", encoding="utf-8")


# ==============================================================================
# Phase 1: Prepare & Freeze Step-2 Corpora (`R, T, N, OLMo`), Precondition & Heldout-1600
# ==============================================================================


def phase_prepare_step2_assets(work_dir: Path, *, dry_run_no_gpu: bool = False) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from transformers import AutoTokenizer

    verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    _startup_preflight_banner(require_datacenter_gpu=(not dry_run_no_gpu))
    api, tok = _get_private_hf_api()
    pub_api = HfApi()
    data_dir = work_dir / "data_cache"
    held_dir = work_dir / "heldout_math_1600"
    raw_gen_cache_dir = work_dir / "raw_vllm_generations_cache"
    for _d in ((data_dir, held_dir) if dry_run_no_gpu else (data_dir, held_dir, raw_gen_cache_dir)):
        _d.mkdir(parents=True, exist_ok=True)

    # 1. Pull teacher corpora AND probes FIRST (`P0-07` & `Astra R9-2`: mandatory `.meta.json` & canonical SHA verification!)
    for fn in (
        "qwen3_8b_10k.jsonl",
        "qwen3_8b_10k.jsonl.meta.json",
        "qwen3_probe.jsonl",
        "qwen3_probe.jsonl.meta.json",
        "olmo2_7b_10k.jsonl",
        "olmo2_7b_10k.jsonl.meta.json",
        "olmo2_probe.jsonl",
        "olmo2_probe.jsonl.meta.json",
    ):
        local_p = data_dir / fn
        if not local_p.is_file():
            dl = hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=f"{PRIVATE_HF_SUBDIR}/data_cache/{fn}",
                token=tok,
            )
            local_p.write_bytes(Path(dl).read_bytes())

    q_id_rep = validate_dataset_identity(
        data_dir / "qwen3_8b_10k.jsonl",
        data_dir / "qwen3_probe.jsonl",
        expected_dataset_tag="qwen3_8b_10k",
        expected_probe_tag="qwen3_probe",
        expected_generator_model="Qwen/Qwen3-8B",
        expected_tokenizer_family="qwen3",
        expected_count=STEP2_REQUIRED_EXAMPLES,
        require_probe=True,
    )
    o_id_rep = validate_dataset_identity(
        data_dir / "olmo2_7b_10k.jsonl",
        data_dir / "olmo2_probe.jsonl",
        expected_dataset_tag="olmo2_7b_10k",
        expected_probe_tag="olmo2_probe",
        expected_generator_model="allenai/OLMo-2-1124-7B-Instruct",
        expected_tokenizer_family="olmo2",
        expected_count=STEP2_REQUIRED_EXAMPLES,
        require_probe=True,
    )
    if STEP2_REQUIRED_EXAMPLES == 10000:
        if hashlib.sha256((data_dir / "qwen3_8b_10k.jsonl").read_bytes()).hexdigest() != CANONICAL_QWEN3_DATASET_SHA256:
            raise RuntimeError("qwen3_8b_10k.jsonl raw file SHA-256 mismatch against CANONICAL_QWEN3_DATASET_SHA256 (`Astra R9-2`)!")
        if hashlib.sha256((data_dir / "qwen3_probe.jsonl").read_bytes()).hexdigest() != CANONICAL_QWEN3_PROBE_SHA256:
            raise RuntimeError("qwen3_probe.jsonl raw file SHA-256 mismatch against CANONICAL_QWEN3_PROBE_SHA256 (`Astra R9-2`)!")
        if (q_id_rep.get("meta") or {}).get("dataset_sha256") != "05686d4fe01144c6d79c81cb978c1f11f9c210fb2b2f4111feeb13187f532458":
            raise RuntimeError("qwen3_8b_10k.jsonl canonical dataset_sha256 mismatch!")
        if (o_id_rep.get("meta") or {}).get("dataset_sha256") != CANONICAL_OLMO2_DATASET_META_SHA256:
            raise RuntimeError("olmo2_7b_10k.jsonl canonical dataset_sha256 mismatch (`Astra R9-2`)!")
        if (o_id_rep.get("probe_meta") or {}).get("dataset_sha256") != CANONICAL_OLMO2_PROBE_META_SHA256:
            raise RuntimeError("olmo2_probe.jsonl canonical dataset_sha256 mismatch (`Astra R9-2`)!")

    def _reject_any_dry_run_stubs(rows_chk: Sequence[Dict[str, Any]], label_chk: str) -> None:
        for idx_s, r_s in enumerate(rows_chk):
            resp_s = str(r_s.get("response") or "")
            if ("is_dry_run_stub" in r_s and r_s.get("is_dry_run_stub") is not False) or "stub dry-run" in resp_s.lower():
                raise RuntimeError(f"Placeholder dry-run stub detected in {label_chk} at row {idx_s} (id={r_s.get('id')!r}; `Astra R9-2/R10 §5.4`)!")

    qwen_t_raw = [json.loads(ln) for ln in (data_dir / "qwen3_8b_10k.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_t_raw = [json.loads(ln) for ln in (data_dir / "olmo2_7b_10k.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    probes_all = [
        json.loads(ln)
        for pfn in ("qwen3_probe.jsonl", "olmo2_probe.jsonl")
        for ln in (data_dir / pfn).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    _reject_any_dry_run_stubs(qwen_t_raw, "qwen3_8b_10k.jsonl")
    _reject_any_dry_run_stubs(olmo_t_raw, "olmo2_7b_10k.jsonl")
    _reject_any_dry_run_stubs(probes_all, "probes")

    meta_t_existing = json.loads((data_dir / "qwen3_8b_10k.jsonl.meta.json").read_text(encoding="utf-8"))
    meta_o_existing = json.loads((data_dir / "olmo2_7b_10k.jsonl.meta.json").read_text(encoding="utf-8"))
    verify_teacher_decoding_parity(meta_t_existing, FROZEN_TEACHER_DECODING_CONFIG)
    verify_teacher_decoding_parity(meta_o_existing, FROZEN_TEACHER_DECODING_CONFIG)

    # 2. Full-corpus subword parity & OLMo-2 shared-EOS (100257) assertion
    q_stu_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    q_tea_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    o_stu_tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B")
    o_tea_tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-1124-7B-Instruct")

    q_parity = verify_teacher_student_subword_parity(q_stu_tok, q_tea_tok, [r["response"] for r in qwen_t_raw])
    o_parity = verify_teacher_student_subword_parity(
        o_stu_tok, o_tea_tok, [r["response"] for r in olmo_t_raw], expected_shared_eos_id=100257
    )
    if not q_parity["subword_parity_ok"] or not o_parity["subword_parity_ok"]:
        raise RuntimeError(f"Full-corpus subword parity check failed: qwen={q_parity}, olmo={o_parity}")

    # 3. Record pinned dataset SHAs & stream the 8 HF seed datasets (failing closed on unpinned/unknown revisions, `Astra R10 §5.2`!)
    def _require_pinned_dataset_sha(hf_id_chk: str) -> str:
        d_info = pub_api.dataset_info(hf_id_chk)
        rev_s = str(getattr(d_info, "sha", "") or "").strip()
        if not rev_s or rev_s.lower() in _INVALID_GPU_PLACEHOLDER_TOKENS or re.fullmatch(r"[0-9a-f]{7,64}", rev_s) is None:
            raise RuntimeError(
                f"Failed to resolve pinned hexadecimal commit revision for HuggingFace dataset {hf_id_chk!r} "
                f"(got {rev_s!r}; refusing unpinned streaming or `'unknown'` provenance per `Astra R10 §5.2`)!"
            )
        return rev_s

    source_revs: Dict[str, str] = {}
    for src in DEFAULT_SEED_SOURCES:
        source_revs[src.name] = _require_pinned_dataset_sha(src.hf_id)

    needed_max_idx: Dict[str, int] = {}
    for row in qwen_t_raw + olmo_t_raw:
        parsed = parse_seed_source_and_index(str(row.get("id", "")))
        if parsed is not None:
            sname, sidx = parsed
            needed_max_idx[sname] = max(needed_max_idx.get(sname, 0), sidx)

    forbidden_ids: Set[str] = {str(r.get("id", "")) for r in qwen_t_raw + olmo_t_raw + probes_all}
    forbidden_p_hashes: Set[str] = {_prompt_norm_sha256(str(r.get("prompt", ""))) for r in qwen_t_raw + olmo_t_raw + probes_all}

    source_lookup: Dict[str, Dict[int, Dict[str, Any]]] = {s.name: {} for s in DEFAULT_SEED_SOURCES}
    spare_non_math_prompts: List[Dict[str, Any]] = []
    spare_all_domain_prompts: List[Dict[str, Any]] = []
    per_source_non_math_cap = 2200
    per_source_all_domain_cap = 150

    for src in DEFAULT_SEED_SOURCES:
        cap_idx = max(needed_max_idx.get(src.name, 0) + 3200, 20000)
        ds = load_dataset(src.hf_id, src.subset, split=src.split, revision=source_revs[src.name], streaming=True)
        src_nm_cnt = 0
        src_all_cnt = 0
        for idx, raw_row in enumerate(ds):
            if idx <= needed_max_idx.get(src.name, 0) + 1200:
                source_lookup[src.name][idx] = dict(raw_row)
            cid = f"{src.name}_{idx}"
            if cid not in forbidden_ids:
                p_txt = _extract_prompt_from_hf_row(raw_row, src)
                if p_txt and _prompt_norm_sha256(p_txt) not in forbidden_p_hashes:
                    t_cat = str(raw_row.get("task_category") or raw_row.get("category") or "")
                    if src_all_cnt < per_source_all_domain_cap:
                        source_lookup[src.name][idx] = dict(raw_row)
                        spare_all_domain_prompts.append({"id": cid, "domain": src.domain, "source": src.name, "prompt": p_txt})
                        src_all_cnt += 1
                    if (
                        src.domain in ("general", "code")
                        and src.name not in MATH_SEED_SOURCE_NAMES
                        and src_nm_cnt < per_source_non_math_cap
                    ):
                        if not is_hidden_math_text(p_txt, "", src.name, task_category=t_cat):
                            spare_non_math_prompts.append(
                                {"id": cid, "domain": src.domain, "source": src.name, "task_category": t_cat, "prompt": p_txt}
                            )
                            src_nm_cnt += 1
            if idx >= cap_idx and (src.domain == "math" or src_nm_cnt >= per_source_non_math_cap):
                break

    bench_suites = load_benchmark_suites_from_hf(names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"])

    # Fable P1-6 & Astra R10 §5.2 Fix: Require pinned MATH revision & verify 500/500 distinct MATH-500 exclusions on CPU BEFORE any paid GPU generation!
    math_rev = _require_pinned_dataset_sha("DigitalLearningGmbH/MATH-lighteval")
    full_math_test = list(
        load_dataset(
            "DigitalLearningGmbH/MATH-lighteval",
            split="test",
            revision=math_rev,
        )
    )
    precheck_held_dir = work_dir / "_precheck_heldout_cpu"
    precheck_held_dir.mkdir(parents=True, exist_ok=True)
    try:
        precheck_held_man = build_math_heldout_1600(
            full_math_test,
            math500_items=bench_suites["math500"],
            gsm8k_test_items=bench_suites["gsm8k"],
            audited_training_corpora=qwen_t_raw + olmo_t_raw,
            probe_items=probes_all,
            out_dir=precheck_held_dir,
            target_count=1600,
            seed=20261217,
            require_exact_500_math500_exclusions=True,
            source_dataset_id="DigitalLearningGmbH/MATH-lighteval",
            source_dataset_revision=math_rev,
        )
    finally:
        shutil.rmtree(precheck_held_dir, ignore_errors=True)

    qwen_r_rec, qwen_t_rec, qwen_r_rep = recover_source_response_corpus(
        qwen_t_raw, source_lookup, source_revisions=source_revs, min_prompt_agreement=0.99
    )
    olmo_r_rec, olmo_t_rec, olmo_r_rep = recover_source_response_corpus(
        olmo_t_raw, source_lookup, source_revisions=source_revs, min_prompt_agreement=0.99
    )
    qwen_target_domains: Dict[str, int] = {}
    for _tr in qwen_t_rec:
        _dm = str(_tr.get("domain") or "general").strip().lower() or "general"
        qwen_target_domains[_dm] = qwen_target_domains.get(_dm, 0) + 1
    olmo_target_domains: Dict[str, int] = {}
    for _tr in olmo_t_rec:
        _dm = str(_tr.get("domain") or "general").strip().lower() or "general"
        olmo_target_domains[_dm] = olmo_target_domains.get(_dm, 0) + 1

    # Fable P0-1 Fix: Pre-filter paired `(R_i, T_i)` for response-level 13-gram & `def <func>(` collisions BEFORE joint tokenization!
    qwen_r_pre, qwen_t_pre, qwen_decontam_rep = filter_benchmark_contaminated_pairs(qwen_r_rec, qwen_t_rec, bench_suites, ngram_size=13)
    olmo_r_pre, olmo_t_pre, olmo_decontam_rep = filter_benchmark_contaminated_pairs(olmo_r_rec, olmo_t_rec, bench_suites, ngram_size=13)
    qwen_r_rep["response_decontamination"] = qwen_decontam_rep
    olmo_r_rep["response_decontamination"] = olmo_decontam_rep

    # Domain-stratified reserve teacher pairs (`code`, `math`, `general`) with durable raw generation cache (`Fable P0-1`)!
    clean_reserve_all, _ = deduplicate_against_benchmarks(spare_all_domain_prompts, bench_suites, ngram_size=13)
    stratified_reserve = stratify_reserve_prompts_by_domain(clean_reserve_all, per_domain_cap=200)
    qwen_res_r: List[Dict[str, Any]] = []
    qwen_res_t: List[Dict[str, Any]] = []
    olmo_res_r: List[Dict[str, Any]] = []
    olmo_res_t: List[Dict[str, Any]] = []

    # Astra R8-1 Fix: Isolate `--dry_run_no_gpu` into a dedicated ephemeral scratch directory (NEVER writing to
    # `raw_vllm_generations_cache`), purge any unauthenticated or placeholder files from `raw_vllm_generations_cache`,
    # cryptographically authenticate live caches against ordered `(id, prompt)` + `model_id` + `FROZEN_TEACHER_DECODING_CONFIG`,
    # and run full Arm N + final `MATH-Heldout-1600` construction during CPU rehearsal!
    dry_ephemeral_dir = work_dir / "_dry_run_ephemeral_scratch"
    shutil.rmtree(dry_ephemeral_dir, ignore_errors=True)
    if dry_run_no_gpu:
        dry_ephemeral_dir.mkdir(parents=True, exist_ok=True)
    clean_nonmath_templates = [
        r
        for r in qwen_t_pre
        if str(r.get("domain") or "") in ("general", "code")
        and str(r.get("response") or "").strip()
        and not is_hidden_math_text(
            str(r.get("prompt") or ""),
            str(r.get("response") or ""),
            str(r.get("source") or ""),
            task_category=str(r.get("task_category") or ""),
        )
    ]

    def _ordered_prompt_batch_sha256(prompts_batch: Sequence[Dict[str, Any]], model_id: str) -> str:
        return _canonical_hash(
            {
                "model_id": model_id,
                "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                "ordered_prompts": [{"id": str(p.get("id") or ""), "prompt": str(p.get("prompt") or "")} for p in prompts_batch],
            }
        )

    def _validate_authenticated_live_cache(
        durable_out: Path,
        auth_file: Path,
        prompts_batch: Sequence[Dict[str, Any]],
        model_id: str,
    ) -> Optional[List[Dict[str, Any]]]:
        if not (durable_out.is_file() and auth_file.is_file()):
            return None
        try:
            auth_doc = json.loads(auth_file.read_text(encoding="utf-8"))
            exp_in_sha = _ordered_prompt_batch_sha256(prompts_batch, model_id)
            act_out_sha = hashlib.sha256(durable_out.read_bytes()).hexdigest()
            if (
                not isinstance(auth_doc, dict)
                or auth_doc.get("is_dry_run") is not False
                or auth_doc.get("model_id") != model_id
                or auth_doc.get("decoding_config") != FROZEN_TEACHER_DECODING_CONFIG
                or auth_doc.get("ordered_prompts_sha256") != exp_in_sha
                or auth_doc.get("output_file_sha256") != act_out_sha
            ):
                return None
            cached_rows = [json.loads(ln) for ln in durable_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(cached_rows) != len(prompts_batch):
                return None
            for c_row, p_row in zip(cached_rows, prompts_batch):
                resp_txt = str(c_row.get("response") or "")
                if (
                    str(c_row.get("id") or "") != str(p_row.get("id") or "")
                    or str(c_row.get("prompt") or "") != str(p_row.get("prompt") or "")
                    or ("is_dry_run_stub" in c_row and c_row.get("is_dry_run_stub") is not False)
                    or "stub dry-run" in resp_txt.lower()
                ):
                    return None
            return cached_rows
        except Exception:
            return None

    def _generate_or_load_cached_vllm(prompts_batch: Sequence[Dict[str, Any]], cache_name: str, model_id: str) -> List[Dict[str, Any]]:
        tea_tok_chk = q_tea_tok if "Qwen" in model_id else o_tea_tok
        max_p_toks = int(FROZEN_TEACHER_DECODING_CONFIG["max_prompt_tokens"])
        eligible_prompts = [
            dict(p_row)
            for p_row in prompts_batch
            if len(tea_tok_chk.encode(_format_non_thinking_prompt(str(p_row.get("prompt") or ""), tea_tok_chk), add_special_tokens=False))
            <= max_p_toks
        ]
        if dry_run_no_gpu:
            # Never read or write `raw_gen_cache_dir`; synthesize realistic length/EOS-distributed rehearsal rows in ephemeral scratch!
            rehearsal_rows: List[Dict[str, Any]] = []
            for idx_p, p_row in enumerate(eligible_prompts):
                if clean_nonmath_templates:
                    tmpl = clean_nonmath_templates[idx_p % len(clean_nonmath_templates)]
                    syn_resp = str(tmpl["response"])
                    syn_fin = tmpl.get("teacher_finish_reason", "stop")
                    syn_stop = tmpl.get("teacher_stop_reason", None)
                    syn_ntok = int(tmpl.get("teacher_num_tokens") or max(1, len(syn_resp.split())))
                else:
                    syn_resp = " Clean rehearsal explanation step. " * 24
                    syn_fin = "stop"
                    syn_stop = None
                    syn_ntok = 144
                rehearsal_rows.append(
                    {
                        **dict(p_row),
                        "response": syn_resp,
                        "teacher_finish_reason": syn_fin,
                        "teacher_stop_reason": syn_stop,
                        "teacher_num_tokens": syn_ntok,
                        "is_dry_run_stub": True,
                    }
                )
            (dry_ephemeral_dir / cache_name).write_text(
                "\n".join(json.dumps(r, ensure_ascii=True) for r in rehearsal_rows) + "\n", encoding="utf-8"
            )
            return rehearsal_rows

        durable_out = raw_gen_cache_dir / cache_name
        auth_file = raw_gen_cache_dir / f"{cache_name}.auth.json"
        verified_cached = _validate_authenticated_live_cache(durable_out, auth_file, eligible_prompts, model_id)
        if verified_cached is not None:
            return verified_cached
        # Purge any unauthenticated, mismatched, or contaminated cache file before running live vLLM!
        durable_out.unlink(missing_ok=True)
        auth_file.unlink(missing_ok=True)

        tmp_in = raw_gen_cache_dir / f"_in_{cache_name}"
        tmp_in.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in eligible_prompts) + "\n", encoding="utf-8")
        with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
            subprocess.run(
                [sys.executable, __file__, "--_internal_vllm_worker", "--worker_in", str(tmp_in), "--worker_out", str(durable_out), "--worker_model", model_id],
                check=True,
            )
        tmp_in.unlink(missing_ok=True)
        out_sha = hashlib.sha256(durable_out.read_bytes()).hexdigest()
        auth_payload = {
            "is_dry_run": False,
            "model_id": model_id,
            "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
            "ordered_prompts_sha256": _ordered_prompt_batch_sha256(eligible_prompts, model_id),
            "output_file_sha256": out_sha,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        auth_file.write_text(json.dumps(auth_payload, indent=2), encoding="utf-8")
        verified_fresh = _validate_authenticated_live_cache(durable_out, auth_file, eligible_prompts, model_id)
        if verified_fresh is None:
            raise RuntimeError(f"Freshly generated vLLM output {durable_out} failed input/model authentication!")
        return verified_fresh

    try:
        if len(qwen_r_pre) < STEP2_REQUIRED_EXAMPLES + 150 and stratified_reserve:
            gen_res_t = _generate_or_load_cached_vllm(stratified_reserve, "raw_reserve_qwen3_8b.jsonl", "Qwen/Qwen3-8B")
            q_rr, q_rt, _ = recover_source_response_corpus(gen_res_t, source_lookup, source_revisions=source_revs, min_prompt_agreement=0.90)
            qwen_res_r, qwen_res_t, q_res_decontam = filter_benchmark_contaminated_pairs(q_rr, q_rt, bench_suites, ngram_size=13)
            qwen_r_rep["reserve_decontamination"] = q_res_decontam

        if len(olmo_r_pre) < STEP2_REQUIRED_EXAMPLES + 150 and stratified_reserve:
            gen_olmo_t = _generate_or_load_cached_vllm(stratified_reserve, "raw_reserve_olmo2_7b.jsonl", "allenai/OLMo-2-1124-7B-Instruct")
            o_rr, o_rt, _ = recover_source_response_corpus(gen_olmo_t, source_lookup, source_revisions=source_revs, min_prompt_agreement=0.90)
            olmo_res_r, olmo_res_t, o_res_decontam = filter_benchmark_contaminated_pairs(o_rr, o_rt, bench_suites, ngram_size=13)
            olmo_r_rep["reserve_decontamination"] = o_res_decontam

        # Enforce exact 10,000 jointly tokenization-valid paired examples (= 625 steps at mb=4, ga=4!) with like-for-like domain replenishment!
        qwen_r, qwen_t, qwen_joint_rep = enforce_exact_joint_valid_pair_count(
            qwen_r_pre, qwen_t_pre, q_stu_tok, q_tea_tok, reserve_r=qwen_res_r, reserve_t=qwen_res_t, required_count=STEP2_REQUIRED_EXAMPLES, target_domain_counts=qwen_target_domains
        )
        olmo_r, olmo_t, olmo_joint_rep = enforce_exact_joint_valid_pair_count(
            olmo_r_pre, olmo_t_pre, o_stu_tok, o_tea_tok, reserve_r=olmo_res_r, reserve_t=olmo_res_t, required_count=STEP2_REQUIRED_EXAMPLES, target_domain_counts=olmo_target_domains
        )

        # 4. Generate Qwen3-8B trajectories for Arm N inside an isolated child subprocess with durable raw cache & response de-contamination!
        clean_spare, _ = deduplicate_against_benchmarks(spare_non_math_prompts, bench_suites, ngram_size=13)
        spare_teacher_rows_raw = _generate_or_load_cached_vllm(clean_spare, "raw_arm_n_spare_qwen3_8b.jsonl", "Qwen/Qwen3-8B")
        spare_teacher_rows, spare_decontam_rep = filter_benchmark_contaminated_rows(spare_teacher_rows_raw, bench_suites, ngram_size=13)

        qwen_n, qwen_n_rep = build_non_math_replacement_corpus(
            qwen_t,
            spare_teacher_rows,
            forbidden_extra_ids=forbidden_ids,
            forbidden_extra_prompt_hashes=forbidden_p_hashes,
            student_tokenizer=q_stu_tok,
            cutoff_len=4096,
            max_token_exposure_rel_diff=0.02,
        )

        # Screen final complete R, T, N, OLMo corpora (prompts + responses!) against Core-6 benchmarks (`P0-07` & `Astra R9-2`)
        for cname, crows in (
            ("qwen_r", qwen_r),
            ("qwen_t", qwen_t),
            ("qwen_n", qwen_n),
            ("olmo_r", olmo_r),
            ("olmo_t", olmo_t),
        ):
            verify_zero_benchmark_contamination(crows, bench_suites, ngram_size=13, raise_on_leak=True)
            if not dry_run_no_gpu:
                _reject_any_dry_run_stubs(crows, f"final_{cname}")

        if dry_run_no_gpu:
            dry_held_dir = dry_ephemeral_dir / "heldout_1600_rehearsal"
            dry_held_man = build_math_heldout_1600(
                full_math_test,
                math500_items=bench_suites["math500"],
                gsm8k_test_items=bench_suites["gsm8k"],
                audited_training_corpora=qwen_r + qwen_t + qwen_n + olmo_r + olmo_t,
                probe_items=probes_all,
                out_dir=dry_held_dir,
                target_count=1600,
                seed=20261217,
                require_exact_500_math500_exclusions=True,
                source_dataset_id="DigitalLearningGmbH/MATH-lighteval",
                source_dataset_revision=math_rev,
            )
            dry_summary = {
                "status": "dry_run_no_gpu_passed",
                "math_heldout_precheck_exclusions": precheck_held_man.get("excluded_counts"),
                "math_heldout_final_rehearsal_exclusions": dry_held_man.get("excluded_counts"),
                "qwen_decontamination": qwen_decontam_rep,
                "olmo_decontamination": olmo_decontam_rep,
                "spare_decontamination": spare_decontam_rep,
                "qwen_joint_10k": qwen_joint_rep,
                "olmo_joint_10k": olmo_joint_rep,
                "qwen_nonmath_n": qwen_n_rep,
            }
            (work_dir / "step2_prep_dry_run_summary.json").write_text(json.dumps(dry_summary, indent=2), encoding="utf-8")
            return dry_summary
    finally:
        shutil.rmtree(dry_ephemeral_dir, ignore_errors=True)

    # 5. Evaluate OLMo-2 Orig GSM8K natural-EOS precondition (>= 80%) ONCE globally (reuse authenticated HF record if already frozen!)
    remote_now = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model"))
    olmo_pre_hf_rel = f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json"
    olmo_precond_dir = work_dir / "olmo2_precondition"
    olmo_precond_file = work_dir / "olmo2_orig_precondition.json"
    reused_existing_olmo_precond = False
    olmo_am_reuse = next(
        (
            c
            for c in (
                f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
            )
            if c in remote_now
        ),
        None,
    )
    olmo_gsm_reuse = next(
        (
            c
            for c in (
                f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
            )
            if c in remote_now
        ),
        None,
    )
    any_olmo_frozen = any(
        p in remote_now
        for p in (
            olmo_pre_hf_rel,
            f"{STEP1_AUDIT_HF_DIR}/audit_olmo2_precondition.json",
            f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
            f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
        )
    )
    if any_olmo_frozen:
        if olmo_pre_hf_rel not in remote_now or olmo_am_reuse is None or olmo_gsm_reuse is None:
            raise RuntimeError(
                "Partial previously frozen OLMo-2 Orig evidence detected on Private HF (missing complete 3-file set "
                "`olmo2_orig_precondition.json` + `audit_metrics_orig_olmo2_0425_1b.json` + `audit_gsm8k_paired_orig_olmo2_0425_1b.json`; `Astra R10-1` fail-closed)!"
            )
        dl_pre = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_pre_hf_rel, token=tok, force_download=True)
        dl_oam = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_am_reuse, token=tok, force_download=True)
        dl_ogsm = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_gsm_reuse, token=tok, force_download=True)
        existing_pre = json.loads(Path(dl_pre).read_text(encoding="utf-8"))
        verify_olmo2_orig_precondition_strict(
            existing_pre,
            json.loads(Path(dl_oam).read_text(encoding="utf-8")),
            json.loads(Path(dl_ogsm).read_text(encoding="utf-8")),
            ctx="prepare_step2_assets OLMo-2 reuse",
        )
        olmo_precond_doc = existing_pre
        olmo_precond_file.write_text(json.dumps(olmo_precond_doc, indent=2), encoding="utf-8")
        reused_existing_olmo_precond = True
    else:
        with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neo_modern.contract_audit_eval",
                    "--model_path",
                    "allenai/OLMo-2-0425-1B",
                    "--run_id",
                    "orig_olmo2_0425_1b",
                    "--out_dir",
                    str(olmo_precond_dir),
                    "--orig_model_path",
                    "allenai/OLMo-2-0425-1B",
                    "--probe_jsonl",
                    str(data_dir / "olmo2_probe.jsonl"),
                    "--skip_code_grid",
                    "--skip_mcq_cyclic",
                ],
                check=True,
            )
        olmo_am_fresh_p = olmo_precond_dir / "audit_metrics_orig_olmo2_0425_1b.json"
        olmo_gsm_fresh_p = olmo_precond_dir / "audit_gsm8k_paired_orig_olmo2_0425_1b.json"
        if not (olmo_am_fresh_p.is_file() and olmo_gsm_fresh_p.is_file()):
            raise RuntimeError("Fresh OLMo-2 Orig audit failed to emit both `audit_metrics` and `audit_gsm8k_paired` files (`Astra R10-1`)!")
        olmo_orig_audit = json.loads(olmo_am_fresh_p.read_text(encoding="utf-8"))
        olmo_orig_gsm = json.loads(olmo_gsm_fresh_p.read_text(encoding="utf-8"))
        _, _, _, _, fresh_olmo_cnts = verify_gsm8k_paired_and_audit_metrics_strict(
            olmo_orig_gsm,
            olmo_orig_audit,
            expected_run_id="orig_olmo2_0425_1b",
            ctx="prepare_step2_assets OLMo-2 fresh execution",
        )
        olmo_eos = fresh_olmo_cnts["nat"] / 1319.0
        olmo_precond_doc = {
            "model": "allenai/OLMo-2-0425-1B",
            "gsm8k_natural_eos_before_delim": olmo_eos,
            "gsm8k_first_answer_acc": fresh_olmo_cnts["fa"] / 1319.0,
            "gsm8k_self_terminated_acc": fresh_olmo_cnts["st"] / 1319.0,
            "threshold": 0.80,
            "olmo2_replication_enabled": (Fraction(fresh_olmo_cnts["nat"], 1319) >= Fraction(4, 5)),
            "audit_protocol_hash": olmo_orig_audit["protocol_hash"],
            "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        olmo_precond_doc["precondition_sha256"] = _canonical_hash(olmo_precond_doc)
        verify_olmo2_orig_precondition_strict(
            olmo_precond_doc,
            olmo_orig_audit,
            olmo_orig_gsm,
            ctx="prepare_step2_assets OLMo-2 fresh pre-publication",
        )
        olmo_precond_file.write_text(json.dumps(olmo_precond_doc, indent=2), encoding="utf-8")

    # 6. Write verified corpora + `.meta.json` and build zero-overlap `MATH-Heldout-1600`
    corpora_to_write = [
        (qwen_r, "qwen3_step2_source_r.jsonl", "qwen3_step2_source_r", R_GENERATOR_ID, "qwen3", "source_ground_truth", None, {**qwen_r_rep, **qwen_joint_rep}),
        (qwen_t, "qwen3_step2_teacher_t.jsonl", "qwen3_step2_teacher_t", "Qwen/Qwen3-8B", "qwen3", "teacher_trajectories", FROZEN_TEACHER_DECODING_CONFIG, {**qwen_r_rep, **qwen_joint_rep}),
        (qwen_n, "qwen3_step2_nonmath_n.jsonl", "qwen3_step2_nonmath_n", "Qwen/Qwen3-8B", "qwen3", "non_math_teacher_trajectories", FROZEN_TEACHER_DECODING_CONFIG, qwen_n_rep),
        (olmo_r, "olmo2_step2_source_r.jsonl", "olmo2_step2_source_r", R_GENERATOR_ID, "olmo2", "source_ground_truth", None, {**olmo_r_rep, **olmo_joint_rep}),
        (olmo_t, "olmo2_step2_teacher_t.jsonl", "olmo2_step2_teacher_t", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", "teacher_trajectories", FROZEN_TEACHER_DECODING_CONFIG, {**olmo_r_rep, **olmo_joint_rep}),
    ]
    corpus_digests: Dict[str, str] = {
        "qwen3_probe.jsonl": hashlib.sha256((data_dir / "qwen3_probe.jsonl").read_bytes()).hexdigest(),
        "olmo2_probe.jsonl": hashlib.sha256((data_dir / "olmo2_probe.jsonl").read_bytes()).hexdigest(),
    }
    ops = []
    for rows, fn, dtag, gmod, tfam, origin, dec_cfg, rep in corpora_to_write:
        fp = data_dir / fn
        write_verified_step2_corpus_with_meta(
            rows,
            fp,
            dataset_tag=dtag,
            generator_model=gmod,
            tokenizer_family=tfam,
            response_origin=origin,
            teacher_decoding_config=dec_cfg,
            extra_meta={"audit_report": rep},
        )
        corpus_digests[fn] = hashlib.sha256(fp.read_bytes()).hexdigest()
        ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_corpora/{fn}", path_or_fileobj=str(fp)))
        ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_corpora/{fn}.meta.json", path_or_fileobj=str(fp) + ".meta.json"))

    held_manifest = build_math_heldout_1600(
        full_math_test,
        math500_items=bench_suites["math500"],
        gsm8k_test_items=bench_suites["gsm8k"],
        audited_training_corpora=qwen_r + qwen_t + qwen_n + olmo_r + olmo_t,
        probe_items=probes_all,
        out_dir=held_dir,
        target_count=1600,
        seed=20261217,
        require_exact_500_math500_exclusions=True,
        source_dataset_id="DigitalLearningGmbH/MATH-lighteval",
        source_dataset_revision=math_rev,
        corpus_digests=corpus_digests,
    )

    for hfn in ("math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl", "math_heldout_1600_manifest.json"):
        ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}", path_or_fileobj=str(held_dir / hfn)))
    if not reused_existing_olmo_precond:
        ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json", path_or_fileobj=str(olmo_precond_file)))
        ops.append(CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json", path_or_fileobj=str(olmo_precond_dir / "audit_metrics_orig_olmo2_0425_1b.json")))
        ops.append(CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json", path_or_fileobj=str(olmo_precond_dir / "audit_gsm8k_paired_orig_olmo2_0425_1b.json")))

    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=ops,
        commit_message=f"[neo-step2-prep] Freeze 10k R/T/N/OLMo corpora + OLMo precondition + MATH-Heldout-1600 ({held_manifest['questions_sha256'][:12]})",
    )
    summary = {
        "qwen_parity": q_parity,
        "olmo_parity": o_parity,
        "olmo_precondition": olmo_precond_doc,
        "qwen_joint_10k": qwen_joint_rep,
        "olmo_joint_10k": olmo_joint_rep,
        "qwen_nonmath_n": qwen_n_rep,
        "math_heldout_1600": held_manifest,
    }
    (work_dir / "step2_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ==============================================================================
# Phase 2: Step-1 Fixed-Weight Execution & Interface-Contract Audit
# ==============================================================================


def phase_step1_audit(work_dir: Path) -> Dict[str, Any]:
    from huggingface_hub import CommitOperationAdd, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    verify_sidecar_code_sandbox_preflight()
    preflight = _startup_preflight_banner(require_datacenter_gpu=True)
    api, tok = _get_private_hf_api()
    remote_files = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model"))

    bundles_dir = work_dir / "step1_bundles"
    merged_dir = work_dir / "step1_merged"
    peft_dir = work_dir / "step1_peft"
    out_dir = work_dir / "results_step1_audit_v1_1"
    for d in (bundles_dir, merged_dir, peft_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    probe_p = work_dir / "data_cache" / "qwen3_probe.jsonl"
    if not probe_p.is_file():
        probe_p.parent.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/data_cache/qwen3_probe.jsonl", token=tok)
        probe_p.write_bytes(Path(dl).read_bytes())
    actual_probe_sha256 = hashlib.sha256(probe_p.read_bytes()).hexdigest()
    if actual_probe_sha256 != CANONICAL_QWEN3_PROBE_SHA256:
        raise RuntimeError(
            f"Step-1 Gate 1A qwen3_probe.jsonl SHA-256 mismatch: actual={actual_probe_sha256} != canonical={CANONICAL_QWEN3_PROBE_SHA256}!"
        )
    probe_items = [json.loads(ln) for ln in probe_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(probe_items) != 64:
        raise RuntimeError(f"Step-1 Gate 1A qwen3_probe.jsonl expected 64 probe items, got {len(probe_items)}!")

    held_q = work_dir / "heldout_math_1600" / "math_heldout_1600_questions.jsonl"
    held_a = work_dir / "heldout_math_1600" / "math_heldout_1600_answers.jsonl"
    if not (held_q.is_file() and held_a.is_file()) and f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_questions.jsonl" in remote_files:
        held_q.parent.mkdir(parents=True, exist_ok=True)
        for hfn, hp in (("math_heldout_1600_questions.jsonl", held_q), ("math_heldout_1600_answers.jsonl", held_a)):
            dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}", token=tok)
            hp.write_bytes(Path(dl).read_bytes())

    # P0-02 Fix: Resolve the union of ALL Step-1 anchors BEFORE starting GPU inference!
    all_needed_ids = sorted(set(STEP1_GATE1A_ANCHOR_IDS) | set(STEP1_FULL_AUDIT_ANCHOR_IDS))
    resolved_bundles: Dict[str, Path] = {}
    missing_historical_bundles: Dict[str, str] = {}
    for rid in all_needed_ids:
        try:
            resolved_bundles[rid] = _pull_vaulted_bundle(rid, bundles_dir, api, tok, remote_files=remote_files)
        except FileNotFoundError:
            if rid in HISTORICAL_PRE_VAULT_OPTIONAL_IDS:
                missing_historical_bundles[rid] = "unavailable_pre_vault_reaped"
                print(f"[step1-audit] Historical optional bundle {rid} unavailable pre-vault; recorded explicitly.", flush=True)
            else:
                raise

    with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
        suites_1a = load_benchmark_suites_from_hf(names=["math500", "gsm8k"])
        if len(suites_1a["math500"]) != 500 or len(suites_1a["gsm8k"]) != 1319:
            raise RuntimeError("Unexpected MATH-500 or GSM8K benchmark size.")
        q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
        if q_tok.pad_token_id is None:
            q_tok.pad_token = q_tok.eos_token
        math_prompts_p0 = [f"{MATH_FEWSHOT_PREFIX}Problem:\n{it['question'].strip()}\nSolution:\n" for it in suites_1a["math500"]]
        gsm_prompts_nostop, _ = build_true_stop_disabled_prompts("gsm8k", suites_1a["gsm8k"], tokenizer=q_tok)

        gate1a_report: Dict[str, Any] = {
            "audit_version": CONTRACT_AUDIT_VERSION,
            "hardware_and_stack": preflight["hardware"],
            "frozen_hashes": preflight["frozen_hashes"],
            "probe_sha256": actual_probe_sha256,
            "probe_item_count": len(probe_items),
            "missing_historical_bundles": missing_historical_bundles,
            "anchors": {},
            "all_same_card_aa_passed": True,
        }

        q_eos_ids = resolve_model_eos_id_set("Qwen/Qwen3-1.7B-Base", q_tok)
        # 1A-0: Orig Qwen3-1.7B-Base same-card cold-start A/A check (each run in an isolated child process!)
        orig_r1 = score_math_p0_compatible_records(
            suites_1a["math500"],
            _run_vllm_batch_in_isolated_subprocess(
                work_dir, "Qwen/Qwen3-1.7B-Base", math_prompts_p0, stop_sequences=["\nProblem:", "\n\nProblem:"]
            ),
        )
        orig_r2 = score_math_p0_compatible_records(
            suites_1a["math500"],
            _run_vllm_batch_in_isolated_subprocess(
                work_dir, "Qwen/Qwen3-1.7B-Base", math_prompts_p0, stop_sequences=["\nProblem:", "\n\nProblem:"]
            ),
        )
        orig_aa = summarize_paired_execution_repeatability(
            orig_r1, orig_r2, is_math500=True, expected_count=500, eos_id_set=q_eos_ids
        )
        if not orig_aa["gate_1a_passed"]:
            gate1a_report["all_same_card_aa_passed"] = False
        gate1a_report["anchors"]["orig_qwen3_1p7b_base"] = {"same_card_aa_math500": orig_aa}

        # 1A-1: LoRA anchors — Same-card A/A + PyTorch FP32-LoRA vs BF16-Merge + vLLM Merged vs Runtime LoRA
        for rid in STEP1_GATE1A_ANCHOR_IDS:
            if rid not in resolved_bundles:
                gate1a_report["anchors"][rid] = {"status": "unavailable_pre_vault"}
                continue
            bdir = resolved_bundles[rid]
            exp_list = merge_saved_bundle_to_export_dir(bdir, merged_dir / rid, wise_ft_lambdas="1.0", bf16=True)
            m_path = str(exp_list[0][1])
            p_dir = export_peft_adapter_dir_from_bundle(bdir, peft_dir / rid)
            meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
            r_rank = int(meta.get("lora_rank", 64))

            # Direct PyTorch FP32-LoRA branch vs BF16 merged probe comparison (`P0-03`)
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            pt_merged = AutoModelForCausalLM.from_pretrained(m_path, torch_dtype=torch.bfloat16).to(dev)
            pt_runtime, _, _ = load_runtime_unmerged_bundle_model(bdir, base_dtype=torch.bfloat16, device=dev)
            pt_equiv = compare_pytorch_merged_vs_fp32_runtime_probe(pt_merged, pt_runtime, probe_items, q_tok)
            pt_equiv["probe_sha256"] = actual_probe_sha256
            pt_equiv["probe_item_count"] = len(probe_items)
            del pt_merged, pt_runtime
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            run1 = score_math_p0_compatible_records(
                suites_1a["math500"],
                _run_vllm_batch_in_isolated_subprocess(work_dir, m_path, math_prompts_p0, stop_sequences=["\nProblem:", "\n\nProblem:"]),
            )
            run2 = score_math_p0_compatible_records(
                suites_1a["math500"],
                _run_vllm_batch_in_isolated_subprocess(work_dir, m_path, math_prompts_p0, stop_sequences=["\nProblem:", "\n\nProblem:"]),
            )
            rt_math = score_math_p0_compatible_records(
                suites_1a["math500"],
                _run_vllm_batch_in_isolated_subprocess(
                    work_dir,
                    "Qwen/Qwen3-1.7B-Base",
                    math_prompts_p0,
                    stop_sequences=["\nProblem:", "\n\nProblem:"],
                    peft_lora_dir=p_dir,
                    max_lora_rank=r_rank,
                ),
            )
            m_eos_ids = resolve_model_eos_id_set(m_path, q_tok) | q_eos_ids
            gsm_m_sum, gsm_m_recs = score_termination_intervention_records(
                "gsm8k",
                suites_1a["gsm8k"],
                _run_vllm_batch_in_isolated_subprocess(work_dir, m_path, gsm_prompts_nostop, stop_sequences=None),
                eos_id_set=m_eos_ids,
            )
            gsm_r_sum, gsm_r_recs = score_termination_intervention_records(
                "gsm8k",
                suites_1a["gsm8k"],
                _run_vllm_batch_in_isolated_subprocess(
                    work_dir, "Qwen/Qwen3-1.7B-Base", gsm_prompts_nostop, stop_sequences=None, peft_lora_dir=p_dir, max_lora_rank=r_rank
                ),
                eos_id_set=m_eos_ids,
            )
            (out_dir / f"audit_gate1a_gsm8k_merged_vs_runtime_{rid}.json").write_text(
                json.dumps({"merged": gsm_m_recs, "runtime_lora": gsm_r_recs}), encoding="utf-8"
            )

            aa_rep = summarize_paired_execution_repeatability(run1, run2, is_math500=True, expected_count=500, eos_id_set=m_eos_ids)
            mr_rep = summarize_paired_execution_repeatability(run1, rt_math, is_math500=True, expected_count=500, eos_id_set=m_eos_ids)
            if not aa_rep["gate_1a_passed"]:
                gate1a_report["all_same_card_aa_passed"] = False
            gate1a_report["anchors"][rid] = {
                "bundle_weights_sha256": meta.get("weights_sha256"),
                "exported_merged_sha256": compute_model_dir_weights_sha256(m_path),
                "pytorch_fp32_lora_vs_bf16_merged_probe": pt_equiv,
                "same_card_aa_math500": aa_rep,
                "vllm_merged_vs_runtime_lora_math500": mr_rep,
                "gsm8k_unstopped_merged": gsm_m_sum,
                "gsm8k_unstopped_runtime_lora": gsm_r_sum,
            }
            shutil.rmtree(m_path, ignore_errors=True)

        g1a_file = out_dir / "audit_gate1a_execution_and_bf16_report.json"
        # Fable P1-1 Fix: Persist full Gate-1A evidence to disk BEFORE validation so diagnostic data is never lost!
        g1a_file.write_text(json.dumps(gate1a_report, indent=2), encoding="utf-8")
        validate_gate1a_report_strict(gate1a_report)
        api.create_commit(
            repo_id=PRIVATE_HF_REPO,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/{g1a_file.name}", path_or_fileobj=str(g1a_file))],
            commit_message="[neo-step1-gate1a] Upload Gate 1A repeatability & BF16/runtime-LoRA report",
        )

        hq_arg = str(held_q) if held_q.is_file() else None
        ha_arg = str(held_a) if held_a.is_file() else None

        def _upload_anchor_files(tag_id: str) -> None:
            anchor_files = [
                out_dir / fn
                for fn in (
                    f"audit_metrics_{tag_id}.json",
                    f"audit_gsm8k_paired_{tag_id}.json",
                    f"audit_math500_paired_{tag_id}.json",
                    f"audit_math500_prefix_paired_{tag_id}.json",
                    f"audit_code_grid_paired_{tag_id}.json",
                    f"audit_mcq_paired_{tag_id}.json",
                    f"audit_heldout1600_paired_{tag_id}.json",
                )
                if (out_dir / fn).is_file()
            ]
            if anchor_files:
                api.create_commit(
                    repo_id=PRIVATE_HF_REPO,
                    repo_type="model",
                    operations=[CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/{p.name}", path_or_fileobj=str(p)) for p in anchor_files],
                    commit_message=f"[neo-step1-audit] Upload Three-Score audit for {tag_id}",
                )

        # Full Three-Score Audit on Orig, Teacher, and all available Step-1 Student Anchors (each isolated in its own OS subprocess!)
        spotcheck_flags: Dict[str, bool] = {}
        orig_res = _run_three_score_audit_in_subprocess(
            "Qwen/Qwen3-1.7B-Base",
            run_id="orig_qwen3_1p7b_base",
            out_dir=out_dir,
            orig_model_path="Qwen/Qwen3-1.7B-Base",
            probe_jsonl=probe_p,
            heldout_math_questions_jsonl=hq_arg,
            heldout_math_answers_jsonl=ha_arg,
            include_real_512_spotcheck=True,
        )
        spotcheck_flags["orig_qwen3_1p7b_base"] = bool(orig_res["gates"]["math500_real512_validation_1f"]["within_1pp_gate"])
        _upload_anchor_files("orig_qwen3_1p7b_base")

        _run_three_score_audit_in_subprocess(
            "Qwen/Qwen3-8B",
            run_id="teacher_qwen3_8b",
            out_dir=out_dir,
            heldout_math_questions_jsonl=hq_arg,
            heldout_math_answers_jsonl=ha_arg,
        )
        _upload_anchor_files("teacher_qwen3_8b")

        # Also evaluate OLMo-2 Orig GSM8K precondition in Step 1 if not yet uploaded (`P1-7`)!
        olmo_pre_hf_path = f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json"
        olmo_s1_am_rel = next(
            (
                c
                for c in (
                    f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                    f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                )
                if c in remote_files
            ),
            None,
        )
        olmo_s1_gsm_rel = next(
            (
                c
                for c in (
                    f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
                    f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
                )
                if c in remote_files
            ),
            None,
        )
        any_s1_olmo_frozen = any(
            p in remote_files
            for p in (
                olmo_pre_hf_path,
                f"{STEP1_AUDIT_HF_DIR}/audit_olmo2_precondition.json",
                f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
            )
        )
        if any_s1_olmo_frozen:
            if olmo_pre_hf_path not in remote_files or olmo_s1_am_rel is None or olmo_s1_gsm_rel is None:
                raise RuntimeError(
                    "Partial previously frozen OLMo-2 Orig evidence detected on Private HF during step1_audit "
                    "(missing complete 3-file evidence set; `Astra R10-1` fail-closed)!"
                )
            verify_olmo2_orig_precondition_strict(
                json.loads(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_pre_hf_path, token=tok, force_download=True)).read_text(encoding="utf-8")),
                json.loads(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_s1_am_rel, token=tok, force_download=True)).read_text(encoding="utf-8")),
                json.loads(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_s1_gsm_rel, token=tok, force_download=True)).read_text(encoding="utf-8")),
                ctx="step1_audit OLMo-2 Orig reuse",
            )
        else:
            olmo_orig_res = _run_three_score_audit_in_subprocess(
                "allenai/OLMo-2-0425-1B",
                run_id="orig_olmo2_0425_1b",
                out_dir=out_dir,
                include_code_grid=False,
                include_mcq_cyclic=False,
            )
            s1_oam_p = out_dir / "audit_metrics_orig_olmo2_0425_1b.json"
            s1_ogsm_p = out_dir / "audit_gsm8k_paired_orig_olmo2_0425_1b.json"
            if not (s1_oam_p.is_file() and s1_ogsm_p.is_file()):
                raise RuntimeError("Fresh Step-1 OLMo-2 Orig audit failed to write both `audit_metrics` and `audit_gsm8k_paired` files (`Astra R10-1`)!")
            s1_oam_doc = json.loads(s1_oam_p.read_text(encoding="utf-8"))
            s1_ogsm_rows = json.loads(s1_ogsm_p.read_text(encoding="utf-8"))
            _, _, _, _, s1_ocnts = verify_gsm8k_paired_and_audit_metrics_strict(
                s1_ogsm_rows,
                s1_oam_doc,
                expected_run_id="orig_olmo2_0425_1b",
                ctx="step1_audit OLMo-2 fresh execution",
            )
            o_eos = s1_ocnts["nat"] / 1319.0
            o_doc = {
                "model": "allenai/OLMo-2-0425-1B",
                "gsm8k_natural_eos_before_delim": o_eos,
                "gsm8k_first_answer_acc": s1_ocnts["fa"] / 1319.0,
                "gsm8k_self_terminated_acc": s1_ocnts["st"] / 1319.0,
                "threshold": 0.80,
                "olmo2_replication_enabled": (Fraction(s1_ocnts["nat"], 1319) >= Fraction(4, 5)),
                "audit_protocol_hash": olmo_orig_res["protocol_hash"],
                "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            o_doc["precondition_sha256"] = _canonical_hash(o_doc)
            verify_olmo2_orig_precondition_strict(
                o_doc,
                s1_oam_doc,
                s1_ogsm_rows,
                ctx="step1_audit OLMo-2 fresh pre-publication",
            )
            _upload_anchor_files("orig_olmo2_0425_1b")
            o_fp = out_dir / "olmo2_orig_precondition.json"
            o_fp.write_text(json.dumps(o_doc, indent=2), encoding="utf-8")
            api.create_commit(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                operations=[
                    CommitOperationAdd(path_in_repo=olmo_pre_hf_path, path_or_fileobj=str(o_fp)),
                    CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/audit_olmo2_precondition.json", path_or_fileobj=str(o_fp)),
                ],
                commit_message=f"[neo-step1-olmo-precond] Upload OLMo-2 Orig precondition (natural_eos={o_eos:.3f})",
            )

        audited_count = 2
        for rid in STEP1_FULL_AUDIT_ANCHOR_IDS:
            if rid not in resolved_bundles:
                continue
            bdir = resolved_bundles[rid]
            exp_list = merge_saved_bundle_to_export_dir(bdir, merged_dir / rid, wise_ft_lambdas="1.0", bf16=True)
            m_path = str(exp_list[0][1])
            try:
                use_spot = "pakd_align1_ce_only_r8" in rid
                res_s = _run_three_score_audit_in_subprocess(
                    m_path,
                    run_id=rid,
                    out_dir=out_dir,
                    orig_model_path="Qwen/Qwen3-1.7B-Base",
                    probe_jsonl=probe_p,
                    heldout_math_questions_jsonl=hq_arg if ("pakd_align1_ce_only_r8" in rid or "seqkd_r8" in rid) else None,
                    heldout_math_answers_jsonl=ha_arg if ("pakd_align1_ce_only_r8" in rid or "seqkd_r8" in rid) else None,
                    include_real_512_spotcheck=use_spot,
                )
                if use_spot:
                    spotcheck_flags[rid] = bool(res_s["gates"]["math500_real512_validation_1f"]["within_1pp_gate"])
                _upload_anchor_files(rid)
                audited_count += 1
            finally:
                shutil.rmtree(m_path, ignore_errors=True)

    return {
        "status": "step1_audit_completed",
        "anchors_audited": audited_count,
        "real512_spotcheck_within_1pp_flags": spotcheck_flags,
        "missing_historical_bundles": missing_historical_bundles,
    }


# ==============================================================================
# Phase 3: Step-2 Shard Runner (Gate 1A Check -> Dual-Stream Train -> Frozen P0 + Sidecar + W_lambda)
# ==============================================================================


EXPECTED_ADDENDUM3_VERSION = "addendum_3_v2.0_locked"

ADDENDUM3_BOUND_IMPLEMENTATION_FILES: Tuple[str, ...] = (
    "neo_modern/eval_harness.py",
    "neo_modern/data_pipeline.py",
    "neo_modern/contract_audit_eval.py",
    "neo_modern/step2_supervision_matrix.py",
    "neo_modern/tools/run_post_review_campaign.py",
    "neo_modern/train_kd.py",
    "neo_modern/orchestrator.py",
    "neo_modern/losses.py",
    "neo_modern/scaling.py",
    "neo_modern/probes.py",
    "neo_modern/stage2_specs.py",
    "neo_modern/tools/wave3_decisive_verification.py",
)


def verify_addendum3_preregistration_binding(addendum3_path: Path, repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    """
    Fail closed unless `docs/PREREGISTERED_STEP2_ADDENDUM_3.md` exists, contains a valid machine-readable
    `implementation_sha256` JSON block covering all 12 core, treatment-defining & frozen files, every on-disk
    file matches byte-for-byte, and tracked git working tree is clean (`Fable P1-4`)!
    """
    if not addendum3_path.is_file():
        raise RuntimeError(f"Missing mandatory Step-2 pre-registration document: {addendum3_path}")
    txt = addendum3_path.read_text(encoding="utf-8")
    m = re.search(r"```json\s*(\{[^`]*?\"implementation_sha256\"[^`]*?\})\s*```", txt, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Addendum 3 ({addendum3_path}) lacks mandatory ```json implementation_sha256``` binding block!")
    block = json.loads(m.group(1))
    obs_ver = str(block.get("addendum_version") or "").strip()
    if obs_ver != EXPECTED_ADDENDUM3_VERSION:
        raise RuntimeError(
            f"Addendum 3 version mismatch (`Astra R8-4`): expected {EXPECTED_ADDENDUM3_VERSION!r}, got {obs_ver!r}!"
        )
    reg_map = block.get("implementation_sha256")
    if not isinstance(reg_map, dict):
        raise RuntimeError("Invalid `implementation_sha256` mapping in Addendum 3.")
    verified: Dict[str, str] = {}
    for rel_f in ADDENDUM3_BOUND_IMPLEMENTATION_FILES:
        exp_sha = str(reg_map.get(rel_f) or "").strip()
        if len(exp_sha) != 64:
            raise RuntimeError(f"Addendum 3 missing 64-hex SHA-256 registration for {rel_f!r}!")
        fp = repo_root / rel_f
        if not fp.is_file():
            raise FileNotFoundError(f"Bound implementation file missing on disk: {fp}")
        act_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(f"Addendum 3 implementation SHA-256 drift on {rel_f}: registered={exp_sha} != disk={act_sha}")
        verified[rel_f] = act_sha

    if (
        repo_root == REPO_ROOT
        and (repo_root / ".git").exists()
        and "PYTEST_CURRENT_TEST" not in os.environ
        and os.environ.get("NEO_ALLOW_DIRTY_GIT_FOR_TEST", "").strip() != "1"
    ):
        st_proc = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if st_proc.returncode != 0 or st_proc.stdout.strip():
            raise RuntimeError(
                f"Refusing campaign execution on unverified or dirty tracked git working tree (`Astra R8-4` / `Fable P1-4`, rc={st_proc.returncode}):\n"
                f"{(st_proc.stdout or st_proc.stderr or '').strip()}"
            )
    return verified


def _require_hex64_sha256(val: Any, ctx: str) -> str:
    if not isinstance(val, str):
        raise RuntimeError(f"{ctx}: expected 64-char lowercase hexadecimal SHA-256 string, got {val!r}")
    s = val.strip()
    if re.fullmatch(r"[0-9a-f]{64}", s) is None:
        raise RuntimeError(f"{ctx}: invalid non-hexadecimal or wrong-length SHA-256 digest {val!r}")
    return s


def _require_finite_float_in(mapping: Dict[str, Any], key: str, lo: float, hi: float, ctx: str) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RuntimeError(f"{ctx}: {key!r} must be a finite numeric value, got {val!r}")
    fval = float(val)
    if (not math.isfinite(fval)) or (not (lo <= fval <= hi)):
        raise RuntimeError(f"{ctx}: {key!r}={fval!r} is non-finite or outside [{lo}, {hi}]")
    return fval


def _require_exact_int(mapping: Dict[str, Any], key: str, expected: int, ctx: str) -> int:
    val = mapping.get(key)
    if type(val) is not int or val != expected:
        raise RuntimeError(f"{ctx}: expected exact integer {key!r}=={expected}, got {val!r}")
    return val


def validate_gate1a_report_strict(g1a_rep: Dict[str, Any]) -> None:
    """
    Fail closed on incomplete, empty, NaN/Inf, or hash-mismatched Gate-1A evidence (`Astra P0-02/P0-05` fix):
    verifies frozen Stage-2 hashes, canonical `qwen3_probe.jsonl` SHA-256 (`64` items), and all mandatory anchors!
    """
    if not isinstance(g1a_rep, dict) or g1a_rep.get("all_same_card_aa_passed") is not True:
        raise RuntimeError("Refusing Step-2 training: Gate 1A `all_same_card_aa_passed` is not True!")
    fh = g1a_rep.get("frozen_hashes")
    if not isinstance(fh, dict) or fh.get("eval_harness_sha256") != FROZEN_EVAL_HARNESS_SHA256 or fh.get("data_pipeline_sha256") != FROZEN_DATA_PIPELINE_SHA256:
        raise RuntimeError("Gate 1A report lacks matching frozen Stage-2 SHA-256 hashes!")
    rep_probe_sha = _require_hex64_sha256(g1a_rep.get("probe_sha256"), "Gate 1A report probe_sha256")
    if rep_probe_sha != CANONICAL_QWEN3_PROBE_SHA256:
        raise RuntimeError(
            f"Gate 1A report probe_sha256={rep_probe_sha} != canonical {CANONICAL_QWEN3_PROBE_SHA256}!"
        )
    _require_exact_int(g1a_rep, "probe_item_count", 64, "Gate 1A report")
    anchors = g1a_rep.get("anchors")
    if not isinstance(anchors, dict):
        raise RuntimeError("Gate 1A report lacks `anchors` dictionary!")

    required_ids = ["orig_qwen3_1p7b_base"] + sorted(MANDATORY_GATE1A_VAULTED_IDS)
    for aid in required_ids:
        a_rec = anchors.get(aid)
        if not isinstance(a_rec, dict):
            raise RuntimeError(f"Gate 1A report missing mandatory anchor record {aid!r}!")
        aa = a_rec.get("same_card_aa_math500")
        if not isinstance(aa, dict):
            raise RuntimeError(f"Gate 1A anchor {aid!r} missing `same_card_aa_math500` repeatability evidence!")
        if aa.get("gate_1a_passed") is not True:
            raise RuntimeError(f"Gate 1A anchor {aid!r} failed gate_1a_passed==True: {aa}")
        _require_exact_int(aa, "n_items", 500, f"Gate 1A {aid} same_card_aa_math500")
        _require_finite_float_in(aa, "abs_acc_diff", 0.0, 0.01 + 1e-12, f"Gate 1A {aid} same_card_aa_math500")
        _require_finite_float_in(aa, "correctness_flip_rate", 0.0, 0.03 + 1e-12, f"Gate 1A {aid} same_card_aa_math500")
        if aid != "orig_qwen3_1p7b_base":
            pt_ev = a_rec.get("pytorch_fp32_lora_vs_bf16_merged_probe")
            mr_ev = a_rec.get("vllm_merged_vs_runtime_lora_math500")
            if not isinstance(pt_ev, dict) or not isinstance(mr_ev, dict):
                raise RuntimeError(f"Gate 1A LoRA anchor {aid!r} missing PyTorch/vLLM merged-vs-runtime evidence!")
            tvt = pt_ev.get("total_valid_tokens")
            if type(tvt) is not int or tvt < 64:
                raise RuntimeError(f"Gate 1A LoRA anchor {aid!r} has empty or truncated PyTorch probe evidence: {pt_ev}")
            pt_p_sha = _require_hex64_sha256(pt_ev.get("probe_sha256"), f"Gate 1A {aid} pytorch_probe probe_sha256")
            if pt_p_sha != CANONICAL_QWEN3_PROBE_SHA256:
                raise RuntimeError(f"Gate 1A LoRA anchor {aid!r} probe_sha256={pt_p_sha} != canonical {CANONICAL_QWEN3_PROBE_SHA256}!")
            _require_exact_int(pt_ev, "probe_item_count", 64, f"Gate 1A {aid} pytorch_probe")
            _require_finite_float_in(pt_ev, "abs_probe_ce_diff", 0.0, 0.05, f"Gate 1A {aid} pytorch_probe")
            _require_finite_float_in(pt_ev, "next_token_argmax_agreement_rate", 0.90, 1.0, f"Gate 1A {aid} pytorch_probe")
            for opt_pt_k in ("merged_bf16_probe_ce", "runtime_fp32_lora_probe_ce", "kl_runtime_fp32_to_merged_bf16", "terminal_eos_prob_abs_diff_median"):
                if opt_pt_k in pt_ev:
                    _require_finite_float_in(pt_ev, opt_pt_k, 0.0, 1e6, f"Gate 1A {aid} pytorch_probe")
            _require_exact_int(mr_ev, "n_items", 500, f"Gate 1A {aid} vllm_merged_vs_runtime")
            # Fable P1-1 Fix: Gate fail-closed strictly on same-card A/A repeatability + PyTorch probe equivalence;
            # validate vLLM merged-vs-runtime accuracy drift as finite in [0, 1] and report descriptively!
            _require_finite_float_in(mr_ev, "abs_acc_diff", 0.0, 1.0, f"Gate 1A {aid} vllm_merged_vs_runtime")


def validate_w_lambda_report_strict(
    w_doc: Any,
    expected_seed: int,
    lr_s: str = "2e-05",
    *,
    aligned_kbare_selfterm_vec: Optional[Sequence[float]] = None,
    aligned_wlam_selfterm_vec: Optional[Sequence[float]] = None,
    aligned_wlam_nateos_vec: Optional[Sequence[float]] = None,
    sidecar_audit_metrics: Optional[Dict[str, Any]] = None,
    aligned_kchat_selfterm_vec: Optional[Sequence[float]] = None,
    aligned_kchat_nateos_vec: Optional[Sequence[float]] = None,
    aligned_wlam_heldout_vec: Optional[Sequence[float]] = None,
    aligned_kchat_heldout_vec: Optional[Sequence[float]] = None,
    kchat_audit_metrics: Optional[Dict[str, Any]] = None,
    interm_dose_verified_endpoints: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Strictly validate seed/source-run identity, exact canonical 32/32 even/odd `qwen3_probe` ID split,
    exact rational 5% calibration/verification boundary, 64-hex digest, BOTH seeds' (`31001` & `31002`)
    `W_lambda` & `K_chat` scalar-KL + Heldout endpoints, all 5 intermediate `doselam*` raw sidecar audits
    on seed `31001` (`Astra R9-3`), AND explicit secondary `"not_adjudicable_kl_mismatch"` reporting (`Fable P0-2`)!
    """
    ctx = f"W_lambda report (expected seed={expected_seed})"
    if not isinstance(w_doc, dict):
        raise RuntimeError(f"{ctx}: report is not a JSON object!")
    _require_exact_int(w_doc, "seed", int(expected_seed), ctx)
    exp_run_id = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{expected_seed}"
    exp_kb_id = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{expected_seed}"
    exp_kc_id = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{expected_seed}"
    if str(w_doc.get("run_id") or "") != exp_run_id:
        raise RuntimeError(f"{ctx}: run_id={w_doc.get('run_id')!r} != expected {exp_run_id!r}")
    if str(w_doc.get("source_kbare_run_id") or "") != exp_kb_id:
        raise RuntimeError(f"{ctx}: source_kbare_run_id={w_doc.get('source_kbare_run_id')!r} != expected {exp_kb_id!r}")
    if str(w_doc.get("source_kchat_run_id") or "") != exp_kc_id:
        raise RuntimeError(f"{ctx}: source_kchat_run_id={w_doc.get('source_kchat_run_id')!r} != expected {exp_kc_id!r}")

    cal_ids_raw = w_doc.get("calibration_probe_ids")
    ver_ids_raw = w_doc.get("verification_probe_ids")
    if not isinstance(cal_ids_raw, list) or not isinstance(ver_ids_raw, list) or len(cal_ids_raw) != 32 or len(ver_ids_raw) != 32:
        raise RuntimeError(f"{ctx}: expected 32 calibration_probe_ids and 32 verification_probe_ids!")
    if any(x is None or isinstance(x, bool) or not str(x).strip() for x in cal_ids_raw + ver_ids_raw):
        raise RuntimeError(f"{ctx}: calibration/verification probe IDs must be non-empty non-null strings!")
    cal_ids = [str(x).strip() for x in cal_ids_raw]
    ver_ids = [str(x).strip() for x in ver_ids_raw]
    if len(set(cal_ids)) != 32 or len(set(ver_ids)) != 32 or not set(cal_ids).isdisjoint(set(ver_ids)):
        raise RuntimeError(f"{ctx}: calibration_probe_ids and verification_probe_ids must be unique and strictly disjoint (32 + 32 = 64)!")
    if cal_ids != list(CANONICAL_QWEN3_CALIBRATION_PROBE_IDS) or ver_ids != list(CANONICAL_QWEN3_VERIFICATION_PROBE_IDS):
        raise RuntimeError(
            f"{ctx}: calibration_probe_ids / verification_probe_ids do not match canonical even/odd qwen3_probe split (`Astra R9-3`)!"
        )
    p_sha_w = _require_hex64_sha256(w_doc.get("probe_sha256"), f"{ctx} probe_sha256")
    if p_sha_w != CANONICAL_QWEN3_PROBE_SHA256:
        raise RuntimeError(f"{ctx}: probe_sha256={p_sha_w} != canonical {CANONICAL_QWEN3_PROBE_SHA256}!")

    sol = w_doc.get("solver_result")
    if not isinstance(sol, dict):
        raise RuntimeError(f"{ctx}: missing solver_result dictionary!")
    lam_star = _require_finite_float_in(w_doc, "lambda_star", 0.0, 1.25, ctx)
    sol_lam = _require_finite_float_in(sol, "lambda_star", 0.0, 1.25, f"{ctx} solver_result")
    if abs(lam_star - sol_lam) > 1e-9:
        raise RuntimeError(f"{ctx}: lambda_star={lam_star} != solver_result.lambda_star={sol_lam}")

    kb_cal = _require_finite_float_in(w_doc, "kbare_calibration_kl", 1e-12, 1e6, ctx)
    kb_ver = _require_finite_float_in(w_doc, "kbare_verification_kl", 1e-12, 1e6, ctx)
    sol_tgt = _require_finite_float_in(sol, "target_kl", 1e-12, 1e6, f"{ctx} solver_result")
    if abs(sol_tgt - kb_cal) > 1e-9:
        raise RuntimeError(f"{ctx}: solver_result.target_kl={sol_tgt} != kbare_calibration_kl={kb_cal} (`Astra R10-3`)!")
    sol_tol_val = _require_finite_float_in(sol, "rel_tol", 1e-9, 0.05, f"{ctx} solver_result") if "rel_tol" in sol else 0.005
    sol_tol_r = Fraction(str(float(sol_tol_val)))

    ach_cal = _require_finite_float_in(sol, "achieved_calibration_kl", 0.0, 1e6, f"{ctx} solver_result")
    sol_rel = _require_finite_float_in(sol, "relative_error", 0.0, 1e6, f"{ctx} solver_result")
    recomp_cal_rel_r, recomp_cal_rel, cal_5pct_ok = exact_kl_relative_error_and_within_tol(ach_cal, kb_cal)
    _, _, cal_tol_ok = exact_kl_relative_error_and_within_tol(ach_cal, kb_cal, tol_fraction=sol_tol_r)
    if abs(recomp_cal_rel - sol_rel) > 1e-5:
        raise RuntimeError(f"{ctx}: calibration KL relative error={recomp_cal_rel:.6f} != recorded={sol_rel:.6f}!")

    if type(sol.get("converged_within_tol")) is not bool:
        raise RuntimeError(f"{ctx}: solver_result missing mandatory boolean `converged_within_tol` (`Astra R10-3`)!")
    if "rel_tol" in sol and sol["converged_within_tol"] is not cal_tol_ok:
        raise RuntimeError(
            f"{ctx}: solver_result.converged_within_tol={sol['converged_within_tol']} contradicts exact relative error {recomp_cal_rel:.6f} vs rel_tol={sol_tol_val} (`Astra R10-3`)!"
        )
    if sol["converged_within_tol"] is True and not cal_5pct_ok:
        raise RuntimeError(f"{ctx}: solver_result claims converged_within_tol=True while calibration error {recomp_cal_rel:.6f} > 5% (`Astra R10-3`)!")
    if "converged_within_5pct" in sol:
        if type(sol["converged_within_5pct"]) is not bool or sol["converged_within_5pct"] is not cal_5pct_ok:
            raise RuntimeError(
                f"{ctx}: solver_result.converged_within_5pct={sol.get('converged_within_5pct')!r} contradicts exact 5% check ({cal_5pct_ok}; `Astra R10-3`)!"
            )

    raw_trace = sol.get("search_trace")
    if not isinstance(raw_trace, list) or len(raw_trace) == 0:
        raise RuntimeError(f"{ctx}: solver_result missing mandatory non-empty `search_trace` (`Astra R10-3`)!")
    if "iterations" in sol:
        _require_exact_int(sol, "iterations", len(raw_trace), f"{ctx} solver_result")
    parsed_trace: List[Tuple[float, float, Fraction]] = []
    matched_trace_hits = 0
    for t_i, t_pair in enumerate(raw_trace):
        if not isinstance(t_pair, (list, tuple)) or len(t_pair) != 2:
            raise RuntimeError(f"{ctx}: solver_result.search_trace[{t_i}] must be a 2-element [lambda, kl] pair (`Astra R10-3`)!")
        tl_raw, tk_raw = t_pair[0], t_pair[1]
        if (
            isinstance(tl_raw, bool)
            or isinstance(tk_raw, bool)
            or not isinstance(tl_raw, (int, float))
            or not isinstance(tk_raw, (int, float))
            or not math.isfinite(float(tl_raw))
            or not math.isfinite(float(tk_raw))
            or not (0.0 <= float(tl_raw) <= 1.25)
            or float(tk_raw) < 0.0
        ):
            raise RuntimeError(f"{ctx}: invalid trace entry search_trace[{t_i}]={t_pair!r} (`Astra R10-3`)!")
        tl_f, tk_f = float(tl_raw), float(tk_raw)
        t_rel_r, _, _ = exact_kl_relative_error_and_within_tol(tk_f, kb_cal)
        parsed_trace.append((tl_f, tk_f, t_rel_r))
        if abs(tl_f - sol_lam) <= 1e-9 and abs(tk_f - ach_cal) <= 1e-9:
            matched_trace_hits += 1
    if matched_trace_hits == 0:
        raise RuntimeError(
            f"{ctx}: selected (lambda_star={sol_lam}, achieved_calibration_kl={ach_cal}) does NOT appear in solver_result.search_trace (`Astra R10-3`)!"
        )
    min_trace_rel_r = min(t[2] for t in parsed_trace)
    if sol["converged_within_tol"] is True:
        last_lam, last_kl, _ = parsed_trace[-1]
        if not (abs(last_lam - sol_lam) <= 1e-9 and abs(last_kl - ach_cal) <= 1e-9):
            raise RuntimeError(
                f"{ctx}: converged solver_result selected ({sol_lam}, {ach_cal}) instead of terminal converged iterate ({last_lam}, {last_kl}) (`Astra R10-3`)!"
            )
    else:
        if recomp_cal_rel_r > min_trace_rel_r:
            raise RuntimeError(
                f"{ctx}: non-converged solver_result selected suboptimal trace point (rel={float(recomp_cal_rel_r):.6f} > min={float(min_trace_rel_r):.6f}; `Astra R10-3`)!"
            )
        if "rel_tol" in sol and min_trace_rel_r <= sol_tol_r:
            raise RuntimeError(
                f"{ctx}: solver_result claims converged_within_tol=False despite trace achieving rel_err={float(min_trace_rel_r):.6f} <= rel_tol={sol_tol_val} (`Astra R10-3`)!"
            )

    kc_ver = _require_finite_float_in(w_doc, "kchat_lambda_verification_kl", 0.0, 1e6, ctx)
    ver_rel = _require_finite_float_in(w_doc, "verification_relative_error", 0.0, 1e6, ctx)
    recomp_ver_rel_r, recomp_ver_rel, ver_5pct_ok = exact_kl_relative_error_and_within_tol(kc_ver, kb_ver)
    if abs(recomp_ver_rel - ver_rel) > 1e-5:
        raise RuntimeError(f"{ctx}: disjoint verification KL relative error={recomp_ver_rel:.6f} != recorded={ver_rel:.6f}!")

    raw_status = str(w_doc.get("kl_match_status") or "matched").strip()
    if raw_status not in ("matched", "not_adjudicable_kl_mismatch"):
        raise RuntimeError(f"{ctx}: invalid kl_match_status={raw_status!r}!")
    expected_adjudicable = cal_5pct_ok and ver_5pct_ok
    expected_status = "matched" if expected_adjudicable else "not_adjudicable_kl_mismatch"

    if type(w_doc.get("verification_within_5pct")) is not bool or bool(w_doc.get("verification_within_5pct")) is not ver_5pct_ok:
        raise RuntimeError(
            f"{ctx}: verification_within_5pct={w_doc.get('verification_within_5pct')!r} contradicts recomputed "
            f"recomp_ver_rel={recomp_ver_rel:.6f} <= 0.05 ({ver_5pct_ok})!"
        )
    if raw_status != expected_status:
        if raw_status == "matched" and not cal_5pct_ok:
            raise RuntimeError(
                f"{ctx}: calibration solver did not converge within 5% tolerance (recomp_cal_rel={recomp_cal_rel:.6f} > 0.05): {sol!r}"
            )
        raise RuntimeError(
            f"{ctx}: supplied kl_match_status={raw_status!r} contradicts recomputed 5% adjudicability "
            f"(cal_rel={recomp_cal_rel:.6f}, ver_rel={recomp_ver_rel:.6f} -> expected {expected_status!r})!"
        )
    if not expected_adjudicable and w_doc.get("preregistered_w_lambda_hypothesis_passed") not in (False, None):
        raise RuntimeError(f"{ctx}: non-adjudicable W_lambda report cannot claim preregistered_w_lambda_hypothesis_passed=True!")
    if expected_adjudicable and ("preregistered_w_lambda_hypothesis_passed" in w_doc) and type(w_doc["preregistered_w_lambda_hypothesis_passed"]) is not bool:
        raise RuntimeError(f"{ctx}: invalid non-boolean preregistered_w_lambda_hypothesis_passed!")

    w_nat = _require_finite_float_in(w_doc, "w_lambda_gsm8k_natural_eos", 0.0, 1.0, ctx)
    w_adv = _require_finite_float_in(w_doc, "self_terminated_advantage_over_kbare", -1.0, 1.0, ctx)
    w_st = _require_finite_float_in(w_doc, "w_lambda_gsm8k_self_terminated_acc", 0.0, 1.0, ctx)
    kb_st = _require_finite_float_in(w_doc, "kbare_gsm8k_self_terminated_acc", 0.0, 1.0, ctx)
    if abs((w_st - kb_st) - w_adv) > 1e-6:
        raise RuntimeError(f"{ctx}: self_terminated_advantage_over_kbare={w_adv} != {w_st} - {kb_st}")

    if aligned_kbare_selfterm_vec is not None:
        recomp_kb_st = sum(aligned_kbare_selfterm_vec) / len(aligned_kbare_selfterm_vec)
        if abs(recomp_kb_st - kb_st) > 1e-6:
            raise RuntimeError(
                f"{ctx}: stale kbare_gsm8k_self_terminated_acc={kb_st:.6f} != paired K_bare GSM8K mean={recomp_kb_st:.6f}!"
            )
    else:
        recomp_kb_st = kb_st

    if aligned_wlam_selfterm_vec is not None:
        recomp_w_st = sum(aligned_wlam_selfterm_vec) / len(aligned_wlam_selfterm_vec)
        if abs(recomp_w_st - w_st) > 1e-6:
            raise RuntimeError(
                f"{ctx}: stale w_lambda_gsm8k_self_terminated_acc={w_st:.6f} != paired W_lambda GSM8K mean={recomp_w_st:.6f}!"
            )
    else:
        recomp_w_st = w_st

    if aligned_wlam_nateos_vec is not None:
        recomp_w_nat = sum(aligned_wlam_nateos_vec) / len(aligned_wlam_nateos_vec)
        if abs(recomp_w_nat - w_nat) > 1e-6:
            raise RuntimeError(
                f"{ctx}: stale w_lambda_gsm8k_natural_eos={w_nat:.6f} != paired W_lambda natural-EOS mean={recomp_w_nat:.6f}!"
            )
    else:
        recomp_w_nat = w_nat

    if aligned_wlam_selfterm_vec is not None and aligned_kbare_selfterm_vec is not None:
        if len(aligned_wlam_selfterm_vec) != len(aligned_kbare_selfterm_vec) or len(aligned_wlam_selfterm_vec) == 0:
            raise RuntimeError(f"{ctx}: mismatched paired vector lengths between W_lambda and K_bare!")
        recomp_w_adv = (sum(aligned_wlam_selfterm_vec) - sum(aligned_kbare_selfterm_vec)) / float(len(aligned_wlam_selfterm_vec))
    else:
        recomp_w_adv = recomp_w_st - recomp_kb_st
    if abs(recomp_w_adv - w_adv) > 1e-6:
        raise RuntimeError(
            f"{ctx}: stale self_terminated_advantage_over_kbare={w_adv:.6f} != recomputed paired advantage={recomp_w_adv:.6f}!"
        )

    exp_w_sha = _require_hex64_sha256(w_doc.get("exported_weights_sha256"), f"{ctx} exported_weights_sha256")

    sc_kl_verified: Optional[float] = None
    kc_kl_verified: Optional[float] = None
    if sidecar_audit_metrics is not None:
        if not isinstance(sidecar_audit_metrics, dict):
            raise RuntimeError(f"{ctx}: sidecar_audit_metrics is not a JSON object!")
        if str(sidecar_audit_metrics.get("run_id") or "") != exp_run_id:
            raise RuntimeError(
                f"{ctx}: sidecar audit_metrics run_id={sidecar_audit_metrics.get('run_id')!r} != expected {exp_run_id!r}"
            )
        sc_w_sha = _require_hex64_sha256(sidecar_audit_metrics.get("weights_sha256"), f"{ctx} sidecar weights_sha256")
        if sc_w_sha != exp_w_sha:
            raise RuntimeError(
                f"{ctx}: sidecar weights_sha256={sc_w_sha} contradicts W_lambda exported_weights_sha256={exp_w_sha}!"
            )
        sc_ts = sidecar_audit_metrics.get("three_scores_summary")
        if not isinstance(sc_ts, dict):
            raise RuntimeError(f"{ctx}: sidecar audit_metrics missing three_scores_summary!")
        sc_st = _require_finite_float_in(sc_ts, "gsm8k_self_terminated_acc", 0.0, 1.0, f"{ctx} sidecar summary")
        sc_nat = _require_finite_float_in(sc_ts, "gsm8k_natural_eos_before_delim", 0.0, 1.0, f"{ctx} sidecar summary")
        if abs(sc_st - recomp_w_st) > 1e-6 or abs(sc_nat - recomp_w_nat) > 1e-6:
            raise RuntimeError(
                f"{ctx}: sidecar three_scores_summary (self_term={sc_st:.6f}, nat_eos={sc_nat:.6f}) contradicts "
                f"W_lambda report/paired GSM8K (self_term={recomp_w_st:.6f}, nat_eos={recomp_w_nat:.6f})!"
            )
        # Astra R9-3 Fix: Require finite `five_bucket_position_kl_1c.scalar_kl_full_vocab` & paired Heldout on BOTH seeds 31001 & 31002!
        sc_fb_all = (sidecar_audit_metrics.get("gates") or {}).get("five_bucket_position_kl_1c")
        if not isinstance(sc_fb_all, dict) or "scalar_kl_full_vocab" not in sc_fb_all:
            raise RuntimeError(f"{ctx}: sidecar audit_metrics missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R9-3`)!")
        sc_kl_verified = _require_finite_float_in(sc_fb_all, "scalar_kl_full_vocab", 0.0, 1e6, f"{ctx} sidecar scalar_kl")
        if aligned_wlam_heldout_vec is None or len(aligned_wlam_heldout_vec) == 0:
            raise RuntimeError(f"{ctx}: missing mandatory aligned_wlam_heldout_vec (`Astra R9-3`)!")
        if "three_scores_summary" in w_doc:
            rep_ts = w_doc.get("three_scores_summary")
            if not isinstance(rep_ts, dict):
                raise RuntimeError(f"{ctx}: embedded three_scores_summary is not a dict!")
            rep_ts_st = _require_finite_float_in(rep_ts, "gsm8k_self_terminated_acc", 0.0, 1.0, f"{ctx} embedded summary")
            rep_ts_nat = _require_finite_float_in(rep_ts, "gsm8k_natural_eos_before_delim", 0.0, 1.0, f"{ctx} embedded summary")
            if abs(rep_ts_st - sc_st) > 1e-6 or abs(rep_ts_nat - sc_nat) > 1e-6:
                raise RuntimeError(f"{ctx}: embedded three_scores_summary contradicts sidecar audit_metrics!")

    if kchat_audit_metrics is not None:
        if not isinstance(kchat_audit_metrics, dict) or str(kchat_audit_metrics.get("run_id") or "") != exp_kc_id:
            raise RuntimeError(f"{ctx}: K_chat audit_metrics missing or run_id != {exp_kc_id!r}!")
        kc_fb_all = (kchat_audit_metrics.get("gates") or {}).get("five_bucket_position_kl_1c")
        if not isinstance(kc_fb_all, dict) or "scalar_kl_full_vocab" not in kc_fb_all:
            raise RuntimeError(f"{ctx}: K_chat audit_metrics missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R9-3`)!")
        kc_kl_verified = _require_finite_float_in(kc_fb_all, "scalar_kl_full_vocab", 0.0, 1e6, f"{ctx} K_chat scalar_kl")
        if aligned_kchat_heldout_vec is None or len(aligned_kchat_heldout_vec) == 0:
            raise RuntimeError(f"{ctx}: missing mandatory aligned_kchat_heldout_vec (`Astra R9-3`)!")

    if int(expected_seed) == 31001:
        dc = w_doc.get("dose_response_curve")
        if not isinstance(dc, list) or len(dc) != 7:
            raise RuntimeError(f"{ctx}: expected exact 7-point dose_response_curve for seed 31001, got {type(dc).__name__} (len={len(dc) if isinstance(dc, list) else 'N/A'})!")
        lams_seen: List[float] = []
        run_ids_seen: List[str] = []
        pt_by_rid: Dict[str, Dict[str, Any]] = {}
        for d_idx, d_pt in enumerate(dc):
            if not isinstance(d_pt, dict):
                raise RuntimeError(f"{ctx}: dose_response_curve[{d_idx}] is not a dict!")
            d_l = _require_finite_float_in(d_pt, "lambda", 0.0, 1.25, f"{ctx} dose[{d_idx}]")
            _require_finite_float_in(d_pt, "scalar_kl", 0.0, 1e6, f"{ctx} dose[{d_idx}]")
            _require_finite_float_in(d_pt, "gsm8k_natural_eos_before_delim", 0.0, 1.0, f"{ctx} dose[{d_idx}]")
            _require_finite_float_in(d_pt, "gsm8k_self_terminated_acc", 0.0, 1.0, f"{ctx} dose[{d_idx}]")
            _require_finite_float_in(d_pt, "heldout1600_fair_first_acc", 0.0, 1.0, f"{ctx} dose[{d_idx}]")
            d_rid = str(d_pt.get("run_id") or "").strip()
            if not d_rid:
                raise RuntimeError(f"{ctx}: dose_response_curve[{d_idx}] missing non-empty run_id!")
            lams_seen.append(d_l)
            run_ids_seen.append(d_rid)
            pt_by_rid[d_rid] = d_pt
        if any(lams_seen[i] > lams_seen[i + 1] + 1e-9 for i in range(len(lams_seen) - 1)):
            raise RuntimeError(f"{ctx}: dose_response_curve lambdas are not sorted non-decreasingly: {lams_seen}")
        if len(set(run_ids_seen)) != 7:
            raise RuntimeError(f"{ctx}: duplicate run_id entries in 7-point dose_response_curve: {run_ids_seen}")
        # Element-by-element multiplicity-preserving comparison against the exact sorted 7-element registered grid (`Astra Round-6 P0-12/14` fix)!
        expected_sorted_doses = sorted([0.0, 0.25, 0.50, 0.75, 1.0, 1.25, float(lam_star)])
        if any(abs(obs_l - exp_l) > 1e-4 for obs_l, exp_l in zip(lams_seen, expected_sorted_doses)):
            raise RuntimeError(
                f"{ctx}: sorted dose_response_curve grid {lams_seen} != expected registered multiset {expected_sorted_doses}!"
            )
        # Astra R8-2 Fix: Enforce exact 7-element registered dose `run_id` whitelist for seed 31001 AND
        # require non-optional finite `five_bucket_position_kl_1c.scalar_kl_full_vocab` + Heldout vectors
        # whenever `sidecar_audit_metrics` / `kchat_audit_metrics` are supplied!
        expected_interm_map = {
            f"p2_qwen3_1p7b_armKchat_doselam0p0_s{expected_seed}": 0.0,
            f"p2_qwen3_1p7b_armKchat_doselam0p25_s{expected_seed}": 0.25,
            f"p2_qwen3_1p7b_armKchat_doselam0p5_s{expected_seed}": 0.50,
            f"p2_qwen3_1p7b_armKchat_doselam0p75_s{expected_seed}": 0.75,
            f"p2_qwen3_1p7b_armKchat_doselam1p25_s{expected_seed}": 1.25,
        }
        expected_7_rids = set(expected_interm_map.keys()) | {exp_run_id, exp_kc_id}
        if set(run_ids_seen) != expected_7_rids:
            raise RuntimeError(
                f"{ctx}: 7-point dose_response_curve run_id set {sorted(run_ids_seen)} != expected registered set {sorted(expected_7_rids)}!"
            )
        for int_rid, exp_int_lam in expected_interm_map.items():
            int_pt = pt_by_rid[int_rid]
            if abs(float(int_pt["lambda"]) - exp_int_lam) > 1e-4:
                raise RuntimeError(f"{ctx}: dose point {int_rid} lambda={int_pt['lambda']} != {exp_int_lam}!")
            if sidecar_audit_metrics is not None:
                if not isinstance(interm_dose_verified_endpoints, dict) or int_rid not in interm_dose_verified_endpoints:
                    raise RuntimeError(f"{ctx}: missing mandatory raw sidecar verification evidence for intermediate dose {int_rid} (`Astra R9-3`)!")
            if isinstance(interm_dose_verified_endpoints, dict) and int_rid in interm_dose_verified_endpoints:
                ev_int = interm_dose_verified_endpoints[int_rid]
                for mk_i in ("scalar_kl", "gsm8k_natural_eos_before_delim", "gsm8k_self_terminated_acc", "heldout1600_fair_first_acc"):
                    if abs(float(int_pt[mk_i]) - float(ev_int[mk_i])) > 1e-6:
                        raise RuntimeError(
                            f"{ctx}: intermediate dose {int_rid} {mk_i}={int_pt[mk_i]} contradicts raw sidecar audit {ev_int[mk_i]} (`Astra R9-3`)!"
                        )

        w_pt = pt_by_rid[exp_run_id]
        if (
            abs(float(w_pt["lambda"]) - lam_star) > 1e-4
            or abs(float(w_pt["gsm8k_self_terminated_acc"]) - recomp_w_st) > 1e-6
            or abs(float(w_pt["gsm8k_natural_eos_before_delim"]) - recomp_w_nat) > 1e-6
        ):
            raise RuntimeError(f"{ctx}: dose_response_curve entry for {exp_run_id} contradicts W_lambda endpoints!")
        if sidecar_audit_metrics is not None:
            if aligned_wlam_heldout_vec is None or len(aligned_wlam_heldout_vec) == 0:
                raise RuntimeError(f"{ctx}: missing mandatory aligned_wlam_heldout_vec for W_lambda endpoint verification!")
            recomp_w_held = sum(aligned_wlam_heldout_vec) / float(len(aligned_wlam_heldout_vec))
            if abs(float(w_pt["heldout1600_fair_first_acc"]) - recomp_w_held) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve Heldout accuracy contradicts W_lambda paired Heldout!")
            sc_fb = (sidecar_audit_metrics.get("gates") or {}).get("five_bucket_position_kl_1c")
            if not isinstance(sc_fb, dict) or "scalar_kl_full_vocab" not in sc_fb:
                raise RuntimeError(f"{ctx}: sidecar audit_metrics missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R8-2`)!")
            sc_kl = _require_finite_float_in(sc_fb, "scalar_kl_full_vocab", 0.0, 1e6, f"{ctx} sidecar scalar_kl")
            if abs(float(w_pt["scalar_kl"]) - sc_kl) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve scalar_kl for {exp_run_id} contradicts sidecar audit_metrics!")
        elif aligned_wlam_heldout_vec is not None:
            recomp_w_held = sum(aligned_wlam_heldout_vec) / float(len(aligned_wlam_heldout_vec))
            if abs(float(w_pt["heldout1600_fair_first_acc"]) - recomp_w_held) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve Heldout accuracy contradicts W_lambda paired Heldout!")

        kc_pt = pt_by_rid[exp_kc_id]
        if abs(float(kc_pt["lambda"]) - 1.0) > 1e-4:
            raise RuntimeError(f"{ctx}: dose_response_curve entry for {exp_kc_id} has lambda={kc_pt['lambda']} != 1.0!")
        if aligned_kchat_selfterm_vec is not None and aligned_kchat_nateos_vec is not None:
            kc_st_m = sum(aligned_kchat_selfterm_vec) / float(len(aligned_kchat_selfterm_vec))
            kc_nat_m = sum(aligned_kchat_nateos_vec) / float(len(aligned_kchat_nateos_vec))
            if (
                abs(float(kc_pt["gsm8k_self_terminated_acc"]) - kc_st_m) > 1e-6
                or abs(float(kc_pt["gsm8k_natural_eos_before_delim"]) - kc_nat_m) > 1e-6
            ):
                raise RuntimeError(f"{ctx}: dose_response_curve entry for {exp_kc_id} contradicts K_chat paired GSM8K!")
        if kchat_audit_metrics is not None:
            if aligned_kchat_heldout_vec is None or len(aligned_kchat_heldout_vec) == 0:
                raise RuntimeError(f"{ctx}: missing mandatory aligned_kchat_heldout_vec for K_chat endpoint verification!")
            kc_held_m = sum(aligned_kchat_heldout_vec) / float(len(aligned_kchat_heldout_vec))
            if abs(float(kc_pt["heldout1600_fair_first_acc"]) - kc_held_m) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve entry for {exp_kc_id} contradicts K_chat paired Heldout!")
            kc_fb = (kchat_audit_metrics.get("gates") or {}).get("five_bucket_position_kl_1c")
            if not isinstance(kc_fb, dict) or "scalar_kl_full_vocab" not in kc_fb:
                raise RuntimeError(f"{ctx}: K_chat audit_metrics missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R8-2`)!")
            kc_kl = _require_finite_float_in(kc_fb, "scalar_kl_full_vocab", 0.0, 1e6, f"{ctx} K_chat scalar_kl")
            if abs(float(kc_pt["scalar_kl"]) - kc_kl) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve scalar_kl for {exp_kc_id} contradicts K_chat audit_metrics!")
        elif aligned_kchat_heldout_vec is not None:
            kc_held_m = sum(aligned_kchat_heldout_vec) / float(len(aligned_kchat_heldout_vec))
            if abs(float(kc_pt["heldout1600_fair_first_acc"]) - kc_held_m) > 1e-6:
                raise RuntimeError(f"{ctx}: dose_response_curve entry for {exp_kc_id} contradicts K_chat paired Heldout!")

    w_pass = expected_adjudicable and (recomp_w_nat >= 0.80) and (recomp_w_adv >= 0.25)
    if expected_adjudicable and ("preregistered_w_lambda_hypothesis_passed" in w_doc):
        if bool(w_doc["preregistered_w_lambda_hypothesis_passed"]) is not w_pass:
            raise RuntimeError(
                f"{ctx}: recorded preregistered_w_lambda_hypothesis_passed={w_doc['preregistered_w_lambda_hypothesis_passed']!r} "
                f"contradicts recomputed w_pass={w_pass}!"
            )
    return {
        "kl_match_status": expected_status,
        "adjudicable": expected_adjudicable,
        "lambda_star": lam_star,
        "calibration_relative_error": recomp_cal_rel,
        "verification_relative_error": recomp_ver_rel,
        "verification_within_5pct": ver_5pct_ok,
        "w_lambda_gsm8k_natural_eos": recomp_w_nat,
        "self_terminated_advantage_over_kbare": recomp_w_adv,
        "preregistered_w_lambda_hypothesis_passed": w_pass,
    }


def verify_frozen_p0_code_sandbox_preflight() -> None:
    """Preflight frozen `data_pipeline.execute_python_code_sandbox` so interpreter `OSError` fails closed upfront (`P0-10`)."""
    from neo_modern.data_pipeline import execute_python_code_sandbox

    ok_pf, st_pf = execute_python_code_sandbox(
        "def _neo_p0_preflight(x):\n",
        "    return x + 1\n",
        "assert _neo_p0_preflight(1) == 2\n",
        entry_point="_neo_p0_preflight",
        timeout_sec=5.0,
    )
    if (not ok_pf) or st_pf != "passed":
        raise RuntimeError(f"Frozen P0 code evaluation sandbox preflight failed closed: ok={ok_pf}, status={st_pf!r}")


def verify_p0_paired_archive_file_strict(paired_archive_path: Path, expected_run_id: Optional[str] = None) -> None:
    """
    Validate a single exact frozen-P0 paired archive file (`.jsonl.zst`, `.jsonl.gz`, or `.jsonl`) directly
    by `Path` (never searching a shared directory where a stale `.zst` could conceal a remote `.gz` error!),
    failing closed if ANY record has `exec_status='sandbox_error:*'` or zero code records exist (`Astra Round-6 P0-10`).
    """
    found_p = Path(paired_archive_path)
    if not found_p.is_file():
        raise FileNotFoundError(f"Missing frozen-P0 paired records archive {found_p} (run_id={expected_run_id!r})")
    if found_p.name.endswith(".zst"):
        try:
            import zstandard as zstd  # type: ignore

            raw_txt = zstd.ZstdDecompressor().decompress(found_p.read_bytes()).decode("utf-8")
        except ImportError:
            raw_txt = subprocess.run(["zstd", "-d", "-c", str(found_p)], check=True, capture_output=True, text=True).stdout
    elif found_p.name.endswith(".gz"):
        with gzip.open(found_p, "rt", encoding="utf-8") as gzf:
            raw_txt = gzf.read()
    else:
        raw_txt = found_p.read_text(encoding="utf-8")

    code_items_seen = 0
    for ln in raw_txt.splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid non-object paired record in {found_p}")
        exec_st = str(rec.get("exec_status") or "")
        if exec_st.startswith("sandbox_error:"):
            raise RuntimeError(
                f"Frozen-P0 code sandbox infrastructure failure ({exec_st!r}) detected on {rec.get('benchmark')}:{rec.get('id')!r} in {found_p}!"
            )
        if rec.get("benchmark") in ("humaneval_plus", "mbpp_plus"):
            code_items_seen += 1
    if code_items_seen <= 0:
        raise RuntimeError(f"Zero code benchmark records found in frozen-P0 paired archive {found_p}!")


def verify_p0_paired_no_sandbox_infra_errors(res_p0_dir: Path, run_id: str) -> None:
    """
    Inspect the exact frozen-P0 paired archive referenced by `metrics_<run_id>.json` (when present, otherwise
    falling back strictly when unambiguous) and fail closed on any `sandbox_error:*` (`Astra P0-10` fix).
    """
    mp = res_p0_dir / f"metrics_{run_id}.json"
    if mp.is_file():
        m_obj = json.loads(mp.read_text(encoding="utf-8"))
        pf_ref = str(m_obj.get("paired_file") or "").strip()
        if pf_ref:
            pf_name = Path(pf_ref).name
            if not pf_name.startswith(f"paired_{run_id}."):
                raise RuntimeError(f"metrics_{run_id}.json paired_file={pf_ref!r} does not match expected run_id {run_id!r}!")
            target_p = res_p0_dir / pf_name
            verify_p0_paired_archive_file_strict(target_p, expected_run_id=run_id)
            return
    candidates = [
        p
        for p in (
            res_p0_dir / f"paired_{run_id}.jsonl.zst",
            res_p0_dir / f"paired_{run_id}.jsonl.gz",
            res_p0_dir / f"paired_{run_id}.jsonl",
        )
        if p.is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"Missing frozen-P0 paired records file for {run_id!r} in {res_p0_dir}")
    if len(candidates) > 1:
        raise RuntimeError(f"Ambiguous multiple paired archives in {res_p0_dir} for {run_id!r}: {[c.name for c in candidates]}")
    verify_p0_paired_archive_file_strict(candidates[0], expected_run_id=run_id)


def verify_heldout_manifest_and_corpus_digests(held_dir: Path, data_dir: Path) -> Dict[str, Any]:
    """
    Verify `MATH-Heldout-1600` cryptographic integrity AND check all 7 downloaded Step-2 corpus/probe files
    against `hman['audited_corpus_and_probe_sha256']` (`Astra P0-08` fix).
    """
    hman = json.loads((held_dir / "math_heldout_1600_manifest.json").read_text(encoding="utf-8"))
    hman_copy = {k: v for k, v in hman.items() if k != "manifest_body_sha256"}
    if _canonical_hash(hman_copy) != hman.get("manifest_body_sha256"):
        raise RuntimeError("MATH-Heldout-1600 manifest_body_sha256 tamper/mismatch!")
    if hashlib.sha256((held_dir / "math_heldout_1600_questions.jsonl").read_bytes()).hexdigest() != hman.get("questions_sha256"):
        raise RuntimeError("MATH-Heldout-1600 questions SHA-256 mismatch!")
    if hashlib.sha256((held_dir / "math_heldout_1600_answers.jsonl").read_bytes()).hexdigest() != hman.get("answers_sha256"):
        raise RuntimeError("MATH-Heldout-1600 answers SHA-256 mismatch!")

    recorded_digests = hman.get("audited_corpus_and_probe_sha256")
    required_7 = (
        "qwen3_step2_source_r.jsonl",
        "qwen3_step2_teacher_t.jsonl",
        "qwen3_step2_nonmath_n.jsonl",
        "olmo2_step2_source_r.jsonl",
        "olmo2_step2_teacher_t.jsonl",
        "qwen3_probe.jsonl",
        "olmo2_probe.jsonl",
    )
    if not isinstance(recorded_digests, dict):
        raise RuntimeError("MATH-Heldout-1600 manifest lacks `audited_corpus_and_probe_sha256` dictionary!")
    for fn in required_7:
        exp_sha = str(recorded_digests.get(fn) or "").strip()
        if len(exp_sha) != 64:
            raise RuntimeError(f"MATH-Heldout-1600 manifest missing 64-hex audited digest for {fn!r}!")
        local_f = data_dir / fn
        if not local_f.is_file():
            raise FileNotFoundError(f"Missing local Step-2 asset {local_f} required for heldout digest verification!")
        act_sha = hashlib.sha256(local_f.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(
                f"Downloaded Step-2 asset {fn} SHA-256 ({act_sha}) != MATH-Heldout-1600 audited digest ({exp_sha})!"
            )
    return hman


def _wait_for_primary_steady_state(
    runs_dir: Path,
    active_pri_set: Set[str],
    pri_lock: threading.Lock,
    min_step: int = 2,
    timeout_s: float = 420.0,
    poll_s: float = 5.0,
    *,
    pri_cursor_ref: Optional[List[int]] = None,
    pri_finished_event: Optional[threading.Event] = None,
) -> None:
    """
    Wait until at least one primary KD run has registered (unless all primaries already finished) AND
    EVERY currently active primary KD run has reached `step >= min_step`, failing closed (`TimeoutError`)
    if `timeout_s` expires before warmup completes (`Astra P0-14` + `Fable P1-9` fix).
    """
    t0 = time.time()
    while True:
        if pri_finished_event is not None and pri_finished_event.is_set():
            return
        with pri_lock:
            snap = sorted(active_pri_set)
            started_any = (pri_cursor_ref[0] > 0) if pri_cursor_ref is not None else True
        if not snap:
            if started_any:
                return
            if (time.time() - t0) >= timeout_s:
                raise TimeoutError(f"No primary KD worker registered within {timeout_s}s; refusing unsafe companion admission!")
            time.sleep(min(poll_s, 0.5))
            continue
        all_ready = True
        for cur in snap:
            tm = runs_dir / cur / "train_metrics.jsonl"
            step_ok = False
            if tm.is_file():
                try:
                    lines = [ln for ln in tm.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if lines and int(json.loads(lines[-1]).get("step", 0)) >= min_step:
                        step_ok = True
                except Exception:
                    pass
            if not step_ok:
                all_ready = False
                break
        if all_ready:
            return
        if (time.time() - t0) >= timeout_s:
            raise TimeoutError(
                f"Primary KD stream(s) {snap} did not reach steady-state step >= {min_step} within {timeout_s}s; "
                "refusing unsafe companion admission!"
            )
        time.sleep(poll_s)


def _verify_625_step_train_manifest(
    rdir: Path,
    expected_spec_hash: str,
    expected_probe_sha: str,
    expected_dataset_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enforce exact 625-step, 10,000-sample, `mb=4, ga=4, world_size=1` training provenance with ZERO
    success-valued fallback defaults (`Astra P0-06` fix: rejects `samples_consumed=0` and missing keys!).
    """
    if not is_train_completed(
        rdir.name,
        rdir.parent,
        expected_spec_hash=expected_spec_hash,
        require_steps_and_weights=True,
        expected_probe_sha256=expected_probe_sha,
        require_probe_trace=True,
        expected_target_steps=STEP2_TARGET_STEPS,
    ):
        raise RuntimeError(f"is_train_completed verification failed for {rdir.name}")

    man = json.loads((rdir / "train_manifest.json").read_text(encoding="utf-8"))
    td = json.loads((rdir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
    for req_k in ("target_steps", "completed_steps", "world_size", "samples_consumed", "effective_supervised_tokens", "dataset_sha256", "probe_sha256", "config"):
        if req_k not in man or man[req_k] is None:
            raise RuntimeError(f"train_manifest.json on {rdir.name} missing mandatory field {req_k!r}!")
    if int(man["target_steps"]) != STEP2_TARGET_STEPS or int(man["completed_steps"]) != STEP2_TARGET_STEPS:
        raise RuntimeError(f"Step count mismatch on {rdir.name}: target={man['target_steps']}, completed={man['completed_steps']} != 625")
    if int(td.get("completed_steps", -1)) != STEP2_TARGET_STEPS:
        raise RuntimeError(f"TRAIN_DONE.json completed_steps ({td.get('completed_steps')}) != 625 on {rdir.name}")

    cfg = man["config"]
    if not isinstance(cfg, dict) or "per_device_batch_size" not in cfg or "grad_accum_steps" not in cfg:
        raise RuntimeError(f"train_manifest.json config missing batch/grad_accum fields on {rdir.name}")
    if int(man["world_size"]) != 1:
        raise RuntimeError(f"Expected world_size=1 on {rdir.name}, got {man['world_size']}")
    if int(cfg["per_device_batch_size"]) != 4 or int(cfg["grad_accum_steps"]) != 4:
        raise RuntimeError(f"Micro-batch/grad-accum drift on {rdir.name}: mb={cfg['per_device_batch_size']}, ga={cfg['grad_accum_steps']}")
    if int(man["samples_consumed"]) != STEP2_REQUIRED_EXAMPLES:
        raise RuntimeError(f"Consumed examples ({man['samples_consumed']}) != {STEP2_REQUIRED_EXAMPLES} on {rdir.name}")
    if int(man["effective_supervised_tokens"]) <= 0:
        raise RuntimeError(f"Invalid effective_supervised_tokens={man['effective_supervised_tokens']} on {rdir.name}")
    if str(man["probe_sha256"]) != str(expected_probe_sha):
        raise RuntimeError(f"Manifest probe_sha256 mismatch on {rdir.name}: {man['probe_sha256']} != {expected_probe_sha}")
    if expected_dataset_sha is not None and str(man["dataset_sha256"]) != str(expected_dataset_sha):
        raise RuntimeError(f"Manifest dataset_sha256 mismatch on {rdir.name}: {man['dataset_sha256']} != {expected_dataset_sha}")
    return man


def _run_kl_matched_w_lambda_evaluation(
    *,
    seed: int,
    kb_bundle_dir: Path,
    kc_bundle_dir: Path,
    probe_jsonl: Path,
    held_q: Path,
    held_a: Path,
    merged_dir: Path,
    res_audit_dir: Path,
) -> Dict[str, Any]:
    """
    Execute the complete `$W_\\lambda = W_0 + \\lambda \\Delta W_{K_{chat}}$` displacement sensitivity test (`P0-12`):
      1. Deterministically split `qwen3_probe.jsonl` into disjoint calibration (even) & verification (odd) halves;
      2. Measure `K_bare` calibration and verification `KL(orig || K_bare)`;
      3. Solve `lambda_star` on calibration split via `solve_kl_matched_lambda(..., rel_tol=0.05)`;
      4. Export `W_{lambda_star}(K_chat)`, verify disjoint verification `KL` match (`<= 5%`), and run full solo
         Three-Score + `MATH-Heldout-1600` evaluation!
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    probe_sha_w = hashlib.sha256(probe_jsonl.read_bytes()).hexdigest()
    if probe_sha_w != CANONICAL_QWEN3_PROBE_SHA256:
        raise RuntimeError(f"W_lambda probe_jsonl SHA-256 mismatch: {probe_sha_w} != {CANONICAL_QWEN3_PROBE_SHA256}")
    p_rows = [json.loads(ln) for ln in probe_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(p_rows) != 64:
        raise ValueError(f"Expected 64 items in qwen3_probe.jsonl, got {len(p_rows)}.")
    calib_items = [r for idx, r in enumerate(p_rows) if (idx % 2) == 0]
    verif_items = [r for idx, r in enumerate(p_rows) if (idx % 2) == 1]
    calib_probe_ids = [
        str(r["id"] if (r.get("id") is not None and not isinstance(r.get("id"), bool) and str(r.get("id")).strip()) else f"qwen3_probe_even_{idx}").strip()
        for idx, r in enumerate(p_rows)
        if (idx % 2) == 0
    ]
    verif_probe_ids = [
        str(r["id"] if (r.get("id") is not None and not isinstance(r.get("id"), bool) and str(r.get("id")).strip()) else f"qwen3_probe_odd_{idx}").strip()
        for idx, r in enumerate(p_rows)
        if (idx % 2) == 1
    ]
    if len(set(calib_probe_ids)) != 32 or len(set(verif_probe_ids)) != 32 or not set(calib_probe_ids).isdisjoint(set(verif_probe_ids)):
        raise ValueError("Probe corpus failed disjoint 32/32 calibration/verification ID split.")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    orig_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16).to(dev)
    orig_mod.eval()

    try:
        kb_exp = merge_saved_bundle_to_export_dir(kb_bundle_dir, merged_dir / f"_tmp_kb_{seed}", wise_ft_lambdas="1.0", bf16=True)[0][1]
        kb_mod = AutoModelForCausalLM.from_pretrained(str(kb_exp), torch_dtype=torch.bfloat16).to(dev)
        kb_calib_kl = float(compute_five_bucket_position_kl(orig_mod, kb_mod, calib_items, tok)["scalar_kl_full_vocab"])
        kb_verif_kl = float(compute_five_bucket_position_kl(orig_mod, kb_mod, verif_items, tok)["scalar_kl_full_vocab"])
        del kb_mod
        shutil.rmtree(kb_exp, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def _eval_kc_kl(lam: float) -> float:
            tmp_d = merged_dir / f"_tmp_kc_lam_{seed}"
            shutil.rmtree(tmp_d, ignore_errors=True)
            exp_p = merge_saved_bundle_to_export_dir(kc_bundle_dir, tmp_d, wise_ft_lambdas=f"{lam:.8f}", bf16=True)[0][1]
            m = AutoModelForCausalLM.from_pretrained(str(exp_p), torch_dtype=torch.bfloat16).to(dev)
            try:
                return float(compute_five_bucket_position_kl(orig_mod, m, calib_items, tok)["scalar_kl_full_vocab"])
            finally:
                del m
                shutil.rmtree(exp_p, ignore_errors=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Fable P0-2 & Astra R10-3 Fix: Share ONE exact rational 5% helper between solver, writer, and validator!
        sol = solve_kl_matched_lambda(_eval_kc_kl, target_kl=kb_calib_kl, rel_tol=0.005, upper_bound=1.25)
        lam_star = float(sol["lambda_star"])
        _, cal_rel_err, cal_5pct_ok = exact_kl_relative_error_and_within_tol(float(sol["achieved_calibration_kl"]), kb_calib_kl)
        sol["relative_error"] = cal_rel_err
        sol["converged_within_5pct"] = cal_5pct_ok
        final_exp = merge_saved_bundle_to_export_dir(
            kc_bundle_dir, merged_dir / f"w_lambda_kchat_s{seed}", wise_ft_lambdas=f"{lam_star:.8f}", bf16=True
        )[0][1]
        w_sha = compute_model_dir_weights_sha256(final_exp)
        w_mod = AutoModelForCausalLM.from_pretrained(str(final_exp), torch_dtype=torch.bfloat16).to(dev)
        kc_verif_kl = float(compute_five_bucket_position_kl(orig_mod, w_mod, verif_items, tok)["scalar_kl_full_vocab"])
        del w_mod
    finally:
        del orig_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _, verif_rel_err, verif_5pct_ok = exact_kl_relative_error_and_within_tol(kc_verif_kl, kb_verif_kl)
    kl_matched_ok = cal_5pct_ok and verif_5pct_ok
    kl_match_status = "matched" if kl_matched_ok else "not_adjudicable_kl_mismatch"
    if not kl_matched_ok:
        print(
            f"[W_lambda] Secondary KL match outside 5% on seed {seed} (cal_rel={cal_rel_err:.4f}, verif_rel={verif_rel_err:.4f}); "
            "recording kl_match_status='not_adjudicable_kl_mismatch' without blocking co-primary synthesis (`Fable P0-2`)!",
            flush=True,
        )
    w_run_id = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{seed}"
    try:
        audit_res = _run_three_score_audit_in_subprocess(
            str(final_exp),
            run_id=w_run_id,
            out_dir=res_audit_dir,
            orig_model_path="Qwen/Qwen3-1.7B-Base",
            probe_jsonl=probe_jsonl,
            heldout_math_questions_jsonl=held_q,
            heldout_math_answers_jsonl=held_a,
            include_code_grid=True,
            include_mcq_cyclic=True,
        )
    finally:
        shutil.rmtree(final_exp, ignore_errors=True)

    kb_audit_p = res_audit_dir / f"audit_metrics_{kb_bundle_dir.name}.json"
    kc_audit_p = res_audit_dir / f"audit_metrics_{kc_bundle_dir.name}.json"
    kb_audit = json.loads(kb_audit_p.read_text(encoding="utf-8"))
    kc_audit = json.loads(kc_audit_p.read_text(encoding="utf-8"))
    w_nat_eos = float(audit_res["three_scores_summary"]["gsm8k_natural_eos_before_delim"])
    w_self_term = float(audit_res["three_scores_summary"]["gsm8k_self_terminated_acc"])
    kb_self_term = float(kb_audit["three_scores_summary"]["gsm8k_self_terminated_acc"])
    w_adv_over_kb = w_self_term - kb_self_term
    w_hypothesis_passed = kl_matched_ok and (w_nat_eos >= 0.80) and (w_adv_over_kb >= 0.25)

    # Complete 7-point zero-training pharmacological dose-response curve on seed 31001 (`lambda in {0, 0.25, 0.50, 0.75, lam*, 1.0, 1.25}`)
    dose_curve: List[Dict[str, Any]] = []
    if int(seed) == 31001:
        def _extract_dose_point(lam_val: float, rid_val: str, res_obj: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "lambda": lam_val,
                "run_id": rid_val,
                "scalar_kl": (res_obj.get("gates") or {}).get("five_bucket_position_kl_1c", {}).get("scalar_kl_full_vocab"),
                "gsm8k_natural_eos_before_delim": res_obj["three_scores_summary"]["gsm8k_natural_eos_before_delim"],
                "gsm8k_self_terminated_acc": res_obj["three_scores_summary"]["gsm8k_self_terminated_acc"],
                "heldout1600_fair_first_acc": (
                    (res_obj.get("gates") or {})
                    .get("math_heldout_1600", {})
                    .get("contract_fair_concise_boxed_eos_only", {})
                    .get("first_answer_accuracy")
                ),
            }

        # Evaluate lambda=0.0 (`Orig`) if not cached locally
        orig_d_rid = f"p2_qwen3_1p7b_armKchat_doselam0p0_s{seed}"
        orig_d_res = _run_three_score_audit_in_subprocess(
            "Qwen/Qwen3-1.7B-Base",
            run_id=orig_d_rid,
            out_dir=res_audit_dir,
            orig_model_path="Qwen/Qwen3-1.7B-Base",
            probe_jsonl=probe_jsonl,
            heldout_math_questions_jsonl=held_q,
            heldout_math_answers_jsonl=held_a,
            include_code_grid=False,
            include_mcq_cyclic=False,
        )
        dose_curve.append(_extract_dose_point(0.0, orig_d_rid, orig_d_res))

        for d_lam in (0.25, 0.50, 0.75, 1.25):
            d_tag = str(d_lam).replace(".", "p")
            d_rid = f"p2_qwen3_1p7b_armKchat_doselam{d_tag}_s{seed}"
            d_exp = merge_saved_bundle_to_export_dir(
                kc_bundle_dir, merged_dir / f"w_dose_{d_tag}_s{seed}", wise_ft_lambdas=f"{d_lam:.4f}", bf16=True
            )[0][1]
            try:
                d_res = _run_three_score_audit_in_subprocess(
                    str(d_exp),
                    run_id=d_rid,
                    out_dir=res_audit_dir,
                    orig_model_path="Qwen/Qwen3-1.7B-Base",
                    probe_jsonl=probe_jsonl,
                    heldout_math_questions_jsonl=held_q,
                    heldout_math_answers_jsonl=held_a,
                    include_code_grid=False,
                    include_mcq_cyclic=False,
                )
                dose_curve.append(_extract_dose_point(d_lam, d_rid, d_res))
            finally:
                shutil.rmtree(d_exp, ignore_errors=True)

        dose_curve.append(_extract_dose_point(lam_star, w_run_id, audit_res))
        dose_curve.append(_extract_dose_point(1.0, kc_bundle_dir.name, kc_audit))
        dose_curve.sort(key=lambda x: float(x["lambda"]))

    doc = {
        "run_id": w_run_id,
        "seed": seed,
        "kl_match_status": kl_match_status,
        "probe_sha256": probe_sha_w,
        "source_kbare_run_id": kb_bundle_dir.name,
        "source_kchat_run_id": kc_bundle_dir.name,
        "calibration_probe_ids": calib_probe_ids,
        "verification_probe_ids": verif_probe_ids,
        "kbare_calibration_kl": kb_calib_kl,
        "kbare_verification_kl": kb_verif_kl,
        "solver_result": sol,
        "lambda_star": lam_star,
        "kchat_lambda_verification_kl": kc_verif_kl,
        "verification_relative_error": verif_rel_err,
        "verification_within_5pct": verif_5pct_ok,
        "w_lambda_gsm8k_natural_eos": w_nat_eos,
        "w_lambda_gsm8k_self_terminated_acc": w_self_term,
        "kbare_gsm8k_self_terminated_acc": kb_self_term,
        "self_terminated_advantage_over_kbare": w_adv_over_kb,
        "preregistered_w_lambda_hypothesis_passed": w_hypothesis_passed,
        "exported_weights_sha256": w_sha,
        "three_scores_summary": audit_res["three_scores_summary"],
        "dose_response_curve": dose_curve,
    }
    validate_w_lambda_report_strict(doc, expected_seed=int(seed), lr_s="2e-05")
    (res_audit_dir / f"kl_matched_w_lambda_s{seed}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def _wait_for_sustained_vram_headroom(
    phys_gpu: int,
    pri_finished_event: threading.Event,
    *,
    min_free_gib: float = 40.0,
    sustain_sec: float = 60.0,
    poll_sec: float = 10.0,
) -> bool:
    """Require `>= min_free_gib` sustained continuously for `sustain_sec` (`60s`) before companion admission (`P1-4`)."""
    stable_since: Optional[float] = None
    while not pri_finished_event.is_set():
        free_g = _gpu_free_gib(phys_gpu)
        if free_g >= min_free_gib:
            if stable_since is None:
                stable_since = time.time()
            if (time.time() - stable_since) >= sustain_sec:
                return True
        else:
            stable_since = None
        time.sleep(poll_sec)
    return True


def phase_step2_shard(work_dir: Path, shard_idx: int, num_cards: int, gpu_index: Optional[int] = None) -> Dict[str, Any]:
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    if gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    addendum3_p = REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md"
    bound_shas = verify_addendum3_preregistration_binding(addendum3_p)

    _startup_preflight_banner(require_datacenter_gpu=True)
    api, tok = _get_private_hf_api()
    py = sys.executable
    phys_gpu = int(gpu_index) if gpu_index is not None else _resolve_assigned_physical_gpu_index()
    total_vram_gib = _gpu_total_gib(phys_gpu)

    data_dir = work_dir / "data_cache"
    held_dir = work_dir / "heldout_math_1600"
    runs_dir = work_dir / f"runs_step2_s{shard_idx}"
    res_p0_dir = work_dir / f"results_step2_p0_s{shard_idx}"
    res_audit_dir = work_dir / f"results_step2_audit_s{shard_idx}"
    merged_dir = work_dir / f"merged_scratch_s{shard_idx}"
    log_dir = work_dir / "logs"
    for d in (data_dir, held_dir, runs_dir, res_p0_dir, res_audit_dir, merged_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. P0-05 Fix: Mandatory Gate-1A Verification BEFORE Training!
    g1a_dl = hf_hub_download(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        filename=f"{STEP1_AUDIT_HF_DIR}/audit_gate1a_execution_and_bf16_report.json",
        token=tok,
    )
    g1a_rep = json.loads(Path(g1a_dl).read_text(encoding="utf-8"))
    validate_gate1a_report_strict(g1a_rep)

    # 2. Pull frozen Step-2 corpora, probes, OLMo precondition, and MATH-Heldout-1600
    for fn in (
        "qwen3_step2_source_r.jsonl",
        "qwen3_step2_teacher_t.jsonl",
        "qwen3_step2_nonmath_n.jsonl",
        "olmo2_step2_source_r.jsonl",
        "olmo2_step2_teacher_t.jsonl",
    ):
        for suf in ("", ".meta.json"):
            lp = data_dir / f"{fn}{suf}"
            if not lp.is_file():
                dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/step2_corpora/{fn}{suf}", token=tok)
                lp.write_bytes(Path(dl).read_bytes())

    for pfn in ("qwen3_probe.jsonl", "qwen3_probe.jsonl.meta.json", "olmo2_probe.jsonl", "olmo2_probe.jsonl.meta.json"):
        lp = data_dir / pfn
        if not lp.is_file():
            dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/data_cache/{pfn}", token=tok)
            lp.write_bytes(Path(dl).read_bytes())

    for hfn in ("math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl", "math_heldout_1600_manifest.json"):
        lp = held_dir / hfn
        if not lp.is_file():
            dl = hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}", token=tok)
            lp.write_bytes(Path(dl).read_bytes())

    olmo_pre_dl = hf_hub_download(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        filename=f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json",
        token=tok,
        force_download=True,
    )
    olmo_pre = json.loads(Path(olmo_pre_dl).read_text(encoding="utf-8"))
    shard_rfiles = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model"))
    shard_o_am = next(
        (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json") if c in shard_rfiles),
        None,
    )
    shard_o_gsm = next(
        (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json") if c in shard_rfiles),
        None,
    )
    if shard_o_am is None or shard_o_gsm is None:
        raise RuntimeError("Step-2 shard refuses launch: missing independent OLMo-2 Orig audit_metrics or paired GSM8K on Private HF!")
    _s_oam = json.loads(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=shard_o_am, token=tok, force_download=True)).read_text(encoding="utf-8"))
    _s_ogsm = json.loads(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=shard_o_gsm, token=tok, force_download=True)).read_text(encoding="utf-8"))
    verify_olmo2_orig_precondition_strict(olmo_pre, _s_oam, _s_ogsm, ctx="step2_shard OLMo-2 precondition")

    hman = verify_heldout_manifest_and_corpus_digests(held_dir, data_dir)

    all_specs = build_step2_specs(
        max_steps=STEP2_TARGET_STEPS,
        include_olmo2=bool(olmo_pre["olmo2_replication_enabled"]),
    )
    specs_by_id = {s.run_id: s for s in all_specs}
    sched = build_dual_stream_gpu_schedule(all_specs, num_cards=num_cards)[shard_idx]
    pri_q = list(sched["primary_kd_stream"])
    comp_q = list(sched["companion_ce_stream"])

    corpus_map = {
        "qwen3_step2_source_r": (data_dir / "qwen3_step2_source_r.jsonl", data_dir / "qwen3_probe.jsonl"),
        "qwen3_step2_teacher_t": (data_dir / "qwen3_step2_teacher_t.jsonl", data_dir / "qwen3_probe.jsonl"),
        "qwen3_step2_nonmath_n": (data_dir / "qwen3_step2_nonmath_n.jsonl", data_dir / "qwen3_probe.jsonl"),
        "olmo2_step2_source_r": (data_dir / "olmo2_step2_source_r.jsonl", data_dir / "olmo2_probe.jsonl"),
        "olmo2_step2_teacher_t": (data_dir / "olmo2_step2_teacher_t.jsonl", data_dir / "olmo2_probe.jsonl"),
    }

    base_env = dict(os.environ)
    base_env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(phys_gpu),
            "PYTHONPATH": str(REPO_ROOT),
            "NEO_REPO_ROOT": str(REPO_ROOT),
            "HF_TOKEN": tok,
            "NEO_HF_SUBDIR": PRIVATE_HF_SUBDIR,
            "NEO_MERGED_ROOT": str(merged_dir),
            "NEO_FORCE_MB": "4",
            "NEO_FORCE_SAVED_BUNDLE_MERGE": "1",
            "NEO_CONSERVE_HF_COMMITS": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TORCH_COMPILE_DISABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )

    def _build_orch_cmd(rid: str, mode_flag: str) -> List[str]:
        sp = specs_by_id[rid]
        ds_p, pr_p = corpus_map[sp.dataset_tag]
        return [
            py,
            "-m",
            "neo_modern.orchestrator",
            "--manifest",
            "stage2",
            "--single_run_id",
            rid,
            "--tier",
            sp.tier,
            "--spec_json",
            json.dumps(asdict(sp)),
            "--output_root",
            str(runs_dir),
            "--results_dir",
            str(res_p0_dir),
            "--save_every_steps",
            "100",
            "--dataset_jsonl",
            str(ds_p),
            "--probe_jsonl",
            str(pr_p),
            "--require_probe",
            mode_flag,
        ]

    active_pri_set: Set[str] = set()
    pri_finished_all = threading.Event()
    deferred_solo_retry: List[str] = []
    train_failures: List[str] = []
    comp_lock = threading.Lock()
    pri_q_lock = threading.Lock()
    pri_cursor = [0]
    # On >=135 GiB H200/B200 GPUs, saturate VRAM (85%-92%) with 2 PRI-KD + 1 COMP1-CE streams (`P1-4` & GEMINI.md §2.2)!
    num_pri_workers = 2 if total_vram_gib >= 135.0 and len(pri_q) >= 2 else 1
    active_pri_workers_remaining = [num_pri_workers]

    # P0-06 Fix: `train_kd.py:1787` records raw file SHA-256 (`_file_sha256(ds_path)`), matching `hman["audited_corpus_and_probe_sha256"]`!
    ds_sha_cache: Dict[str, str] = {tag: hashlib.sha256(paths[0].read_bytes()).hexdigest() for tag, paths in corpus_map.items()}
    cur_shard_hw = _collect_hardware_and_stack_provenance()
    cur_shard_gpu_pair = _extract_gpu_pair_from_provenance_doc(cur_shard_hw, f"step2_shard_{shard_idx}_current_gpu")

    # Astra R9-4 & Addendum 3 §1 Host-Reclamation Enforcement:
    # Group assigned runs by `(family, seed)` block; if an incomplete block has any run/checkpoint from a different
    # physical GPU, wipe the entire incomplete block so all arms re-execute on THIS physical GPU; if an already-complete
    # block was trained on a different physical GPU, NEVER overwrite `training_gpu_provenance.json` — fail closed!
    block_groups: Dict[Tuple[str, int], List[str]] = {}
    for _rid_b in (pri_q + comp_q):
        _sp_b = specs_by_id[_rid_b]
        _fam_b = "olmo2" if "olmo2" in _rid_b else "qwen3"
        block_groups.setdefault((_fam_b, int(_sp_b.seed)), []).append(_rid_b)
    for (_fam_k, _sd_k), _blk_rids in block_groups.items():
        _blk_foreign = False
        _blk_all_done = True
        for _br in _blk_rids:
            _bdir = runs_dir / _br
            _bsp = specs_by_id[_br]
            _, _bpr = corpus_map[_bsp.dataset_tag]
            _done_b = is_train_completed(
                _br,
                runs_dir,
                expected_spec_hash=_bsp.spec_hash,
                require_steps_and_weights=True,
                expected_probe_sha256=hashlib.sha256(_bpr.read_bytes()).hexdigest(),
                require_probe_trace=True,
                expected_target_steps=STEP2_TARGET_STEPS,
            )
            if not _done_b:
                _blk_all_done = False
            try:
                _obs_bp = _verify_full_local_bundle_gpu_agreement(
                    _bdir,
                    _br,
                    expected_gpu_pair=None,
                    require_complete_three_files=bool(_done_b),
                )
                if _obs_bp is not None and _obs_bp != cur_shard_gpu_pair:
                    _blk_foreign = True
            except RuntimeError:
                if _done_b:
                    raise
                _blk_foreign = True
        if _blk_foreign:
            if _blk_all_done:
                raise RuntimeError(
                    f"Cross-GPU hardware mismatch on completed seed block ({_fam_k}, seed={_sd_k}): "
                    f"existing bundles were NOT trained on current GPU {cur_shard_gpu_pair}; refusing provenance overwrite (`Astra R9-4/R10-4`)!"
                )
            print(
                f"[RECLAIM] Incomplete seed block ({_fam_k}, seed={_sd_k}) has cross-GPU or incomplete artifacts; wiping entire block {_blk_rids} per Addendum 3 §1!",
                flush=True,
            )
            for _br in _blk_rids:
                shutil.rmtree(runs_dir / _br, ignore_errors=True)

    def _verify_trainer_bound_gpu_provenance(rdir_chk: Path, expected_gpu_pair: Tuple[str, str], rid_chk: str) -> None:
        _verify_full_local_bundle_gpu_agreement(
            rdir_chk,
            rid_chk,
            expected_gpu_pair=expected_gpu_pair,
            require_complete_three_files=True,
        )

    def _run_train_cmd(rid: str, tag: str, allow_defer_on_fail: bool = False) -> bool:
        sp = specs_by_id[rid]
        _, pr_p = corpus_map[sp.dataset_tag]
        probe_sha = hashlib.sha256(pr_p.read_bytes()).hexdigest()
        exp_ds_sha = ds_sha_cache[sp.dataset_tag]
        rdir = runs_dir / rid
        if is_train_completed(
            rid,
            runs_dir,
            expected_spec_hash=sp.spec_hash,
            require_steps_and_weights=True,
            expected_probe_sha256=probe_sha,
            require_probe_trace=True,
            expected_target_steps=STEP2_TARGET_STEPS,
        ):
            _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
            _verify_625_step_train_manifest(rdir, sp.spec_hash, probe_sha, expected_dataset_sha=exp_ds_sha)
            print(f"[{tag}] ALREADY_VERIFIED_TRAINED {rid}", flush=True)
            return True

        # Astra R8-5 & R9-4 Fix: Pass `--no_hf_sync` during `--train_only_no_eval` AND never overwrite pre-existing provenance!
        if (rdir / "TRAIN_DONE.json").is_file():
            _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
        cmd = _build_orch_cmd(rid, "--train_only_no_eval") + ["--no_hf_sync"]
        print(f"[{tag}] LAUNCH_TRAIN {rid} on phys_gpu={phys_gpu} (total_vram={total_vram_gib:.1f}GiB)", flush=True)
        with open(log_dir / f"train_{tag}_{rid}.log", "w") as lf:
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=base_env, stdout=lf, stderr=subprocess.STDOUT)
        print(f"[{tag}] DONE_TRAIN {rid} rc={rc}", flush=True)
        if rc != 0:
            if allow_defer_on_fail:
                print(f"[{tag}] Deferring {rid} for clean solo retry after streams drain (preserving resume_state.pt)!", flush=True)
                with comp_lock:
                    if rid not in deferred_solo_retry:
                        deferred_solo_retry.append(rid)
                return False
            with comp_lock:
                train_failures.append(f"{rid}:rc={rc}")
            return False

        _verify_625_step_train_manifest(rdir, sp.spec_hash, probe_sha, expected_dataset_sha=exp_ds_sha)
        (rdir / "resume_state.pt").unlink(missing_ok=True)
        # Astra R9-4 Fix: Verify trainer-written `training_gpu_provenance.json` WITHOUT overwriting it!
        _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
        try:
            early_tar = work_dir / f"{rid}_train_adapter.tar.gz"
            with tarfile.open(early_tar, "w:gz") as tf_e:
                for fn_e in ("adapter_weights.safetensors", "adapter_meta.json", "TRAIN_DONE.json", "train_manifest.json", "probe_trace.jsonl", "training_gpu_provenance.json"):
                    if (rdir / fn_e).is_file():
                        tf_e.add(str(rdir / fn_e), arcname=fn_e)
            with comp_lock:
                api.create_commit(
                    repo_id=PRIVATE_HF_REPO,
                    repo_type="model",
                    operations=[CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_runs/{rid}/adapter_bundle.tar.gz", path_or_fileobj=str(early_tar))],
                    commit_message=f"[neo-step2-train-vault] Immediately vault trained 625-step adapter {rid}",
                )
            early_tar.unlink(missing_ok=True)
        except Exception as exc_v:
            print(f"[{tag}] Warning: immediate post-train adapter vault commit deferred to Phase B ({exc_v})", flush=True)
        return True

    def _pri_worker(worker_slot: int) -> None:
        # Fable P1-9 Fix: Wrap warmup wait INSIDE `try/finally` so `active_pri_workers_remaining` ALWAYS decrements!
        try:
            if worker_slot > 0:
                try:
                    _wait_for_primary_steady_state(
                        runs_dir,
                        active_pri_set,
                        pri_q_lock,
                        min_step=2,
                        timeout_s=420.0,
                        pri_cursor_ref=pri_cursor,
                        pri_finished_event=pri_finished_all,
                    )
                    _wait_for_sustained_vram_headroom(phys_gpu, pri_finished_all, min_free_gib=62.0, sustain_sec=60.0)
                except TimeoutError as exc_pw:
                    print(f"[PRI-KD-{worker_slot}] Secondary primary warmup timeout ({exc_pw}); yielding to slot 0!", flush=True)
                    return
            while True:
                with pri_q_lock:
                    if pri_cursor[0] >= len(pri_q):
                        break
                    rid = pri_q[pri_cursor[0]]
                    pri_cursor[0] += 1
                    active_pri_set.add(rid)
                try:
                    _run_train_cmd(rid, f"PRI-KD-{worker_slot}", allow_defer_on_fail=True)
                finally:
                    with pri_q_lock:
                        active_pri_set.discard(rid)
        finally:
            with pri_q_lock:
                active_pri_workers_remaining[0] -= 1
                if active_pri_workers_remaining[0] <= 0:
                    pri_finished_all.set()

    def _comp_worker() -> None:
        for rid in comp_q:
            # Admission control re-checked at EVERY transition: ALL active primaries >= step 2 + 60s sustained >= 40 GiB free VRAM!
            if not pri_finished_all.is_set():
                try:
                    _wait_for_primary_steady_state(
                        runs_dir,
                        active_pri_set,
                        pri_q_lock,
                        min_step=2,
                        timeout_s=420.0,
                        pri_cursor_ref=pri_cursor,
                        pri_finished_event=pri_finished_all,
                    )
                    _wait_for_sustained_vram_headroom(phys_gpu, pri_finished_all, min_free_gib=40.0, sustain_sec=60.0)
                except TimeoutError as exc_to:
                    print(f"[COMP1-CE] Warmup timeout ({exc_to}); deferring {rid} until all primaries finish!", flush=True)
                    with comp_lock:
                        if rid not in deferred_solo_retry:
                            deferred_solo_retry.append(rid)
                    continue
            _run_train_cmd(rid, "COMP1-CE", allow_defer_on_fail=(not pri_finished_all.is_set()))

    # Phase A: Saturated Multi-Stream Training + Clean Solo Retry for Any Deferred Job (Never Aborting Phase B!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_pri_workers + 1) as pool:
        futs = [pool.submit(_pri_worker, w_i) for w_i in range(num_pri_workers)]
        futs.append(pool.submit(_comp_worker))
        for f in futs:
            f.result()

    for rid in list(deferred_solo_retry):
        _run_train_cmd(rid, "SOLO-RETRY", allow_defer_on_fail=False)

    # Phase B: Evaluate & Vault EVERY Completed Run Under Hard Solo-GPU Lock (Even If a Sibling Run Failed!)
    assigned_ids = pri_q + comp_q
    completed_ids: List[str] = []
    eval_failures: List[str] = []
    w_lambda_docs: List[Dict[str, Any]] = []
    with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
        verify_frozen_p0_code_sandbox_preflight()
        verify_sidecar_code_sandbox_preflight()
        for rid in assigned_ids:
            sp = specs_by_id[rid]
            rdir = runs_dir / rid
            _, pr_p = corpus_map[sp.dataset_tag]
            probe_sha = hashlib.sha256(pr_p.read_bytes()).hexdigest()
            if not is_train_completed(
                rid,
                runs_dir,
                expected_spec_hash=sp.spec_hash,
                require_steps_and_weights=True,
                expected_probe_sha256=probe_sha,
                require_probe_trace=True,
                expected_target_steps=STEP2_TARGET_STEPS,
            ):
                eval_failures.append(f"{rid}:train_not_completed")
                continue

            # Fable P1-5 & Astra R10-4 Fix: Re-verify full 3-file GPU agreement BEFORE frozen P0/sidecar evaluation!
            try:
                _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
                # B1. Mandatory Frozen `P0` Evaluation + Export Probe CE Consistency Gate (`P0-05`!)
                if not is_run_completed(
                    rid,
                    res_p0_dir,
                    runs_dir,
                    require_eval=True,
                    expected_spec_hash=sp.spec_hash,
                    expected_eval_hash=_expected_eval_hash_for_spec(sp),
                    expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp),
                    wise_ft_lambdas=sp.wise_ft_lambdas,
                    expected_benchmarks=_expected_benchmarks_for_spec(sp, None),
                    require_export_probe_gate=True,
                    expected_probe_sha256=probe_sha,
                ):
                    p0_cmd = _build_orch_cmd(rid, "--eval_pending_only") + ["--no_hf_sync"]
                    p0_eval_env = dict(base_env)
                    p0_eval_env["HF_TOKEN"] = ""
                    p0_eval_env.pop("HUGGING_FACE_HUB_TOKEN", None)
                    print(f"[SOLO-EVAL] LAUNCH_FROZEN_P0 (credential-free) {rid}", flush=True)
                    with open(log_dir / f"eval_p0_{rid}.log", "w") as lf:
                        subprocess.run(p0_cmd, cwd=str(REPO_ROOT), env=p0_eval_env, stdout=lf, stderr=subprocess.STDOUT, check=True)
                    if not is_run_completed(
                        rid,
                        res_p0_dir,
                        runs_dir,
                        require_eval=True,
                        expected_spec_hash=sp.spec_hash,
                        expected_eval_hash=_expected_eval_hash_for_spec(sp),
                        expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp),
                        wise_ft_lambdas=sp.wise_ft_lambdas,
                        expected_benchmarks=_expected_benchmarks_for_spec(sp, None),
                        require_export_probe_gate=True,
                        expected_probe_sha256=probe_sha,
                    ):
                        raise RuntimeError(f"Frozen P0 completion or export_probe_consistency_gate failed for {rid}!")

                verify_p0_paired_no_sandbox_infra_errors(res_p0_dir, rid)
                p0_metrics = json.loads((res_p0_dir / f"metrics_{rid}.json").read_text(encoding="utf-8"))
                p0_exported_sha = str(
                    (p0_metrics.get("provenance") or {}).get("export_probe_consistency_gate", {}).get("exported_weights_sha256")
                    or p0_metrics.get("weights_sha256")
                    or ""
                )

                # B2. Standalone Contract-Audit Sidecar Three-Score + `MATH-Heldout-1600`
                is_olmo = "olmo2" in rid
                needs_code_and_mcq = (not is_olmo) and any(t in rid for t in ("_armT_", "_armKbare_", "_armKchat_"))
                exp_list = merge_saved_bundle_to_export_dir(rdir, merged_dir / rid, wise_ft_lambdas="1.0", bf16=True)
                m_path = str(exp_list[0][1])
                try:
                    sidecar_export_sha = compute_model_dir_weights_sha256(m_path)
                    if p0_exported_sha and sidecar_export_sha != p0_exported_sha:
                        raise RuntimeError(f"Exported weights SHA-256 drift between P0 ({p0_exported_sha}) and sidecar ({sidecar_export_sha}) on {rid}!")
                    _run_three_score_audit_in_subprocess(
                        m_path,
                        run_id=rid,
                        out_dir=res_audit_dir,
                        orig_model_path=sp.student_model,
                        probe_jsonl=pr_p,
                        heldout_math_questions_jsonl=held_dir / "math_heldout_1600_questions.jsonl",
                        heldout_math_answers_jsonl=held_dir / "math_heldout_1600_answers.jsonl",
                        include_code_grid=needs_code_and_mcq,
                        include_mcq_cyclic=needs_code_and_mcq,
                        env=base_env,
                    )
                    if (rdir / "training_gpu_provenance.json").is_file():
                        am_p_loc = res_audit_dir / f"audit_metrics_{rid}.json"
                        if am_p_loc.is_file():
                            am_loc_obj = json.loads(am_p_loc.read_text(encoding="utf-8"))
                            am_loc_obj["training_hardware_and_stack"] = json.loads(
                                (rdir / "training_gpu_provenance.json").read_text(encoding="utf-8")
                            )
                            am_p_loc.write_text(json.dumps(am_loc_obj, indent=2), encoding="utf-8")
                finally:
                    shutil.rmtree(m_path, ignore_errors=True)

                # B3. Vault verified adapter, P0 metrics, and sidecar paired JSONs to Private HF
                ops = []
                tar_p = work_dir / f"{rid}_adapter.tar.gz"
                with tarfile.open(tar_p, "w:gz") as tf:
                    for fn in ("adapter_weights.safetensors", "adapter_meta.json", "TRAIN_DONE.json", "EVAL_DONE.json", "VERIFIED.json", "train_manifest.json", "probe_trace.jsonl", "training_gpu_provenance.json"):
                        if (rdir / fn).is_file():
                            tf.add(str(rdir / fn), arcname=fn)
                ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_runs/{rid}/adapter_bundle.tar.gz", path_or_fileobj=str(tar_p)))
                for p0_f in sorted(res_p0_dir.glob(f"*{rid}*")):
                    if p0_f.is_file() and not p0_f.name.endswith(".tmp"):
                        ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/p0/{p0_f.name}", path_or_fileobj=str(p0_f)))
                for af in sorted(res_audit_dir.glob(f"*{rid}*.json")):
                    ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{af.name}", path_or_fileobj=str(af)))
                api.create_commit(
                    repo_id=PRIVATE_HF_REPO,
                    repo_type="model",
                    operations=ops,
                    commit_message=f"[neo-step2] Vault verified 625-step {rid} (P0 + Three-Score + Heldout-1600)",
                )
                tar_p.unlink(missing_ok=True)
                completed_ids.append(rid)
            except Exception as exc_ev:
                print(f"[SOLO-EVAL] ERROR on {rid}: {type(exc_ev).__name__}: {exc_ev}", flush=True)
                eval_failures.append(f"{rid}:{type(exc_ev).__name__}:{exc_ev}")

        # B4. Execute `$W_\lambda$` `KL`-Matched Calibration & Disjoint Verification on Same-Seed Pairs (`31001, 31002`)
        lr_s = "2e-05"
        for sd in STEP2_FACTORIAL_SEEDS:
            kb_id = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}"
            kc_id = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}"
            if kb_id in completed_ids and kc_id in completed_ids:
                w_doc = _run_kl_matched_w_lambda_evaluation(
                    seed=sd,
                    kb_bundle_dir=runs_dir / kb_id,
                    kc_bundle_dir=runs_dir / kc_id,
                    probe_jsonl=data_dir / "qwen3_probe.jsonl",
                    held_q=held_dir / "math_heldout_1600_questions.jsonl",
                    held_a=held_dir / "math_heldout_1600_answers.jsonl",
                    merged_dir=merged_dir,
                    res_audit_dir=res_audit_dir,
                )
                w_lambda_docs.append(w_doc)
                # Fable P1-7 Fix: Upload all `doselam*` raw dose-response audit JSONs alongside `klmatched_wlam`!
                w_ops = [
                    CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{wf.name}", path_or_fileobj=str(wf))
                    for wf in sorted(res_audit_dir.glob(f"*s{sd}*.json"))
                    if ("klmatched_wlam" in wf.name or "doselam" in wf.name or wf.name == f"kl_matched_w_lambda_s{sd}.json")
                ]
                if w_ops:
                    api.create_commit(
                        repo_id=PRIVATE_HF_REPO,
                        repo_type="model",
                        operations=w_ops,
                        commit_message=f"[neo-step2-wlambda] Upload KL-matched W_lambda evaluation for seed {sd}",
                    )

    # B5. Strict Artifact Checklist Gate BEFORE Writing `ALL_H200_DONE.json` (`P0-5`): never trigger reaper if any run is incomplete!
    if train_failures or eval_failures or set(completed_ids) != set(assigned_ids):
        err_doc = {
            "role": f"STEP2_SHARD_{shard_idx}_OF_{num_cards}",
            "status": "incomplete_failed_checklist",
            "assigned_runs": assigned_ids,
            "completed_and_vaulted_runs": completed_ids,
            "train_failures": train_failures,
            "eval_failures": eval_failures,
            "ts": time.time(),
        }
        (work_dir / f"STEP2_SHARD_{shard_idx}_ERROR.json").write_text(json.dumps(err_doc, indent=2), encoding="utf-8")
        raise RuntimeError(f"Refusing to write ALL_H200_DONE.json due to incomplete shard checklist: {err_doc}")

    for sd in STEP2_FACTORIAL_SEEDS:
        kb_id = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd}"
        kc_id = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd}"
        if kb_id in assigned_ids and kc_id in assigned_ids and sd not in {d["seed"] for d in w_lambda_docs}:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda artifact for seed {sd}!")

    shard_done = {
        "role": f"STEP2_SHARD_{shard_idx}_OF_{num_cards}",
        "status": "done",
        "addendum_version": EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": bound_shas,
        "runs_completed": completed_ids,
        "w_lambda_seeds_evaluated": [d["seed"] for d in w_lambda_docs],
        "ts": time.time(),
    }
    shard_done_p = work_dir / f"STEP2_SHARD_{shard_idx}_DONE.json"
    shard_done_p.write_text(json.dumps(shard_done, indent=2), encoding="utf-8")
    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{shard_done_p.name}", path_or_fileobj=str(shard_done_p))],
        commit_message=f"[neo-step2-shard] Mark shard {shard_idx}/{num_cards} done ({len(completed_ids)} runs)",
    )
    # P0-14 Fix: Individual shards NEVER write global `ALL_H200_DONE.json`! Global completion is emitted
    # strictly by `phase_step2_analyze` once all cross-shard runs and both W_lambda seeds are verified!
    return shard_done


def _align_and_validate_paired_vector_by_id(
    ids_seq: Sequence[Any],
    scores_seq: Sequence[Any],
    *,
    reference_ids: Optional[Sequence[str]],
    expected_count: int,
    label: str,
    require_binary: bool = True,
) -> Tuple[List[str], List[float]]:
    """
    Validate non-null non-empty unique item IDs, enforce binary `{0.0, 1.0}` correctness scores (`Astra Round-5 P0-11`),
    verify exact ID-set equality with `reference_ids`, and deterministically reorder `scores_seq` to match `reference_ids`.
    """
    if len(ids_seq) != expected_count or len(scores_seq) != expected_count:
        raise ValueError(f"{label}: expected {expected_count} paired items, got ids={len(ids_seq)}, scores={len(scores_seq)}")
    str_ids: List[str] = []
    for raw_id in ids_seq:
        if raw_id is None or isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            raise ValueError(f"{label}: missing or non-string/int item ID {raw_id!r} detected!")
        s_id = str(raw_id).strip()
        if not s_id:
            raise ValueError(f"{label}: empty item ID detected!")
        str_ids.append(s_id)
    if len(set(str_ids)) != expected_count:
        raise ValueError(f"{label}: duplicate item IDs detected!")
    id_to_score: Dict[str, float] = {}
    for k, v in zip(str_ids, scores_seq):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{label}: non-numeric score {v!r} on item {k!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label}: non-finite score {fv!r} on item {k!r}")
        if require_binary and fv not in (0.0, 1.0):
            raise ValueError(f"{label}: expected binary correctness score in {{0.0, 1.0}}, got {fv!r} on item {k!r}")
        id_to_score[k] = fv
    if reference_ids is None:
        # Astra Round-7 #1 Fix: Always establish canonical lexicographic item-ID order on the initial reference vector
        # so any permutation of item records produces bit-for-bit identical bootstrap samples and primary outcomes!
        canonical_ids = sorted(str_ids)
        return canonical_ids, [id_to_score[k] for k in canonical_ids]
    ref_list = list(reference_ids)
    if set(str_ids) != set(ref_list):
        missing = sorted(set(ref_list) - set(str_ids))[:5]
        extra = sorted(set(str_ids) - set(ref_list))[:5]
        raise ValueError(f"{label}: item ID set mismatch against canonical reference (missing={missing}, extra={extra})")
    return ref_list, [id_to_score[k] for k in ref_list]


def is_eligible_for_one_time_31004_extension(outcome_tree_3seed: Dict[str, Any]) -> bool:
    """
    Enforce the exact `Addendum 3 §2.3` Outcome I / Outcome II mathematical boundary-zone rule for `s31004`:
      1. 3-seed outcome must be `Outcome_Undecided...` (`seed_ids == [31001, 31002, 31003]`);
      2. Co-primary stopping (`K_chat - K_bare >= +30.0 pp`, all 3 seeds `> 0`, Holm `p < 0.05`) MUST already hold;
      3. `T - R` on `MATH-Heldout-1600` MUST be genuinely unresolved between Outcome I and Outcome II:
         - `-0.02 <= diff < 0.04`;
         - Excludes extreme negatives (`diff < -0.02`, e.g., `-56.19 pp`);
         - Excludes recovery-only misses where mathematical equivalence is ALREADY conclusively established
           (`|diff| <= 0.02` AND `tost_equivalent_90ci is True`) (`Astra Round-5 Addendum 3 §2.3` fix);
         - Excludes cases where `T - R` already conclusively passed Outcome I (`diff >= 0.03`, all 3 seeds `> 0`,
           `ci_low > 0`, `holm_p_value < 0.05`).
    """
    if not isinstance(outcome_tree_3seed, dict):
        return False
    if str(outcome_tree_3seed.get("outcome") or "") != "Outcome_Undecided_Report_Exact_Intervals_Without_PostHoc_Stopping":
        return False
    if list(outcome_tree_3seed.get("seed_ids") or []) != list(STEP2_CORE_SEEDS):
        return False
    stop_obj = outcome_tree_3seed.get("Kchat_minus_Kbare_selfterm_gsm8k")
    tr_obj = outcome_tree_3seed.get("T_minus_R_math1600")
    if not isinstance(stop_obj, dict) or not isinstance(tr_obj, dict):
        return False

    def _finite_num(obj_d: Dict[str, Any], k_n: str) -> Optional[float]:
        v = obj_d.get(k_n)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
        return float(v)

    stop_diff = _finite_num(stop_obj, "diff")
    stop_holm = _finite_num(stop_obj, "holm_p_value")
    tr_diff = _finite_num(tr_obj, "diff")
    tr_ci_low = _finite_num(tr_obj, "ci_low")
    tr_holm = _finite_num(tr_obj, "holm_p_value")
    tost_low = _finite_num(tr_obj, "tost_90ci_low")
    tost_high = _finite_num(tr_obj, "tost_90ci_high")
    tost_margin = _finite_num(tr_obj, "tost_margin") if "tost_margin" in tr_obj else 0.02
    if (
        stop_diff is None
        or stop_holm is None
        or tr_diff is None
        or tr_ci_low is None
        or tr_holm is None
        or tost_low is None
        or tost_high is None
        or tost_margin is None
        or abs(tost_margin - 0.02) > 1e-12
        or tost_low > tr_diff + 1e-9
        or tost_high < tr_diff - 1e-9
    ):
        return False
    if type(tr_obj.get("tost_equivalent_90ci")) is not bool:
        return False
    recomp_tost_eq = (tost_low > -tost_margin) and (tost_high < tost_margin)
    if tr_obj["tost_equivalent_90ci"] is not recomp_tost_eq:
        return False

    raw_stop_seeds = stop_obj.get("per_seed_diffs")
    raw_tr_seeds = tr_obj.get("per_seed_diffs")
    if not isinstance(raw_stop_seeds, list) or len(raw_stop_seeds) != 3 or not isinstance(raw_tr_seeds, list) or len(raw_tr_seeds) != 3:
        return False
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in raw_stop_seeds + raw_tr_seeds):
        return False
    stop_seeds = [float(x) for x in raw_stop_seeds]
    tr_seeds = [float(x) for x in raw_tr_seeds]
    if not all(d > 0.0 for d in stop_seeds):
        return False
    if stop_diff < 0.30 or stop_holm >= 0.05:
        return False
    if not (-0.02 <= tr_diff < 0.04):
        return False
    # Exclude recovery-only misses when mathematical equivalence (`|T-R| <= 2 pp` & recomputed 90% TOST CI inside +-2 pp) is already established!
    if abs(tr_diff) <= 0.02 and recomp_tost_eq:
        return False
    if tr_diff >= 0.03 and all(s > 0.0 for s in tr_seeds) and tr_ci_low > 0.0 and tr_holm < 0.05:
        return False
    return True


def phase_step2_extension_31004(work_dir: Path, gpu_index: Optional[int] = None) -> Dict[str, Any]:
    """
    Executable one-time pre-registered `seed=31004` extension (`Addendum 3 §2.3`):
    Acquires `STEP2_EXTENSION_31004_LOCK.json` atomically against the inspected repository commit revision
    (`parent_commit` CAS + launcher nonce verification) so concurrent launchers can never both proceed.
    """
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    if gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    ext_bound_shas = verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    _startup_preflight_banner(require_datacenter_gpu=True)
    api, tok = _get_private_hf_api()

    rinfo = getattr(api, "_neo_inspected_repo_info", None)
    if rinfo is None:
        if not hasattr(api, "repo_info"):
            raise RuntimeError("Refusing s31004 extension: HF API client lacks repo_info() needed for atomic CAS locking!")
        rinfo = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model")
    inspected_rev = str(getattr(rinfo, "sha", "") or "").strip()
    if not inspected_rev:
        raise RuntimeError("Refusing s31004 extension: api.repo_info() returned empty revision SHA; cannot enforce atomic CAS lock!")

    lrf_sig = inspect.signature(api.list_repo_files)
    if "revision" not in lrf_sig.parameters:
        raise RuntimeError("Refusing s31004 extension: api.list_repo_files lacks explicit mandatory `revision` parameter (`Astra R9 §5.1 / R10 §5.3`)!")
    remote_files = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev))

    existing_ext_hits = sorted(
        rf for rf in remote_files if (f"_s{STEP2_EXTENSION_SEED}" in rf or "STEP2_EXTENSION_31004_" in rf)
    )
    if existing_ext_hits:
        raise RuntimeError(
            f"Refusing repeated s31004 execution: one-time extension lock or s31004 artifacts already exist on Private HF: {existing_ext_hits[:6]}"
        )

    syn_rel = f"{STEP2_AUDIT_HF_DIR}/final_post_review_statistical_synthesis.json"
    if syn_rel not in remote_files:
        raise RuntimeError("Refusing s31004 extension: 3-seed synthesis does not exist yet on Private HF!")
    dl_sig = inspect.signature(hf_hub_download)
    for req_ext_dlp in ("revision", "cache_dir", "force_download"):
        if req_ext_dlp not in dl_sig.parameters:
            raise RuntimeError(f"Refusing s31004 extension: hf_hub_download lacks explicit mandatory `{req_ext_dlp}` parameter (`Astra R9 §5.1 / R10 §5.3`)!")
    ext_hub_cache = work_dir / "_ext31004_hf_hub_cache"
    shutil.rmtree(ext_hub_cache, ignore_errors=True)
    ext_hub_cache.mkdir(parents=True, exist_ok=True)
    syn_3 = json.loads(
        Path(
            hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=syn_rel,
                token=tok,
                revision=inspected_rev,
                cache_dir=str(ext_hub_cache),
                force_download=True,
            )
        ).read_text(encoding="utf-8")
    )
    out_3 = syn_3.get("outcome_tree") or {}
    recomp_elig_3 = is_eligible_for_one_time_31004_extension(out_3)
    if type(syn_3.get("eligible_for_one_time_31004_extension")) is not bool:
        raise RuntimeError(
            "Refusing s31004 extension: 3-seed synthesis lacks explicit boolean `eligible_for_one_time_31004_extension` (`Astra R10-5`)!"
        )
    if syn_3["eligible_for_one_time_31004_extension"] is not recomp_elig_3:
        raise RuntimeError(
            f"Refusing s31004 extension: stored eligible_for_one_time_31004_extension={syn_3['eligible_for_one_time_31004_extension']!r} "
            f"contradicts recomputed outcome_tree TOST/boundary eligibility={recomp_elig_3} (`Astra R10-5`)!"
        )
    if not recomp_elig_3:
        raise RuntimeError(
            f"Refusing s31004 extension: 3-seed outcome_tree does not satisfy Addendum 3 §2.3 I/II boundary criteria: {out_3}"
        )
    if syn_3.get("outcome_tree_4seed_extension_31004") is not None:
        raise RuntimeError("Refusing s31004 extension: one-time extension was already adjudicated!")

    cc_sig = inspect.signature(api.create_commit)
    if "parent_commit" not in cc_sig.parameters:
        raise RuntimeError("Refusing s31004 extension: api.create_commit lacks explicit `parent_commit` atomic CAS parameter (`Astra R10 §5.3`)!")

    # Astra R10-4 Fix: Validate remote 3-seed GPU provenance AND any pre-existing local extension bundles BEFORE acquiring one-time CAS lock!
    for sd_pre_chk in STEP2_CORE_SEEDS:
        sd_pre_gpus: Set[Tuple[str, str]] = set()
        for arm_tag_chk in (
            f"p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s{sd_pre_chk}",
            f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr2e-05_s{sd_pre_chk}",
            f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s{sd_pre_chk}",
            f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd_pre_chk}",
            f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd_pre_chk}",
        ):
            am_pre_rel = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{arm_tag_chk}.json"
            if am_pre_rel in remote_files:
                am_pre_doc = json.loads(
                    Path(
                        hf_hub_download(
                            repo_id=PRIVATE_HF_REPO,
                            repo_type="model",
                            filename=am_pre_rel,
                            token=tok,
                            revision=inspected_rev,
                            cache_dir=str(ext_hub_cache),
                            force_download=True,
                        )
                    ).read_text(encoding="utf-8")
                )
                a_p = _extract_gpu_pair_from_provenance_doc(am_pre_doc.get("hardware_and_stack"), f"ext_prelock_audit:{arm_tag_chk}")
                thw_p = am_pre_doc.get("training_hardware_and_stack")
                if not isinstance(thw_p, dict):
                    raise RuntimeError(f"Missing `training_hardware_and_stack` on 3-seed run {arm_tag_chk} before s31004 lock (`Astra R10-4`)!")
                t_p = _extract_gpu_pair_from_provenance_doc(thw_p, f"ext_prelock_train:{arm_tag_chk}", require_device_records=True)
                if t_p != a_p:
                    raise RuntimeError(f"Training vs audit GPU mismatch on 3-seed run {arm_tag_chk} before s31004 lock (`Astra R10-4`)!")
                _verify_host_provenance_history_strict(
                    thw_p.get("host_provenance_history"),
                    a_p,
                    f"ext_prelock_history:{arm_tag_chk}",
                    require_device_records=True,
                )
                sd_pre_gpus.add(a_p)
        if len(sd_pre_gpus) > 1:
            raise RuntimeError(f"Cross-GPU confounding detected in 3-seed block s{sd_pre_chk} before s31004 lock: {sd_pre_gpus} (`Astra R10-4`)!")

    ext_specs = build_step2_extension_31004_specs(max_steps=STEP2_TARGET_STEPS)
    runs_dir = work_dir / "runs_step2_ext31004"
    data_dir = work_dir / "data_cache"
    prelock_local_exists = any((runs_dir / sp.run_id).exists() for sp in ext_specs)
    if torch.cuda.is_available() or prelock_local_exists:
        prelock_cur_gpu = _extract_gpu_pair_from_provenance_doc(_collect_hardware_and_stack_provenance(), "ext31004_prelock_current_gpu")
        if prelock_local_exists:
            prelock_pr_sha = (
                hashlib.sha256((data_dir / "qwen3_probe.jsonl").read_bytes()).hexdigest()
                if (data_dir / "qwen3_probe.jsonl").is_file()
                else CANONICAL_QWEN3_PROBE_SHA256
            )
            pre_foreign = False
            pre_all_done = True
            for sp in ext_specs:
                _erdir = runs_dir / sp.run_id
                _edone = is_train_completed(
                    sp.run_id,
                    runs_dir,
                    expected_spec_hash=sp.spec_hash,
                    require_steps_and_weights=True,
                    expected_probe_sha256=prelock_pr_sha,
                    require_probe_trace=True,
                    expected_target_steps=STEP2_TARGET_STEPS,
                )
                if not _edone:
                    pre_all_done = False
                try:
                    _ep = _verify_full_local_bundle_gpu_agreement(
                        _erdir,
                        sp.run_id,
                        expected_gpu_pair=None,
                        require_complete_three_files=bool(_edone),
                    )
                    if _ep is not None and _ep != prelock_cur_gpu:
                        pre_foreign = True
                except RuntimeError:
                    if _edone:
                        raise
                    pre_foreign = True
            if pre_foreign:
                if pre_all_done:
                    raise RuntimeError(
                        f"Cross-GPU hardware mismatch on pre-existing completed s31004 bundles vs current GPU {prelock_cur_gpu}; "
                        "refusing lock acquisition and refusing to overwrite training_gpu_provenance.json (`Astra R9-4/R10-4`)!"
                    )
                for sp in ext_specs:
                    shutil.rmtree(runs_dir / sp.run_id, ignore_errors=True)

    with _INPROC_EXT31004_CAS_LOCK:
        cas_key = (id(api), inspected_rev)
        if cas_key in _INPROC_EXT31004_CLAIMED_REVS:
            raise RuntimeError(f"Concurrent s31004 extension launcher conflict on inspected parent_commit={inspected_rev}!")
        _INPROC_EXT31004_CLAIMED_REVS.add(cas_key)

    eligible_out_sha = _canonical_hash(out_3)
    launcher_nonce = uuid.uuid4().hex
    lock_rel = f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"
    lock_doc = {
        "seed": STEP2_EXTENSION_SEED,
        "parent_commit": inspected_rev,
        "launcher_nonce": launcher_nonce,
        "eligible_3seed_outcome_sha256": eligible_out_sha,
        "runs": [s.run_id for s in ext_specs],
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    lock_p = work_dir / f"STEP2_EXTENSION_31004_LOCK_{launcher_nonce[:8]}.json"
    lock_p.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=lock_rel, path_or_fileobj=str(lock_p))],
        commit_message=f"[neo-step2-ext31004] CAS-lock one-time s31004 extension to {eligible_out_sha[:12]} @ {inspected_rev[:12]}",
        parent_commit=inspected_rev,
    )
    verified_lock = json.loads(
        Path(
            hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=lock_rel,
                token=tok,
                cache_dir=str(ext_hub_cache),
                force_download=True,
            )
        ).read_text(encoding="utf-8")
    )
    if verified_lock.get("launcher_nonce") != launcher_nonce:
        raise RuntimeError("Concurrent s31004 lock acquisition race detected: remote launcher_nonce mismatch!")
    phys_gpu = int(gpu_index) if gpu_index is not None else _resolve_assigned_physical_gpu_index()
    data_dir = work_dir / "data_cache"
    held_dir = work_dir / "heldout_math_1600"
    runs_dir = work_dir / "runs_step2_ext31004"
    res_p0_dir = work_dir / "results_step2_p0_ext31004"
    res_audit_dir = work_dir / "results_step2_audit_ext31004"
    merged_dir = work_dir / "merged_scratch_ext31004"
    log_dir = work_dir / "logs"
    for d in (data_dir, held_dir, runs_dir, res_p0_dir, res_audit_dir, merged_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fn in ("qwen3_step2_source_r.jsonl", "qwen3_step2_teacher_t.jsonl", "qwen3_step2_nonmath_n.jsonl", "olmo2_step2_source_r.jsonl", "olmo2_step2_teacher_t.jsonl"):
        for suf in ("", ".meta.json"):
            lp = data_dir / f"{fn}{suf}"
            if not lp.is_file():
                lp.write_bytes(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/step2_corpora/{fn}{suf}", token=tok)).read_bytes())
    for pfn in ("qwen3_probe.jsonl", "qwen3_probe.jsonl.meta.json", "olmo2_probe.jsonl", "olmo2_probe.jsonl.meta.json"):
        lp = data_dir / pfn
        if not lp.is_file():
            lp.write_bytes(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/data_cache/{pfn}", token=tok)).read_bytes())
    for hfn in ("math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl", "math_heldout_1600_manifest.json"):
        lp = held_dir / hfn
        if not lp.is_file():
            lp.write_bytes(Path(hf_hub_download(repo_id=PRIVATE_HF_REPO, repo_type="model", filename=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}", token=tok)).read_bytes())
    verify_heldout_manifest_and_corpus_digests(held_dir, data_dir)

    base_env = dict(os.environ)
    base_env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(phys_gpu),
            "PYTHONPATH": str(REPO_ROOT),
            "NEO_REPO_ROOT": str(REPO_ROOT),
            "HF_TOKEN": tok,
            "NEO_HF_SUBDIR": PRIVATE_HF_SUBDIR,
            "NEO_MERGED_ROOT": str(merged_dir),
            "NEO_FORCE_MB": "4",
            "NEO_FORCE_SAVED_BUNDLE_MERGE": "1",
            "NEO_CONSERVE_HF_COMMITS": "1",
            "TORCH_COMPILE_DISABLE": "1",
        }
    )
    pr_p = data_dir / "qwen3_probe.jsonl"
    probe_sha = hashlib.sha256(pr_p.read_bytes()).hexdigest()
    cur_ext_gpu_pair = _extract_gpu_pair_from_provenance_doc(_collect_hardware_and_stack_provenance(), "ext31004_current_gpu")
    # Astra R9-4 & R10-4 Fix: Inspect pre-existing local bundles with full 3-file agreement; NEVER overwrite foreign GPU provenance!
    ext_foreign_found = False
    ext_all_done = True
    for sp in ext_specs:
        _erdir = runs_dir / sp.run_id
        _edone = is_train_completed(
            sp.run_id,
            runs_dir,
            expected_spec_hash=sp.spec_hash,
            require_steps_and_weights=True,
            expected_probe_sha256=probe_sha,
            require_probe_trace=True,
            expected_target_steps=STEP2_TARGET_STEPS,
        )
        if not _edone:
            ext_all_done = False
        try:
            _ep = _verify_full_local_bundle_gpu_agreement(
                _erdir,
                sp.run_id,
                expected_gpu_pair=None,
                require_complete_three_files=bool(_edone),
            )
            if _ep is not None and _ep != cur_ext_gpu_pair:
                ext_foreign_found = True
        except RuntimeError:
            if _edone:
                raise
            ext_foreign_found = True
    if ext_foreign_found:
        if ext_all_done:
            raise RuntimeError(
                f"Cross-GPU hardware mismatch on pre-existing completed s31004 bundles vs current GPU {cur_ext_gpu_pair}; "
                "refusing to overwrite training_gpu_provenance.json (`Astra R9-4/R10-4`)!"
            )
        for sp in ext_specs:
            shutil.rmtree(runs_dir / sp.run_id, ignore_errors=True)

    for sp in ext_specs:
        ds_p = data_dir / f"{sp.dataset_tag}.jsonl"
        ds_sha = hashlib.sha256(ds_p.read_bytes()).hexdigest()
        rdir_e = runs_dir / sp.run_id
        if (rdir_e / "TRAIN_DONE.json").is_file():
            _verify_full_local_bundle_gpu_agreement(rdir_e, sp.run_id, expected_gpu_pair=cur_ext_gpu_pair, require_complete_three_files=True)
        cmd_base = [
            sys.executable, "-m", "neo_modern.orchestrator", "--manifest", "stage2", "--single_run_id", sp.run_id,
            "--tier", sp.tier, "--spec_json", json.dumps(asdict(sp)), "--output_root", str(runs_dir),
            "--results_dir", str(res_p0_dir), "--save_every_steps", "100", "--dataset_jsonl", str(ds_p),
            "--probe_jsonl", str(pr_p), "--require_probe",
        ]
        with open(log_dir / f"train_ext31004_{sp.run_id}.log", "w") as lf:
            subprocess.run(cmd_base + ["--train_only_no_eval", "--no_hf_sync"], cwd=str(REPO_ROOT), env=base_env, stdout=lf, stderr=subprocess.STDOUT, check=True)
        _verify_625_step_train_manifest(rdir_e, sp.spec_hash, probe_sha, expected_dataset_sha=ds_sha)
        _verify_full_local_bundle_gpu_agreement(rdir_e, sp.run_id, expected_gpu_pair=cur_ext_gpu_pair, require_complete_three_files=True)

    with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
        verify_frozen_p0_code_sandbox_preflight()
        verify_sidecar_code_sandbox_preflight()
        p0_env = dict(base_env)
        p0_env["HF_TOKEN"] = ""
        p0_env.pop("HUGGING_FACE_HUB_TOKEN", None)
        for sp in ext_specs:
            ds_p = data_dir / f"{sp.dataset_tag}.jsonl"
            cmd_p0 = [
                sys.executable, "-m", "neo_modern.orchestrator", "--manifest", "stage2", "--single_run_id", sp.run_id,
                "--tier", sp.tier, "--spec_json", json.dumps(asdict(sp)), "--output_root", str(runs_dir),
                "--results_dir", str(res_p0_dir), "--dataset_jsonl", str(ds_p), "--probe_jsonl", str(pr_p),
                "--require_probe", "--eval_pending_only", "--no_hf_sync",
            ]
            with open(log_dir / f"eval_p0_ext31004_{sp.run_id}.log", "w") as lf:
                subprocess.run(cmd_p0, cwd=str(REPO_ROOT), env=p0_env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not is_run_completed(
                sp.run_id,
                res_p0_dir,
                runs_dir,
                require_eval=True,
                expected_spec_hash=sp.spec_hash,
                expected_eval_hash=_expected_eval_hash_for_spec(sp),
                expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp),
                wise_ft_lambdas=sp.wise_ft_lambdas,
                expected_benchmarks=_expected_benchmarks_for_spec(sp, None),
                require_export_probe_gate=True,
                expected_probe_sha256=probe_sha,
            ):
                raise RuntimeError(f"Frozen P0 completion or export_probe_consistency_gate failed for extension run {sp.run_id}!")
            verify_p0_paired_no_sandbox_infra_errors(res_p0_dir, sp.run_id)
            needs_cm = any(t in sp.run_id for t in ("_armT_", "_armKbare_", "_armKchat_"))
            m_path = str(merge_saved_bundle_to_export_dir(runs_dir / sp.run_id, merged_dir / sp.run_id, wise_ft_lambdas="1.0", bf16=True)[0][1])
            try:
                _run_three_score_audit_in_subprocess(
                    m_path, run_id=sp.run_id, out_dir=res_audit_dir, orig_model_path=sp.student_model, probe_jsonl=pr_p,
                    heldout_math_questions_jsonl=held_dir / "math_heldout_1600_questions.jsonl",
                    heldout_math_answers_jsonl=held_dir / "math_heldout_1600_answers.jsonl",
                    include_code_grid=needs_cm, include_mcq_cyclic=needs_cm, env=base_env,
                )
                ext_am_p = res_audit_dir / f"audit_metrics_{sp.run_id}.json"
                if ext_am_p.is_file() and (runs_dir / sp.run_id / "training_gpu_provenance.json").is_file():
                    ext_am_obj = json.loads(ext_am_p.read_text(encoding="utf-8"))
                    ext_am_obj["training_hardware_and_stack"] = json.loads(
                        (runs_dir / sp.run_id / "training_gpu_provenance.json").read_text(encoding="utf-8")
                    )
                    ext_am_p.write_text(json.dumps(ext_am_obj, indent=2), encoding="utf-8")
            finally:
                shutil.rmtree(m_path, ignore_errors=True)
            ops = []
            for p0_f in sorted(res_p0_dir.glob(f"*{sp.run_id}*")):
                if p0_f.is_file() and not p0_f.name.endswith(".tmp"):
                    ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/p0/{p0_f.name}", path_or_fileobj=str(p0_f)))
            for af in sorted(res_audit_dir.glob(f"*{sp.run_id}*.json")):
                ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{af.name}", path_or_fileobj=str(af)))
            api.create_commit(repo_id=PRIVATE_HF_REPO, repo_type="model", operations=ops, commit_message=f"[neo-step2-ext31004] Upload {sp.run_id}")

    ext_done_doc = {
        "seed": STEP2_EXTENSION_SEED,
        "status": "done",
        "addendum_version": EXPECTED_ADDENDUM3_VERSION,
        "bound_addendum3_sha256": ext_bound_shas,
        "eligible_3seed_outcome_sha256": eligible_out_sha,
        "runs_completed": [s.run_id for s in ext_specs],
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ext_done_p = work_dir / "STEP2_EXTENSION_31004_DONE.json"
    ext_done_p.write_text(json.dumps(ext_done_doc, indent=2), encoding="utf-8")
    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{ext_done_p.name}", path_or_fileobj=str(ext_done_p))],
        commit_message="[neo-step2-ext31004] Mark one-time s31004 extension done",
    )
    return {"status": "step2_extension_31004_completed", "runs": [s.run_id for s in ext_specs], "eligible_3seed_outcome_sha256": eligible_out_sha}


# ==============================================================================
# Phase 4: Confirmatory Statistical Synthesis Across All Persisted Paired Vectors
# ==============================================================================


def phase_step2_analyze(work_dir: Path) -> Dict[str, Any]:
    """Reconstruct all paired recovery ratios, 2x2 factorial effects, and Outcome I/II/III from Private HF."""
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    # P0-10 Fix (`Astra Round-6 #4`): Immediately invalidate any prior completion/synthesis markers and wipe
    # local analysis pull cache BEFORE reanalysis so failed reanalysis NEVER leaves a stale `ALL_H200_DONE.json`
    # or stale cached `.zst`/`.gz` archive behind!
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "ALL_H200_DONE.json").unlink(missing_ok=True)
    (work_dir / "final_post_review_statistical_synthesis.json").unlink(missing_ok=True)
    dl_dir = work_dir / "analysis_pull"
    shutil.rmtree(dl_dir, ignore_errors=True)
    dl_dir.mkdir(parents=True, exist_ok=True)

    local_bound_shas = verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    verify_frozen_stage2_files_untouched(log_banner=True)
    api, tok = _get_private_hf_api()

    # Astra Round-7 #3 & Round-8 §5.1 Fix: Require non-optional `revision`, `cache_dir`, `force_download`, and
    # `parent_commit` support with ZERO silent compatibility fallbacks!
    rinfo_an = getattr(api, "_neo_inspected_repo_info", None)
    if rinfo_an is None:
        if not hasattr(api, "repo_info"):
            raise RuntimeError("Refusing Step-2 synthesis: HF API client lacks repo_info() needed for pinned revision verification!")
        rinfo_an = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model")
    inspected_rev = str(getattr(rinfo_an, "sha", "") or "").strip()
    if not inspected_rev:
        raise RuntimeError("Refusing Step-2 synthesis: api.repo_info() returned empty revision SHA!")

    lrf_sig_an = inspect.signature(api.list_repo_files)
    if "revision" not in lrf_sig_an.parameters:
        raise RuntimeError("Refusing Step-2 synthesis: api.list_repo_files lacks explicit mandatory `revision` parameter (`Astra R10 §5.3`)!")
    remote_files = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev))

    isolated_hub_cache = dl_dir / "hf_hub_cache"
    isolated_hub_cache.mkdir(parents=True, exist_ok=True)
    dl_sig_an = inspect.signature(hf_hub_download)
    for req_dl_param in ("revision", "cache_dir", "force_download"):
        if req_dl_param not in dl_sig_an.parameters:
            raise RuntimeError(f"Refusing Step-2 synthesis: hf_hub_download lacks explicit mandatory `{req_dl_param}` parameter (`Astra R10 §5.3`)!")
    cc_sig_an = inspect.signature(api.create_commit)
    if "parent_commit" not in cc_sig_an.parameters:
        raise RuntimeError("Refusing Step-2 synthesis: api.create_commit lacks explicit mandatory `parent_commit` CAS parameter (`Astra R10 §5.3`)!")

    def _pinned_hf_download(rel_hf_path: str) -> Path:
        return Path(
            hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=rel_hf_path,
                token=tok,
                revision=inspected_rev,
                cache_dir=str(isolated_hub_cache),
                force_download=True,
            )
        )

    def _pull_json(rel_hf_path: str) -> Any:
        dl = _pinned_hf_download(rel_hf_path)
        return json.loads(dl.read_text(encoding="utf-8"))

    # 1. Validate & align Orig MCQ (`MMLU-Strat2000`) and BOTH Orig Code (`HumanEval+` raw & fair!) by canonical ID (`Astra P0-11`!)
    orig_mcq = _pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json")["mmlu_strat2000"]
    orig_code = _pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json")["humaneval_plus"]
    if not orig_mcq:
        raise ValueError("Empty Orig MMLU-Strat2000 paired records!")
    orig_mmlu_ids, orig_mmlu_raw = _align_and_validate_paired_vector_by_id(
        [r.get("id") for r in orig_mcq],
        [r["raw_r0_correct"] for r in orig_mcq],
        reference_ids=None,
        expected_count=2000,
        label="Orig_mmlu_raw",
    )
    _, orig_mmlu_fair = _align_and_validate_paired_vector_by_id(
        [r.get("id") for r in orig_mcq],
        [r["semantic_agg_correct"] for r in orig_mcq],
        reference_ids=orig_mmlu_ids,
        expected_count=2000,
        label="Orig_mmlu_fair",
    )
    orig_raw_he_cell = orig_code["plain_fewshot__offline_default_stops__literal_strict"]
    orig_fair_he_cell = orig_code["plain_fewshot__no_early_stops__fence_ast_fair"]
    orig_he_ids, orig_he_raw = _align_and_validate_paired_vector_by_id(
        orig_raw_he_cell["item_ids"],
        orig_raw_he_cell["per_item_scores"],
        reference_ids=None,
        expected_count=164,
        label="Orig_he_raw",
    )
    _, orig_he_fair = _align_and_validate_paired_vector_by_id(
        orig_fair_he_cell["item_ids"],
        orig_fair_he_cell["per_item_scores"],
        reference_ids=orig_he_ids,
        expected_count=164,
        label="Orig_he_fair",
    )
    # Astra Round-7 #2 Fix: Require `audit_metrics_orig_qwen3_1p7b_base.json` unconditionally AND validate BOTH
    # Orig MMLU summaries and BOTH Orig HumanEval+ raw & fair grid cell accuracies against paired scores!
    orig_am_rel = f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"
    if orig_am_rel not in remote_files:
        raise RuntimeError(f"Missing mandatory Orig audit_metrics {orig_am_rel} on Private HF (`Astra Round-7 #2`)!")
    orig_am = _pull_json(orig_am_rel)
    if not isinstance(orig_am, dict) or str(orig_am.get("run_id") or "") != "orig_qwen3_1p7b_base":
        raise RuntimeError(f"Orig audit_metrics run_id mismatch: {orig_am.get('run_id') if isinstance(orig_am, dict) else orig_am!r}")
    o_ts = orig_am.get("three_scores_summary")
    if not isinstance(o_ts, dict):
        raise RuntimeError("Orig audit_metrics missing mandatory `three_scores_summary`!")
    o_m_raw_sum = _require_finite_float_in(o_ts, "mmlu_raw_r0_acc", 0.0, 1.0, "Orig audit_metrics")
    o_m_fair_sum = _require_finite_float_in(o_ts, "mmlu_contract_fair_semantic_acc", 0.0, 1.0, "Orig audit_metrics")
    if abs((sum(orig_mmlu_raw) / 2000.0) - o_m_raw_sum) > 1e-6:
        raise RuntimeError("Orig MMLU raw paired records contradict Orig audit_metrics summary!")
    if abs((sum(orig_mmlu_fair) / 2000.0) - o_m_fair_sum) > 1e-6:
        raise RuntimeError("Orig MMLU fair paired records contradict Orig audit_metrics summary!")
    orig_cg_he = ((orig_am.get("gates") or {}).get("code_contract_grid_1e") or {}).get("humaneval_plus")
    if not isinstance(orig_cg_he, dict):
        raise RuntimeError("Orig audit_metrics missing mandatory `gates.code_contract_grid_1e.humaneval_plus` (`Astra Round-7 #2`)!")
    for he_cell_k, he_vec, he_lbl in (
        ("plain_fewshot__offline_default_stops__literal_strict", orig_he_raw, "Orig HumanEval+ raw"),
        ("plain_fewshot__no_early_stops__fence_ast_fair", orig_he_fair, "Orig HumanEval+ fair"),
    ):
        cell_obj = orig_cg_he.get(he_cell_k)
        if not isinstance(cell_obj, dict):
            raise RuntimeError(f"Orig audit_metrics missing HumanEval+ cell {he_cell_k!r}!")
        exp_orig_he_acc = _require_finite_float_in(cell_obj, "accuracy", 0.0, 1.0, he_lbl)
        if abs((sum(he_vec) / 164.0) - exp_orig_he_acc) > 1e-6:
            raise RuntimeError(f"{he_lbl} paired records ({sum(he_vec)/164.0:.6f}) contradict Orig audit_metrics ({exp_orig_he_acc:.6f})!")

    am_cache: Dict[str, Dict[str, Any]] = {}

    def _pull_and_verify_audit_metrics(run_id_check: str) -> Dict[str, Any]:
        if run_id_check in am_cache:
            return am_cache[run_id_check]
        am_chk = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{run_id_check}.json")
        if not isinstance(am_chk, dict) or str(am_chk.get("run_id") or "") != run_id_check:
            raise RuntimeError(
                f"Embedded run_id mismatch in audit_metrics_{run_id_check}.json: got {am_chk.get('run_id') if isinstance(am_chk, dict) else am_chk!r} != {run_id_check!r}!"
            )
        am_cache[run_id_check] = am_chk
        return am_chk

    def _extract_verified_gpu_identity(run_id_check: str, *, require_training_provenance: bool = True) -> Tuple[str, str]:
        am_chk = _pull_and_verify_audit_metrics(run_id_check)
        hw_chk = am_chk.get("hardware_and_stack")
        a_name, a_uuid = _extract_gpu_pair_from_provenance_doc(hw_chk, f"audit:{run_id_check}")
        thw_chk = am_chk.get("training_hardware_and_stack")
        if require_training_provenance:
            if not isinstance(thw_chk, dict):
                raise RuntimeError(f"Missing mandatory `training_hardware_and_stack` on trained Step-2 run {run_id_check} (`Astra R8-5`)!")
            if str(thw_chk.get("run_id") or run_id_check) != run_id_check:
                raise RuntimeError(f"run_id mismatch in `training_hardware_and_stack` on {run_id_check}: {thw_chk.get('run_id')!r} (`Astra R10-4`)!")
            t_name, t_uuid = _extract_gpu_pair_from_provenance_doc(thw_chk, f"train:{run_id_check}", require_device_records=True)
            if (t_name, t_uuid) != (a_name, a_uuid):
                raise RuntimeError(f"Training vs audit physical GPU drift on {run_id_check}: train={(t_name, t_uuid)} != audit={(a_name, a_uuid)}!")
            _verify_host_provenance_history_strict(
                thw_chk.get("host_provenance_history"),
                (a_name, a_uuid),
                f"train_history:{run_id_check}",
                require_device_records=True,
            )
        return (a_name, a_uuid)

    # Astra R10-6 Fix: Unconditionally require pinned `MATH-Heldout-1600` manifest + question/answer files,
    # authenticate manifest body & raw file SHA-256 digests, and derive the canonical 1,600 item-ID reference directly from those files!
    held_man_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_manifest.json"
    held_q_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_questions.jsonl"
    held_a_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_answers.jsonl"
    for req_held_rel in (held_man_rel, held_q_rel, held_a_rel):
        if req_held_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory frozen MATH-Heldout-1600 corpus file {req_held_rel} on Private HF (`Astra R10-6`)!")
    hm_remote = _pull_json(held_man_rel)
    if not isinstance(hm_remote, dict) or str(hm_remote.get("benchmark_name") or "") != "MATH-Heldout-1600":
        raise RuntimeError(f"Invalid `math_heldout_1600_manifest.json` header: {hm_remote!r} (`Astra R10-6`)!")
    hm_body_sha = _require_hex64_sha256(hm_remote.get("manifest_body_sha256"), f"{held_man_rel} manifest_body_sha256")
    hm_body_copy = {k: v for k, v in hm_remote.items() if k != "manifest_body_sha256"}
    if _canonical_hash(hm_body_copy) != hm_body_sha:
        raise RuntimeError("MATH-Heldout-1600 manifest_body_sha256 failed cryptographic authentication (`Astra R10-6`)!")
    exp_hq_sha = _require_hex64_sha256(hm_remote.get("questions_sha256"), held_man_rel)
    exp_ha_sha = _require_hex64_sha256(hm_remote.get("answers_sha256"), held_man_rel)
    hq_dl_p = _pinned_hf_download(held_q_rel)
    ha_dl_p = _pinned_hf_download(held_a_rel)
    if hashlib.sha256(hq_dl_p.read_bytes()).hexdigest() != exp_hq_sha:
        raise RuntimeError("MATH-Heldout-1600 questions.jsonl SHA-256 mismatch against authenticated manifest (`Astra R10-6`)!")
    if hashlib.sha256(ha_dl_p.read_bytes()).hexdigest() != exp_ha_sha:
        raise RuntimeError("MATH-Heldout-1600 answers.jsonl SHA-256 mismatch against authenticated manifest (`Astra R10-6`)!")
    hq_rows = [json.loads(ln) for ln in hq_dl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ha_rows = [json.loads(ln) for ln in ha_dl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(hq_rows) != 1600 or len(ha_rows) != 1600:
        raise RuntimeError(f"Expected 1600 MATH-Heldout-1600 question/answer rows, got q={len(hq_rows)}, a={len(ha_rows)} (`Astra R10-6`)!")
    hq_ordered_ids: List[str] = []
    ha_ordered_ids: List[str] = []
    for idx_hq, (qr, ar) in enumerate(zip(hq_rows, ha_rows)):
        if not isinstance(qr, dict) or not isinstance(ar, dict):
            raise RuntimeError(f"Non-object Heldout question/answer row at {idx_hq} (`Astra R10-6`)!")
        qid = qr.get("id")
        aid = ar.get("id")
        if qid is None or isinstance(qid, bool) or not isinstance(qid, str) or not qid.strip():
            raise RuntimeError(f"Invalid Heldout question ID {qid!r} at row {idx_hq} (`Astra R10-6`)!")
        if aid is None or isinstance(aid, bool) or not isinstance(aid, str) or not aid.strip():
            raise RuntimeError(f"Invalid Heldout answer ID {aid!r} at row {idx_hq} (`Astra R10-6`)!")
        if not str(qr.get("question") or "").strip() or not str(ar.get("answer") or "").strip():
            raise RuntimeError(f"Empty Heldout question or answer text on ID {qid!r} (`Astra R10-6`)!")
        hq_ordered_ids.append(qid.strip())
        ha_ordered_ids.append(aid.strip())
    if hq_ordered_ids != ha_ordered_ids or len(set(hq_ordered_ids)) != 1600:
        raise RuntimeError("MATH-Heldout-1600 question/answer ID order or 1600-uniqueness mismatch (`Astra R10-6`)!")
    if "selected_ids_sha256" in hm_remote:
        exp_sel_sha = _require_hex64_sha256(hm_remote.get("selected_ids_sha256"), f"{held_man_rel} selected_ids_sha256")
        if _canonical_hash(hq_ordered_ids) != exp_sel_sha:
            raise RuntimeError("MATH-Heldout-1600 selected_ids_sha256 mismatch (`Astra R10-6`)!")
    canonical_heldout_ids_sorted: List[str] = sorted(hq_ordered_ids)
    canonical_heldout_q_sha: List[Optional[str]] = [exp_hq_sha]
    canonical_heldout_a_sha: List[Optional[str]] = [exp_ha_sha]

    def _pull_and_verify_heldout1600_paired(
        expected_rid: str,
        ref_ids: Optional[Sequence[str]],
        label: str,
    ) -> Tuple[List[str], List[float]]:
        """
        Require exact embedded `run_id`, consistent 64-hex Heldout `questions_sha256` & `answers_sha256` across all arms,
        valid `fair_self_terminated_correct <= fair_first_answer_correct` (& natural-EOS conjunction), and summary cross-checks
        (`Astra Round-6 #2` & `Astra R8-5` fix).
        """
        h_doc = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{expected_rid}.json")
        if not isinstance(h_doc, dict) or str(h_doc.get("run_id") or "") != expected_rid:
            raise RuntimeError(
                f"{label}: embedded run_id mismatch in audit_heldout1600_paired_{expected_rid}.json "
                f"(got {h_doc.get('run_id') if isinstance(h_doc, dict) else type(h_doc).__name__!r} != {expected_rid!r})!"
            )
        aligned_ids, vec = _align_and_validate_paired_vector_by_id(
            h_doc.get("ids") or (),
            h_doc.get("fair_first_answer_correct") or (),
            reference_ids=ref_ids,
            expected_count=1600,
            label=label,
        )
        am_doc = _pull_and_verify_audit_metrics(expected_rid)
        mh_gate = (am_doc.get("gates") or {}).get("math_heldout_1600")
        if not isinstance(mh_gate, dict):
            raise RuntimeError(f"{label}: missing mandatory `gates.math_heldout_1600` in audit_metrics_{expected_rid}.json!")
        am_q_sha = _require_hex64_sha256(mh_gate.get("questions_sha256"), f"{label} audit_metrics Heldout questions_sha256")
        am_a_sha = _require_hex64_sha256(mh_gate.get("answers_sha256"), f"{label} audit_metrics Heldout answers_sha256")
        # Astra R9-5 Fix: Unconditionally require `questions_sha256`, `answers_sha256`, and `fair_natural_eos_before_next_question` in paired Heldout JSON!
        hp_q_sha = _require_hex64_sha256(h_doc.get("questions_sha256"), f"{label} paired Heldout questions_sha256")
        hp_a_sha = _require_hex64_sha256(h_doc.get("answers_sha256"), f"{label} paired Heldout answers_sha256")
        if hp_q_sha != am_q_sha:
            raise RuntimeError(f"{label}: paired Heldout questions_sha256 contradicts audit_metrics_{expected_rid}.json!")
        if hp_a_sha != am_a_sha:
            raise RuntimeError(f"{label}: paired Heldout answers_sha256 contradicts audit_metrics_{expected_rid}.json!")
        if canonical_heldout_q_sha[0] is None:
            canonical_heldout_q_sha[0] = am_q_sha
            canonical_heldout_a_sha[0] = am_a_sha
        elif am_q_sha != canonical_heldout_q_sha[0] or am_a_sha != canonical_heldout_a_sha[0]:
            raise RuntimeError(
                f"{label}: contradictory MATH-Heldout-1600 corpus SHA-256 across arms ({am_q_sha[:12]} != {str(canonical_heldout_q_sha[0])[:12]})!"
            )

        h_gate_obj = mh_gate.get("contract_fair_concise_boxed_eos_only")
        if not isinstance(h_gate_obj, dict) or h_gate_obj.get("first_answer_accuracy") is None:
            raise RuntimeError(f"{label}: missing mandatory Heldout summary accuracy in audit_metrics_{expected_rid}.json!")
        h_gate_acc = _require_finite_float_in(h_gate_obj, "first_answer_accuracy", 0.0, 1.0, f"{label} Heldout summary")
        if abs((sum(vec) / 1600.0) - h_gate_acc) > 1e-6:
            raise RuntimeError(
                f"{label}: Heldout paired mean ({sum(vec)/1600.0:.6f}) contradicts audit_metrics_{expected_rid}.json ({h_gate_acc:.6f})!"
            )
        if "fair_self_terminated_correct" not in h_doc:
            raise RuntimeError(f"{label}: missing mandatory `fair_self_terminated_correct` in audit_heldout1600_paired_{expected_rid}.json!")
        if "fair_natural_eos_before_next_question" not in h_doc:
            raise RuntimeError(f"{label}: missing mandatory `fair_natural_eos_before_next_question` in audit_heldout1600_paired_{expected_rid}.json (`Astra R9-5`)!")
        _, st_h_vec = _align_and_validate_paired_vector_by_id(
            h_doc.get("ids") or (),
            h_doc.get("fair_self_terminated_correct") or (),
            reference_ids=aligned_ids,
            expected_count=1600,
            label=f"{label}_selfterm",
        )
        for idx_h, (fa_h, st_h) in enumerate(zip(vec, st_h_vec)):
            if st_h > fa_h:
                raise ValueError(
                    f"{label}: impossible Heldout self-termination score on item {aligned_ids[idx_h]!r}: "
                    f"fair_self_terminated_correct={st_h} > fair_first_answer_correct={fa_h}!"
                )
        raw_h_nat = h_doc.get("fair_natural_eos_before_next_question")
        if not isinstance(raw_h_nat, list) or len(raw_h_nat) != 1600:
            raise ValueError(f"{label}: invalid fair_natural_eos_before_next_question length!")
        nat_h_num: List[float] = []
        for ne_h in raw_h_nat:
            if isinstance(ne_h, bool):
                nat_h_num.append(1.0 if ne_h else 0.0)
            elif isinstance(ne_h, (int, float)) and math.isfinite(float(ne_h)) and float(ne_h) in (0.0, 1.0):
                nat_h_num.append(float(ne_h))
            else:
                raise ValueError(f"{label}: invalid Heldout natural_eos value {ne_h!r}!")
        _, nat_h_vec = _align_and_validate_paired_vector_by_id(
            h_doc.get("ids") or (), nat_h_num, reference_ids=aligned_ids, expected_count=1600, label=f"{label}_nateos"
        )
        for idx_h, (fa_h, ne_hv, st_h) in enumerate(zip(vec, nat_h_vec, st_h_vec)):
            exp_h_st = 1.0 if (fa_h == 1.0 and ne_hv == 1.0) else 0.0
            if st_h != exp_h_st:
                raise ValueError(
                    f"{label}: contradictory Heldout termination conjunction on {aligned_ids[idx_h]!r}: "
                    f"self_term={st_h} != (first_ans={fa_h} AND nat_eos={ne_hv})!"
                )
        h_st_acc = _require_finite_float_in(h_gate_obj, "self_terminated_accuracy", 0.0, 1.0, f"{label} Heldout self_term")
        if abs((sum(st_h_vec) / 1600.0) - h_st_acc) > 1e-6:
            raise RuntimeError(f"{label}: Heldout paired self_terminated mean contradicts audit_metrics_{expected_rid}.json (`Astra R9-5`)!")
        h_nat_acc = _require_finite_float_in(
            h_gate_obj, "natural_eos_before_next_question_rate", 0.0, 1.0, f"{label} Heldout natural_eos_rate"
        )
        if abs((sum(nat_h_vec) / 1600.0) - h_nat_acc) > 1e-6:
            raise RuntimeError(f"{label}: Heldout paired natural_eos mean contradicts audit_metrics_{expected_rid}.json (`Astra R9-5`)!")
        return aligned_ids, vec

    def _pull_and_verify_gsm8k_paired(
        expected_rid: str,
        ref_ids: Optional[Sequence[str]],
        label: str,
    ) -> Tuple[List[str], List[float], List[float], List[float]]:
        """
        Enforce strictly typed underlying termination invariants (`final_natural_eos`, `continued_into_new_question`,
        `hit_delimiter`, `cap_exhausted`), canonical `gsm8k_0..gsm8k_1318` IDs, `three_scores_summary`, and
        `gates.gsm8k_termination_1b` across EVERY Step-2 GSM8K paired document (`Astra R10-2`).
        """
        g_rows = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{expected_rid}.json")
        am_doc = _pull_and_verify_audit_metrics(expected_rid)
        aligned_ids, st_vec, nat_vec, fa_vec, _ = verify_gsm8k_paired_and_audit_metrics_strict(
            g_rows,
            am_doc,
            expected_run_id=expected_rid,
            reference_ids=ref_ids,
            ctx=label,
        )
        return aligned_ids, st_vec, nat_vec, fa_vec

    lr_s = "2e-05"
    t_math_seeds, r_math_seeds, n_math_seeds, kc_math_seeds = [], [], [], []
    kc_gsm_seeds, kb_gsm_seeds, t_gsm_seeds = [], [], []
    kc_gsm_nateos_by_sd: Dict[int, List[float]] = {}
    kb_gsm_nateos_by_sd: Dict[int, List[float]] = {}
    kc_math_by_sd: Dict[int, List[float]] = {}
    kc_mmlu_raw_seeds: List[List[float]] = []
    kc_mmlu_fair_seeds: List[List[float]] = []
    kc_he_raw_seeds: List[List[float]] = []
    kc_he_fair_seeds: List[List[float]] = []
    math_ids: Optional[List[str]] = list(canonical_heldout_ids_sorted)
    gsm_ids: Optional[List[str]] = sorted(CANONICAL_GSM8K_ITEM_IDS)
    recovery_ratios: List[float] = []
    recovery_details: Dict[str, Any] = {}
    seed_gpu_by_sd: Dict[int, Tuple[str, str]] = {}

    def _collect_seed_arms(sd: int) -> None:
        nonlocal math_ids, gsm_ids
        ids_map = {
            "R": f"p2_qwen3_1p7b_armR_source_sft_r8_lr{lr_s}_s{sd}",
            "N": f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr{lr_s}_s{sd}",
            "T": f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr{lr_s}_s{sd}",
            "K_bare": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}",
            "K_chat": f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}",
        }
        seed_gpu_identities = {_extract_verified_gpu_identity(arm_rid) for arm_rid in ids_map.values()}
        if len(seed_gpu_identities) > 1:
            raise RuntimeError(f"Cross-GPU hardware confounding detected within seed {sd}: {seed_gpu_identities}!")
        seed_gpu_by_sd[sd] = next(iter(seed_gpu_identities))

        # P0-11 Fix: Canonical ID + embedded `run_id` validation & explicit reordering across every arm and every seed!
        math_ids, t_m_vec = _pull_and_verify_heldout1600_paired(ids_map["T"], math_ids, f"T_math_s{sd}")
        _, r_m_vec = _pull_and_verify_heldout1600_paired(ids_map["R"], math_ids, f"R_math_s{sd}")
        _, n_m_vec = _pull_and_verify_heldout1600_paired(ids_map["N"], math_ids, f"N_math_s{sd}")
        _, kc_m_vec = _pull_and_verify_heldout1600_paired(ids_map["K_chat"], math_ids, f"Kchat_math_s{sd}")
        t_math_seeds.append(t_m_vec)
        r_math_seeds.append(r_m_vec)
        n_math_seeds.append(n_m_vec)
        kc_math_seeds.append(kc_m_vec)

        gsm_ids, kc_g_vec, kc_nat_vec, _ = _pull_and_verify_gsm8k_paired(ids_map["K_chat"], gsm_ids, f"Kchat_gsm_s{sd}")
        _, kb_g_vec, kb_nat_vec, _ = _pull_and_verify_gsm8k_paired(ids_map["K_bare"], gsm_ids, f"Kbare_gsm_s{sd}")
        _, t_g_vec, _, _ = _pull_and_verify_gsm8k_paired(ids_map["T"], gsm_ids, f"T_gsm_s{sd}")
        kc_gsm_seeds.append(kc_g_vec)
        kb_gsm_seeds.append(kb_g_vec)
        t_gsm_seeds.append(t_g_vec)
        kc_gsm_nateos_by_sd[sd] = kc_nat_vec
        kb_gsm_nateos_by_sd[sd] = kb_nat_vec
        kc_math_by_sd[sd] = kc_m_vec

        kc_am = _pull_and_verify_audit_metrics(ids_map["K_chat"])
        kc_ts = kc_am.get("three_scores_summary") or {}
        kc_mcq = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{ids_map['K_chat']}.json")["mmlu_strat2000"]
        _, kc_m_raw = _align_and_validate_paired_vector_by_id(
            [r.get("id") for r in kc_mcq], [r["raw_r0_correct"] for r in kc_mcq], reference_ids=orig_mmlu_ids, expected_count=2000, label=f"Kchat_mmlu_raw_s{sd}"
        )
        _, kc_m_fair = _align_and_validate_paired_vector_by_id(
            [r.get("id") for r in kc_mcq], [r["semantic_agg_correct"] for r in kc_mcq], reference_ids=orig_mmlu_ids, expected_count=2000, label=f"Kchat_mmlu_fair_s{sd}"
        )
        kc_m_raw_sum = _require_finite_float_in(kc_ts, "mmlu_raw_r0_acc", 0.0, 1.0, f"K_chat s{sd} MMLU raw summary")
        kc_m_fair_sum = _require_finite_float_in(kc_ts, "mmlu_contract_fair_semantic_acc", 0.0, 1.0, f"K_chat s{sd} MMLU fair summary")
        if abs((sum(kc_m_raw) / 2000.0) - kc_m_raw_sum) > 1e-6:
            raise RuntimeError(f"K_chat s{sd} MMLU raw paired records contradict audit_metrics summary!")
        if abs((sum(kc_m_fair) / 2000.0) - kc_m_fair_sum) > 1e-6:
            raise RuntimeError(f"K_chat s{sd} MMLU fair paired records contradict audit_metrics summary!")
        rec_m = compute_interface_recovery_ratio(
            orig_mmlu_raw,
            kc_m_raw,
            orig_mmlu_fair,
            kc_m_fair,
            ids_raw_orig=orig_mmlu_ids,
            ids_raw_kd=orig_mmlu_ids,
            ids_fair_orig=orig_mmlu_ids,
            ids_fair_kd=orig_mmlu_ids,
            is_code_domain=False,
        )
        kc_code = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{ids_map['K_chat']}.json")["humaneval_plus"]
        raw_cell = kc_code["plain_fewshot__offline_default_stops__literal_strict"]
        fair_cell = kc_code["plain_fewshot__no_early_stops__fence_ast_fair"]
        _, kc_c_raw = _align_and_validate_paired_vector_by_id(
            raw_cell["item_ids"], raw_cell["per_item_scores"], reference_ids=orig_he_ids, expected_count=len(orig_he_ids), label=f"Kchat_he_raw_s{sd}"
        )
        _, kc_c_fair = _align_and_validate_paired_vector_by_id(
            fair_cell["item_ids"], fair_cell["per_item_scores"], reference_ids=orig_he_ids, expected_count=len(orig_he_ids), label=f"Kchat_he_fair_s{sd}"
        )
        kc_cg_he = ((kc_am.get("gates") or {}).get("code_contract_grid_1e") or {}).get("humaneval_plus")
        if not isinstance(kc_cg_he, dict):
            raise RuntimeError(f"K_chat s{sd} audit_metrics missing mandatory `gates.code_contract_grid_1e.humaneval_plus`!")
        for he_cell_k, he_vec, he_lbl in (
            ("plain_fewshot__offline_default_stops__literal_strict", kc_c_raw, f"K_chat s{sd} HumanEval+ raw"),
            ("plain_fewshot__no_early_stops__fence_ast_fair", kc_c_fair, f"K_chat s{sd} HumanEval+ fair"),
        ):
            cell_obj = kc_cg_he.get(he_cell_k)
            if not isinstance(cell_obj, dict):
                raise RuntimeError(f"{he_lbl} missing cell {he_cell_k!r} in audit_metrics!")
            exp_kc_he_acc = _require_finite_float_in(cell_obj, "accuracy", 0.0, 1.0, he_lbl)
            if abs((sum(he_vec) / 164.0) - exp_kc_he_acc) > 1e-6:
                raise RuntimeError(f"{he_lbl} paired records contradict audit_metrics summary!")
        rec_c = compute_interface_recovery_ratio(
            orig_he_raw,
            kc_c_raw,
            orig_he_fair,
            kc_c_fair,
            ids_raw_orig=orig_he_ids,
            ids_raw_kd=orig_he_ids,
            ids_fair_orig=orig_he_ids,
            ids_fair_kd=orig_he_ids,
            is_code_domain=True,
        )
        recovery_details[f"K_chat_s{sd}"] = {"mmlu": rec_m, "humaneval_plus": rec_c}
        if sd in STEP2_CORE_SEEDS:
            kc_mmlu_raw_seeds.append(kc_m_raw)
            kc_mmlu_fair_seeds.append(kc_m_fair)
            kc_he_raw_seeds.append(kc_c_raw)
            kc_he_fair_seeds.append(kc_c_fair)
            for r_obj in (rec_m, rec_c):
                if r_obj["applicable"] and r_obj["recovery_ratio_R"] is not None:
                    recovery_ratios.append(float(r_obj["recovery_ratio_R"]))

    for sd in STEP2_CORE_SEEDS:
        _collect_seed_arms(sd)

    # 2. 2x2 Prefix x EOS Factorial & W_lambda Scientific Pass Adjudication across seeds 31001, 31002
    kb_f, p_f, e_f, kc_f = [], [], [], []
    kb_nat_f, p_nat_f, e_nat_f, kc_nat_f = [], [], [], []
    w_lambda_adjudications: Dict[str, Any] = {}
    for idx_s, sd in enumerate(STEP2_FACTORIAL_SEEDS):
        p_id = f"p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr{lr_s}_s{sd}"
        e_id = f"p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr{lr_s}_s{sd}"
        kc_id_sd = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}"
        w_rid = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{sd}"
        # P0-13 Fix: Factorial arms P, E, AND W_lambda MUST share the exact same physical GPU `(name, uuid)` as their seed's core arms!
        w_am_rel = f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{w_rid}.json"
        if w_am_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory W_lambda sidecar audit_metrics {w_am_rel} on Private HF (`P0-12`)!")
        fact_gpus = {
            seed_gpu_by_sd[sd],
            _extract_verified_gpu_identity(p_id, require_training_provenance=True),
            _extract_verified_gpu_identity(e_id, require_training_provenance=True),
            _extract_verified_gpu_identity(w_rid, require_training_provenance=False),
        }
        if len(fact_gpus) > 1:
            raise RuntimeError(f"Cross-GPU hardware confounding between factorial/W_lambda and core arms on seed {sd}: {fact_gpus}!")
        _, gp_vec, gp_nat_vec, _ = _pull_and_verify_gsm8k_paired(p_id, gsm_ids, f"P_gsm_s{sd}")
        _, ge_vec, ge_nat_vec, _ = _pull_and_verify_gsm8k_paired(e_id, gsm_ids, f"E_gsm_s{sd}")
        kb_f.append(sum(kb_gsm_seeds[idx_s]) / len(kb_gsm_seeds[idx_s]))
        kc_f.append(sum(kc_gsm_seeds[idx_s]) / len(kc_gsm_seeds[idx_s]))
        p_f.append(sum(gp_vec) / len(gp_vec))
        e_f.append(sum(ge_vec) / len(ge_vec))
        kb_nat_f.append(sum(kb_gsm_nateos_by_sd[sd]) / len(kb_gsm_nateos_by_sd[sd]))
        kc_nat_f.append(sum(kc_gsm_nateos_by_sd[sd]) / len(kc_gsm_nateos_by_sd[sd]))
        p_nat_f.append(sum(gp_nat_vec) / len(gp_nat_vec))
        e_nat_f.append(sum(ge_nat_vec) / len(ge_nat_vec))

        w_rel = f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{sd}.json"
        w_gsm_rel = f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{w_rid}.json"
        w_held_rel = f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{w_rid}.json"
        if w_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda report {w_rel} on Private HF (`P0-12`)!")
        if w_gsm_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired GSM8K file {w_gsm_rel} on Private HF (`P0-12`)!")
        if w_held_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired Heldout-1600 file {w_held_rel} on Private HF (`Astra Round-7 #4`)!")
        w_doc = _pull_json(w_rel)
        w_am_doc = _pull_and_verify_audit_metrics(w_rid)
        kc_am_doc = _pull_and_verify_audit_metrics(kc_id_sd)
        _, w_gsm_self_vec, w_gsm_eos_vec, _ = _pull_and_verify_gsm8k_paired(w_rid, gsm_ids, f"Wlam_gsm_s{sd}")
        _, w_held_vec = _pull_and_verify_heldout1600_paired(w_rid, math_ids, f"Wlam_math_s{sd}")
        interm_verified_s1: Optional[Dict[str, Dict[str, float]]] = None
        if int(sd) == 31001:
            interm_verified_s1 = {}
            for _itag in ("0p0", "0p25", "0p5", "0p75", "1p25"):
                _irid = f"p2_qwen3_1p7b_armKchat_doselam{_itag}_s31001"
                for _irel in (
                    f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_irid}.json",
                    f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_irid}.json",
                    f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_irid}.json",
                ):
                    if _irel not in remote_files:
                        raise RuntimeError(f"Missing mandatory intermediate dose raw sidecar file {_irel} on Private HF (`Astra R9-3`)!")
                if _extract_verified_gpu_identity(_irid, require_training_provenance=False) != seed_gpu_by_sd[sd]:
                    raise RuntimeError(f"Cross-GPU hardware confounding on intermediate dose {_irid} vs seed {sd}!")
                _iam = _pull_and_verify_audit_metrics(_irid)
                _ifb = (_iam.get("gates") or {}).get("five_bucket_position_kl_1c")
                if not isinstance(_ifb, dict) or "scalar_kl_full_vocab" not in _ifb:
                    raise RuntimeError(f"Intermediate dose {_irid} missing `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R9-3`)!")
                _ikl = _require_finite_float_in(_ifb, "scalar_kl_full_vocab", 0.0, 1e6, f"{_irid} scalar_kl")
                _, _ig_st, _ig_nat, _ = _pull_and_verify_gsm8k_paired(_irid, gsm_ids, f"{_irid}_gsm")
                _, _ih_vec = _pull_and_verify_heldout1600_paired(_irid, math_ids, f"{_irid}_math")
                interm_verified_s1[_irid] = {
                    "scalar_kl": _ikl,
                    "gsm8k_natural_eos_before_delim": sum(_ig_nat) / float(len(_ig_nat)),
                    "gsm8k_self_terminated_acc": sum(_ig_st) / float(len(_ig_st)),
                    "heldout1600_fair_first_acc": sum(_ih_vec) / float(len(_ih_vec)),
                }
        w_lambda_adjudications[f"s{sd}"] = validate_w_lambda_report_strict(
            w_doc,
            expected_seed=int(sd),
            lr_s=lr_s,
            aligned_kbare_selfterm_vec=kb_gsm_seeds[idx_s],
            aligned_wlam_selfterm_vec=w_gsm_self_vec,
            aligned_wlam_nateos_vec=w_gsm_eos_vec,
            sidecar_audit_metrics=w_am_doc,
            aligned_kchat_selfterm_vec=kc_gsm_seeds[idx_s],
            aligned_kchat_nateos_vec=kc_gsm_nateos_by_sd.get(int(sd)),
            aligned_wlam_heldout_vec=w_held_vec,
            aligned_kchat_heldout_vec=kc_math_by_sd.get(int(sd)),
            kchat_audit_metrics=kc_am_doc,
            interm_dose_verified_endpoints=interm_verified_s1,
        )

    factorial_res = compute_two_by_two_prefix_eos_factorial(kb_f, p_f, e_f, kc_f)
    factorial_nateos_res = compute_two_by_two_prefix_eos_factorial(kb_nat_f, p_nat_f, e_nat_f, kc_nat_f)
    # Co-report seed-pooled domain interface recovery ratios with paired-bootstrap numerator 95% CIs (`Fable P1-11`)!
    pooled_kc_m_raw = [sum(kc_mmlu_raw_seeds[s][i] for s in range(3)) / 3.0 for i in range(2000)]
    pooled_kc_m_fair = [sum(kc_mmlu_fair_seeds[s][i] for s in range(3)) / 3.0 for i in range(2000)]
    pooled_kc_he_raw = [sum(kc_he_raw_seeds[s][i] for s in range(3)) / 3.0 for i in range(164)]
    pooled_kc_he_fair = [sum(kc_he_fair_seeds[s][i] for s in range(3)) / 3.0 for i in range(164)]
    recovery_seed_pooled = {
        "mmlu_3seed_pooled": compute_interface_recovery_ratio(
            orig_mmlu_raw, pooled_kc_m_raw, orig_mmlu_fair, pooled_kc_m_fair,
            ids_raw_orig=orig_mmlu_ids, ids_raw_kd=orig_mmlu_ids, ids_fair_orig=orig_mmlu_ids, ids_fair_kd=orig_mmlu_ids,
            is_code_domain=False,
        ),
        "humaneval_plus_3seed_pooled": compute_interface_recovery_ratio(
            orig_he_raw, pooled_kc_he_raw, orig_he_fair, pooled_kc_he_fair,
            ids_raw_orig=orig_he_ids, ids_raw_kd=orig_he_ids, ids_fair_orig=orig_he_ids, ids_fair_kd=orig_he_ids,
            is_code_domain=True,
        ),
    }
    # P0-11 Fix: Preserve undefined recovery as `None` (NEVER `0.0`) so inapplicable cells never infer Outcome III!
    max_rec: Optional[float] = max(recovery_ratios) if recovery_ratios else None
    outcome_res = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=t_math_seeds[:3],
        heldout_math_R_per_seed=r_math_seeds[:3],
        heldout_math_N_per_seed=n_math_seeds[:3],
        gsm8k_self_term_Kchat_per_seed=kc_gsm_seeds[:3],
        gsm8k_self_term_Kbare_per_seed=kb_gsm_seeds[:3],
        heldout_math_Kchat_per_seed=kc_math_seeds[:3],
        gsm8k_self_term_T_per_seed=t_gsm_seeds[:3],
        max_interface_recovery_ratio=max_rec,
        item_ids_math=math_ids,
        item_ids_gsm=gsm_ids,
    )

    def _verify_remote_p0_metrics_and_paired_strict(run_id_chk: str) -> None:
        """
        Require `p0/metrics_<run_id>.json` AND the exact remote paired archive referenced by `paired_file`,
        and validate that exact downloaded archive directly by `Path` (`Astra Round-6 #4` fix).
        """
        p0_m_rel = f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{run_id_chk}.json"
        if p0_m_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory remote P0 metrics {p0_m_rel}!")
        p0_m = _pull_json(p0_m_rel)
        if not isinstance(p0_m, dict) or str(p0_m.get("run_id") or "") != run_id_chk:
            raise RuntimeError(f"Embedded run_id mismatch in {p0_m_rel}: {p0_m.get('run_id') if isinstance(p0_m, dict) else p0_m!r} != {run_id_chk!r}")
        _require_finite_float_in(p0_m, "macro_avg", 0.0, 1.0, p0_m_rel)
        pf_ref = str(p0_m.get("paired_file") or "").strip()
        if not pf_ref:
            raise RuntimeError(f"P0 metrics {p0_m_rel} lacks mandatory `paired_file` archive reference!")
        pf_base = Path(pf_ref).name
        allowed_names = {
            f"paired_{run_id_chk}.jsonl.zst",
            f"paired_{run_id_chk}.jsonl.gz",
            f"paired_{run_id_chk}.jsonl",
        }
        if pf_base not in allowed_names:
            raise RuntimeError(f"P0 metrics {p0_m_rel} paired_file={pf_ref!r} basename {pf_base!r} not in {sorted(allowed_names)}!")
        p0_paired_rel = f"{STEP2_AUDIT_HF_DIR}/p0/{pf_base}"
        if p0_paired_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory remote P0 paired archive {p0_paired_rel} referenced by {p0_m_rel}!")
        dl_p0 = _pinned_hf_download(p0_paired_rel)
        verify_p0_paired_archive_file_strict(dl_p0, expected_run_id=run_id_chk)
        # Astra Round-7 #3 Fix: Apply full `_strict_verify_metrics_and_paired` canonical benchmark-count,
        # item-ID uniqueness/population digest, macro_avg, and paired-hit validation to every downloaded archive!
        p0_stage_dir = dl_dir / "p0_strict_stage"
        p0_stage_dir.mkdir(parents=True, exist_ok=True)
        staged_mp = p0_stage_dir / f"metrics_{run_id_chk}.json"
        staged_m_obj = dict(p0_m)
        staged_m_obj["paired_file"] = str(dl_p0)
        staged_mp.write_text(json.dumps(staged_m_obj), encoding="utf-8")
        _strict_verify_metrics_and_paired(
            staged_mp,
            expected_benchmarks=CORE6_BENCHMARK_NAMES,
            expected_run_id=run_id_chk,
        )

    # Co-reporting of 4-seed (`31001..31004`) table ONLY when 3-seed `outcome_res` is strictly eligible AND bound (`Addendum 3 §2.3`)
    outcome_res_4seed: Optional[Dict[str, Any]] = None
    ext_remote_hits = sorted(
        rf for rf in remote_files if (f"_s{STEP2_EXTENSION_SEED}" in rf or "STEP2_EXTENSION_31004_" in rf)
    )
    if ext_remote_hits:
        if not is_eligible_for_one_time_31004_extension(outcome_res):
            raise RuntimeError(
                f"Ineligible s31004 extension artifacts detected on Private HF ({ext_remote_hits[:6]}) while freshly computed "
                f"3-seed outcome_tree is ineligible ({outcome_res.get('outcome')})! Refusing 4-seed adjudication and global completion!"
            )
        lock_rel = f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_LOCK.json"
        done_rel = f"{STEP2_AUDIT_HF_DIR}/STEP2_EXTENSION_31004_DONE.json"
        if lock_rel not in remote_files or done_rel not in remote_files:
            raise RuntimeError(
                f"Incomplete s31004 extension state: missing {lock_rel} or {done_rel} alongside {ext_remote_hits[:4]}!"
            )
        exp_out3_sha = _canonical_hash(outcome_res)
        lock_doc = _pull_json(lock_rel)
        done_doc = _pull_json(done_rel)
        ext_specs_expected = build_step2_extension_31004_specs(max_steps=STEP2_TARGET_STEPS)
        ext_ids_expected = {sp.run_id for sp in ext_specs_expected}
        if (
            lock_doc.get("eligible_3seed_outcome_sha256") != exp_out3_sha
            or done_doc.get("eligible_3seed_outcome_sha256") != exp_out3_sha
            or done_doc.get("status") != "done"
            or set(done_doc.get("runs_completed") or ()) != ext_ids_expected
            or done_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION
            or done_doc.get("bound_addendum3_sha256") != local_bound_shas
        ):
            raise RuntimeError(
                f"s31004 extension binding or Addendum-3 SHA-256 mismatch against freshly computed 3-seed outcome_tree ({exp_out3_sha})!"
            )
        missing_ext_arts = [
            req_ext
            for sp_e in ext_specs_expected
            for req_ext in (
                f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e.run_id}.json",
            )
            if req_ext not in remote_files
        ]
        if missing_ext_arts:
            raise RuntimeError(f"Missing mandatory s31004 extension artifacts: {missing_ext_arts[:6]}")
        for sp_e in ext_specs_expected:
            _verify_remote_p0_metrics_and_paired_strict(sp_e.run_id)
            _pull_and_verify_heldout1600_paired(sp_e.run_id, math_ids, f"ext_held_{sp_e.run_id}")
            _pull_and_verify_gsm8k_paired(sp_e.run_id, gsm_ids, f"ext_gsm_{sp_e.run_id}")
        _collect_seed_arms(STEP2_EXTENSION_SEED)
        ext_recs = [
            float(r_obj["recovery_ratio_R"])
            for k_sd, d_sd in recovery_details.items()
            for r_obj in d_sd.values()
            if r_obj["applicable"] and r_obj["recovery_ratio_R"] is not None
        ]
        outcome_res_4seed = evaluate_step2_outcome_tree(
            heldout_math_T_per_seed=t_math_seeds,
            heldout_math_R_per_seed=r_math_seeds,
            heldout_math_N_per_seed=n_math_seeds,
            gsm8k_self_term_Kchat_per_seed=kc_gsm_seeds,
            gsm8k_self_term_Kbare_per_seed=kb_gsm_seeds,
            heldout_math_Kchat_per_seed=kc_math_seeds,
            gsm8k_self_term_T_per_seed=t_gsm_seeds,
            max_interface_recovery_ratio=(max(ext_recs) if ext_recs else None),
            seed_ids=STEP2_CORE_SEEDS + (STEP2_EXTENSION_SEED,),
            item_ids_math=math_ids,
            item_ids_gsm=gsm_ids,
        )

    # 3. Leave-recipe-out 5-bucket KL predictor check if >= 3 recipes available (excluding W_lambda/doselam interpolations, `Fable P1-16`)
    lro_rows = []
    for rf in sorted(remote_files):
        if rf.startswith(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_p2_qwen3_1p7b_"):
            if "klmatched_wlam" in rf or "doselam" in rf:
                continue
            m_obj = _pull_json(rf)
            fb = (m_obj.get("gates") or {}).get("five_bucket_position_kl_1c")
            ts = m_obj.get("three_scores_summary") or {}
            if fb and ts.get("gsm8k_natural_eos_before_delim") is not None:
                b_kl = fb["bucket_kl_full_vocab"]
                recipe_tag = m_obj["run_id"].split("_r8_")[0]
                lro_rows.append(
                    {
                        "recipe": recipe_tag,
                        "scalar_kl": float(fb["scalar_kl_full_vocab"]),
                        "terminal_kl": float(b_kl["terminal_eos_fence_delim"] or 0.0),
                        "body_kl": float(b_kl["math_derivation_body"] or b_kl["general_code_body"] or 0.0),
                        "eos_log_odds_margin": float(fb["terminal_eos_vs_top_continuation_log_odds_median_stu"] or 0.0),
                        "natural_eos_rate": float(ts["gsm8k_natural_eos_before_delim"]),
                    }
                )
    lro_res = evaluate_leave_recipe_out_kl_predictors(lro_rows) if len({r["recipe"] for r in lro_rows}) >= 3 else None

    # Astra Round-7 #5 Fix: Authenticate `olmo2_orig_precondition.json` SHA-256 & recompute `>= 0.80` inclusion
    # BEFORE determining `expected_all_specs`, and validate EVERY mandatory paired Heldout & GSM8K document!
    olmo_pre_rel = f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json"
    if olmo_pre_rel not in remote_files:
        raise RuntimeError(f"Missing mandatory OLMo-2 Orig precondition {olmo_pre_rel} on Private HF (`Astra Round-7 #5`)!")
    olmo_pre_doc = _pull_json(olmo_pre_rel)
    olmo_am_found = next(
        (
            c
            for c in (
                f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
            )
            if c in remote_files
        ),
        None,
    )
    olmo_gsm_found = next(
        (
            c
            for c in (
                f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
            )
            if c in remote_files
        ),
        None,
    )
    if olmo_am_found is None or olmo_gsm_found is None:
        raise RuntimeError(
            "Missing mandatory independent OLMo-2 Orig `audit_metrics_orig_olmo2_0425_1b.json` or "
            "`audit_gsm8k_paired_orig_olmo2_0425_1b.json` on Private HF (`Astra R8-5`)!"
        )
    _o_am = _pull_json(olmo_am_found)
    _o_gsm_rows = _pull_json(olmo_gsm_found)
    recomp_olmo_enabled = verify_olmo2_orig_precondition_strict(
        olmo_pre_doc, _o_am, _o_gsm_rows, ctx="step2_analyze OLMo-2 Orig precondition"
    )
    am_cache["orig_olmo2_0425_1b"] = _o_am
    include_olmo_expected = recomp_olmo_enabled
    if not include_olmo_expected:
        orphan_olmo_runs = sorted(rf for rf in remote_files if "p2_olmo2_1b_" in rf)
        if orphan_olmo_runs:
            raise RuntimeError(
                f"Contradictory remote state (`Astra R8-5`): OLMo-2 replication disabled (<0.80), yet OLMo-2 Step-2 "
                f"artifacts exist on Private HF: {orphan_olmo_runs[:6]}!"
            )
    expected_all_specs = build_step2_specs(max_steps=STEP2_TARGET_STEPS, include_olmo2=include_olmo_expected)
    expected_ids_set = {sp.run_id for sp in expected_all_specs}

    missing_artifacts: List[str] = []
    for sp in expected_all_specs:
        for req_rel in (
            f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp.run_id}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp.run_id}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp.run_id}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp.run_id}.json",
        ):
            if req_rel not in remote_files:
                missing_artifacts.append(req_rel)
    if missing_artifacts:
        raise RuntimeError(
            f"Refusing global synthesis/completion: missing {len(missing_artifacts)} required P0/paired Step-2 artifacts: {missing_artifacts[:8]}"
        )
    # Validate EVERY mandatory P0 archive, audit_metrics summary, Heldout-1600 paired doc, and GSM8K paired doc across ALL expected runs!
    for sp in expected_all_specs:
        _extract_verified_gpu_identity(sp.run_id, require_training_provenance=True)
        _verify_remote_p0_metrics_and_paired_strict(sp.run_id)
        _pull_and_verify_heldout1600_paired(sp.run_id, math_ids, f"mandatory_held_{sp.run_id}")
        _pull_and_verify_gsm8k_paired(sp.run_id, gsm_ids, f"mandatory_gsm_{sp.run_id}")

    shard_marker_files = sorted(rf for rf in remote_files if re.search(r"STEP2_SHARD_\d+_DONE\.json$", rf))
    if not shard_marker_files:
        raise RuntimeError("Refusing global synthesis/completion: zero `STEP2_SHARD_*_DONE.json` shard completion markers found on Private HF!")
    shard_covered_ids: Set[str] = set()
    for sm_rel in shard_marker_files:
        sm_doc = _pull_json(sm_rel)
        if sm_doc.get("status") != "done":
            raise RuntimeError(f"Shard marker {sm_rel} status={sm_doc.get('status')!r} != 'done'!")
        # Astra R8-4 Fix: Verify shard-reported `addendum_version` and `bound_addendum3_sha256` against local 12-file lock!
        if sm_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION or sm_doc.get("bound_addendum3_sha256") != local_bound_shas:
            raise RuntimeError(
                f"Shard marker {sm_rel} implementation binding mismatch against verified {EXPECTED_ADDENDUM3_VERSION} 12-file SHA-256 lock (`Astra R8-4`)!"
            )
        shard_covered_ids.update(str(x) for x in (sm_doc.get("runs_completed") or ()))
    if not expected_ids_set.issubset(shard_covered_ids):
        uncovered = sorted(expected_ids_set - shard_covered_ids)[:8]
        raise RuntimeError(f"Shard completion markers do not cover all expected Step-2 runs; uncovered={uncovered}!")

    olmo_summary: Optional[Dict[str, Any]] = None
    if include_olmo_expected:
        olmo_specs = [sp for sp in expected_all_specs if sp.batch_group == "STEP2_OLMO2_REPL"]
        olmo_by_seed: Dict[int, List[str]] = {}
        for sp in olmo_specs:
            olmo_by_seed.setdefault(int(sp.seed), []).append(sp.run_id)
        for o_sd, o_rids in olmo_by_seed.items():
            o_gpus = {_extract_verified_gpu_identity(r) for r in o_rids}
            if len(o_gpus) > 1:
                raise RuntimeError(f"Cross-GPU hardware confounding within OLMo-2 seed {o_sd}: {o_gpus}!")
        olmo_stop_diffs: List[float] = []
        for o_sd in (31001, 31002):
            o_kb_id = f"p2_olmo2_1b_armKbare_skl_align0_std_r8_lr{lr_s}_s{o_sd}"
            o_kc_id = f"p2_olmo2_1b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{o_sd}"
            o_t_id = f"p2_olmo2_1b_armT_teacher_seqkd_r8_lr{lr_s}_s{o_sd}"
            for oid in (o_kb_id, o_kc_id, o_t_id):
                _pull_and_verify_heldout1600_paired(oid, math_ids, f"{oid}_math")
            _, okb_v, _, _ = _pull_and_verify_gsm8k_paired(o_kb_id, gsm_ids, f"{o_kb_id}_gsm")
            _, okc_v, _, _ = _pull_and_verify_gsm8k_paired(o_kc_id, gsm_ids, f"{o_kc_id}_gsm")
            olmo_stop_diffs.append((sum(okc_v) - sum(okb_v)) / 1319.0)
        o_r_id_s1 = f"p2_olmo2_1b_armR_source_sft_r8_lr{lr_s}_s31001"
        o_t_id_s1 = f"p2_olmo2_1b_armT_teacher_seqkd_r8_lr{lr_s}_s31001"
        _, or_mv = _pull_and_verify_heldout1600_paired(o_r_id_s1, math_ids, "olmo_R_math")
        _, ot_mv = _pull_and_verify_heldout1600_paired(o_t_id_s1, math_ids, "olmo_T_math")
        olmo_summary = {
            "kchat_minus_kbare_selfterm_gsm8k_per_seed": olmo_stop_diffs,
            "t_minus_r_math1600_s31001": (sum(ot_mv) - sum(or_mv)) / 1600.0,
        }

    synthesis = {
        "audit_version": CONTRACT_AUDIT_VERSION,
        "inspected_repo_revision": inspected_rev,
        "outcome_tree": outcome_res,
        "eligible_for_one_time_31004_extension": (
            outcome_res_4seed is None and is_eligible_for_one_time_31004_extension(outcome_res)
        ),
        "outcome_tree_4seed_extension_31004": outcome_res_4seed,
        "factorial_2x2_gsm8k_self_terminated": factorial_res,
        "factorial_2x2_gsm8k_natural_eos": factorial_nateos_res,
        "w_lambda_kl_matched_adjudication": {
            "per_seed": w_lambda_adjudications,
            "all_seeds_adjudicable": all(v.get("adjudicable", True) for v in w_lambda_adjudications.values()),
            "all_seeds_passed": all(v["preregistered_w_lambda_hypothesis_passed"] for v in w_lambda_adjudications.values()),
        },
        "olmo2_replication_summary": olmo_summary,
        "interface_recovery": recovery_details,
        "interface_recovery_seed_pooled": recovery_seed_pooled,
        "leave_recipe_out_c1_predictor": lro_res,
        "verified_total_runs": len(expected_all_specs),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    syn_p = work_dir / "final_post_review_statistical_synthesis.json"
    syn_p.write_text(json.dumps(synthesis, indent=2), encoding="utf-8")
    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=[CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{syn_p.name}", path_or_fileobj=str(syn_p))],
        commit_message=f"[neo-step2-synthesis] Upload final statistical synthesis ({outcome_res['outcome']}) @ {inspected_rev[:12]}",
        parent_commit=inspected_rev,
    )
    # Emit global completion marker STRICTLY AFTER Private HF commit succeeds!
    (work_dir / "ALL_H200_DONE.json").write_text(
        json.dumps({"role": "STEP2_GLOBAL_COORDINATOR", "status": "done", "verified_runs": len(expected_all_specs), "ts": time.time()}, indent=2),
        encoding="utf-8",
    )
    return synthesis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prepare_step2_assets", "step1_audit", "step2_shard", "step2_extension_31004", "step2_analyze"])
    ap.add_argument("--work_dir", default="/var/tmp/neo_post_review")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_cards", type=int, default=3)
    ap.add_argument("--gpu_index", type=int, default=None)
    ap.add_argument("--dry_run_no_gpu", action="store_true")
    ap.add_argument("--_internal_vllm_worker", action="store_true")
    ap.add_argument("--_internal_gate1a_vllm_worker", action="store_true")
    ap.add_argument("--worker_in", default="")
    ap.add_argument("--worker_out", default="")
    ap.add_argument("--worker_model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    if args._internal_vllm_worker:
        _internal_vllm_arm_n_worker(Path(args.worker_in), Path(args.worker_out), args.worker_model)
        return
    if args._internal_gate1a_vllm_worker:
        _internal_gate1a_vllm_worker(Path(args.worker_in), Path(args.worker_out))
        return

    if not args.phase:
        raise SystemExit("--phase is required.")
    wdir = Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare_step2_assets":
        out = phase_prepare_step2_assets(wdir, dry_run_no_gpu=bool(args.dry_run_no_gpu))
    elif args.phase == "step1_audit":
        out = phase_step1_audit(wdir)
    elif args.phase == "step2_shard":
        out = phase_step2_shard(wdir, args.shard_idx, args.num_cards, gpu_index=args.gpu_index)
    elif args.phase == "step2_extension_31004":
        out = phase_step2_extension_31004(wdir, gpu_index=args.gpu_index)
    else:
        out = phase_step2_analyze(wdir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
