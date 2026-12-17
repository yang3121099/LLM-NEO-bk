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
    FIVE_BUCKET_NAMES,
    FROZEN_DATA_PIPELINE_SHA256,
    FROZEN_EVAL_HARNESS_SHA256,
    _collect_hardware_and_stack_provenance,
    _is_native_eos_termination,
    _reconcile_vllm_incremental_utf8_holdback,
    _resolve_canonical_decode_and_utf8_tail,
    _verify_decoded_text_matches_token_ids,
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
from neo_modern.eval_harness import (
    MATH_FEWSHOT_PREFIX,
    compute_model_dir_weights_sha256,
    normalize_math_answer,
    normalize_numeric_str,
)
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
from neo_modern.scaling import apply_parameterization, resolve_scaling_spec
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
    holm_bonferroni_adjust,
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
from neo_modern.train_kd import (
    TrainKDConfig,
    _compute_training_hash,
    merge_saved_bundle_to_export_dir,
    validate_resume_checkpoint_payload,
)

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
CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256: Optional[str] = (
    "9a3cdc38c270c378066dc26cf3561b1024241bbb9918c91eaa1242631af13d62"
)
CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256: Optional[str] = (
    "06b04dd98152fbc036362b18a7d595577bc57589915f31bc640f9a692c7fa820"
)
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


def _verify_pinned_hf_client_signatures(
    api: Any,
    hf_hub_download_fn: Any,
    ctx: str,
    *,
    refresh_repo_info: bool = False,
) -> str:
    """
    Verify `api.repo_info`, `api.list_repo_files(revision=...)`, `hf_hub_download(revision=..., cache_dir=..., force_download=...)`,
    and `api.create_commit(parent_commit=...)` checking BOTH parameter presence AND explicit keyword-accepting `.kind`
    (`POSITIONAL_OR_KEYWORD` or `KEYWORD_ONLY` — rejecting `VAR_KEYWORD` like `**parent_commit` and `VAR_POSITIONAL`; `Astra R11 §5`).
    """
    rinfo = None if refresh_repo_info else getattr(api, "_neo_inspected_repo_info", None)
    if rinfo is None:
        if not callable(getattr(api, "repo_info", None)):
            raise RuntimeError(f"Refusing {ctx}: HF API client lacks repo_info() needed for pinned revision & atomic CAS verification!")
        rinfo = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model")
    inspected_rev = str(getattr(rinfo, "sha", "") or "").strip()
    if not inspected_rev or inspected_rev.lower() in _INVALID_GPU_PLACEHOLDER_TOKENS:
        raise RuntimeError(f"Refusing {ctx}: api.repo_info() returned empty or placeholder revision SHA ({inspected_rev!r})!")

    allowed_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)

    def _req_kw_param(fn_obj: Any, p_name: str, fn_lbl: str) -> None:
        if not callable(fn_obj):
            raise RuntimeError(f"Refusing {ctx}: {fn_lbl} is not callable!")
        sig = inspect.signature(fn_obj)
        param = sig.parameters.get(p_name)
        if param is None or param.kind not in allowed_kinds:
            raise RuntimeError(
                f"Refusing {ctx}: {fn_lbl} lacks explicit mandatory `{p_name}` keyword parameter "
                f"(kind={getattr(param, 'kind', None)!r}; `Astra R10 §5.3 / R11 §5`)!"
            )

    _req_kw_param(getattr(api, "list_repo_files", None), "revision", "api.list_repo_files")
    for req_dlp in ("revision", "cache_dir", "force_download"):
        _req_kw_param(hf_hub_download_fn, req_dlp, "hf_hub_download")
    _req_kw_param(getattr(api, "create_commit", None), "parent_commit", "api.create_commit")
    return inspected_rev


def _extract_gpu_pair_from_provenance_doc(doc: Any, ctx: str, *, require_device_records: bool = False) -> Tuple[str, str]:
    """
    Extract `(name, uuid)` from a GPU provenance document and enforce strict index-level agreement across
    explicit `assigned_physical_gpu` (NEVER inferred when missing!), `cuda_runtime_device` (index 0),
    `gpu_devices` (PyTorch logical device index 0), and `gpus` (`nvidia-smi` physical list via `cuda_visible_devices`)
    (`Astra R10-4` & `Astra R11-5`).
    """
    if not isinstance(doc, dict):
        raise RuntimeError(f"Invalid non-object GPU provenance document on {ctx}!")
    agpu = doc.get("assigned_physical_gpu")
    if not isinstance(agpu, dict):
        raise RuntimeError(f"Missing explicit `assigned_physical_gpu` in GPU provenance on {ctx} (`Astra R11-5` fail-closed)!")
    a_pair = _validate_nonplaceholder_gpu_identity(agpu.get("name"), agpu.get("uuid"), ctx)

    c_rt = doc.get("cuda_runtime_device")
    if c_rt is not None:
        if not isinstance(c_rt, dict):
            raise RuntimeError(f"Invalid non-dict `cuda_runtime_device` on {ctx} (`Astra R10-4`)!")
        if "index" in c_rt:
            c_idx_raw = c_rt.get("index")
            if isinstance(c_idx_raw, bool) or str(c_idx_raw).strip() != "0":
                raise RuntimeError(f"`cuda_runtime_device` index={c_idx_raw!r} != 0 on {ctx} (`Astra R11-5`)!")
        c_pair = _validate_nonplaceholder_gpu_identity(c_rt.get("name"), c_rt.get("uuid"), f"{ctx}:cuda_runtime_device")
        if c_pair != a_pair:
            raise RuntimeError(f"CUDA runtime device {c_pair} contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R10-4`)!")

    raw_gpus = doc.get("gpus")
    raw_gpu_devs = doc.get("gpu_devices")
    if raw_gpus is not None and not isinstance(raw_gpus, list):
        raise RuntimeError(f"Invalid non-list `gpus` field on {ctx} (`Astra R11-5`)!")
    if raw_gpu_devs is not None and not isinstance(raw_gpu_devs, list):
        raise RuntimeError(f"Invalid non-list `gpu_devices` field on {ctx} (`Astra R11-5`)!")
    has_gpus = isinstance(raw_gpus, list) and len(raw_gpus) > 0
    has_gpu_devs = isinstance(raw_gpu_devs, list) and len(raw_gpu_devs) > 0
    if require_device_records and not (has_gpus or has_gpu_devs):
        raise RuntimeError(f"Missing mandatory non-empty `gpus`/`gpu_devices` record on {ctx} (`Astra R10-4/R11-5`)!")

    def _parse_device_list(d_list: List[Any], list_lbl: str) -> List[Tuple[str, Tuple[str, str]]]:
        parsed: List[Tuple[str, Tuple[str, str]]] = []
        seen_idx: Set[str] = set()
        seen_uuids: Set[str] = set()
        for d_i, d_item in enumerate(d_list):
            if not isinstance(d_item, dict):
                raise RuntimeError(f"Non-object device entry[{d_i}] in `{list_lbl}` on {ctx}!")
            raw_idx = d_item.get("index", d_i)
            if isinstance(raw_idx, bool) or re.fullmatch(r"\d+", str(raw_idx).strip()) is None:
                raise RuntimeError(f"Invalid device index {raw_idx!r} in `{list_lbl}`[{d_i}] on {ctx} (`Astra R11-5`)!")
            idx_s = str(int(str(raw_idx).strip()))
            if idx_s in seen_idx:
                raise RuntimeError(f"Duplicate device index {idx_s!r} in `{list_lbl}` on {ctx} (`Astra R11-5`)!")
            seen_idx.add(idx_s)
            dp = _validate_nonplaceholder_gpu_identity(d_item.get("name"), d_item.get("uuid"), f"{ctx}:{list_lbl}[{d_i}]")
            if dp[1] in seen_uuids:
                raise RuntimeError(f"Duplicate device UUID {dp[1]!r} in `{list_lbl}` on {ctx} (`Astra R11-5`)!")
            seen_uuids.add(dp[1])
            parsed.append((idx_s, dp))
        return parsed

    if has_gpu_devs:
        logical_pairs = _parse_device_list(raw_gpu_devs, "gpu_devices")
        if logical_pairs[0][0] != "0":
            raise RuntimeError(
                f"Logical `gpu_devices`[0] has index {logical_pairs[0][0]!r} != '0' on {ctx} (`Astra R11-5`)!"
            )
        if logical_pairs[0][1] != a_pair:
            raise RuntimeError(
                f"Logical training device index 0 {logical_pairs[0][1]} contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R11-5`)!"
            )

    if has_gpus:
        phys_pairs = _parse_device_list(raw_gpus, "gpus")
        cvd_raw = str(doc.get("cuda_visible_devices") or "").strip()
        sel_tok = cvd_raw.split(",")[0].strip() if (cvd_raw and cvd_raw.lower() != "all") else "0"
        if re.fullmatch(r"\d+", sel_tok):
            sel_tok = str(int(sel_tok))
        matched_sel = [dp for idx_s, dp in phys_pairs if idx_s == sel_tok or dp[1] == sel_tok]
        if len(phys_pairs) == 1 and not matched_sel and (not cvd_raw or cvd_raw.lower() == "all"):
            matched_sel = [phys_pairs[0][1]]
        if not matched_sel:
            raise RuntimeError(
                f"Active physical GPU selection (cuda_visible_devices={cvd_raw!r} -> {sel_tok!r}) not found in `gpus` {phys_pairs} on {ctx} (`Astra R11-5`)!"
            )
        if matched_sel[0] != a_pair:
            raise RuntimeError(
                f"Selected physical device {matched_sel[0]} (cuda_visible_devices={cvd_raw!r}) contradicts assigned_physical_gpu {a_pair} on {ctx} (`Astra R10-4/R11-5`)!"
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
    """Require non-empty, explicit step-0 anchored, monotonic `host_provenance_history` where every segment agrees on GPU (`Astra R10-4/R11-5`)."""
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
        if s_idx == 0:
            if (
                "segment_start_step" not in seg
                or type(seg.get("segment_start_step")) is not int
                or int(seg["segment_start_step"]) != 0
                or ("resumed_from_step" in seg and (type(seg.get("resumed_from_step")) is not int or int(seg["resumed_from_step"]) != 0))
            ):
                raise RuntimeError(
                    f"Initial `host_provenance_history` segment[0] lacks explicit integer `segment_start_step=0` on {ctx} (`Astra R11-5`)!"
                )
            raw_st = 0
        else:
            raw_st = seg.get("resumed_from_step")
            if type(raw_st) is not int or ("segment_start_step" in seg and seg.get("segment_start_step") != raw_st):
                raise RuntimeError(
                    f"Incomplete step provenance on `host_provenance_history` segment[{s_idx}] of {ctx}: missing integer `resumed_from_step` (`Astra R10-4/R11-5`)!"
                )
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


def verify_orig_audit_metrics_identity_strict(
    am_doc: Any,
    *,
    expected_run_id: str,
    expected_model_path: str,
    ctx: str,
) -> None:
    """Authenticate actual Orig base-model identity and strict absence of LoRA/runtime adapters (`Astra R12-1`)."""
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: invalid or mismatched run_id in audit_metrics_{expected_run_id}.json!")
    raw_mp = am_doc.get("model_path")
    if type(raw_mp) is not str or raw_mp.strip() != expected_model_path:
        raise RuntimeError(
            f"{ctx}: Orig model_path={raw_mp!r} != expected base checkpoint {expected_model_path!r} (`Astra R12-1` fail-closed)!"
        )
    if "peft_lora_dir" not in am_doc or am_doc.get("peft_lora_dir") is not None:
        raise RuntimeError(
            f"{ctx}: Orig audit_metrics_{expected_run_id}.json must explicitly record `peft_lora_dir=None` (got {am_doc.get('peft_lora_dir')!r}; `Astra R12-1`)!"
        )
    if "bundle_dir_for_runtime" not in am_doc or am_doc.get("bundle_dir_for_runtime") is not None:
        raise RuntimeError(
            f"{ctx}: Orig audit_metrics_{expected_run_id}.json must explicitly record `bundle_dir_for_runtime=None` (got {am_doc.get('bundle_dir_for_runtime')!r}; `Astra R14-6`)!"
        )
    for forbidden_adapter_k in ("adapter_path", "lora_path"):
        if am_doc.get(forbidden_adapter_k) is not None:
            raise RuntimeError(
                f"{ctx}: Orig audit_metrics_{expected_run_id}.json carries non-null {forbidden_adapter_k}={am_doc.get(forbidden_adapter_k)!r} (`Astra R12-1`)!"
            )


def verify_gsm8k_paired_and_audit_metrics_strict(
    gsm_rows: Any,
    am_doc: Any,
    *,
    expected_run_id: str,
    reference_ids: Optional[Sequence[str]] = None,
    reference_gold_holder: Optional[List[Optional[Dict[str, str]]]] = None,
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

    raw_eos_list = gsm_gate.get("eos_id_set")
    if (
        not isinstance(raw_eos_list, list)
        or len(raw_eos_list) == 0
        or any(type(x) is not int or x <= 0 for x in raw_eos_list)
        or len(set(raw_eos_list)) != len(raw_eos_list)
        or raw_eos_list != sorted(raw_eos_list)
    ):
        raise RuntimeError(
            f"{ctx}: missing or invalid `gates.gsm8k_termination_1b.eos_id_set`={raw_eos_list!r} on {expected_run_id} (`Astra R11-1/R11-3`)!"
        )
    eos_set: Set[int] = set(raw_eos_list)
    rid_low = expected_run_id.lower()
    if "olmo2" in rid_low:
        if eos_set != {100257}:
            raise RuntimeError(
                f"{ctx}: OLMo-2 run {expected_run_id} declared `eos_id_set`={sorted(eos_set)} != registered [100257] (`Astra R11-1`)!"
            )
    elif "qwen3" in rid_low:
        if eos_set != {151643}:
            raise RuntimeError(
                f"{ctx}: Qwen3 Base student run {expected_run_id} declared drifted `eos_id_set`={sorted(eos_set)} != registered [151643] (`Astra R15-2A` fail-closed)!"
            )
    else:
        raise RuntimeError(f"{ctx}: unrecognized model family in expected_run_id={expected_run_id!r} for EOS authentication (`Astra R11-1`)!")

    if not isinstance(gsm_rows, list) or len(gsm_rows) != 1319:
        raise RuntimeError(f"{ctx}: expected 1319 paired GSM8K rows in audit_gsm8k_paired_{expected_run_id}.json!")

    raw_ids: List[str] = []
    raw_st: List[float] = []
    raw_fa: List[float] = []
    raw_nat: List[float] = []
    seen_ids: Set[str] = set()
    gold_by_id: Dict[str, str] = {}
    total_num_tokens = 0
    counts = {"nat": 0, "fa": 0, "full": 0, "st": 0, "cont": 0, "final_nat": 0, "cap": 0}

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
            "full_output_correct",
            "self_terminated_correct",
            "natural_eos_before_next_question",
            "final_natural_eos",
            "continued_into_new_question",
            "hit_delimiter",
            "finish_reason",
            "cap_exhausted",
            "num_tokens",
            "stop_reason",
            "final_token_id",
            "parsed_first_answer",
            "parsed_full_answer",
            "gold",
        ):
            if req_fk not in r:
                raise RuntimeError(f"{ctx}: row {sid!r} missing mandatory termination/answer field {req_fk!r} (`Astra R10-2/R11-1/R11-3/R12-1`)!")

        fa_v = r["first_answer_correct"]
        full_v = r["full_output_correct"]
        st_v = r["self_terminated_correct"]
        if isinstance(fa_v, bool) or not isinstance(fa_v, (int, float)) or not math.isfinite(float(fa_v)) or float(fa_v) not in (0.0, 1.0):
            raise RuntimeError(f"{ctx}: non-binary first_answer_correct={fa_v!r} on {sid!r}!")
        if isinstance(full_v, bool) or not isinstance(full_v, (int, float)) or not math.isfinite(float(full_v)) or float(full_v) not in (0.0, 1.0):
            raise RuntimeError(f"{ctx}: non-binary full_output_correct={full_v!r} on {sid!r} (`Astra R11-3`)!")
        if isinstance(st_v, bool) or not isinstance(st_v, (int, float)) or not math.isfinite(float(st_v)) or float(st_v) not in (0.0, 1.0):
            raise RuntimeError(f"{ctx}: non-binary self_terminated_correct={st_v!r} on {sid!r}!")

        ne_v = r["natural_eos_before_next_question"]
        fn_v = r["final_natural_eos"]
        cn_v = r["continued_into_new_question"]
        ce_v = r["cap_exhausted"]
        hd_v = r["hit_delimiter"]
        fin_v = r["finish_reason"]
        ntok_v = r["num_tokens"]
        sr_v = r["stop_reason"]
        ftok_v = r["final_token_id"]
        p_first_v = r["parsed_first_answer"]
        p_full_v = r["parsed_full_answer"]
        gold_v = r["gold"]

        if type(ne_v) is not bool or type(fn_v) is not bool or type(cn_v) is not bool or type(ce_v) is not bool:
            raise RuntimeError(
                f"{ctx}: strictly typed boolean termination fields required on {sid!r} (got nat={ne_v!r}, final={fn_v!r}, cont={cn_v!r}, cap={ce_v!r}; `Astra R10-2`)!"
            )
        if type(fin_v) is not str or fin_v not in ("stop", "length"):
            raise RuntimeError(f"{ctx}: invalid finish_reason={fin_v!r} on {sid!r} (`Astra R11-1/R11-3`)!")
        if type(ntok_v) is not int or not (1 <= ntok_v <= 2048):
            raise RuntimeError(f"{ctx}: invalid or zero num_tokens={ntok_v!r} outside [1, 2048] on {sid!r} (`Astra R12-1/R13-1`)!")
        if sr_v is not None and (type(sr_v) is not int or sr_v < 0):
            raise RuntimeError(
                f"{ctx}: external or non-integer stop_reason={sr_v!r} forbidden under eos_only_no_external_stops on {sid!r} (`Astra R13-1`)!"
            )
        if type(ftok_v) is not int or ftok_v < 0:
            raise RuntimeError(f"{ctx}: missing or invalid final_token_id={ftok_v!r} on {sid!r} (`Astra R11-1/R11-3/R12-1`)!")
        if "has_interior_eos" not in r or type(r["has_interior_eos"]) is not bool or r["has_interior_eos"] is not False:
            raise RuntimeError(
                f"{ctx}: missing, invalid, or positive has_interior_eos={r.get('has_interior_eos')!r} on {sid!r} (`Astra R14-1B/R15-9/R16-2` fail-closed)!"
            )
        if "text_token_reconciled" not in r or type(r["text_token_reconciled"]) is not bool or r["text_token_reconciled"] is not True:
            raise RuntimeError(
                f"{ctx}: row {sid!r} missing or failed decoded-text vs token_ids reconciliation (`text_token_reconciled`={r.get('text_token_reconciled')!r}; `Astra R15-2B/R16-2` fail-closed)!"
            )
        if "raw_finish_reason" in r and r["raw_finish_reason"] is not None:
            rfr_v = r["raw_finish_reason"]
            if type(rfr_v) is not str or rfr_v not in ("stop", "length"):
                raise RuntimeError(f"{ctx}: invalid raw_finish_reason={rfr_v!r} on {sid!r} (`Astra R15-9` fail-closed)!")
            if fin_v == "stop" and rfr_v == "length" and ntok_v != 2048:
                raise RuntimeError(
                    f"{ctx}: finish_reason='stop' with raw_finish_reason='length' at num_tokens={ntok_v} != 2048 on {sid!r} (`Astra R15-9` fail-closed)!"
                )
            if fin_v == "length" and rfr_v != "length":
                raise RuntimeError(
                    f"{ctx}: finish_reason='length' contradicts raw_finish_reason={rfr_v!r} on {sid!r} (`Astra R15-9` fail-closed)!"
                )
        if "raw_stop_reason" in r and r["raw_stop_reason"] is not None:
            rsr_v = r["raw_stop_reason"]
            if type(rsr_v) is not int or rsr_v not in eos_set:
                raise RuntimeError(
                    f"{ctx}: conflicting non-EOS raw_stop_reason={rsr_v!r} on {sid!r} (`Astra R15-9` fail-closed)!"
                )
        if "non_eos_num_tokens" in r:
            exp_neos_nt = (ntok_v - 1) if fin_v == "stop" else ntok_v
            if type(r["non_eos_num_tokens"]) is not int or int(r["non_eos_num_tokens"]) != exp_neos_nt:
                raise RuntimeError(
                    f"{ctx}: non_eos_num_tokens={r.get('non_eos_num_tokens')!r} != expected {exp_neos_nt} on {sid!r} (`Astra R14-1`)!"
                )
        if fin_v == "stop":
            if sr_v is not None:
                if sr_v not in eos_set:
                    raise RuntimeError(
                        f"{ctx}: final_natural_eos={fn_v} contradicts underlying non-EOS stop_reason={sr_v!r} not in {sorted(eos_set)} on {sid!r} (`Astra R11-1/R13-1`)!"
                    )
                if ftok_v != sr_v:
                    raise RuntimeError(
                        f"{ctx}: stop_reason={sr_v!r} contradicts recorded final_token_id={ftok_v!r} on {sid!r} (`Astra R12-1/R13-1`)!"
                    )
            if ftok_v not in eos_set:
                raise RuntimeError(
                    f"{ctx}: finish_reason='stop' carries non-EOS final_token_id={ftok_v!r} not in {sorted(eos_set)} on {sid!r} (`Astra R12-1/R13-1`)!"
                )
            if ntok_v == 1:
                if (
                    p_first_v is not None
                    or p_full_v is not None
                    or hd_v is not None
                    or cn_v is not False
                    or float(fa_v) != 0.0
                    or float(full_v) != 0.0
                    or float(st_v) != 0.0
                ):
                    raise RuntimeError(
                        f"{ctx}: impossible 1-token native-EOS completion (final_token_id={ftok_v}) carrying parsed answer/delimiter/correctness on {sid!r} (`Astra R14-1A` fail-closed)!"
                    )
        else:
            if sr_v is not None:
                raise RuntimeError(f"{ctx}: impossible non-null stop_reason={sr_v!r} on finish_reason='length' row {sid!r} (`Astra R11-1/R13-1`)!")
            if ntok_v != 2048:
                raise RuntimeError(
                    f"{ctx}: finish_reason='length' carries num_tokens={ntok_v!r} != max_tokens=2048 under eos_only_no_external_stops on {sid!r} (`Astra R13-1`)!"
                )
            if ftok_v in eos_set:
                raise RuntimeError(
                    f"{ctx}: finish_reason='length' carries native EOS final_token_id={ftok_v!r} in {sorted(eos_set)} on {sid!r} (`Astra R13-1`)!"
                )
        if p_first_v is not None and type(p_first_v) is not str:
            raise RuntimeError(f"{ctx}: invalid parsed_first_answer={p_first_v!r} on {sid!r} (`Astra R11-3`)!")
        if p_full_v is not None and type(p_full_v) is not str:
            raise RuntimeError(f"{ctx}: invalid parsed_full_answer={p_full_v!r} on {sid!r} (`Astra R11-3`)!")
        if type(gold_v) is not str or not gold_v.strip():
            raise RuntimeError(f"{ctx}: missing or invalid gold={gold_v!r} on {sid!r} (`Astra R11-3`)!")

        gold_norm = normalize_numeric_str(gold_v.strip())
        if gold_norm is None or not gold_norm.strip():
            raise RuntimeError(f"{ctx}: unnormalizable gold={gold_v!r} on {sid!r} (`Astra R11-3`)!")
        gold_by_id[sid] = gold_norm
        total_num_tokens += ntok_v
        exp_fa_f = 1.0 if (normalize_numeric_str(p_first_v) == gold_norm) else 0.0
        exp_full_f = 1.0 if (normalize_numeric_str(p_full_v) == gold_norm) else 0.0
        if float(fa_v) != exp_fa_f:
            raise RuntimeError(
                f"{ctx}: first_answer_correct={fa_v} contradicts parsed_first_answer={p_first_v!r} vs gold={gold_v!r} on {sid!r} (`Astra R11-3`)!"
            )
        if float(full_v) != exp_full_f:
            raise RuntimeError(
                f"{ctx}: full_output_correct={full_v} contradicts parsed_full_answer={p_full_v!r} vs gold={gold_v!r} on {sid!r} (`Astra R11-3`)!"
            )

        if hd_v is not None and (type(hd_v) is not str or hd_v not in VALID_GSM8K_HIT_DELIMITERS):
            raise RuntimeError(f"{ctx}: invalid hit_delimiter={hd_v!r} on {sid!r} (`Astra R10-1`)!")
        if cn_v is not (hd_v is not None):
            raise RuntimeError(
                f"{ctx}: contradictory continued_into_new_question={cn_v!r} vs hit_delimiter={hd_v!r} on {sid!r} (`Astra R10-1`)!"
            )
        if hd_v is None and (p_first_v != p_full_v or float(fa_v) != float(full_v)):
            raise RuntimeError(
                f"{ctx}: contradictory parsed_first_answer={p_first_v!r} (correct={fa_v}) vs parsed_full_answer={p_full_v!r} "
                f"(correct={full_v}) when hit_delimiter is None on {sid!r} (`Astra R11-3`)!"
            )

        recomp_cap_b = fin_v == "length"
        if recomp_cap_b and sr_v is not None:
            raise RuntimeError(f"{ctx}: impossible non-null stop_reason={sr_v!r} on finish_reason='length' row {sid!r} (`Astra R11-1`)!")
        if ce_v is not recomp_cap_b:
            raise RuntimeError(
                f"{ctx}: cap_exhausted={ce_v} contradicts finish_reason={fin_v!r} on {sid!r} (`Astra R11-1/R11-3`)!"
            )
        recomp_fn_b = _is_native_eos_termination(fin_v, sr_v, eos_set, final_token_id=ftok_v, num_tokens=ntok_v)
        if fn_v is not recomp_fn_b:
            raise RuntimeError(
                f"{ctx}: final_natural_eos={fn_v} contradicts underlying (finish_reason={fin_v!r}, stop_reason={sr_v!r}, "
                f"eos_id_set={sorted(eos_set)}) -> {recomp_fn_b} on {sid!r} (`Astra R11-1/R11-3`)!"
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
        if float(full_v) == 1.0:
            counts["full"] += 1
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
        ("full_output_accuracy", counts["full"]),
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

    if "mean_tokens" in gsm_gate:
        obs_mt = _require_finite_float_in(gsm_gate, "mean_tokens", 1.0, 2048.0, f"{ctx} gates.gsm8k_termination_1b")
        if abs(obs_mt - (total_num_tokens / 1319.0)) > 1e-6:
            raise RuntimeError(
                f"{ctx}: gates.gsm8k_termination_1b.mean_tokens={obs_mt:.6f} contradicts paired GSM8K ({total_num_tokens / 1319.0:.6f}; `Astra R12-1`)!"
            )

    computed_gold_sha = _canonical_hash(gold_by_id)
    if CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256 is not None and computed_gold_sha != CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256:
        raise RuntimeError(
            f"{ctx}: paired GSM8K normalized gold-map SHA-256 ({computed_gold_sha}) != pinned canonical GSM8K answer-key digest "
            f"({CANONICAL_GSM8K_NORMALIZED_GOLD_MAP_SHA256}; `Astra R12-3` fail-closed)!"
        )
    if "gold_map_sha256" in gsm_gate:
        gate_gold_sha = _require_hex64_sha256(gsm_gate.get("gold_map_sha256"), f"{ctx} gates.gsm8k_termination_1b.gold_map_sha256")
        if gate_gold_sha != computed_gold_sha:
            raise RuntimeError(
                f"{ctx}: gates.gsm8k_termination_1b.gold_map_sha256={gate_gold_sha} contradicts paired GSM8K gold digest {computed_gold_sha} (`Astra R12-3`)!"
            )
    if reference_gold_holder is not None:
        if reference_gold_holder[0] is None:
            reference_gold_holder[0] = dict(gold_by_id)
        elif gold_by_id != reference_gold_holder[0]:
            ref_g = reference_gold_holder[0]
            diff_sid = next((k for k in sorted(gold_by_id) if gold_by_id.get(k) != ref_g.get(k)), "unknown")
            raise RuntimeError(
                f"{ctx}: cross-arm GSM8K gold answer-key mismatch on {diff_sid!r}: got {gold_by_id.get(diff_sid)!r} != canonical {ref_g.get(diff_sid)!r} (`Astra R12-3` fail-closed)!"
            )

    return aligned_ids, st_vec, nat_vec, fa_vec, counts


def verify_mcq_paired_and_audit_metrics_strict(
    mcq_doc_or_rows: Any,
    am_doc: Any,
    *,
    expected_run_id: str,
    expected_count: int = 2000,
    reference_ids: Optional[Sequence[str]] = None,
    reference_answer_idx_holder: Optional[List[Optional[Dict[str, Tuple[int, int]]]]] = None,
    ctx: str = "MMLU-Strat2000 paired verification",
) -> Tuple[List[str], List[float], List[float]]:
    """
    Shared strict Gate-1D cyclic MCQ paired-record & summary verifier across `phase_step2_analyze` and
    `phase_step2_extension_31004` (`Astra R13-2`):
      1. Requires `k >= 2`, `orig_answer_idx in [0, k)`, `raw_r0_pred_slot in [0, k)`, `semantic_agg_pred in [0, k)`,
         and `semantic_mean_logprobs` (`k` finite floats);
      2. Independently recomputes `semantic_agg_pred == argmax(semantic_mean_logprobs)`,
         `raw_r0_correct == (raw_r0_pred_slot == orig_answer_idx)`, and
         `semantic_agg_correct == (semantic_agg_pred == orig_answer_idx)`;
      3. Enforces cross-arm `(k, orig_answer_idx)` answer-key identity between `Orig` and every `K_chat` seed;
      4. Reconciles BOTH `three_scores_summary` AND `gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000`!
    """
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(
            f"{ctx}: audit_metrics run_id={am_doc.get('run_id') if isinstance(am_doc, dict) else am_doc!r} != {expected_run_id!r}!"
        )
    if isinstance(mcq_doc_or_rows, dict):
        if "mmlu_strat2000" not in mcq_doc_or_rows:
            raise RuntimeError(f"{ctx}: missing `mmlu_strat2000` key in paired MCQ document (`Astra R13-2`)!")
        mcq_rows = mcq_doc_or_rows["mmlu_strat2000"]
    else:
        mcq_rows = mcq_doc_or_rows
    if not isinstance(mcq_rows, list) or len(mcq_rows) != expected_count:
        got_len = len(mcq_rows) if isinstance(mcq_rows, list) else -1
        raise ValueError(f"{ctx}: expected {expected_count} paired items, got {got_len}!")

    raw_ids: List[Any] = []
    raw_r0_scores: List[Any] = []
    cyc_scores: List[float] = []
    sem_scores: List[Any] = []
    ans_key_by_id: Dict[str, Tuple[int, int]] = {}
    seen_ids: Set[str] = set()
    req_mcq_keys = (
        "id",
        "k",
        "orig_answer_idx",
        "raw_r0_pred_slot",
        "raw_r0_correct",
        "cyclic_mean_correct",
        "semantic_agg_pred",
        "semantic_agg_correct",
        "semantic_mean_logprobs",
    )
    for idx_m, r in enumerate(mcq_rows):
        if not isinstance(r, dict):
            raise RuntimeError(f"{ctx}: non-object MCQ paired record at row {idx_m} (`Astra R13-2`)!")
        missing_mk = [mk for mk in req_mcq_keys if mk not in r]
        if missing_mk:
            raise RuntimeError(f"{ctx}: row {idx_m} missing mandatory cyclic MCQ fields {missing_mk} (`Astra R13-2/R14-2`)!")
        raw_id = r["id"]
        if raw_id is None or isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            raise ValueError(f"{ctx}: missing or non-string/int item ID {raw_id!r} at row {idx_m}!")
        sid = str(raw_id).strip()
        if not sid or sid in seen_ids:
            raise ValueError(f"{ctx}: empty or duplicate MCQ item ID {sid!r} at row {idx_m}!")
        seen_ids.add(sid)

        k_v = r["k"]
        ans_v = r["orig_answer_idx"]
        r0_slot_v = r["raw_r0_pred_slot"]
        sem_pred_v = r["semantic_agg_pred"]
        r0_ok_v = r["raw_r0_correct"]
        cyc_v = r["cyclic_mean_correct"]
        sem_ok_v = r["semantic_agg_correct"]
        sem_lps_v = r["semantic_mean_logprobs"]
        if type(k_v) is not int or not (2 <= k_v <= 16) or (expected_count == 2000 and k_v != 4):
            raise RuntimeError(f"{ctx}: invalid arity k={k_v!r} on {sid!r} (`Astra R13-2/R14-2`)!")
        if type(ans_v) is not int or not (0 <= ans_v < k_v):
            raise RuntimeError(f"{ctx}: invalid orig_answer_idx={ans_v!r} outside [0, {k_v}) on {sid!r} (`Astra R13-2`)!")
        if type(r0_slot_v) is not int or not (0 <= r0_slot_v < k_v):
            raise RuntimeError(f"{ctx}: invalid raw_r0_pred_slot={r0_slot_v!r} outside [0, {k_v}) on {sid!r} (`Astra R13-2`)!")
        if type(sem_pred_v) is not int or not (0 <= sem_pred_v < k_v):
            raise RuntimeError(f"{ctx}: invalid semantic_agg_pred={sem_pred_v!r} outside [0, {k_v}) on {sid!r} (`Astra R13-2`)!")
        if (
            not isinstance(sem_lps_v, list)
            or len(sem_lps_v) != k_v
            or any(isinstance(lp_x, bool) or not isinstance(lp_x, (int, float)) or not math.isfinite(float(lp_x)) for lp_x in sem_lps_v)
        ):
            raise RuntimeError(
                f"{ctx}: invalid semantic_mean_logprobs={sem_lps_v!r} (expected {k_v} finite floats) on {sid!r} (`Astra R13-2`)!"
            )
        recomp_sem_pred = max(range(k_v), key=lambda m_idx: float(sem_lps_v[m_idx]))
        if sem_pred_v != recomp_sem_pred:
            raise RuntimeError(
                f"{ctx}: semantic_agg_pred={sem_pred_v} != argmax(semantic_mean_logprobs)={recomp_sem_pred} on {sid!r} (`Astra R13-2`)!"
            )
        if isinstance(r0_ok_v, bool) or not isinstance(r0_ok_v, (int, float)) or not math.isfinite(float(r0_ok_v)) or float(r0_ok_v) not in (0.0, 1.0):
            raise ValueError(f"{ctx}: non-binary raw_r0_correct={r0_ok_v!r} on {sid!r}!")
        if isinstance(sem_ok_v, bool) or not isinstance(sem_ok_v, (int, float)) or not math.isfinite(float(sem_ok_v)) or float(sem_ok_v) not in (0.0, 1.0):
            raise ValueError(f"{ctx}: non-binary semantic_agg_correct={sem_ok_v!r} on {sid!r}!")
        exp_r0_f = 1.0 if r0_slot_v == ans_v else 0.0
        exp_sem_f = 1.0 if sem_pred_v == ans_v else 0.0
        if float(r0_ok_v) != exp_r0_f:
            raise RuntimeError(
                f"{ctx}: raw_r0_correct={r0_ok_v} contradicts raw_r0_pred_slot={r0_slot_v} vs orig_answer_idx={ans_v} on {sid!r} (`Astra R13-2`)!"
            )
        if float(sem_ok_v) != exp_sem_f:
            raise RuntimeError(
                f"{ctx}: semantic_agg_correct={sem_ok_v} contradicts semantic_agg_pred={sem_pred_v} vs orig_answer_idx={ans_v} on {sid!r} (`Astra R13-2`)!"
            )
        if isinstance(cyc_v, bool) or not isinstance(cyc_v, (int, float)) or not math.isfinite(float(cyc_v)) or not (0.0 <= float(cyc_v) <= 1.0):
            raise RuntimeError(f"{ctx}: invalid cyclic_mean_correct={cyc_v!r} on {sid!r} (`Astra R13-2/R14-2`)!")
        rot_hits = int(round(float(cyc_v) * k_v))
        if abs(rot_hits - (float(cyc_v) * k_v)) > 1e-12:
            raise RuntimeError(
                f"{ctx}: cyclic_mean_correct={cyc_v!r} is not an exact integer multiple of 1/{k_v} on {sid!r} (`Astra R13-2/R14-2/R17-3`)!"
            )
        r0_hit_int = 1 if float(r0_ok_v) == 1.0 else 0
        if not (r0_hit_int <= rot_hits <= r0_hit_int + (k_v - 1)):
            raise RuntimeError(
                f"{ctx}: impossible cyclic_mean_correct={cyc_v!r} (rot_hits={rot_hits}/{k_v}) given rotation-0 raw_r0_correct={r0_ok_v!r} on {sid!r} (`Astra R14-2A` fail-closed)!"
            )
        max_sem_lp = max(float(lp_x) for lp_x in sem_lps_v)
        gold_sem_lp = float(sem_lps_v[ans_v])
        if rot_hits == k_v and (float(sem_ok_v) != 1.0 or gold_sem_lp < max_sem_lp - 1e-12):
            raise RuntimeError(
                f"{ctx}: impossible cyclic_mean_correct=1.0 (all {k_v}/{k_v} rotations won by gold={ans_v}) while semantic_mean_logprobs={sem_lps_v!r} favors option {sem_pred_v} on {sid!r} (`Astra R15-3A/R17-3` fail-closed)!"
            )
        if "per_rotation_pred_orig_idx" not in r:
            raise RuntimeError(
                f"{ctx}: missing mandatory `per_rotation_pred_orig_idx` on {sid!r} (`Astra R16-4` fail-closed)!"
            )
        pr_orig = r["per_rotation_pred_orig_idx"]
        if (
            not isinstance(pr_orig, list)
            or len(pr_orig) != k_v
            or any(type(px) is not int or not (0 <= px < k_v) for px in pr_orig)
        ):
            raise RuntimeError(f"{ctx}: invalid per_rotation_pred_orig_idx={pr_orig!r} on {sid!r} (`Astra R15-3A/R16-4` fail-closed)!")
        if pr_orig[0] != r0_slot_v:
            raise RuntimeError(
                f"{ctx}: per_rotation_pred_orig_idx[0]={pr_orig[0]} != raw_r0_pred_slot={r0_slot_v} on {sid!r} (`Astra R15-3A/R16-4` fail-closed)!"
            )
        if sum(1 for px in pr_orig if px == ans_v) != rot_hits:
            raise RuntimeError(
                f"{ctx}: per_rotation_pred_orig_idx={pr_orig!r} gold hit count != rot_hits={rot_hits} on {sid!r} (`Astra R15-3A/R16-4` fail-closed)!"
            )
        if abs(float(cyc_v) - (rot_hits / float(k_v))) > 1e-12:
            raise RuntimeError(
                f"{ctx}: cyclic_mean_correct={cyc_v!r} != exact {rot_hits}/{k_v} on {sid!r} (`Astra R17-3` fail-closed)!"
            )
        if len(set(pr_orig)) == 1:
            unanim_opt = int(pr_orig[0])
            unanim_lp = float(sem_lps_v[unanim_opt])
            if unanim_lp < max_sem_lp - 1e-12 or sem_pred_v != unanim_opt:
                raise RuntimeError(
                    f"{ctx}: unanimous per-rotation winner option {unanim_opt} ({pr_orig!r}) contradicts semantic_agg_pred={sem_pred_v} / semantic_mean_logprobs={sem_lps_v!r} on {sid!r} (`Astra R16-4/R17-3` fail-closed)!"
                )
        if "per_rotation_semantic_logprobs" not in r or r["per_rotation_semantic_logprobs"] is None:
            raise RuntimeError(
                f"{ctx}: missing mandatory `per_rotation_semantic_logprobs` matrix on {sid!r} (`Astra R17-3` fail-closed)!"
            )
        pr_lps = r["per_rotation_semantic_logprobs"]
        if (
            not isinstance(pr_lps, list)
            or len(pr_lps) != k_v
            or any(
                not isinstance(row_l, list)
                or len(row_l) != k_v
                or any(isinstance(v_x, bool) or not isinstance(v_x, (int, float)) or not math.isfinite(float(v_x)) for v_x in row_l)
                for row_l in pr_lps
            )
        ):
            raise RuntimeError(f"{ctx}: invalid per_rotation_semantic_logprobs matrix on {sid!r} (`Astra R16-4/R17-3` fail-closed)!")
        for rot_idx, row_l in enumerate(pr_lps):
            obs_rot_w = pr_orig[rot_idx]
            best_slot_r = max(range(k_v), key=lambda s_j: float(row_l[(s_j + rot_idx) % k_v]))
            recomp_rot_orig_w = (best_slot_r + rot_idx) % k_v
            if obs_rot_w != recomp_rot_orig_w:
                raise RuntimeError(
                    f"{ctx}: rotation {rot_idx} winner {obs_rot_w} != slot-order recomputed winner {recomp_rot_orig_w} from per_rotation_semantic_logprobs={row_l!r} on {sid!r} (`Astra R17-3` fail-closed)!"
                )
        recomp_sem_means = [
            sum(float(pr_lps[rot_idx][opt_c]) for rot_idx in range(k_v)) / float(k_v)
            for opt_c in range(k_v)
        ]
        for opt_c in range(k_v):
            if abs(recomp_sem_means[opt_c] - float(sem_lps_v[opt_c])) > 1e-12:
                raise RuntimeError(
                    f"{ctx}: semantic_mean_logprobs[{opt_c}]={sem_lps_v[opt_c]!r} != exact recomputed rotation mean {recomp_sem_means[opt_c]!r} on {sid!r} (`Astra R17-3` fail-closed)!"
                )
        recomp_matrix_sem_pred = max(range(k_v), key=lambda m_i: recomp_sem_means[m_i])
        if sem_pred_v != recomp_matrix_sem_pred:
            raise RuntimeError(
                f"{ctx}: semantic_agg_pred={sem_pred_v} != argmax(recomputed rotation means)={recomp_matrix_sem_pred} on {sid!r} (`Astra R17-3` fail-closed)!"
            )
        if rot_hits == 0 and sem_pred_v == ans_v and k_v == 2:
            raise RuntimeError(f"{ctx}: impossible 0/2 cyclic hits with semantic win on {sid!r} (`Astra R15-3A`)!")
        ans_key_by_id[sid] = (k_v, ans_v)
        raw_ids.append(sid)
        raw_r0_scores.append(float(r0_ok_v))
        cyc_scores.append(float(cyc_v))
        sem_scores.append(float(sem_ok_v))

    aligned_ids, aligned_raw = _align_and_validate_paired_vector_by_id(
        raw_ids, raw_r0_scores, reference_ids=reference_ids, expected_count=expected_count, label=f"{ctx}_raw"
    )
    _, aligned_fair = _align_and_validate_paired_vector_by_id(
        raw_ids, sem_scores, reference_ids=aligned_ids, expected_count=expected_count, label=f"{ctx}_fair"
    )

    if reference_answer_idx_holder is not None:
        if reference_answer_idx_holder[0] is None:
            reference_answer_idx_holder[0] = dict(ans_key_by_id)
        elif ans_key_by_id != reference_answer_idx_holder[0]:
            ref_ak = reference_answer_idx_holder[0]
            diff_mid = next((mk for mk in sorted(ans_key_by_id) if ans_key_by_id.get(mk) != ref_ak.get(mk)), "unknown")
            raise RuntimeError(
                f"{ctx}: cross-arm MMLU (k, orig_answer_idx) mismatch on {diff_mid!r}: got {ans_key_by_id.get(diff_mid)!r} != {ref_ak.get(diff_mid)!r} (`Astra R13-2` fail-closed)!"
            )

    computed_mcq_key_sha = _canonical_hash({sid: [kv, av] for sid, (kv, av) in ans_key_by_id.items()})
    if (
        expected_count == 2000
        and CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256 is not None
        and computed_mcq_key_sha != CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256
    ):
        raise RuntimeError(
            f"{ctx}: MMLU-Strat2000 answer-key SHA-256 ({computed_mcq_key_sha}) != pinned canonical digest "
            f"({CANONICAL_MMLU_STRAT2000_ANSWER_KEY_SHA256}; `Astra R14-2B` fail-closed)!"
        )

    raw_mean = sum(aligned_raw) / float(expected_count)
    cyc_mean = sum(cyc_scores) / float(expected_count)
    fair_mean = sum(aligned_fair) / float(expected_count)
    am_ts = am_doc.get("three_scores_summary")
    if not isinstance(am_ts, dict):
        raise RuntimeError(f"{ctx}: audit_metrics missing mandatory `three_scores_summary` (`Astra R13-2`)!")
    obs_ts_raw = _require_finite_float_in(am_ts, "mmlu_raw_r0_acc", 0.0, 1.0, f"{ctx} three_scores_summary")
    obs_ts_fair = _require_finite_float_in(am_ts, "mmlu_contract_fair_semantic_acc", 0.0, 1.0, f"{ctx} three_scores_summary")
    am_lbl = "Orig audit_metrics" if expected_run_id.startswith("orig_") else "audit_metrics"
    mmlu_lbl = "Orig MMLU" if expected_run_id.startswith("orig_") else "MMLU"
    if abs(raw_mean - obs_ts_raw) > 1e-6:
        raise RuntimeError(
            f"{ctx}: {mmlu_lbl} raw paired records ({raw_mean:.6f}) contradict {am_lbl} three_scores_summary ({obs_ts_raw:.6f}; `Astra R12-6/R13-2`)!"
        )
    if abs(fair_mean - obs_ts_fair) > 1e-6:
        raise RuntimeError(
            f"{ctx}: {mmlu_lbl} fair paired records ({fair_mean:.6f}) contradict {am_lbl} three_scores_summary ({obs_ts_fair:.6f}; `Astra R12-6/R13-2`)!"
        )

    mcq_gate = ((am_doc.get("gates") or {}).get("mcq_cyclic_counterbalancing_1d") or {}).get("mmlu_strat2000")
    if not isinstance(mcq_gate, dict):
        raise RuntimeError(
            f"{ctx}: audit_metrics missing mandatory `gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000` (`Astra R13-2`)!"
        )
    _require_exact_int(mcq_gate, "n_items", expected_count, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000")
    obs_g_raw = _require_finite_float_in(
        mcq_gate, "raw_r0_accuracy", 0.0, 1.0, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000"
    )
    obs_g_fair = _require_finite_float_in(
        mcq_gate, "semantic_agg_accuracy", 0.0, 1.0, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000"
    )
    if abs(raw_mean - obs_g_raw) > 1e-6:
        raise RuntimeError(
            f"{ctx}: MMLU raw paired records ({raw_mean:.6f}) contradict gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.raw_r0_accuracy ({obs_g_raw:.6f}; `Astra R13-2`)!"
        )
    if abs(fair_mean - obs_g_fair) > 1e-6:
        raise RuntimeError(
            f"{ctx}: MMLU fair paired records ({fair_mean:.6f}) contradict gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.semantic_agg_accuracy ({obs_g_fair:.6f}; `Astra R13-2`)!"
        )
    obs_g_cyc = _require_finite_float_in(
        mcq_gate, "cyclic_mean_accuracy", 0.0, 1.0, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000"
    )
    if abs(cyc_mean - obs_g_cyc) > 1e-6:
        raise RuntimeError(
            f"{ctx}: MMLU cyclic paired records ({cyc_mean:.6f}) contradict gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.cyclic_mean_accuracy ({obs_g_cyc:.6f}; `Astra R14-2`)!"
        )
    if "cyclic_minus_raw_diff" in mcq_gate:
        obs_c_diff = _require_finite_float_in(
            mcq_gate, "cyclic_minus_raw_diff", -1.0, 1.0, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000"
        )
        if abs((cyc_mean - raw_mean) - obs_c_diff) > 1e-6:
            raise RuntimeError(
                f"{ctx}: gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.cyclic_minus_raw_diff={obs_c_diff:.6f} != {cyc_mean - raw_mean:.6f} (`Astra R14-2`)!"
            )
    if "semantic_minus_raw_diff" in mcq_gate:
        obs_s_diff = _require_finite_float_in(
            mcq_gate, "semantic_minus_raw_diff", -1.0, 1.0, f"{ctx} gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000"
        )
        if abs((fair_mean - raw_mean) - obs_s_diff) > 1e-6:
            raise RuntimeError(
                f"{ctx}: gates.mcq_cyclic_counterbalancing_1d.mmlu_strat2000.semantic_minus_raw_diff={obs_s_diff:.6f} != {fair_mean - raw_mean:.6f} (`Astra R14-2`)!"
            )
    gate_ak_sha = _require_hex64_sha256(mcq_gate.get("answer_key_sha256"), f"{ctx} mcq_gate.answer_key_sha256 (`Astra R15-3A`)")
    if gate_ak_sha != computed_mcq_key_sha:
        raise RuntimeError(
            f"{ctx}: mcq_gate.answer_key_sha256={gate_ak_sha} contradicts paired MMLU answer-key digest {computed_mcq_key_sha} (`Astra R14-2B/R15-3A`)!"
        )
    return aligned_ids, aligned_raw, aligned_fair


CANONICAL_HUMANEVAL_PLUS_IDS: Set[str] = {f"HumanEval/{i}" for i in range(164)}
FROZEN_CODE_TAXONOMY_LABELS: Set[str] = {
    "pass",
    "AssertionError",
    "SyntaxError",
    "IndentationError",
    "Timeout",
    "placeholder_stub",
    "other_runtime_error",
}
ALL_PLAIN_HUMANEVAL_GRID_CELLS: Tuple[str, ...] = (
    "plain_fewshot__offline_default_stops__literal_strict",
    "plain_fewshot__no_early_stops__literal_strict",
    "plain_fewshot__offline_default_stops__fence_ast_fair",
    "plain_fewshot__no_early_stops__fence_ast_fair",
)


def verify_code_grid_paired_and_audit_metrics_strict(
    code_paired_doc: Any,
    am_doc: Any,
    *,
    expected_run_id: str,
    reference_ids: Optional[Sequence[str]] = None,
    ctx: str = "Code grid",
) -> Tuple[List[str], List[float], List[float]]:
    """
    Shared strict `HumanEval+` Gate-1E paired & summary/taxonomy validator across `phase_step2_analyze`,
    pre-CAS & post-CAS `phase_step2_extension_31004`, and `phase_step2_shard` (`Astra R15-3B` & `Astra R17-4` fail-closed):
      - Validates ALL FOUR registered `plain_fewshot` grid cells (`{offline_default_stops, no_early_stops} x {literal_strict, fence_ast_fair}`),
      - Requires canonical 164 `HumanEval/0..HumanEval/163` item IDs, mandatory `n_items == 164`, binary `{0.0, 1.0}` scores,
        and `exclusive_taxonomy_counts` strictly restricted to `FROZEN_CODE_TAXONOMY_LABELS` summing to `164` with `'pass'` == hit count,
      - Enforces exact cross-cell stop-truncation deduplication parity (`diff_items <= offline_stop_hits`; when `offline_stop_hits == 0`,
        `offline_default_stops` and `no_early_stops` MUST match item-by-item and in taxonomy counts!).
    """
    if not isinstance(code_paired_doc, dict) or not isinstance(code_paired_doc.get("humaneval_plus"), dict):
        raise RuntimeError(f"{ctx}: invalid or missing `humaneval_plus` in audit_code_grid_paired_{expected_run_id}.json (`Astra R15-3B`)!")
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: invalid or mismatched run_id in audit_metrics_{expected_run_id}.json (`Astra R15-3B`)!")
    he_paired = code_paired_doc["humaneval_plus"]
    raw_ck = "plain_fewshot__offline_default_stops__literal_strict"
    nostop_lit_ck = "plain_fewshot__no_early_stops__literal_strict"
    off_fair_ck = "plain_fewshot__offline_default_stops__fence_ast_fair"
    fair_ck = "plain_fewshot__no_early_stops__fence_ast_fair"
    for req_ck in ALL_PLAIN_HUMANEVAL_GRID_CELLS:
        if not isinstance(he_paired.get(req_ck), dict):
            raise RuntimeError(
                f"{ctx}: missing mandatory HumanEval+ plain grid cell {req_ck!r} in audit_code_grid_paired_{expected_run_id}.json (`Astra R15-3B/R17-4` fail-closed)!"
            )
    raw_ids_in = he_paired[raw_ck].get("item_ids") or ()
    if {str(x).strip() for x in raw_ids_in} != CANONICAL_HUMANEVAL_PLUS_IDS:
        raise RuntimeError(f"{ctx}: non-canonical HumanEval+ item IDs in {expected_run_id} (`Astra R15-3B` fail-closed)!")
    aligned_ids, aligned_raw = _align_and_validate_paired_vector_by_id(
        raw_ids_in,
        he_paired[raw_ck].get("per_item_scores") or (),
        reference_ids=reference_ids,
        expected_count=164,
        label=f"{ctx}_he_raw",
    )
    aligned_vecs: Dict[str, List[float]] = {raw_ck: aligned_raw}
    for ck_other in (nostop_lit_ck, off_fair_ck, fair_ck):
        _, vec_o = _align_and_validate_paired_vector_by_id(
            he_paired[ck_other].get("item_ids") or (),
            he_paired[ck_other].get("per_item_scores") or (),
            reference_ids=aligned_ids,
            expected_count=164,
            label=f"{ctx}_{ck_other}",
        )
        aligned_vecs[ck_other] = vec_o
    for ck_v, vec_c in aligned_vecs.items():
        if any(v not in (0.0, 1.0) for v in vec_c):
            raise RuntimeError(f"{ctx}: non-binary HumanEval+ {ck_v} per_item_scores in {expected_run_id} (`Astra R15-3B/R17-4` fail-closed)!")
    cg_he = ((am_doc.get("gates") or {}).get("code_contract_grid_1e") or {}).get("humaneval_plus")
    if not isinstance(cg_he, dict):
        raise RuntimeError(f"{ctx}: audit_metrics_{expected_run_id}.json missing `gates.code_contract_grid_1e.humaneval_plus` (`Astra R15-3B`)!")
    am_lbl = "Orig audit_metrics" if expected_run_id.startswith("orig_") else "audit_metrics"
    stop_hits_by_cell: Dict[str, int] = {}
    tax_by_cell: Dict[str, Dict[str, int]] = {}
    for ck_name in ALL_PLAIN_HUMANEVAL_GRID_CELLS:
        vec_chk = aligned_vecs[ck_name]
        cell_lbl = f"{ctx} HumanEval+ {ck_name}"
        c_obj = cg_he.get(ck_name)
        if not isinstance(c_obj, dict):
            raise RuntimeError(f"{cell_lbl} missing cell {ck_name!r} in {am_lbl} (`Astra R15-3B/R17-4` fail-closed)!")
        _require_exact_int(c_obj, "n_items", 164, cell_lbl)
        exp_acc = _require_finite_float_in(c_obj, "accuracy", 0.0, 1.0, cell_lbl)
        hit_cnt = int(round(sum(vec_chk)))
        if abs((hit_cnt / 164.0) - exp_acc) > 1e-6:
            raise RuntimeError(f"{cell_lbl} paired records ({hit_cnt / 164.0:.6f}) contradict {am_lbl} ({exp_acc:.6f}; `Astra R12-6/R15-3B/R17-4`)!")
        obs_stop_rate = _require_finite_float_in(c_obj, "offline_stop_hit_rate", 0.0, 1.0, cell_lbl)
        sh_int = int(round(obs_stop_rate * 164.0))
        if abs((sh_int / 164.0) - obs_stop_rate) > 1e-6:
            raise RuntimeError(f"{cell_lbl} offline_stop_hit_rate={obs_stop_rate!r} is not an exact integer multiple of 1/164 (`Astra R17-4` fail-closed)!")
        if "stop_hit_count" in c_obj and c_obj["stop_hit_count"] is not None:
            _require_exact_int(c_obj, "stop_hit_count", sh_int, cell_lbl)
        if "__no_early_stops__" in ck_name and sh_int != 0:
            raise RuntimeError(f"{cell_lbl} no_early_stops cell cannot report non-zero offline_stop_hit_rate={obs_stop_rate!r} (`Astra R17-4` fail-closed)!")
        stop_hits_by_cell[ck_name] = sh_int
        if "stop_hit_item_ids" not in c_obj or c_obj["stop_hit_item_ids"] is None:
            raise RuntimeError(
                f"{cell_lbl} missing mandatory `stop_hit_item_ids` list (zero hits must be explicit `[]`; `Astra R19-2 / Opus P2-3` fail-closed)!"
            )
        raw_sh_ids = c_obj["stop_hit_item_ids"]
        if (
            not isinstance(raw_sh_ids, list)
            or len(raw_sh_ids) != sh_int
            or any(type(x) is not str or not x.strip() for x in raw_sh_ids)
            or len(set(raw_sh_ids)) != len(raw_sh_ids)
            or raw_sh_ids != sorted(raw_sh_ids)
            or not set(raw_sh_ids).issubset(set(aligned_ids))
        ):
            raise RuntimeError(
                f"{cell_lbl} invalid `stop_hit_item_ids`={raw_sh_ids!r} vs stop_hit_count={sh_int} (`Astra R18-2/R19-2` fail-closed)!"
            )
        tax_obj = c_obj.get("exclusive_taxonomy_counts")
        if not isinstance(tax_obj, dict) or len(tax_obj) == 0:
            raise RuntimeError(
                f"{cell_lbl} missing mandatory `exclusive_taxonomy_counts` in {am_lbl} (`Astra R15-3B` fail-closed)!"
            )
        if "passed" in tax_obj:
            raise RuntimeError(
                f"{cell_lbl} exclusive_taxonomy_counts uses non-canonical label 'passed' instead of frozen classify_code_error label 'pass' (`Opus R16-2` fail-closed)!"
            )
        tax_tot = 0
        norm_tax: Dict[str, int] = {}
        for tk, tv in tax_obj.items():
            if type(tk) is not str or tk not in FROZEN_CODE_TAXONOMY_LABELS or type(tv) is not int or tv < 0:
                raise RuntimeError(f"{cell_lbl} invalid or unregistered taxonomy count {tk!r}={tv!r} (`Astra R15-3B/R17-4` fail-closed)!")
            tax_tot += tv
            if tv > 0:
                norm_tax[tk] = tv
        if tax_tot != 164:
            raise RuntimeError(
                f"{cell_lbl} exclusive_taxonomy_counts total={tax_tot} != 164 (`Astra R15-3B` fail-closed)!"
            )
        tax_pass = int(tax_obj.get("pass", 0))
        if tax_pass != hit_cnt:
            raise RuntimeError(
                f"{cell_lbl} paired pass count ({hit_cnt}) contradicts exclusive_taxonomy_counts['pass'] ({tax_pass}; `Astra R15-3B / Opus R16-2` fail-closed)!"
            )
        tax_by_cell[ck_name] = norm_tax
    if stop_hits_by_cell[raw_ck] != stop_hits_by_cell[off_fair_ck]:
        raise RuntimeError(
            f"{ctx}: inconsistent offline stop_hit_count across literal_strict ({stop_hits_by_cell[raw_ck]}) vs fence_ast_fair ({stop_hits_by_cell[off_fair_ck]}) on {expected_run_id} (`Astra R17-4` fail-closed)!"
        )
    off_sh = stop_hits_by_cell[raw_ck]
    raw_sh_list = cg_he[raw_ck]["stop_hit_item_ids"]
    fair_sh_list = cg_he[off_fair_ck]["stop_hit_item_ids"]
    if list(raw_sh_list) != list(fair_sh_list):
        raise RuntimeError(
            f"{ctx}: inconsistent `stop_hit_item_ids` across literal_strict vs fence_ast_fair on {expected_run_id} (`Astra R18-2/R19-2` fail-closed)!"
        )
    lit_diff_ids = {
        aligned_ids[i]
        for i, (a_v, b_v) in enumerate(zip(aligned_vecs[raw_ck], aligned_vecs[nostop_lit_ck]))
        if a_v != b_v
    }
    fair_diff_ids = {
        aligned_ids[i]
        for i, (a_v, b_v) in enumerate(zip(aligned_vecs[off_fair_ck], aligned_vecs[fair_ck]))
        if a_v != b_v
    }
    union_diff_ids = lit_diff_ids | fair_diff_ids
    if len(union_diff_ids) > off_sh:
        raise RuntimeError(
            f"{ctx}: HumanEval+ cross-mode union of differing items ({len(union_diff_ids)}: {sorted(union_diff_ids)[:5]}) > offline_stop_hits={off_sh} "
            f"(literal_diff={len(lit_diff_ids)}, fair_diff={len(fair_diff_ids)}) on {expected_run_id} (`Astra R18-2` fail-closed)!"
        )
    if not union_diff_ids.issubset(set(raw_sh_list)):
        raise RuntimeError(
            f"{ctx}: HumanEval+ differing items {sorted(union_diff_ids - set(raw_sh_list))[:5]} lie outside `stop_hit_item_ids` on {expected_run_id} (`Astra R18-2/R19-2` fail-closed)!"
        )
    for off_k, ns_k, ext_lbl in (
        (raw_ck, nostop_lit_ck, "literal_strict"),
        (off_fair_ck, fair_ck, "fence_ast_fair"),
    ):
        diff_items = sum(1 for a_v, b_v in zip(aligned_vecs[off_k], aligned_vecs[ns_k]) if a_v != b_v)
        if diff_items > off_sh:
            raise RuntimeError(
                f"{ctx}: HumanEval+ {ext_lbl} offline_default_stops vs no_early_stops differ on {diff_items} items > offline_stop_hits={off_sh} on {expected_run_id} (`Astra R17-4` fail-closed)!"
            )
        if off_sh == 0 and tax_by_cell[off_k] != tax_by_cell[ns_k]:
            raise RuntimeError(
                f"{ctx}: HumanEval+ {ext_lbl} taxonomy counts differ ({tax_by_cell[off_k]} != {tax_by_cell[ns_k]}) despite zero offline stop hits on {expected_run_id} (`Astra R17-4` fail-closed)!"
            )
    return aligned_ids, aligned_vecs[raw_ck], aligned_vecs[fair_ck]


def compute_heldout1600_normalized_gold_map_sha256(ha_rows: Sequence[Dict[str, Any]]) -> str:
    """Compute canonical normalized-gold map SHA-256 directly from authenticated `math_heldout_1600_answers.jsonl` rows (`Astra R15-1`)."""
    gmap: Dict[str, str] = {}
    for idx_a, r_a in enumerate(ha_rows):
        if not isinstance(r_a, dict):
            raise RuntimeError(f"Non-object Heldout answer row at {idx_a} (`Astra R15-1`)!")
        aid = r_a.get("id")
        raw_ans = r_a.get("answer")
        if type(aid) is not str or not aid.strip() or type(raw_ans) is not str or not raw_ans.strip():
            raise RuntimeError(f"Invalid Heldout answer row at {idx_a}: {r_a!r} (`Astra R15-1`)!")
        norm_ans = normalize_math_answer(raw_ans.strip())
        if norm_ans is None or not str(norm_ans).strip():
            raise RuntimeError(f"Unnormalizable Heldout gold answer on {aid!r}: {raw_ans!r} (`Astra R15-1`)!")
        gmap[aid.strip()] = str(norm_ans)
    if len(gmap) != 1600:
        raise RuntimeError(f"Expected 1600 unique Heldout gold answers, got {len(gmap)} (`Astra R15-1`)!")
    return _canonical_hash(gmap)


def verify_heldout1600_paired_and_audit_metrics_strict(
    h_doc: Any,
    am_doc: Any,
    *,
    expected_run_id: str,
    expected_q_sha: str,
    expected_a_sha: str,
    expected_gold_map_sha: str,
    reference_ids: Optional[Sequence[str]],
    ctx: str,
) -> Tuple[List[str], List[float]]:
    """
    Shared strict `MATH-Heldout-1600` paired & summary validator across `phase_step2_analyze`,
    pre-CAS & post-CAS `phase_step2_extension_31004`, and in-shard `W_lambda` (`Astra R15-1` fail-closed):
      - Reconciles `questions_sha256`, `answers_sha256`, AND normalized `gold_map_sha256` against authenticated answer file,
      - Reconciles `first_answer_accuracy`, `full_output_accuracy`, `self_terminated_accuracy`, `natural_eos_before_next_question_rate`,
        `continued_into_new_question_rate`, `final_natural_eos_rate`, `cap_exhaustion_rate`, and student `eos_id_set`,
      - Rejects impossible `full_output_accuracy != first_answer_accuracy` when `continued_into_new_question_rate == 0`!
    """
    if not isinstance(h_doc, dict) or str(h_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(
            f"{ctx}: embedded run_id mismatch in audit_heldout1600_paired_{expected_run_id}.json "
            f"(got {h_doc.get('run_id') if isinstance(h_doc, dict) else type(h_doc).__name__!r} != {expected_run_id!r})!"
        )
    aligned_ids, vec = _align_and_validate_paired_vector_by_id(
        h_doc.get("ids") or (),
        h_doc.get("fair_first_answer_correct") or (),
        reference_ids=reference_ids,
        expected_count=1600,
        label=ctx,
    )
    if any(v not in (0.0, 1.0) for v in vec):
        raise RuntimeError(f"{ctx}: non-binary Heldout fair_first_answer_correct on {expected_run_id} (`Astra R15-1`)!")
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: invalid audit_metrics_{expected_run_id}.json (`Astra R15-1`)!")
    mh_gate = (am_doc.get("gates") or {}).get("math_heldout_1600")
    if not isinstance(mh_gate, dict):
        raise RuntimeError(f"{ctx}: missing mandatory `gates.math_heldout_1600` in audit_metrics_{expected_run_id}.json!")
    am_q_sha = _require_hex64_sha256(mh_gate.get("questions_sha256"), f"{ctx} audit_metrics Heldout questions_sha256")
    am_a_sha = _require_hex64_sha256(mh_gate.get("answers_sha256"), f"{ctx} audit_metrics Heldout answers_sha256")
    hp_q_sha = _require_hex64_sha256(h_doc.get("questions_sha256"), f"{ctx} paired Heldout questions_sha256")
    hp_a_sha = _require_hex64_sha256(h_doc.get("answers_sha256"), f"{ctx} paired Heldout answers_sha256")
    if hp_q_sha != am_q_sha:
        raise RuntimeError(f"{ctx}: paired Heldout questions_sha256 contradicts audit_metrics_{expected_run_id}.json!")
    if hp_a_sha != am_a_sha:
        raise RuntimeError(f"{ctx}: paired Heldout answers_sha256 contradicts audit_metrics_{expected_run_id}.json!")
    if am_q_sha != expected_q_sha or am_a_sha != expected_a_sha:
        raise RuntimeError(
            f"{ctx}: contradictory MATH-Heldout-1600 corpus SHA-256 ({am_q_sha[:12]}/{am_a_sha[:12]} != {expected_q_sha[:12]}/{expected_a_sha[:12]})!"
        )

    hp_g_sha = _require_hex64_sha256(h_doc.get("gold_map_sha256"), f"{ctx} paired Heldout gold_map_sha256 (`Astra R15-1`)")
    if hp_g_sha != expected_gold_map_sha:
        raise RuntimeError(
            f"{ctx}: paired Heldout gold_map_sha256 ({hp_g_sha}) != authenticated answer-file gold digest ({expected_gold_map_sha}; `Astra R15-1` fail-closed)!"
        )
    if "gold_map_sha256" in mh_gate:
        if _require_hex64_sha256(mh_gate.get("gold_map_sha256"), f"{ctx} mh_gate.gold_map_sha256") != expected_gold_map_sha:
            raise RuntimeError(f"{ctx}: mh_gate.gold_map_sha256 != authenticated gold digest (`Astra R15-1` fail-closed)!")

    h_gate_obj = mh_gate.get("contract_fair_concise_boxed_eos_only")
    if not isinstance(h_gate_obj, dict) or h_gate_obj.get("first_answer_accuracy") is None:
        raise RuntimeError(f"{ctx}: missing mandatory Heldout summary accuracy in audit_metrics_{expected_run_id}.json!")
    fg_g_sha = _require_hex64_sha256(
        h_gate_obj.get("gold_map_sha256"), f"{ctx} Heldout contract_fair gold_map_sha256 (`Astra R15-1`)"
    )
    if fg_g_sha != expected_gold_map_sha:
        raise RuntimeError(
            f"{ctx}: Heldout contract_fair gold_map_sha256 ({fg_g_sha}) != authenticated answer-file gold digest ({expected_gold_map_sha}; `Astra R15-1` fail-closed)!"
        )
    exp_h_eos = [100257] if "olmo2" in expected_run_id.lower() else [151643]
    p0_gate_obj = mh_gate.get("plain_4shot_eos_only")
    if not isinstance(p0_gate_obj, dict):
        raise RuntimeError(
            f"{ctx}: missing mandatory `gates.math_heldout_1600.plain_4shot_eos_only` in audit_metrics_{expected_run_id}.json (`Astra R16-3` fail-closed)!"
        )
    p0_g_sha = _require_hex64_sha256(
        p0_gate_obj.get("gold_map_sha256"), f"{ctx} Heldout plain_4shot gold_map_sha256 (`Astra R15-1/R16-3`)"
    )
    if p0_g_sha != expected_gold_map_sha:
        raise RuntimeError(
            f"{ctx}: Heldout plain_4shot gold_map_sha256 ({p0_g_sha}) != authenticated answer-file gold digest ({expected_gold_map_sha}; `Astra R15-1/R16-3` fail-closed)!"
        )
    _require_exact_int(p0_gate_obj, "n_items", 1600, f"{ctx} Heldout plain_4shot (`Astra R16-3`)")
    p0_eos_raw = p0_gate_obj.get("eos_id_set")
    if not isinstance(p0_eos_raw, list) or any(type(x) is not int for x in p0_eos_raw) or p0_eos_raw != exp_h_eos:
        raise RuntimeError(
            f"{ctx}: Heldout plain_4shot eos_id_set={p0_eos_raw!r} != exact integer {exp_h_eos} on {expected_run_id} (`Astra R16-3/R17 §8` fail-closed)!"
        )
    p0_fa_acc = _require_finite_float_in(p0_gate_obj, "first_answer_accuracy", 0.0, 1.0, f"{ctx} Heldout plain_4shot (`Astra R17 §8`)")
    if "p0_first_answer_correct" in h_doc and h_doc["p0_first_answer_correct"] is not None:
        _, p0_h_vec = _align_and_validate_paired_vector_by_id(
            h_doc.get("ids") or (), h_doc.get("p0_first_answer_correct") or (), reference_ids=aligned_ids, expected_count=1600, label=f"{ctx}_p0"
        )
        if any(v not in (0.0, 1.0) for v in p0_h_vec) or abs((sum(p0_h_vec) / 1600.0) - p0_fa_acc) > 1e-6:
            raise RuntimeError(f"{ctx}: Heldout p0_first_answer_correct vector contradicts plain_4shot summary on {expected_run_id} (`Astra R17 §8`)!")

    h_eos_raw = h_gate_obj.get("eos_id_set")
    if not isinstance(h_eos_raw, list) or any(type(x) is not int for x in h_eos_raw) or h_eos_raw != exp_h_eos:
        raise RuntimeError(
            f"{ctx}: Heldout contract_fair eos_id_set={h_eos_raw!r} != exact integer {exp_h_eos} on {expected_run_id} (`Astra R15-2A/R16-3/R17 §8` fail-closed)!"
        )
    _require_exact_int(h_gate_obj, "n_items", 1600, f"{ctx} Heldout contract_fair (`Astra R16-3`)")

    h_gate_acc = _require_finite_float_in(h_gate_obj, "first_answer_accuracy", 0.0, 1.0, f"{ctx} Heldout summary")
    if abs((sum(vec) / 1600.0) - h_gate_acc) > 1e-6:
        raise RuntimeError(
            f"{ctx}: Heldout paired mean ({sum(vec)/1600.0:.6f}) contradicts audit_metrics_{expected_run_id}.json ({h_gate_acc:.6f})!"
        )
    if "fair_self_terminated_correct" not in h_doc:
        raise RuntimeError(f"{ctx}: missing mandatory `fair_self_terminated_correct` in audit_heldout1600_paired_{expected_run_id}.json!")
    if "fair_natural_eos_before_next_question" not in h_doc:
        raise RuntimeError(f"{ctx}: missing mandatory `fair_natural_eos_before_next_question` in audit_heldout1600_paired_{expected_run_id}.json (`Astra R9-5`)!")
    _, st_h_vec = _align_and_validate_paired_vector_by_id(
        h_doc.get("ids") or (),
        h_doc.get("fair_self_terminated_correct") or (),
        reference_ids=aligned_ids,
        expected_count=1600,
        label=f"{ctx}_selfterm",
    )
    raw_h_nat = h_doc.get("fair_natural_eos_before_next_question")
    if not isinstance(raw_h_nat, list) or len(raw_h_nat) != 1600:
        raise ValueError(f"{ctx}: invalid fair_natural_eos_before_next_question length!")
    nat_h_num: List[float] = []
    for ne_h in raw_h_nat:
        if isinstance(ne_h, bool):
            nat_h_num.append(1.0 if ne_h else 0.0)
        elif isinstance(ne_h, (int, float)) and math.isfinite(float(ne_h)) and float(ne_h) in (0.0, 1.0):
            nat_h_num.append(float(ne_h))
        else:
            raise ValueError(f"{ctx}: invalid Heldout natural_eos value {ne_h!r}!")
    _, nat_h_vec = _align_and_validate_paired_vector_by_id(
        h_doc.get("ids") or (), nat_h_num, reference_ids=aligned_ids, expected_count=1600, label=f"{ctx}_nateos"
    )
    for idx_h, (fa_h, ne_hv, st_h) in enumerate(zip(vec, nat_h_vec, st_h_vec)):
        if st_h > fa_h:
            raise ValueError(
                f"{ctx}: impossible Heldout self-termination score on item {aligned_ids[idx_h]!r}: "
                f"fair_self_terminated_correct={st_h} > fair_first_answer_correct={fa_h}!"
            )
        exp_h_st = 1.0 if (fa_h == 1.0 and ne_hv == 1.0) else 0.0
        if st_h != exp_h_st:
            raise ValueError(
                f"{ctx}: contradictory Heldout termination conjunction on {aligned_ids[idx_h]!r}: "
                f"self_term={st_h} != (first_ans={fa_h} AND nat_eos={ne_hv})!"
            )
    h_st_acc = _require_finite_float_in(h_gate_obj, "self_terminated_accuracy", 0.0, 1.0, f"{ctx} Heldout self_term")
    if abs((sum(st_h_vec) / 1600.0) - h_st_acc) > 1e-6:
        raise RuntimeError(f"{ctx}: Heldout paired self_terminated mean contradicts audit_metrics_{expected_run_id}.json (`Astra R9-5`)!")
    h_nat_acc = _require_finite_float_in(
        h_gate_obj, "natural_eos_before_next_question_rate", 0.0, 1.0, f"{ctx} Heldout natural_eos_rate"
    )
    if abs((sum(nat_h_vec) / 1600.0) - h_nat_acc) > 1e-6:
        raise RuntimeError(f"{ctx}: Heldout paired natural_eos mean contradicts audit_metrics_{expected_run_id}.json (`Astra R9-5`)!")

    h_full_acc = _require_finite_float_in(h_gate_obj, "full_output_accuracy", 0.0, 1.0, f"{ctx} Heldout full_output_accuracy (`Astra R15-1`)")
    h_cont_rate = _require_finite_float_in(
        h_gate_obj, "continued_into_new_question_rate", 0.0, 1.0, f"{ctx} Heldout continued_into_new_question_rate (`Astra R15-1`)"
    )
    h_fn_rate = _require_finite_float_in(
        h_gate_obj, "final_natural_eos_rate", 0.0, 1.0, f"{ctx} Heldout final_natural_eos_rate (`Astra R15-1`)"
    )
    h_cap_rate = _require_finite_float_in(
        h_gate_obj, "cap_exhaustion_rate", 0.0, 1.0, f"{ctx} Heldout cap_exhaustion_rate (`Astra R15-1`)"
    )
    if abs((h_fn_rate + h_cap_rate) - 1.0) > 1e-6:
        raise RuntimeError(f"{ctx}: Heldout final_natural_eos_rate + cap_exhaustion_rate != 1.0 on {expected_run_id} (`Astra R15-1`)!")
    if h_nat_acc > h_fn_rate + 1e-6 or (h_nat_acc + h_cont_rate) > 1.0 + 1e-6 or h_fn_rate > (h_nat_acc + h_cont_rate) + 1e-6:
        raise RuntimeError(f"{ctx}: Heldout natural_eos/continuation rate contradiction on {expected_run_id} (`Astra R15-1/R16-3`)!")
    if h_st_acc > h_full_acc + 1e-6 or h_st_acc > h_gate_acc + 1e-6:
        raise RuntimeError(
            f"{ctx}: Heldout self_terminated_accuracy ({h_st_acc:.6f}) exceeds full_output_accuracy ({h_full_acc:.6f}) or first_answer_accuracy ({h_gate_acc:.6f}) on {expected_run_id} (`Astra R16-3` fail-closed)!"
        )
    if abs(h_full_acc - h_gate_acc) > h_cont_rate + 1e-6:
        raise RuntimeError(
            f"{ctx}: Heldout full_output_accuracy ({h_full_acc:.6f}) vs first_answer_accuracy ({h_gate_acc:.6f}) exceeds continued_into_new_question_rate ({h_cont_rate:.6f}) on {expected_run_id} (`Astra R15-1` fail-closed)!"
        )
    if "fair_full_output_correct" not in h_doc or "fair_continued_into_new_question" not in h_doc:
        raise RuntimeError(
            f"{ctx}: missing mandatory `fair_full_output_correct` or `fair_continued_into_new_question` vector on {expected_run_id} (`Astra R15-1/R16-3` fail-closed)!"
        )
    _, full_h_vec = _align_and_validate_paired_vector_by_id(
        h_doc.get("ids") or (), h_doc.get("fair_full_output_correct") or (), reference_ids=aligned_ids, expected_count=1600, label=f"{ctx}_full"
    )
    if any(v not in (0.0, 1.0) for v in full_h_vec):
        raise RuntimeError(f"{ctx}: non-binary Heldout fair_full_output_correct on {expected_run_id} (`Astra R16-3`)!")
    raw_cont_h = h_doc.get("fair_continued_into_new_question")
    if not isinstance(raw_cont_h, list) or len(raw_cont_h) != 1600 or any(type(cx) is not bool for cx in raw_cont_h):
        raise RuntimeError(f"{ctx}: invalid boolean fair_continued_into_new_question vector on {expected_run_id} (`Astra R15-1/R16-3`)!")
    _, cont_h_vec = _align_and_validate_paired_vector_by_id(
        h_doc.get("ids") or (), [1.0 if cx else 0.0 for cx in raw_cont_h], reference_ids=aligned_ids, expected_count=1600, label=f"{ctx}_cont"
    )
    if abs((sum(full_h_vec) / 1600.0) - h_full_acc) > 1e-6 or abs((sum(cont_h_vec) / 1600.0) - h_cont_rate) > 1e-6:
        raise RuntimeError(f"{ctx}: Heldout paired full/continuation vector contradicts summary on {expected_run_id} (`Astra R15-1/R16-3`)!")
    for idx_fc, (fa_fc, fu_fc, cn_fc, ne_fc, st_fc) in enumerate(zip(vec, full_h_vec, cont_h_vec, nat_h_vec, st_h_vec)):
        if cn_fc == 0.0 and fu_fc != fa_fc:
            raise RuntimeError(
                f"{ctx}: Heldout item {aligned_ids[idx_fc]!r} has full_output_correct={fu_fc} != first_answer_correct={fa_fc} without continuation (`Astra R15-1/R16-3` fail-closed)!"
            )
        if st_fc == 1.0 and (fu_fc != 1.0 or cn_fc != 0.0):
            raise RuntimeError(
                f"{ctx}: Heldout item {aligned_ids[idx_fc]!r} has self_terminated_correct=1.0 with full_output_correct={fu_fc}, continued={cn_fc} (`Astra R16-3` fail-closed)!"
            )
        if cn_fc == 1.0 and ne_fc == 1.0:
            raise RuntimeError(
                f"{ctx}: Heldout item {aligned_ids[idx_fc]!r} claims both natural_eos_before_next_question and continuation (`Astra R15-1/R16-3` fail-closed)!"
            )
    return aligned_ids, vec


def _verify_five_bucket_position_kl_gate_strict(
    am_doc: Any,
    *,
    expected_run_id: str,
    is_zero_dose: bool = False,
    require_split_half: bool = False,
    ctx: str = "5-bucket KL",
) -> Dict[str, Any]:
    """
    Shared strict 5-bucket KL mass, split-half, and physical zero-dose validator across ALL KL-bearing Step-2 arms
    (`K_bare`, `K_chat`, `R`, `N`, `T`, `P`, `E`, `OLMo-2`, `W_lambda`, and `doselam*`; `Astra R15-7A/7B` fail-closed).
    """
    if not isinstance(am_doc, dict) or str(am_doc.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: invalid audit_metrics_{expected_run_id}.json (`Astra R15-7`)!")
    fb = (am_doc.get("gates") or {}).get("five_bucket_position_kl_1c")
    if not isinstance(fb, dict) or "scalar_kl_full_vocab" not in fb:
        raise RuntimeError(f"{ctx}: {expected_run_id} missing mandatory `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R9-3/R15-7`)!")
    sc_kl = _require_finite_float_in(fb, "scalar_kl_full_vocab", 0.0, 1e6, f"{ctx} {expected_run_id} scalar_kl_full_vocab")
    tot_tok = fb.get("total_tokens")
    non_mcq_tok = fb.get("non_mcq_total_tokens")
    if type(tot_tok) is not int or type(non_mcq_tok) is not int or non_mcq_tok < 64 or (tot_tok - non_mcq_tok) < 64:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} invalid `total_tokens`={tot_tok!r} / `non_mcq_total_tokens`={non_mcq_tok!r} (expected non_mcq >= 64 and mcq >= 64; `Astra R14-6B/R15-7`)!"
        )
    hist_kl = _require_finite_float_in(
        fb, "historical_non_mcq_probe_kl_full_vocab", 0.0, 1e6, f"{ctx} {expected_run_id} historical_non_mcq_probe_kl_full_vocab"
    )
    bcnts = fb.get("bucket_counts")
    bkls = fb.get("bucket_kl_full_vocab")
    if not isinstance(bcnts, dict) or not isinstance(bkls, dict):
        raise RuntimeError(
            f"{ctx}: {expected_run_id} missing mandatory `bucket_counts` / `bucket_kl_full_vocab` (`Astra R14-6B/R15-7A` fail-closed)!"
        )
    for b_nm in FIVE_BUCKET_NAMES:
        if type(bcnts.get(b_nm)) is not int or int(bcnts[b_nm]) <= 0:
            raise RuntimeError(f"{ctx}: {expected_run_id} bucket_counts[{b_nm!r}]={bcnts.get(b_nm)!r} must be > 0 (`Astra R15-7A`)!")
        _require_finite_float_in(bkls, b_nm, 0.0, 1e6, f"{ctx} {expected_run_id} bucket_kl_full_vocab")
    if sum(int(bcnts[b_nm]) for b_nm in FIVE_BUCKET_NAMES) != tot_tok:
        raise RuntimeError(f"{ctx}: {expected_run_id} bucket_counts sum != total_tokens={tot_tok} (`Astra R15-7A`)!")
    if int(bcnts["mcq_label"]) != (tot_tok - non_mcq_tok):
        raise RuntimeError(
            f"{ctx}: {expected_run_id} bucket_counts['mcq_label']={bcnts['mcq_label']} != total_tokens - non_mcq_total_tokens ({tot_tok - non_mcq_tok}; `Astra R15-7A`)!"
        )
    tot_mass = sc_kl * float(tot_tok)
    bkt_mass = sum(int(bcnts[b_nm]) * float(bkls[b_nm]) for b_nm in FIVE_BUCKET_NAMES)
    spl_mass = (hist_kl * float(non_mcq_tok)) + (int(bcnts["mcq_label"]) * float(bkls["mcq_label"]))
    mass_tol = max(1e-7, 1e-6 * max(tot_mass, bkt_mass, spl_mass))
    if abs(tot_mass - bkt_mass) > mass_tol or abs(tot_mass - spl_mass) > mass_tol:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} sidecar total KL mass ({tot_mass:.6f}) contradicts 5-bucket mass ({bkt_mass:.6f}) or non-MCQ+MCQ decomposition ({spl_mass:.6f}; `Astra R14-6B/R15-7A` fail-closed)!"
        )
    split_keys = ("calibration_non_mcq_tokens", "verification_non_mcq_tokens", "calibration_half_kl_full_vocab", "verification_half_kl_full_vocab")
    if require_split_half and any(k_sp not in fb or fb[k_sp] is None for k_sp in split_keys):
        raise RuntimeError(
            f"{ctx}: {expected_run_id} missing mandatory split-half probe KL evidence ({split_keys}; `Astra R16-8A/R17-8A` fail-closed)!"
        )
    if expected_run_id.startswith("p2_qwen3_"):
        raw_eos_m = fb.get("terminal_eos_vs_top_continuation_log_odds_median_stu")
        if isinstance(raw_eos_m, bool) or not isinstance(raw_eos_m, (int, float)) or not math.isfinite(float(raw_eos_m)):
            raise RuntimeError(
                f"{ctx}: {expected_run_id} missing or non-finite `terminal_eos_vs_top_continuation_log_odds_median_stu`={raw_eos_m!r} (`Astra R17-7` fail-closed)!"
            )
        if "terminal_eos_vs_all_continuation_log_odds_median_stu" in fb and fb["terminal_eos_vs_all_continuation_log_odds_median_stu"] is not None:
            raw_all_m = fb["terminal_eos_vs_all_continuation_log_odds_median_stu"]
            if isinstance(raw_all_m, bool) or not isinstance(raw_all_m, (int, float)) or not math.isfinite(float(raw_all_m)):
                raise RuntimeError(f"{ctx}: {expected_run_id} non-finite `terminal_eos_vs_all_continuation_log_odds_median_stu` (`Astra R17-7`)!")
            if float(raw_all_m) > float(raw_eos_m) + 1e-6:
                raise RuntimeError(
                    f"{ctx}: {expected_run_id} impossible EOS log-odds margin relationship: vs_all ({raw_all_m}) > vs_top ({raw_eos_m}) (`Astra R17-7` fail-closed)!"
                )
    if require_split_half or any(k_sp in fb for k_sp in split_keys):
        if any(k_sp not in fb or fb[k_sp] is None for k_sp in split_keys):
            raise RuntimeError(
                f"{ctx}: {expected_run_id} incomplete split-half probe KL fields (`Astra R16-8A` fail-closed)!"
            )
        c_tok = fb.get("calibration_non_mcq_tokens")
        v_tok = fb.get("verification_non_mcq_tokens")
        if type(c_tok) is not int or c_tok < 32 or type(v_tok) is not int or v_tok < 32 or (c_tok + v_tok) != non_mcq_tok:
            raise RuntimeError(
                f"{ctx}: {expected_run_id} invalid split-half token counts cal={c_tok!r}, ver={v_tok!r}, non_mcq={non_mcq_tok} (`Astra R15-7B` fail-closed)!"
            )
        c_kl = _require_finite_float_in(fb, "calibration_half_kl_full_vocab", 0.0, 1e6, f"{ctx} {expected_run_id} calibration_half_kl_full_vocab")
        v_kl = _require_finite_float_in(fb, "verification_half_kl_full_vocab", 0.0, 1e6, f"{ctx} {expected_run_id} verification_half_kl_full_vocab")
        exp_h_from_halves = ((float(c_tok) * c_kl) + (float(v_tok) * v_kl)) / float(non_mcq_tok)
        if abs(hist_kl - exp_h_from_halves) > max(1e-7, 1e-6 * max(hist_kl, exp_h_from_halves)):
            raise RuntimeError(
                f"{ctx}: {expected_run_id} historical_non_mcq_probe_kl_full_vocab ({hist_kl:.8f}) contradicts sidecar split-half calibration/verification KL ({exp_h_from_halves:.8f}; `Astra R15-7B` fail-closed)!"
            )
    if is_zero_dose:
        if sc_kl != 0.0 or hist_kl != 0.0:
            raise RuntimeError(
                f"{ctx}: zero-dose sidecar {expected_run_id} carries non-zero full-vocab KL (scalar={sc_kl!r}, historical={hist_kl!r}; `Astra R15-7B` fail-closed)!"
            )
        for b_nm in FIVE_BUCKET_NAMES:
            if float(bkls[b_nm]) != 0.0:
                raise RuntimeError(
                    f"{ctx}: zero-dose sidecar {expected_run_id} carries non-zero bucket_kl_full_vocab[{b_nm!r}]={bkls[b_nm]!r} (`Astra R15-7B` fail-closed)!"
                )
        for req_z64 in ("scalar_kl_top64_tail", "historical_non_mcq_probe_kl_top64_tail", "bucket_kl_top64_tail"):
            if req_z64 not in fb or fb[req_z64] is None:
                raise RuntimeError(
                    f"{ctx}: zero-dose sidecar {expected_run_id} missing mandatory `{req_z64}` (`Astra R16-8A` fail-closed)!"
                )
        for opt_z_k in ("scalar_kl_top64_tail", "historical_non_mcq_probe_kl_top64_tail", "calibration_half_kl_full_vocab", "verification_half_kl_full_vocab", "full_vs_top64_subset_mae"):
            if opt_z_k in fb and fb[opt_z_k] is not None:
                z_v = _require_finite_float_in(fb, opt_z_k, 0.0, 1e6, f"{ctx} {expected_run_id} {opt_z_k}")
                if z_v != 0.0:
                    raise RuntimeError(
                        f"{ctx}: zero-dose sidecar {expected_run_id} carries non-zero {opt_z_k}={z_v!r} (`Astra R15-7B` fail-closed)!"
                    )
        bt64 = fb["bucket_kl_top64_tail"]
        if not isinstance(bt64, dict):
            raise RuntimeError(f"{ctx}: invalid bucket_kl_top64_tail on {expected_run_id} (`Astra R15-7B`)!")
        for b_nm in FIVE_BUCKET_NAMES:
            bv64 = _require_finite_float_in(bt64, b_nm, 0.0, 1e6, f"{ctx} {expected_run_id} bucket_kl_top64_tail")
            if bv64 != 0.0:
                raise RuntimeError(
                    f"{ctx}: zero-dose sidecar {expected_run_id} carries non-zero bucket_kl_top64_tail[{b_nm!r}]={bv64!r} (`Astra R15-7B` fail-closed)!"
                )
    return fb


def _extract_and_verify_p0_exported_weights_sha256(
    p0_m: Any,
    *,
    expected_run_id: str,
    expected_probe_sha256: Optional[str] = None,
    ctx: str = "P0 metrics",
) -> str:
    """
    Shared strict P0 `export_probe_consistency_gate` & `weights_sha256` reconciler across `phase_step2_shard`,
    pre-CAS & post-CAS `phase_step2_extension_31004`, and `phase_step2_analyze` (`Astra R15-8A` fail-closed):
      - Never falls back to top-level `weights_sha256` when `export_probe_consistency_gate` is missing, failed, or contradictory!
    """
    if not isinstance(p0_m, dict) or str(p0_m.get("run_id") or "") != expected_run_id:
        raise RuntimeError(f"{ctx}: embedded run_id mismatch in P0 metrics for {expected_run_id} (`Astra R15-8A`)!")
    _require_finite_float_in(p0_m, "macro_avg", 0.0, 1.0, f"{ctx} {expected_run_id} macro_avg")
    top_w_sha = _require_hex64_sha256(p0_m.get("weights_sha256"), f"{ctx} {expected_run_id} top-level weights_sha256 (`Astra R15-8A`)")
    prov = p0_m.get("provenance")
    if not isinstance(prov, dict):
        raise RuntimeError(f"{ctx}: {expected_run_id} P0 metrics missing mandatory `provenance` object (`Astra R15-8A` fail-closed)!")
    if "weights_sha256" in prov and prov["weights_sha256"] is not None:
        prov_w_sha = _require_hex64_sha256(prov.get("weights_sha256"), f"{ctx} {expected_run_id} provenance.weights_sha256")
        if prov_w_sha != top_w_sha:
            raise RuntimeError(
                f"{ctx}: {expected_run_id} P0 provenance.weights_sha256 ({prov_w_sha}) != top-level weights_sha256 ({top_w_sha}; `Astra R15-8A` fail-closed)!"
            )
    epg = prov.get("export_probe_consistency_gate")
    if not isinstance(epg, dict) or epg.get("passed") is not True:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} P0 metrics missing passing `provenance.export_probe_consistency_gate` (`passed=True`; `Astra R15-8A` fail-closed)!"
        )
    gate_w_sha = _require_hex64_sha256(
        epg.get("exported_weights_sha256"), f"{ctx} {expected_run_id} export_probe_consistency_gate.exported_weights_sha256 (`Astra R15-8A`)"
    )
    if gate_w_sha != top_w_sha:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} P0 export_probe_consistency_gate.exported_weights_sha256 ({gate_w_sha}) contradicts top-level weights_sha256 ({top_w_sha}; `Astra R15-8A` fail-closed)!"
        )
    if "run_id" in epg and epg["run_id"] is not None and str(epg["run_id"]) != expected_run_id:
        raise RuntimeError(f"{ctx}: {expected_run_id} P0 export_probe_consistency_gate.run_id mismatch (`Astra R15-8A`)!")
    exp_ce_v = _require_finite_float_in(epg, "exported_probe_ce", 0.0, 1e6, f"{ctx} {expected_run_id} exported_probe_ce (`Astra R16-6`)")
    inp_ce_v = _require_finite_float_in(epg, "inproc_final_probe_ce", 0.0, 1e6, f"{ctx} {expected_run_id} inproc_final_probe_ce (`Astra R16-6`)")
    abs_ce_d = _require_finite_float_in(epg, "abs_probe_ce_diff", 0.0, 1e6, f"{ctx} {expected_run_id} abs_probe_ce_diff (`Astra R16-6`)")
    recomp_ce_d = abs(exp_ce_v - inp_ce_v)
    if abs(abs_ce_d - recomp_ce_d) > 1e-8 or recomp_ce_d > 0.01 or abs_ce_d > 0.01:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} P0 export_probe_consistency_gate invalid probe CE diff "
            f"(exported={exp_ce_v}, inproc={inp_ce_v}, recomp_diff={recomp_ce_d}, abs_diff={abs_ce_d} > 0.01; `Astra R16-6/R17-5/R18-3` fail-closed)!"
        )
    exp_vtok = _require_finite_float_in(epg, "exported_valid_tokens", 1.0, 1e9, f"{ctx} {expected_run_id} exported_valid_tokens (`Astra R16-6`)")
    inp_vtok = _require_finite_float_in(epg, "inproc_valid_tokens", 1.0, 1e9, f"{ctx} {expected_run_id} inproc_valid_tokens (`Astra R16-6`)")
    if abs(exp_vtok - inp_vtok) > 1e-6:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} P0 export_probe_consistency_gate valid-token mismatch ({exp_vtok} != {inp_vtok}; `Astra R16-6` fail-closed)!"
        )
    if expected_run_id.startswith("p2_"):
        _require_exact_int(epg, "inproc_final_step", STEP2_TARGET_STEPS, f"{ctx} {expected_run_id} export_probe_consistency_gate (`Astra R16-6`)")
    th_copies = [
        str(x).strip()
        for x in (p0_m.get("training_hash"), prov.get("training_hash"), epg.get("training_hash"))
        if x is not None and str(x).strip()
    ]
    if len(set(th_copies)) > 1:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} contradictory P0 training_hash copies {th_copies!r} (`Astra R16-6` fail-closed)!"
        )
    sw_copies = [
        str(x).strip()
        for x in (p0_m.get("source_weights_sha256"), prov.get("source_weights_sha256"), epg.get("source_weights_sha256"))
        if x is not None and str(x).strip()
    ]
    if len(set(sw_copies)) > 1:
        raise RuntimeError(
            f"{ctx}: {expected_run_id} contradictory P0 source_weights_sha256 copies {sw_copies!r} (`Astra R16-6` fail-closed)!"
        )
    if expected_probe_sha256 is not None or ("probe_sha256" in epg and epg["probe_sha256"] is not None):
        g_psha = _require_hex64_sha256(epg.get("probe_sha256"), f"{ctx} {expected_run_id} export_probe_consistency_gate.probe_sha256")
        if expected_probe_sha256 is not None and g_psha != expected_probe_sha256:
            raise RuntimeError(
                f"{ctx}: {expected_run_id} P0 export_probe_consistency_gate.probe_sha256 ({g_psha}) != expected {expected_probe_sha256} (`Astra R15-8A/R16-6`)!"
            )
    return gate_w_sha


def verify_olmo2_orig_precondition_strict(
    olmo_pre_doc: Any,
    olmo_am_doc: Any,
    olmo_gsm_rows: Any,
    *,
    reference_gold_holder: Optional[List[Optional[Dict[str, str]]]] = None,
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

    verify_orig_audit_metrics_identity_strict(
        olmo_am_doc,
        expected_run_id="orig_olmo2_0425_1b",
        expected_model_path="allenai/OLMo-2-0425-1B",
        ctx=ctx,
    )
    am_proto = str(olmo_am_doc.get("protocol_hash") or "").strip()
    if not am_proto or am_proto != pre_proto:
        raise RuntimeError(f"{ctx}: audit_protocol_hash ({pre_proto!r}) != audit_metrics protocol_hash ({am_proto!r})!")

    _, _, _, _, counts = verify_gsm8k_paired_and_audit_metrics_strict(
        olmo_gsm_rows,
        olmo_am_doc,
        expected_run_id="orig_olmo2_0425_1b",
        reference_gold_holder=reference_gold_holder,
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


def _publish_or_reuse_olmo2_orig_evidence_cas(
    *,
    api: Any,
    tok: str,
    work_dir: Path,
    eval_out_dir: Path,
    probe_jsonl: Optional[Path] = None,
    hold_solo_lock: bool = True,
    ctx: str = "OLMo-2 Orig precondition publication",
) -> Tuple[Dict[str, Any], bool]:
    """Shared atomic & CAS-protected OLMo-2 Orig evidence publisher (`Astra R11-2`)."""
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    olmo_pre_hf_rel = f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json"
    olmo_alias_hf_rel = f"{STEP1_AUDIT_HF_DIR}/audit_olmo2_precondition.json"
    am_candidates = (
        f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
        f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json",
    )
    gsm_candidates = (
        f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
        f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json",
    )
    all_watch_paths = (olmo_pre_hf_rel, olmo_alias_hf_rel) + am_candidates + gsm_candidates

    def _try_load_verified_at_rev(rev_sha: str, rset: Set[str], sub_ctx: str) -> Optional[Dict[str, Any]]:
        if not any(p in rset for p in all_watch_paths):
            return None
        am_rel = next((c for c in am_candidates if c in rset), None)
        gsm_rel = next((c for c in gsm_candidates if c in rset), None)
        if olmo_pre_hf_rel not in rset or am_rel is None or gsm_rel is None:
            raise RuntimeError(
                f"Partial previously frozen OLMo-2 Orig evidence detected on Private HF @ {rev_sha[:12]} during {sub_ctx} "
                "(missing complete 3-file set `olmo2_orig_precondition.json` + `audit_metrics_orig_olmo2_0425_1b.json` + "
                "`audit_gsm8k_paired_orig_olmo2_0425_1b.json`; `Astra R10-1/R11-2` fail-closed)!"
            )
        cas_cache = work_dir / f"_olmo_cas_dl_{rev_sha[:12]}_{time.time_ns()}"
        cas_cache.mkdir(parents=True, exist_ok=True)
        try:
            dl_pre = hf_hub_download(
                repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_pre_hf_rel, token=tok,
                revision=rev_sha, cache_dir=str(cas_cache), force_download=True,
            )
            dl_oam = hf_hub_download(
                repo_id=PRIVATE_HF_REPO, repo_type="model", filename=am_rel, token=tok,
                revision=rev_sha, cache_dir=str(cas_cache), force_download=True,
            )
            dl_ogsm = hf_hub_download(
                repo_id=PRIVATE_HF_REPO, repo_type="model", filename=gsm_rel, token=tok,
                revision=rev_sha, cache_dir=str(cas_cache), force_download=True,
            )
            pre_doc = json.loads(Path(dl_pre).read_text(encoding="utf-8"))
            am_doc = json.loads(Path(dl_oam).read_text(encoding="utf-8"))
            gsm_rows = json.loads(Path(dl_ogsm).read_text(encoding="utf-8"))
            verify_olmo2_orig_precondition_strict(pre_doc, am_doc, gsm_rows, ctx=sub_ctx)
            (work_dir / "olmo2_orig_precondition.json").write_text(json.dumps(pre_doc, indent=2), encoding="utf-8")
            return pre_doc
        finally:
            shutil.rmtree(cas_cache, ignore_errors=True)

    inspected_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, ctx, refresh_repo_info=True)
    remote_at_rev = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev))
    existing_pre = _try_load_verified_at_rev(inspected_rev, remote_at_rev, f"{ctx} reuse@{inspected_rev[:12]}")
    if existing_pre is not None:
        return existing_pre, True

    eval_out_dir.mkdir(parents=True, exist_ok=True)
    attempt_dir = eval_out_dir / f"_olmo_attempt_{os.getpid()}_{uuid.uuid4().hex}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    lock_cm: Any = _exclusive_solo_eval_lock(work_dir / "solo_eval.lock") if hold_solo_lock else contextlib.nullcontext()
    try:
        with lock_cm:
            # Re-check under solo lock before running GPU inference in case a sibling launcher just published!
            if hold_solo_lock:
                locked_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, f"{ctx} locked_recheck", refresh_repo_info=True)
                if locked_rev != inspected_rev:
                    locked_rset = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=locked_rev))
                    existing_under_lock = _try_load_verified_at_rev(locked_rev, locked_rset, f"{ctx} locked_reuse@{locked_rev[:12]}")
                    if existing_under_lock is not None:
                        return existing_under_lock, True
                    inspected_rev = locked_rev

            _run_three_score_audit_in_subprocess(
                "allenai/OLMo-2-0425-1B",
                run_id="orig_olmo2_0425_1b",
                out_dir=attempt_dir,
                orig_model_path=("allenai/OLMo-2-0425-1B" if probe_jsonl else None),
                probe_jsonl=probe_jsonl,
                include_code_grid=False,
                include_mcq_cyclic=False,
            )

            am_fresh_p = attempt_dir / "audit_metrics_orig_olmo2_0425_1b.json"
            gsm_fresh_p = attempt_dir / "audit_gsm8k_paired_orig_olmo2_0425_1b.json"
            if not (am_fresh_p.is_file() and gsm_fresh_p.is_file()):
                raise RuntimeError(
                    f"Fresh OLMo-2 Orig audit failed to emit both `audit_metrics` and `audit_gsm8k_paired` files during {ctx} (`Astra R10-1`)!"
                )
            am_raw_bytes = am_fresh_p.read_bytes()
            gsm_raw_bytes = gsm_fresh_p.read_bytes()
            oam_doc = json.loads(am_raw_bytes.decode("utf-8"))
            ogsm_rows = json.loads(gsm_raw_bytes.decode("utf-8"))
            _, _, _, _, fresh_cnts = verify_gsm8k_paired_and_audit_metrics_strict(
                ogsm_rows,
                oam_doc,
                expected_run_id="orig_olmo2_0425_1b",
                ctx=f"{ctx} fresh execution",
            )
            o_eos = fresh_cnts["nat"] / 1319.0
            fresh_pre_doc = {
                "model": "allenai/OLMo-2-0425-1B",
                "gsm8k_natural_eos_before_delim": o_eos,
                "gsm8k_first_answer_acc": fresh_cnts["fa"] / 1319.0,
                "gsm8k_self_terminated_acc": fresh_cnts["st"] / 1319.0,
                "threshold": 0.80,
                "olmo2_replication_enabled": (Fraction(fresh_cnts["nat"], 1319) >= Fraction(4, 5)),
                "audit_protocol_hash": oam_doc["protocol_hash"],
                "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            fresh_pre_doc["precondition_sha256"] = _canonical_hash(fresh_pre_doc)
            verify_olmo2_orig_precondition_strict(fresh_pre_doc, oam_doc, ogsm_rows, ctx=f"{ctx} fresh pre-publication")

            pre_bytes = json.dumps(fresh_pre_doc, indent=2).encode("utf-8")
            pre_p = attempt_dir / "olmo2_orig_precondition.json"
            pre_p.write_bytes(pre_bytes)

            olmo_ops = [
                CommitOperationAdd(path_in_repo=olmo_pre_hf_rel, path_or_fileobj=pre_bytes),
                CommitOperationAdd(path_in_repo=olmo_alias_hf_rel, path_or_fileobj=pre_bytes),
                CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/{am_fresh_p.name}", path_or_fileobj=am_raw_bytes),
                CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/{gsm_fresh_p.name}", path_or_fileobj=gsm_raw_bytes),
            ]
            opt_bytes_map: Dict[str, bytes] = {}
            for opt_fn in (
                "audit_math500_paired_orig_olmo2_0425_1b.json",
                "audit_math500_prefix_paired_orig_olmo2_0425_1b.json",
            ):
                opt_p = attempt_dir / opt_fn
                if opt_p.is_file():
                    opt_b_raw = opt_p.read_bytes()
                    opt_bytes_map[opt_fn] = opt_b_raw
                    olmo_ops.append(CommitOperationAdd(path_in_repo=f"{STEP1_AUDIT_HF_DIR}/{opt_fn}", path_or_fileobj=opt_b_raw))

            cur_parent = inspected_rev
            for _attempt in range(3):
                try:
                    api.create_commit(
                        repo_id=PRIVATE_HF_REPO,
                        repo_type="model",
                        operations=olmo_ops,
                        commit_message=f"[neo-olmo2-precond-atomic] Atomic CAS publish OLMo-2 Orig 3-file evidence (natural_eos={o_eos:.3f}) @ {cur_parent[:12]}",
                        parent_commit=cur_parent,
                    )
                    (eval_out_dir / am_fresh_p.name).write_bytes(am_raw_bytes)
                    (eval_out_dir / gsm_fresh_p.name).write_bytes(gsm_raw_bytes)
                    (eval_out_dir / "olmo2_orig_precondition.json").write_bytes(pre_bytes)
                    for opt_fn_k, opt_b_v in opt_bytes_map.items():
                        (eval_out_dir / opt_fn_k).write_bytes(opt_b_v)
                    (work_dir / "olmo2_orig_precondition.json").write_bytes(pre_bytes)
                    return fresh_pre_doc, False
                except Exception as exc_cas:
                    new_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, f"{ctx} cas_retry", refresh_repo_info=True)
                    if new_rev == cur_parent:
                        raise
                    new_rset = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=new_rev))
                    winner_pre = _try_load_verified_at_rev(new_rev, new_rset, f"{ctx} cas_winner@{new_rev[:12]}")
                    if winner_pre is not None:
                        return winner_pre, True
                    cur_parent = new_rev
                    if _attempt == 2:
                        raise RuntimeError(f"{ctx}: exhausted atomic CAS retries after concurrent unrelated commits ({exc_cas})!") from exc_cas
    finally:
        shutil.rmtree(attempt_dir, ignore_errors=True)
    raise RuntimeError(f"{ctx}: unreachable CAS exit!")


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
        _REGISTERED_SPEC_CACHE = cache
    if run_id in _REGISTERED_SPEC_CACHE:
        return _REGISTERED_SPEC_CACHE[run_id]
    for sp in build_step2_specs(max_steps=STEP2_TARGET_STEPS, include_olmo2=True):
        if sp.run_id == run_id:
            return (sp, "step2")
    for sp in build_step2_extension_31004_specs(max_steps=STEP2_TARGET_STEPS):
        if sp.run_id == run_id:
            return (sp, "step2_ext")
    return None


def _validate_registered_bundle_meta_strict(run_id: str, bdir_check: Path) -> str:
    """
    Validate `adapter_meta.json`, `adapter_weights.safetensors`, `train_manifest.json`, and `TRAIN_DONE.json`
    including ALL execution-affecting scaling/parameterization/student-model metadata against the registered
    `ExperimentSpec` (`Astra R14-7A` fail-closed: blocks `ref_rank`/`scaling_s`/`lora_alpha` multiplier tampering!).
    """
    meta_obj = json.loads((bdir_check / "adapter_meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta_obj, dict) or str(meta_obj.get("run_id") or "") != str(run_id):
        raise ValueError(f"Bundle run_id mismatch in {bdir_check}: {meta_obj.get('run_id') if isinstance(meta_obj, dict) else meta_obj!r} != {run_id!r}")
    w_sha_expected = str(meta_obj.get("weights_sha256") or "").strip()
    if re.fullmatch(r"[0-9a-f]{64}", w_sha_expected) is None:
        raise ValueError(f"Bundle {bdir_check} lacks mandatory lowercase 64-hex weights_sha256 in adapter_meta.json!")
    sh_actual = str(meta_obj.get("spec_hash") or "").strip()
    if not sh_actual:
        raise ValueError(f"Bundle {bdir_check} lacks mandatory pinned spec_hash in adapter_meta.json!")

    reg_hit = _lookup_registered_spec(run_id)
    if reg_hit is None and str(run_id).startswith(("s2", "w3_", "p2_")):
        raise ValueError(f"Unregistered campaign run_id={run_id!r} in _validate_registered_bundle_meta_strict (`Astra R15-8B`)!")
    if reg_hit is not None:
        reg_sp, fam = reg_hit
        if reg_sp.spec_hash and sh_actual != str(reg_sp.spec_hash):
            raise ValueError(
                f"Bundle {bdir_check} spec_hash={sh_actual!r} != registered {fam} spec_hash={reg_sp.spec_hash!r}!"
            )
        # Astra R14-7A, Opus R15-1, & Astra R15-4/R15-8B Fix: Authenticate EVERY execution-affecting field consumed by
        # `merge_saved_bundle_to_export_dir`, `export_peft_adapter_dir_from_bundle`, and `load_runtime_unmerged_bundle_model`!
        exp_is_lora = reg_sp.parameterization in ("lora", "rslora", "fixed_alpha", "dora")
        if meta_obj.get("is_lora") is not exp_is_lora:
            raise ValueError(
                f"Bundle {bdir_check} is_lora={meta_obj.get('is_lora')!r} != registered {exp_is_lora!r} (`Astra R14-7A` fail-closed)!"
            )
        exp_w_file = "adapter_weights.safetensors" if exp_is_lora else "tuned_weights.safetensors"
        if str(meta_obj.get("weights_file") or "") != exp_w_file:
            raise ValueError(
                f"Bundle {bdir_check} weights_file={meta_obj.get('weights_file')!r} != expected {exp_w_file!r} (`Astra R14-7A` fail-closed)!"
            )
        if str(meta_obj.get("student_model") or "") != str(reg_sp.student_model):
            raise ValueError(
                f"Bundle {bdir_check} student_model={meta_obj.get('student_model')!r} != registered {reg_sp.student_model!r} (`Astra R14-7A` fail-closed)!"
            )
        if meta_obj.get("parameterization") != reg_sp.parameterization:
            raise ValueError(
                f"Bundle {bdir_check} parameterization={meta_obj.get('parameterization')!r} != registered {reg_sp.parameterization!r} (`Astra R14-7A` fail-closed)!"
            )
        if meta_obj.get("scaling_rule") != reg_sp.scaling_rule:
            raise ValueError(
                f"Bundle {bdir_check} scaling_rule={meta_obj.get('scaling_rule')!r} != registered {reg_sp.scaling_rule!r} (`Astra R14-7A` fail-closed)!"
            )
        if exp_is_lora:
            if type(meta_obj.get("lora_rank")) is not int or int(meta_obj["lora_rank"]) != int(reg_sp.lora_rank):
                raise ValueError(
                    f"Bundle {bdir_check} lora_rank={meta_obj.get('lora_rank')!r} != registered {reg_sp.lora_rank!r} (`Astra R14-7A` fail-closed)!"
                )
            if type(meta_obj.get("ref_rank")) is not int or int(meta_obj["ref_rank"]) != int(reg_sp.ref_rank):
                raise ValueError(
                    f"Bundle {bdir_check} ref_rank={meta_obj.get('ref_rank')!r} != registered {reg_sp.ref_rank!r} (`Astra R14-7A` fail-closed)!"
                )
            raw_ref_sc = meta_obj.get("ref_scaling")
            if isinstance(raw_ref_sc, bool) or not isinstance(raw_ref_sc, (int, float)) or not math.isfinite(float(raw_ref_sc)) or abs(float(raw_ref_sc) - float(reg_sp.ref_scaling)) > 1e-12:
                raise ValueError(
                    f"Bundle {bdir_check} ref_scaling={raw_ref_sc!r} != registered {reg_sp.ref_scaling!r} (`Astra R14-7A` fail-closed)!"
                )
            if "init_lora_weights" not in meta_obj or meta_obj.get("init_lora_weights") != reg_sp.init_lora_weights:
                raise ValueError(
                    f"Bundle {bdir_check} init_lora_weights={meta_obj.get('init_lora_weights')!r} != registered {reg_sp.init_lora_weights!r} (`Astra R14-7A` fail-closed)!"
                )
            if reg_sp.target_modules is None:
                if "target_modules" not in meta_obj or meta_obj["target_modules"] is not None:
                    raise ValueError(
                        f"Bundle {bdir_check} target_modules={meta_obj.get('target_modules')!r} != registered None (`Astra R15-4` fail-closed: zero falsy coercion)!"
                    )
            else:
                if not isinstance(meta_obj.get("target_modules"), list) or list(meta_obj["target_modules"]) != list(reg_sp.target_modules):
                    raise ValueError(
                        f"Bundle {bdir_check} target_modules={meta_obj.get('target_modules')!r} != registered {reg_sp.target_modules!r} (`Astra R14-7A/R15-4` fail-closed)!"
                    )
            exp_sc = resolve_scaling_spec(
                reg_sp.parameterization,
                reg_sp.scaling_rule,
                lora_rank=reg_sp.lora_rank,
                ref_rank=reg_sp.ref_rank,
                ref_scaling=reg_sp.ref_scaling,
                init_lora_weights=reg_sp.init_lora_weights,
                target_modules=reg_sp.target_modules,
            )
            meta_sc = resolve_scaling_spec(
                meta_obj["parameterization"],
                meta_obj["scaling_rule"],
                lora_rank=int(meta_obj["lora_rank"]),
                ref_rank=int(meta_obj["ref_rank"]),
                ref_scaling=float(meta_obj["ref_scaling"]),
                init_lora_weights=meta_obj["init_lora_weights"],
                target_modules=meta_obj["target_modules"],
            )
            if abs(float(meta_sc.lora_alpha) - float(exp_sc.lora_alpha)) > 1e-12 or abs(float(meta_sc.expected_scaling) - float(exp_sc.expected_scaling)) > 1e-12:
                raise ValueError(
                    f"Bundle {bdir_check} resolved scaling ({meta_sc.lora_alpha}, {meta_sc.expected_scaling}) != registered ({exp_sc.lora_alpha}, {exp_sc.expected_scaling}) (`Astra R14-7A`)!"
                )
            require_explicit_derived = fam in ("step2", "step2_ext")
            if require_explicit_derived or ("lora_alpha" in meta_obj):
                raw_la = meta_obj.get("lora_alpha")
                if isinstance(raw_la, bool) or not isinstance(raw_la, (int, float)) or not math.isfinite(float(raw_la)) or abs(float(raw_la) - float(exp_sc.lora_alpha)) > 1e-12:
                    raise ValueError(
                        f"Bundle {bdir_check} lora_alpha={raw_la!r} != expected {float(exp_sc.lora_alpha)!r} (`Astra R14-7A/R15-8B` fail-closed)!"
                    )
            if require_explicit_derived or ("scaling_s" in meta_obj):
                raw_ss = meta_obj.get("scaling_s")
                if isinstance(raw_ss, bool) or not isinstance(raw_ss, (int, float)) or not math.isfinite(float(raw_ss)) or abs(float(raw_ss) - float(exp_sc.expected_scaling)) > 1e-12:
                    raise ValueError(
                        f"Bundle {bdir_check} scaling_s={raw_ss!r} != expected {float(exp_sc.expected_scaling)!r} (`Astra R14-7A/R15-8B` fail-closed)!"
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
        tm_cfg = tman.get("config")
        if isinstance(tm_cfg, dict):
            for ck in ("student_model", "parameterization", "scaling_rule", "lora_rank", "ref_rank", "ref_scaling"):
                if ck in tm_cfg and ck in meta_obj and tm_cfg[ck] != meta_obj[ck]:
                    raise ValueError(
                        f"Bundle train_manifest.json config.{ck}={tm_cfg[ck]!r} contradicts adapter_meta.json {meta_obj[ck]!r} in {bdir_check} (`Astra R14-7A`)!"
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
    return w_sha_expected


def _pull_vaulted_bundle(
    run_id: str,
    dest_root: Path,
    api: Any,
    tok: str,
    remote_files: Optional[Set[str]] = None,
    *,
    inspected_rev: Optional[str] = None,
    verified_digests_out: Optional[Dict[str, Tuple[str, str, str]]] = None,
) -> Path:
    """Download and verify a vaulted LoRA bundle (`vaulted_step1_adapters` or `runs/<run_id>`) pinned to `inspected_rev`."""
    from huggingface_hub import hf_hub_download

    if inspected_rev is not None:
        _verify_pinned_hf_client_signatures(api, hf_hub_download, f"_pull_vaulted_bundle({run_id})", refresh_repo_info=False)
        eff_rev: Optional[str] = inspected_rev
    elif api is not None and callable(getattr(api, "repo_info", None)):
        eff_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, f"_pull_vaulted_bundle({run_id})", refresh_repo_info=False)
    else:
        eff_rev = None

    rset = (
        remote_files
        if remote_files is not None
        else (
            set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", **({"revision": eff_rev} if eff_rev is not None else {})))
            if api is not None
            else set()
        )
    )
    v_tar = f"{PRIVATE_HF_SUBDIR}/vaulted_step1_adapters/{run_id}/adapter_bundle.tar.gz"
    v_sha = f"{PRIVATE_HF_SUBDIR}/vaulted_step1_adapters/{run_id}/vault_sha256.json"
    r_zst = f"{PRIVATE_HF_SUBDIR}/runs/{run_id}/train_done_adapter.tar.zst"
    r_td = f"{PRIVATE_HF_SUBDIR}/runs/{run_id}/TRAIN_DONE.json"

    def _dl_vault_file(rel_fn: str, dl_cache_dir: Path) -> Path:
        dl_cache_dir.mkdir(parents=True, exist_ok=True)
        if eff_rev is not None:
            return Path(
                hf_hub_download(
                    repo_id=PRIVATE_HF_REPO,
                    repo_type="model",
                    filename=rel_fn,
                    token=tok,
                    revision=eff_rev,
                    cache_dir=str(dl_cache_dir),
                    force_download=True,
                )
            )
        dl_sig = inspect.signature(hf_hub_download)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in dl_sig.parameters.values())
        dl_kw: Dict[str, Any] = {"repo_id": PRIVATE_HF_REPO, "repo_type": "model", "filename": rel_fn, "token": tok}
        if "force_download" in dl_sig.parameters or has_var_kw:
            dl_kw["force_download"] = True
        if "cache_dir" in dl_sig.parameters or has_var_kw:
            dl_kw["cache_dir"] = str(dl_cache_dir)
        return Path(hf_hub_download(**dl_kw))

    def _verify_remote_vault_sha256_strict(bdir_v: Path, w_sha_expected: str) -> None:
        raw_w_actual = hashlib.sha256((bdir_v / "adapter_weights.safetensors").read_bytes()).hexdigest()
        raw_m_actual = hashlib.sha256((bdir_v / "adapter_meta.json").read_bytes()).hexdigest()
        meta_v_obj = json.loads((bdir_v / "adapter_meta.json").read_text(encoding="utf-8"))
        th_expected = str(meta_v_obj.get("training_hash") or "").strip()
        if api is None and not bool(rset) and tok != "dummy":
            raise ValueError(
                f"Step-1 anchor {run_id!r} offline pull without remote authenticator (api=None, empty remote_files) is forbidden (`Astra R16 §5.1` fail-closed)!"
            )
        if api is not None or bool(rset):
            has_vsha = v_sha in rset
            has_rtd = r_td in rset
            if not has_vsha and not has_rtd:
                raise ValueError(
                    f"Step-1 anchor {run_id!r} missing remote sidecar {v_sha} and fallback {r_td} on Private HF (`Astra R13-7/R15-4` fail-closed)!"
                )
            if has_vsha:
                vsha_tmp = dest_root / f"_vsha_dl_{run_id}_{uuid.uuid4().hex}"
                try:
                    sdl = _dl_vault_file(v_sha, vsha_tmp)
                    v_obj = json.loads(sdl.read_text(encoding="utf-8"))
                finally:
                    shutil.rmtree(vsha_tmp, ignore_errors=True)
                if not isinstance(v_obj, dict) or not v_obj.get("adapter_weights_sha256"):
                    raise ValueError(f"Invalid or missing adapter_weights_sha256 in remote {v_sha} for {run_id!r} (`Astra R13-7`)!")
                exp_raw_w = str(v_obj["adapter_weights_sha256"]).strip()
                if len(exp_raw_w) != 64 or raw_w_actual != exp_raw_w:
                    raise ValueError(f"Vault SHA-256 mismatch for {run_id}: {raw_w_actual} != {exp_raw_w} (`Astra R13-7`)!")
                if v_obj.get("adapter_meta_sha256"):
                    exp_raw_m = str(v_obj["adapter_meta_sha256"]).strip()
                    if len(exp_raw_m) != 64 or raw_m_actual != exp_raw_m:
                        raise ValueError(f"Vault adapter_meta.json SHA-256 mismatch for {run_id}: {raw_m_actual} != {exp_raw_m} (`Astra R14-7`)!")
            if has_rtd:
                td_tmp = dest_root / f"_vtd_dl_{run_id}_{uuid.uuid4().hex}"
                try:
                    tdl = _dl_vault_file(r_td, td_tmp)
                    td_rem = json.loads(tdl.read_text(encoding="utf-8"))
                finally:
                    shutil.rmtree(td_tmp, ignore_errors=True)
                if not isinstance(td_rem, dict):
                    raise ValueError(f"Malformed remote TRAIN_DONE.json for {run_id!r} (`Astra R16 §5.1`)!")
                rem_w_sha = str(td_rem.get("weights_sha256") or "").strip()
                if len(rem_w_sha) != 64 or rem_w_sha != w_sha_expected:
                    raise ValueError(
                        f"Remote TRAIN_DONE.json weights_sha256={rem_w_sha!r} != bundle weights_sha256={w_sha_expected!r} on {run_id!r} (`Opus R14-4 / Astra R15-4`)!"
                    )
                td_prov = td_rem.get("provenance")
                if td_rem.get("run_id") is not None and str(td_rem.get("run_id")).strip() != run_id:
                    raise ValueError(f"Remote TRAIN_DONE.json run_id={td_rem.get('run_id')!r} != {run_id!r} (`Astra R17-9` fail-closed)!")
                if isinstance(td_prov, dict):
                    if td_prov.get("run_id") is not None and str(td_prov.get("run_id")).strip() != run_id:
                        raise ValueError(
                            f"Remote TRAIN_DONE.json nested provenance.run_id={td_prov.get('run_id')!r} != {run_id!r} (`Astra R17-9` fail-closed)!"
                        )
                    if td_prov.get("weights_sha256") is not None and str(td_prov.get("weights_sha256")).strip() != rem_w_sha:
                        raise ValueError(
                            f"Remote TRAIN_DONE.json nested provenance.weights_sha256 contradicts top-level weights_sha256 on {run_id!r} (`Astra R16 §5.1` fail-closed)!"
                        )
                    if td_rem.get("training_hash") and td_prov.get("training_hash") and str(td_rem["training_hash"]).strip() != str(td_prov["training_hash"]).strip():
                        raise ValueError(
                            f"Remote TRAIN_DONE.json nested provenance.training_hash contradicts top-level training_hash on {run_id!r} (`Astra R16 §5.1` fail-closed)!"
                        )
                    for _id_k in ("spec_hash", "dataset_sha256", "probe_sha256", "probe_trace_sha256"):
                        _top_id_v = td_rem.get(_id_k)
                        _prv_id_v = td_prov.get(_id_k)
                        if _top_id_v is not None and _prv_id_v is not None and str(_top_id_v).strip() != str(_prv_id_v).strip():
                            raise ValueError(
                                f"Remote TRAIN_DONE.json nested provenance.{_id_k} contradicts top-level {_id_k} on {run_id!r} (`Astra R17-9` fail-closed)!"
                            )
                        _meta_id_v = meta_v_obj.get(_id_k)
                        for _obs_id_v in (_top_id_v, _prv_id_v):
                            if _meta_id_v is not None and _obs_id_v is not None and str(_meta_id_v).strip() != str(_obs_id_v).strip():
                                raise ValueError(
                                    f"Remote TRAIN_DONE.json {_id_k}={_obs_id_v!r} contradicts bundle adapter_meta.json {_meta_id_v!r} on {run_id!r} (`Astra R17-9` fail-closed)!"
                                )
                rem_th = str(td_rem.get("training_hash") or (td_prov.get("training_hash") if isinstance(td_prov, dict) else "") or "").strip()
                if th_expected and (not rem_th or rem_th != th_expected):
                    raise ValueError(
                        f"Remote TRAIN_DONE.json training_hash={rem_th!r} != bundle training_hash={th_expected!r} on {run_id!r} (`Astra R15-4/R16 §5.1`)!"
                    )
        (bdir_v / ".verified_raw_adapter_sha256").write_text(raw_w_actual, encoding="utf-8")
        if verified_digests_out is not None:
            verified_digests_out[run_id] = (w_sha_expected, raw_w_actual, raw_m_actual)

    bdir = dest_root / run_id
    if (bdir / "adapter_meta.json").is_file() and (bdir / "adapter_weights.safetensors").is_file():
        w_exp = _validate_registered_bundle_meta_strict(run_id, bdir)
        _verify_remote_vault_sha256_strict(bdir, w_exp)
        return bdir

    dl_tmp_dir = dest_root / f"_vtar_dl_{run_id}_{uuid.uuid4().hex}"
    try:
        if v_tar in rset:
            bdir.mkdir(parents=True, exist_ok=True)
            dl = _dl_vault_file(v_tar, dl_tmp_dir)
            _safe_extract_archive(dl, bdir)
        elif r_zst in rset:
            bdir.mkdir(parents=True, exist_ok=True)
            dl = _dl_vault_file(r_zst, dl_tmp_dir)
            _safe_extract_archive(dl, bdir)
            if not (bdir / "adapter_meta.json").is_file():
                meta_r = f"{PRIVATE_HF_SUBDIR}/runs/{run_id}/adapter_meta.json"
                if meta_r in rset:
                    mdl = _dl_vault_file(meta_r, dl_tmp_dir)
                    (bdir / "adapter_meta.json").write_bytes(Path(mdl).read_bytes())
        else:
            raise FileNotFoundError(f"Vaulted adapter bundle not found on Private HF for {run_id!r}")
    finally:
        shutil.rmtree(dl_tmp_dir, ignore_errors=True)

    if not ((bdir / "adapter_meta.json").is_file() and (bdir / "adapter_weights.safetensors").is_file()):
        raise RuntimeError(f"Extracted bundle {bdir} missing adapter_meta.json or adapter_weights.safetensors")
    w_exp = _validate_registered_bundle_meta_strict(run_id, bdir)
    _verify_remote_vault_sha256_strict(bdir, w_exp)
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
    t_eos_set = {int(x) for x in resolve_model_eos_id_set(model_name, tok) if type(x) is int and x >= 0}
    m_low = model_name.lower()
    if "qwen" in m_low:
        if t_eos_set != {151643, 151645}:
            raise RuntimeError(
                f"Qwen3 teacher {model_name!r} resolved incomplete EOS set {sorted(t_eos_set)} != [151643, 151645] (`Astra R14-3A` fail-closed)!"
            )
    elif "olmo" in m_low:
        if t_eos_set != {100257}:
            raise RuntimeError(
                f"OLMo-2 teacher {model_name!r} resolved unexpected EOS set {sorted(t_eos_set)} != [100257] (`Astra R14-3A` fail-closed)!"
            )
    elif not t_eos_set:
        raise RuntimeError(f"Empty EOS set resolved for teacher {model_name!r} (`Astra R14-3A`)!")
    max_new_toks = int(cfg["max_new_tokens"])
    recs = []
    for row, out in zip(filtered_rows, outs):
        comp = out.outputs[0]
        tids = [int(x) for x in comp.token_ids]
        raw_fin = comp.finish_reason
        raw_sr = getattr(comp, "stop_reason", None)
        final_tid = int(tids[-1]) if tids else None
        has_interior_eos = bool(len(tids) > 1 and any(t in t_eos_set for t in tids[:-1]))
        raw_sr_clean_or_eos = (raw_sr is None) or (type(raw_sr) is int and int(raw_sr) in t_eos_set)
        # Opus R14-1 & Astra R15-9 Fix: Normalize exact boundary token `max_new_tokens` native-EOS hits from `"length"` -> `"stop"`
        # ONLY when `raw_stop_reason` is absent or native EOS (NEVER erasing an external/conflicting raw_stop_reason)!
        if (
            raw_fin == "length"
            and len(tids) == max_new_toks
            and len(tids) >= 1
            and final_tid in t_eos_set
            and not has_interior_eos
            and raw_sr_clean_or_eos
        ):
            eff_fin = "stop"
            eff_raw_sr = raw_sr
            norm_sr = None
        else:
            eff_fin = raw_fin
            eff_raw_sr = raw_sr
            norm_sr = None if raw_sr_clean_or_eos else raw_sr
        comp_text_t = (
            _reconcile_vllm_incremental_utf8_holdback(comp.text, tids, t_eos_set, tok)
            if type(eff_raw_sr) is not str
            else comp.text
        )
        verified_raw_text = _verify_decoded_text_matches_token_ids(
            comp_text_t,
            tids,
            t_eos_set,
            tok,
            f"teacher:{row.get('id')}",
            allowed_stop_sequences=None,
            raw_stop_reason=eff_raw_sr,
            finish_reason=eff_fin,
        )
        norm_resp = _strip_empty_think_prefix(verified_raw_text).strip()
        raw_content_toks = len(list(tok.encode(verified_raw_text, add_special_tokens=False)))
        norm_content_toks = len(list(tok.encode(norm_resp, add_special_tokens=False)))
        stripped_prefix_toks = max(0, raw_content_toks - norm_content_toks)
        recs.append(
            {
                "id": row.get("id"),
                "domain": row.get("domain"),
                "source": row.get("source") or f"teacher:{model_name}",
                "task_category": row.get("task_category", ""),
                "prompt": row["prompt"],
                "response": norm_resp,
                "teacher_token_ids": tids,
                "teacher_stripped_tokens": int(stripped_prefix_toks),
                "teacher_raw_text_sha256": hashlib.sha256(verified_raw_text.encode("utf-8")).hexdigest(),
                "teacher_finish_reason": eff_fin,
                "teacher_raw_finish_reason": raw_fin,
                "teacher_stop_reason": norm_sr,
                "teacher_raw_stop_reason": eff_raw_sr,
                "teacher_final_token_id": final_tid,
                "teacher_num_tokens": len(tids),
                "teacher_has_interior_eos": has_interior_eos,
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
    verify_teacher_decoding_parity(
        meta_t_existing,
        FROZEN_TEACHER_DECODING_CONFIG,
        allow_pinned_historical_sha=(
            "05686d4fe01144c6d79c81cb978c1f11f9c210fb2b2f4111feeb13187f532458"
            if STEP2_REQUIRED_EXAMPLES == 10000
            else None
        ),
    )
    verify_teacher_decoding_parity(
        meta_o_existing,
        FROZEN_TEACHER_DECODING_CONFIG,
        allow_pinned_historical_sha=(
            CANONICAL_OLMO2_DATASET_META_SHA256
            if STEP2_REQUIRED_EXAMPLES == 10000
            else None
        ),
    )

    def _has_explicit_source_decoding_meta(meta_obj: Dict[str, Any]) -> bool:
        return isinstance(meta_obj.get("teacher_decoding_config"), dict) or isinstance(meta_obj.get("decoding_config"), dict)

    qwen_t_has_explicit_dec = _has_explicit_source_decoding_meta(meta_t_existing)
    olmo_t_has_explicit_dec = _has_explicit_source_decoding_meta(meta_o_existing)
    for _src_rows, _src_lbl, _src_max_toks in (
        (qwen_t_raw, "qwen3_8b_10k.jsonl", (int(FROZEN_TEACHER_DECODING_CONFIG["max_new_tokens"]) if qwen_t_has_explicit_dec else 3072)),
        (olmo_t_raw, "olmo2_7b_10k.jsonl", (int(FROZEN_TEACHER_DECODING_CONFIG["max_new_tokens"]) if olmo_t_has_explicit_dec else 3072)),
    ):
        for _r_i, _r_obj in enumerate(_src_rows):
            if "teacher_finish_reason" in _r_obj and _r_obj["teacher_finish_reason"] is not None:
                if type(_r_obj["teacher_finish_reason"]) is not str or _r_obj["teacher_finish_reason"] not in ("stop", "length"):
                    raise RuntimeError(
                        f"Invalid teacher_finish_reason={_r_obj.get('teacher_finish_reason')!r} in {_src_lbl} row {_r_i} (`Astra R11-7/§5`)!"
                    )
            if "teacher_num_tokens" in _r_obj and _r_obj["teacher_num_tokens"] is not None:
                _nt_s = _r_obj["teacher_num_tokens"]
                if type(_nt_s) is not int or not (1 <= _nt_s <= _src_max_toks):
                    raise RuntimeError(
                        f"Invalid teacher_num_tokens={_nt_s!r} outside [1, {_src_max_toks}] in {_src_lbl} row {_r_i} (`Astra R11-7/§5`)!"
                    )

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

    def _resolve_strict_teacher_eos_set(model_id: str) -> Set[int]:
        tea_tok_v = q_tea_tok if "Qwen" in model_id else o_tea_tok
        t_eos = {int(x) for x in resolve_model_eos_id_set(model_id, tea_tok_v) if type(x) is int and x >= 0}
        m_low = model_id.lower()
        if "qwen" in m_low:
            if t_eos != {151643, 151645}:
                raise RuntimeError(
                    f"Qwen3 teacher {model_id!r} resolved incomplete EOS token ID set {sorted(t_eos)} != [151643, 151645] (`Astra R14-3A` fail-closed)!"
                )
        elif "olmo" in m_low:
            if t_eos != {100257}:
                raise RuntimeError(
                    f"OLMo-2 teacher {model_id!r} resolved unexpected EOS token ID set {sorted(t_eos)} != [100257] (`Astra R14-3A` fail-closed)!"
                )
        elif not t_eos:
            raise RuntimeError(f"Failed to resolve non-empty native EOS token ID set for teacher {model_id!r} (`Astra R13-3/R14-3A`)!")
        return t_eos

    def _ordered_prompt_batch_sha256(prompts_batch: Sequence[Dict[str, Any]], model_id: str) -> str:
        t_eos_sorted = sorted(_resolve_strict_teacher_eos_set(model_id))
        return _canonical_hash(
            {
                "model_id": model_id,
                "eos_id_set": t_eos_sorted,
                "decoding_config": FROZEN_TEACHER_DECODING_CONFIG,
                "ordered_prompts": [{"id": str(p.get("id") or ""), "prompt": str(p.get("prompt") or "")} for p in prompts_batch],
            }
        )

    def _validate_generated_trajectory_rows_strict(
        rows_chk: Sequence[Dict[str, Any]],
        prompts_batch: Sequence[Dict[str, Any]],
        model_id: str,
        label_chk: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Fail closed on ANY batch/protocol/EOS/retokenized-EOS-on-length violation (`Astra R13-3` & `R14-3A/3B`),
        while filtering rare single-row spare content quirks (`empty`, `<think>`, or 1-token retokenization drift)
        provided >= 90% of a multi-row spare batch is usable (`Opus R14-2`)!
        """
        tea_tok_v = q_tea_tok if "Qwen" in model_id else o_tea_tok
        stu_tok_v = q_stu_tok if "Qwen" in model_id else o_stu_tok
        stu_eos_id = getattr(stu_tok_v, "eos_token_id", None)
        t_eos = _resolve_strict_teacher_eos_set(model_id)
        valid_tea_vocab_ids: Set[int] = set(int(x) for x in t_eos)
        if hasattr(tea_tok_v, "get_vocab"):
            _gv = tea_tok_v.get_vocab()
            if isinstance(_gv, dict):
                valid_tea_vocab_ids |= {int(v) for v in _gv.values() if type(v) is int and v >= 0}
            _atd = getattr(tea_tok_v, "added_tokens_decoder", None)
            if isinstance(_atd, dict):
                valid_tea_vocab_ids |= {int(k) for k in _atd.keys() if isinstance(k, int) and k >= 0}
        else:
            valid_tea_vocab_ids |= set(range(max(0, int(getattr(tea_tok_v, "vocab_size", 0) or 0))))
        max_new_toks = int(FROZEN_TEACHER_DECODING_CONFIG["max_new_tokens"])
        if len(rows_chk) == 0 or len(rows_chk) != len(prompts_batch):
            return None
        usable_rows: List[Dict[str, Any]] = []
        for c_row, p_row in zip(rows_chk, prompts_batch):
            if not isinstance(c_row, dict):
                return None
            raw_resp = c_row.get("response")
            if type(raw_resp) is not str:
                return None
            resp_txt = raw_resp
            fin_r = c_row.get("teacher_finish_reason")
            has_explicit_null_sr = ("teacher_stop_reason" in c_row) and (c_row["teacher_stop_reason"] is None)
            has_terminal_evidence = ("teacher_final_token_id" in c_row) and ("teacher_raw_stop_reason" in c_row)
            ntok_r = c_row.get("teacher_num_tokens")
            ftok_r = c_row.get("teacher_final_token_id")
            raw_sr_r = c_row.get("teacher_raw_stop_reason")
            raw_fin_r = c_row.get("teacher_raw_finish_reason")
            has_interior_r = c_row.get("teacher_has_interior_eos")
            if (
                type(c_row.get("id")) is not str
                or type(p_row.get("id")) is not str
                or c_row["id"] != p_row["id"]
                or type(c_row.get("prompt")) is not str
                or type(p_row.get("prompt")) is not str
                or c_row["prompt"] != p_row["prompt"]
                or ("is_dry_run_stub" in c_row and c_row.get("is_dry_run_stub") is not False)
                or "stub dry-run" in resp_txt.lower()
                or type(has_interior_r) is not bool
                or has_interior_r is not False
                or type(fin_r) is not str
                or fin_r not in ("stop", "length")
                or type(raw_fin_r) is not str
                or raw_fin_r not in ("stop", "length")
                or not has_explicit_null_sr
                or not has_terminal_evidence
                or type(ntok_r) is not int
                or not (1 <= ntok_r <= max_new_toks)
                or type(ftok_r) is not int
                or ftok_r < 0
                or (raw_sr_r is not None and (type(raw_sr_r) is not int or raw_sr_r < 0))
            ):
                return None
            if fin_r == "stop":
                if ftok_r not in t_eos:
                    return None
                if raw_sr_r is not None and (raw_sr_r not in t_eos or ftok_r != raw_sr_r):
                    return None
                if raw_fin_r == "length" and ntok_r != max_new_toks:
                    return None
                if ntok_r == 1 and resp_txt.strip() != "":
                    return None
            else:
                if raw_fin_r is not None and raw_fin_r != "length":
                    return None
                if ntok_r != max_new_toks or raw_sr_r is not None or ftok_r in t_eos:
                    return None
            enc_tea = list(tea_tok_v.encode(resp_txt, add_special_tokens=False))
            enc_stu = list(stu_tok_v.encode(resp_txt, add_special_tokens=False))
            raw_t_ids = c_row.get("teacher_token_ids")
            raw_t_sha = c_row.get("teacher_raw_text_sha256")
            if (
                not isinstance(raw_t_ids, list)
                or len(raw_t_ids) != ntok_r
                or any(type(x) is not int or x < 0 or int(x) not in valid_tea_vocab_ids for x in raw_t_ids)
                or int(raw_t_ids[-1]) != ftok_r
                or any(int(x) in t_eos for x in raw_t_ids[:-1])
                or type(raw_t_sha) is not str
                or len(raw_t_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in raw_t_sha)
            ):
                return None
            content_t_ids = [int(x) for x in (raw_t_ids[:-1] if fin_r == "stop" else raw_t_ids)]
            unique_raw_dec, _ = _resolve_canonical_decode_and_utf8_tail(content_t_ids, tea_tok_v)
            if hashlib.sha256(unique_raw_dec.encode("utf-8")).hexdigest() != raw_t_sha:
                return None
            expected_norm_resp = _strip_empty_think_prefix(unique_raw_dec).strip()
            if expected_norm_resp != resp_txt:
                return None
            has_special_tok_in_text = (
                any(tid in t_eos for tid in enc_tea)
                or (type(stu_eos_id) is int and any(tid == stu_eos_id for tid in enc_stu))
                or any(lit_eos in resp_txt for lit_eos in ("<|endoftext|>", "<|im_end|>", "<|im_start|>"))
            )
            # Astra R14-3B & Opus R15-4: ANY `"length"` special-token/EOS anomaly (or small batch) fails closed immediately;
            # rare `"stop"` spare rows discussing literal `<|im_end|>` in code/chat text are filtered under strict > 90% usability!
            if has_special_tok_in_text:
                if fin_r == "length" or len(prompts_batch) <= 10:
                    return None
                continue
            # Opus R14-2 & Astra R15-9: Strictly > 90% usable (`< 10%` loss: 19/20 passes, 18/20 == 90% fails closed)!
            if (
                not resp_txt.strip()
                or "<think>" in resp_txt.lower()
                or "</think>" in resp_txt.lower()
                or not (1 <= len(enc_tea) <= max_new_toks)
                or not (1 <= len(enc_stu) <= max_new_toks)
            ):
                continue
            usable_rows.append(c_row)
        min_usable = len(prompts_batch) if len(prompts_batch) <= 10 else ((9 * len(prompts_batch)) // 10 + 1)
        if len(usable_rows) < min_usable:
            return None
        return usable_rows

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
            exp_eos_sorted = sorted(_resolve_strict_teacher_eos_set(model_id))
            exp_in_sha = _ordered_prompt_batch_sha256(prompts_batch, model_id)
            raw_durable_bytes = durable_out.read_bytes()
            act_out_sha = hashlib.sha256(raw_durable_bytes).hexdigest()
            if (
                not isinstance(auth_doc, dict)
                or auth_doc.get("is_dry_run") is not False
                or auth_doc.get("model_id") != model_id
                or auth_doc.get("eos_id_set") != exp_eos_sorted
                or auth_doc.get("decoding_config") != FROZEN_TEACHER_DECODING_CONFIG
                or auth_doc.get("ordered_prompts_sha256") != exp_in_sha
                or auth_doc.get("output_file_sha256") != act_out_sha
            ):
                return None
            cached_rows = [json.loads(ln) for ln in raw_durable_bytes.decode("utf-8").splitlines() if ln.strip()]
            return _validate_generated_trajectory_rows_strict(cached_rows, prompts_batch, model_id, str(durable_out))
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
            "eos_id_set": sorted(_resolve_strict_teacher_eos_set(model_id)),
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
            max_eos_rate_abs_diff=0.08,
            max_full_corpus_eos_rate_abs_diff=0.035,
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
            dry_hq_rows = [
                json.loads(ln)
                for ln in (dry_held_dir / "math_heldout_1600_questions.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            dry_olmo_hp0, _ = build_true_stop_disabled_prompts("math500", dry_hq_rows, tokenizer=o_stu_tok, use_concise_boxed_math=False)
            dry_olmo_hfair, _ = build_true_stop_disabled_prompts("math500", dry_hq_rows, tokenizer=o_stu_tok, use_concise_boxed_math=True)
            dry_max_olmo_ptoks = max(len(o_stu_tok.encode(p_str, add_special_tokens=True)) for p_str in (dry_olmo_hp0 + dry_olmo_hfair))
            if dry_max_olmo_ptoks + 2048 > 4096:
                raise RuntimeError(
                    f"Dry-run MATH-Heldout-1600 rendered prompt ({dry_max_olmo_ptoks} OLMo-2 tokens) + 2048 exceeds OLMo-2 4,096 context window (`Opus R15-5 / Astra R16 §5.2` fail-closed)!"
                )
            dry_summary = {
                "status": "dry_run_no_gpu_passed",
                "max_olmo2_rendered_prompt_tokens": int(dry_max_olmo_ptoks),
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

    # 5. Evaluate OLMo-2 Orig GSM8K natural-EOS precondition (>= 80%) ONCE globally via shared atomic & CAS-protected publisher (`Astra R11-2`)!
    olmo_precond_dir = work_dir / "olmo2_precondition"
    olmo_precond_doc, _ = _publish_or_reuse_olmo2_orig_evidence_cas(
        api=api,
        tok=tok,
        work_dir=work_dir,
        eval_out_dir=olmo_precond_dir,
        probe_jsonl=(data_dir / "olmo2_probe.jsonl"),
        hold_solo_lock=True,
        ctx="prepare_step2_assets OLMo-2 Orig precondition",
    )

    # 6. Write verified corpora + `.meta.json` and build zero-overlap `MATH-Heldout-1600`
    qwen_t_meta_extra = {**qwen_r_rep, **qwen_joint_rep}
    if not qwen_t_has_explicit_dec:
        qwen_t_meta_extra["historical_source_decoding_provenance"] = (
            "pinned_canonical_stage2_corpus_without_embedded_source_decoding_config"
        )
    olmo_t_meta_extra = {**olmo_r_rep, **olmo_joint_rep}
    if not olmo_t_has_explicit_dec:
        olmo_t_meta_extra["historical_source_decoding_provenance"] = (
            "pinned_canonical_stage2_corpus_without_embedded_source_decoding_config"
        )
    corpora_to_write = [
        (qwen_r, "qwen3_step2_source_r.jsonl", "qwen3_step2_source_r", R_GENERATOR_ID, "qwen3", "source_ground_truth", None, {**qwen_r_rep, **qwen_joint_rep}),
        (
            qwen_t,
            "qwen3_step2_teacher_t.jsonl",
            "qwen3_step2_teacher_t",
            "Qwen/Qwen3-8B",
            "qwen3",
            "teacher_trajectories",
            (FROZEN_TEACHER_DECODING_CONFIG if qwen_t_has_explicit_dec else None),
            qwen_t_meta_extra,
        ),
        (qwen_n, "qwen3_step2_nonmath_n.jsonl", "qwen3_step2_nonmath_n", "Qwen/Qwen3-8B", "qwen3", "non_math_teacher_trajectories", FROZEN_TEACHER_DECODING_CONFIG, qwen_n_rep),
        (olmo_r, "olmo2_step2_source_r.jsonl", "olmo2_step2_source_r", R_GENERATOR_ID, "olmo2", "source_ground_truth", None, {**olmo_r_rep, **olmo_joint_rep}),
        (
            olmo_t,
            "olmo2_step2_teacher_t.jsonl",
            "olmo2_step2_teacher_t",
            "allenai/OLMo-2-1124-7B-Instruct",
            "olmo2",
            "teacher_trajectories",
            (FROZEN_TEACHER_DECODING_CONFIG if olmo_t_has_explicit_dec else None),
            olmo_t_meta_extra,
        ),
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
    # Opus R15-5 Fix: Verify every rendered `MATH-Heldout-1600` prompt (both plain 4-shot and concise boxed) fits within
    # OLMo-2's 4,096 context window (`prompt_tokens + 2048 <= 4096`, i.e., `prompt_tokens <= 2048`) during asset prep!
    hq_prep_rows = [
        json.loads(ln)
        for ln in (held_dir / "math_heldout_1600_questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    olmo_hp0, _ = build_true_stop_disabled_prompts("math500", hq_prep_rows, tokenizer=o_stu_tok, use_concise_boxed_math=False)
    olmo_hfair, _ = build_true_stop_disabled_prompts("math500", hq_prep_rows, tokenizer=o_stu_tok, use_concise_boxed_math=True)
    max_olmo_held_prompt_toks = max(
        len(o_stu_tok.encode(p_str, add_special_tokens=True)) for p_str in (olmo_hp0 + olmo_hfair)
    )
    if max_olmo_held_prompt_toks + 2048 > 4096:
        raise RuntimeError(
            f"MATH-Heldout-1600 rendered prompt ({max_olmo_held_prompt_toks} OLMo-2 tokens) + 2048 exceeds OLMo-2 4,096 context window (`Opus R15-5` fail-closed)!"
        )
    held_manifest["max_olmo2_rendered_prompt_tokens"] = int(max_olmo_held_prompt_toks)
    held_manifest.pop("manifest_body_sha256", None)
    held_manifest["manifest_body_sha256"] = _canonical_hash(held_manifest)
    (held_dir / "math_heldout_1600_manifest.json").write_text(json.dumps(held_manifest, indent=2), encoding="utf-8")

    for hfn in ("math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl", "math_heldout_1600_manifest.json"):
        ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}", path_or_fileobj=str(held_dir / hfn)))

    corp_parent_rev = _verify_pinned_hf_client_signatures(
        api, hf_hub_download, "prepare_step2_assets corpora publication", refresh_repo_info=True
    )
    api.create_commit(
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
        operations=ops,
        commit_message=f"[neo-step2-prep] Freeze 10k R/T/N/OLMo corpora + MATH-Heldout-1600 ({held_manifest['questions_sha256'][:12]})",
        parent_commit=corp_parent_rev,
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

    bound_shas_s1 = verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    verify_sidecar_code_sandbox_preflight()
    preflight = _startup_preflight_banner(require_datacenter_gpu=True)
    probe_p = work_dir / "data_cache" / "qwen3_probe.jsonl"
    if probe_p.is_file():
        pre_probe_sha = hashlib.sha256(probe_p.read_bytes()).hexdigest()
        if pre_probe_sha != CANONICAL_QWEN3_PROBE_SHA256:
            raise RuntimeError(
                f"Step-1 Gate 1A qwen3_probe.jsonl SHA-256 mismatch: actual={pre_probe_sha} != canonical={CANONICAL_QWEN3_PROBE_SHA256}!"
            )
    api, tok = _get_private_hf_api()
    inspected_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, "step1_audit", refresh_repo_info=True)
    remote_files = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev))

    bundles_dir = work_dir / "step1_bundles"
    merged_dir = work_dir / "step1_merged"
    peft_dir = work_dir / "step1_peft"
    out_dir = work_dir / "results_step1_audit_v1_1"
    s1_dl_cache = work_dir / f"_step1_hf_dl_{os.getpid()}_{uuid.uuid4().hex}"
    for d in (bundles_dir, merged_dir, peft_dir, out_dir, s1_dl_cache):
        d.mkdir(parents=True, exist_ok=True)

    try:
        probe_p = work_dir / "data_cache" / "qwen3_probe.jsonl"
        probe_p.parent.mkdir(parents=True, exist_ok=True)
        dl_pr = hf_hub_download(
            repo_id=PRIVATE_HF_REPO,
            repo_type="model",
            filename=f"{PRIVATE_HF_SUBDIR}/data_cache/qwen3_probe.jsonl",
            token=tok,
            revision=inspected_rev,
            cache_dir=str(s1_dl_cache),
            force_download=True,
        )
        pr_raw_b = Path(dl_pr).read_bytes()
        if probe_p.is_file() and hashlib.sha256(probe_p.read_bytes()).hexdigest() != hashlib.sha256(pr_raw_b).hexdigest():
            raise RuntimeError("Step-1 pre-existing local qwen3_probe.jsonl contradicts pinned remote revision (`Astra R14-7B`)!")
        probe_p.write_bytes(pr_raw_b)
        actual_probe_sha256 = hashlib.sha256(pr_raw_b).hexdigest()
        if actual_probe_sha256 != CANONICAL_QWEN3_PROBE_SHA256:
            raise RuntimeError(
                f"Step-1 Gate 1A qwen3_probe.jsonl SHA-256 mismatch: actual={actual_probe_sha256} != canonical={CANONICAL_QWEN3_PROBE_SHA256}!"
            )
        probe_items = [json.loads(ln) for ln in pr_raw_b.decode("utf-8").splitlines() if ln.strip()]
        if len(probe_items) != 64:
            raise RuntimeError(f"Step-1 Gate 1A qwen3_probe.jsonl expected 64 probe items, got {len(probe_items)}!")

        held_q = work_dir / "heldout_math_1600" / "math_heldout_1600_questions.jsonl"
        held_a = work_dir / "heldout_math_1600" / "math_heldout_1600_answers.jsonl"
        held_m = work_dir / "heldout_math_1600" / "math_heldout_1600_manifest.json"
        req_held_remote = [
            f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_questions.jsonl",
            f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_answers.jsonl",
            f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_manifest.json",
        ]
        if not all(rf_h in remote_files for rf_h in req_held_remote):
            raise RuntimeError(
                "Step-1 audit requires `--phase prepare_step2_assets` to publish `MATH-Heldout-1600` on Private HF FIRST (`Opus N1 / R18` fail-closed)!"
            )
        held_q.parent.mkdir(parents=True, exist_ok=True)
        for hfn, hp in (
            ("math_heldout_1600_questions.jsonl", held_q),
            ("math_heldout_1600_answers.jsonl", held_a),
            ("math_heldout_1600_manifest.json", held_m),
        ):
            dl_h = hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}",
                token=tok,
                revision=inspected_rev,
                cache_dir=str(s1_dl_cache),
                force_download=True,
            )
            Path(hp).write_bytes(Path(dl_h).read_bytes())
        hman_s1 = json.loads(held_m.read_text(encoding="utf-8"))
        if (
            not isinstance(hman_s1, dict)
            or hman_s1.get("benchmark_name") != "MATH-Heldout-1600"
            or hashlib.sha256(held_q.read_bytes()).hexdigest() != hman_s1.get("questions_sha256")
            or hashlib.sha256(held_a.read_bytes()).hexdigest() != hman_s1.get("answers_sha256")
            or _canonical_hash({k: v for k, v in hman_s1.items() if k != "manifest_body_sha256"}) != hman_s1.get("manifest_body_sha256")
        ):
            raise RuntimeError("Step-1 audit MATH-Heldout-1600 manifest/file SHA-256 authentication failed (`Opus N1 / R18`)!")
    finally:
        shutil.rmtree(s1_dl_cache, ignore_errors=True)

    # P0-02 & Astra R14-7 Fix: Resolve the union of ALL Step-1 anchors pinned to `inspected_rev` BEFORE GPU inference
    # and retain immutable `(weights_sha256, raw_weights_sha256, raw_meta_sha256)` digests in Python memory!
    all_needed_ids = sorted(set(STEP1_GATE1A_ANCHOR_IDS) | set(STEP1_FULL_AUDIT_ANCHOR_IDS))
    resolved_bundles: Dict[str, Path] = {}
    verified_bundle_digests: Dict[str, Tuple[str, str, str]] = {}
    missing_historical_bundles: Dict[str, str] = {}
    for rid in all_needed_ids:
        try:
            resolved_bundles[rid] = _pull_vaulted_bundle(
                rid,
                bundles_dir,
                api,
                tok,
                remote_files=remote_files,
                inspected_rev=inspected_rev,
                verified_digests_out=verified_bundle_digests,
            )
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
            "addendum_version": EXPECTED_ADDENDUM3_VERSION,
            "bound_addendum3_sha256": bound_shas_s1,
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

        def _reverify_step1_bundle_before_use(bdir_use: Path, rid_use: str) -> None:
            exp_w_meta = _validate_registered_bundle_meta_strict(rid_use, bdir_use)
            act_raw_w = hashlib.sha256((bdir_use / "adapter_weights.safetensors").read_bytes()).hexdigest()
            act_raw_m = hashlib.sha256((bdir_use / "adapter_meta.json").read_bytes()).hexdigest()
            if rid_use not in verified_bundle_digests:
                raise ValueError(f"Missing immutable in-memory verified digest entry for {rid_use!r} (`Astra R14-7B` fail-closed)!")
            mem_w_sha, mem_raw_w, mem_raw_m = verified_bundle_digests[rid_use]
            if exp_w_meta != mem_w_sha or act_raw_w != mem_raw_w or act_raw_m != mem_raw_m:
                raise ValueError(
                    f"Pre-load bundle tamper/drift vs immutable in-memory vault digest on {rid_use!r} "
                    f"(w={exp_w_meta[:12]}/{mem_w_sha[:12]}, raw_w={act_raw_w[:12]}/{mem_raw_w[:12]}, raw_m={act_raw_m[:12]}/{mem_raw_m[:12]}; `Astra R14-7B` fail-closed)!"
                )

        # 1A-1: LoRA anchors — Same-card A/A + PyTorch FP32-LoRA vs BF16-Merge + vLLM Merged vs Runtime LoRA
        for rid in STEP1_GATE1A_ANCHOR_IDS:
            if rid not in resolved_bundles:
                gate1a_report["anchors"][rid] = {"status": "unavailable_pre_vault"}
                continue
            bdir = resolved_bundles[rid]
            _reverify_step1_bundle_before_use(bdir, rid)
            exp_list = merge_saved_bundle_to_export_dir(bdir, merged_dir / rid, wise_ft_lambdas="1.0", bf16=True)
            m_path = str(exp_list[0][1])
            _reverify_step1_bundle_before_use(bdir, rid)
            p_dir = export_peft_adapter_dir_from_bundle(bdir, peft_dir / rid)
            meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
            r_rank = int(meta.get("lora_rank", 64))

            # Direct PyTorch FP32-LoRA branch vs BF16 merged probe comparison (`P0-03`)
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            pt_merged = AutoModelForCausalLM.from_pretrained(m_path, torch_dtype=torch.bfloat16).to(dev)
            _reverify_step1_bundle_before_use(bdir, rid)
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
            m_eos_ids = resolve_model_eos_id_set(m_path, q_tok, family_hint_override="Qwen/Qwen3-1.7B-Base")
            if m_eos_ids != {151643}:
                raise RuntimeError(f"Gate-1A merged Qwen3 Base student {m_path!r} resolved drifted EOS set {sorted(m_eos_ids)} != [151643] (`Astra R16 §5.2`)!")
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

        if not (held_q.is_file() and held_a.is_file()):
            raise RuntimeError("Step-1 audit missing verified MATH-Heldout-1600 question/answer files (`Opus N1 / R18` fail-closed)!")
        hq_arg = str(held_q)
        ha_arg = str(held_a)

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

        # Also evaluate & atomically CAS-publish OLMo-2 Orig GSM8K precondition in Step 1 (`P1-7` & `Astra R11-2`)!
        _publish_or_reuse_olmo2_orig_evidence_cas(
            api=api,
            tok=tok,
            work_dir=work_dir,
            eval_out_dir=out_dir,
            probe_jsonl=None,
            hold_solo_lock=False,
            ctx="step1_audit OLMo-2 Orig precondition",
        )

        audited_count = 2
        for rid in STEP1_FULL_AUDIT_ANCHOR_IDS:
            if rid not in resolved_bundles:
                continue
            bdir = resolved_bundles[rid]
            _reverify_step1_bundle_before_use(bdir, rid)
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


EXPECTED_ADDENDUM3_VERSION = "addendum_3_v2.11_locked"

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
    local_bound_g1a = verify_addendum3_preregistration_binding(REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md")
    if (
        g1a_rep.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION
        or g1a_rep.get("bound_addendum3_sha256") != local_bound_g1a
    ):
        raise RuntimeError(
            f"Gate 1A report implementation binding mismatch against {EXPECTED_ADDENDUM3_VERSION} 12-file SHA-256 lock (`Astra R17-9/R18` fail-closed)!"
        )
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
        aa_abs_d = _require_finite_float_in(aa, "abs_acc_diff", 0.0, 0.01 + 1e-12, f"Gate 1A {aid} same_card_aa_math500")
        aa_flip_r = _require_finite_float_in(aa, "correctness_flip_rate", 0.0, 0.03 + 1e-12, f"Gate 1A {aid} same_card_aa_math500")
        aa_a = _require_finite_float_in(aa, "acc_a", 0.0, 1.0, f"Gate 1A {aid} same_card_aa_math500")
        aa_b = _require_finite_float_in(aa, "acc_b", 0.0, 1.0, f"Gate 1A {aid} same_card_aa_math500")
        if abs(aa_abs_d - abs(aa_a - aa_b)) > 1e-6:
            raise RuntimeError(
                f"Gate 1A {aid} same_card_aa_math500 abs_acc_diff={aa_abs_d} contradicts |acc_a - acc_b|={abs(aa_a - aa_b)} (`Astra R17-9/R18` fail-closed)!"
            )
        aa_flips = aa.get("correctness_flips")
        if type(aa_flips) is not int or not (0 <= aa_flips <= 500) or abs(aa_flip_r - (aa_flips / 500.0)) > 1e-6:
            raise RuntimeError(
                f"Gate 1A {aid} same_card_aa_math500 correctness_flip_rate={aa_flip_r} contradicts correctness_flips={aa_flips!r}/500 (`Astra R17-9/R18` fail-closed)!"
            )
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
            pt_abs_ce = _require_finite_float_in(pt_ev, "abs_probe_ce_diff", 0.0, 0.05, f"Gate 1A {aid} pytorch_probe")
            _require_finite_float_in(pt_ev, "next_token_argmax_agreement_rate", 0.90, 1.0, f"Gate 1A {aid} pytorch_probe")
            for opt_pt_k in ("kl_runtime_fp32_to_merged_bf16", "terminal_eos_prob_abs_diff_median"):
                if opt_pt_k in pt_ev:
                    _require_finite_float_in(pt_ev, opt_pt_k, 0.0, 1e6, f"Gate 1A {aid} pytorch_probe")
            pt_m_ce = _require_finite_float_in(pt_ev, "merged_bf16_probe_ce", 0.0, 1e6, f"Gate 1A {aid} pytorch_probe")
            pt_r_ce = _require_finite_float_in(pt_ev, "runtime_fp32_lora_probe_ce", 0.0, 1e6, f"Gate 1A {aid} pytorch_probe")
            if abs(pt_abs_ce - abs(pt_m_ce - pt_r_ce)) > 1e-6:
                raise RuntimeError(
                    f"Gate 1A {aid} pytorch_probe abs_probe_ce_diff={pt_abs_ce} contradicts |merged - runtime|={abs(pt_m_ce - pt_r_ce)} (`Astra R17-9/R18` fail-closed)!"
                )
            _require_exact_int(mr_ev, "n_items", 500, f"Gate 1A {aid} vllm_merged_vs_runtime")
            # Fable P1-1 Fix: Gate fail-closed strictly on same-card A/A repeatability + PyTorch probe equivalence;
            # validate vLLM merged-vs-runtime accuracy drift as finite in [0, 1] and report descriptively!
            mr_abs_d = _require_finite_float_in(mr_ev, "abs_acc_diff", 0.0, 1.0, f"Gate 1A {aid} vllm_merged_vs_runtime")
            mr_a = _require_finite_float_in(mr_ev, "acc_a", 0.0, 1.0, f"Gate 1A {aid} vllm_merged_vs_runtime")
            mr_b = _require_finite_float_in(mr_ev, "acc_b", 0.0, 1.0, f"Gate 1A {aid} vllm_merged_vs_runtime")
            if abs(mr_abs_d - abs(mr_a - mr_b)) > 1e-6:
                raise RuntimeError(
                    f"Gate 1A {aid} vllm_merged_vs_runtime abs_acc_diff={mr_abs_d} contradicts |acc_a - acc_b|={abs(mr_a - mr_b)} (`Astra R17-9/R18` fail-closed)!"
                )
            mr_flips = mr_ev.get("correctness_flips")
            mr_fr = _require_finite_float_in(mr_ev, "correctness_flip_rate", 0.0, 1.0, f"Gate 1A {aid} vllm_merged_vs_runtime")
            if type(mr_flips) is not int or not (0 <= mr_flips <= 500) or abs(mr_fr - (mr_flips / 500.0)) > 1e-6:
                raise RuntimeError(
                    f"Gate 1A {aid} vllm_merged_vs_runtime correctness_flip_rate={mr_fr} contradicts correctness_flips={mr_flips!r}/500 (`Astra R17-9/R18` fail-closed)!"
                )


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
    kbare_audit_metrics: Optional[Dict[str, Any]] = None,
    kchat_audit_metrics: Optional[Dict[str, Any]] = None,
    interm_dose_verified_endpoints: Optional[Dict[str, Dict[str, float]]] = None,
    doselam0_audit_metrics: Optional[Dict[str, Any]] = None,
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
    n_cal_tok = w_doc.get("calibration_non_mcq_tokens")
    n_ver_tok = w_doc.get("verification_non_mcq_tokens")
    if type(n_cal_tok) is not int or n_cal_tok < 32 or type(n_ver_tok) is not int or n_ver_tok < 32:
        raise RuntimeError(
            f"{ctx}: missing or invalid `calibration_non_mcq_tokens`={n_cal_tok!r} / `verification_non_mcq_tokens`={n_ver_tok!r} (expected ints >= 32; `Astra R13-6`)!"
        )

    sol = w_doc.get("solver_result")
    if not isinstance(sol, dict):
        raise RuntimeError(f"{ctx}: missing solver_result dictionary!")
    for req_sol_k in (
        "target_kl",
        "rel_tol",
        "converged_within_tol",
        "converged_within_5pct",
        "lambda_star",
        "achieved_calibration_kl",
        "relative_error",
        "iterations",
        "search_trace",
    ):
        if req_sol_k not in sol:
            raise RuntimeError(f"{ctx}: solver_result missing mandatory field {req_sol_k!r} (`Astra R11-4`)!")

    lam_star = _require_finite_float_in(w_doc, "lambda_star", 0.0, 1.25, ctx)
    sol_lam = _require_finite_float_in(sol, "lambda_star", 0.0, 1.25, f"{ctx} solver_result")
    lam_star_r = Fraction(str(float(lam_star)))
    sol_lam_r = Fraction(str(float(sol_lam)))
    if lam_star_r != sol_lam_r:
        raise RuntimeError(f"{ctx}: lambda_star={lam_star!r} != solver_result.lambda_star={sol_lam!r} (`Astra R11-4`)!")

    kb_cal = _require_finite_float_in(w_doc, "kbare_calibration_kl", 1e-12, 1e6, ctx)
    kb_ver = _require_finite_float_in(w_doc, "kbare_verification_kl", 1e-12, 1e6, ctx)
    sol_tgt = _require_finite_float_in(sol, "target_kl", 1e-12, 1e6, f"{ctx} solver_result")
    if Fraction(str(float(sol_tgt))) != Fraction(str(float(kb_cal))):
        raise RuntimeError(f"{ctx}: solver_result.target_kl={sol_tgt!r} != kbare_calibration_kl={kb_cal!r} (`Astra R10-3/R11-4`)!")
    sol_tol_val = _require_finite_float_in(sol, "rel_tol", 1e-9, 0.05, f"{ctx} solver_result")
    sol_tol_r = Fraction(str(float(sol_tol_val)))
    if sol_tol_r != Fraction(1, 200):
        raise RuntimeError(f"{ctx}: solver_result.rel_tol={sol_tol_val!r} != registered 0.005 (`Astra R11-4`)!")

    ach_cal = _require_finite_float_in(sol, "achieved_calibration_kl", 0.0, 1e6, f"{ctx} solver_result")
    ach_cal_r = Fraction(str(float(ach_cal)))
    sol_rel = _require_finite_float_in(sol, "relative_error", 0.0, 1e6, f"{ctx} solver_result")
    recomp_cal_rel_r, recomp_cal_rel, cal_5pct_ok = exact_kl_relative_error_and_within_tol(ach_cal, kb_cal)
    _, _, cal_tol_ok = exact_kl_relative_error_and_within_tol(ach_cal, kb_cal, tol_fraction=sol_tol_r)
    if abs(recomp_cal_rel - sol_rel) > 1e-12:
        raise RuntimeError(f"{ctx}: calibration KL relative error={recomp_cal_rel:.12f} != recorded={sol_rel:.12f} (`Astra R11-4`)!")

    if type(sol.get("converged_within_tol")) is not bool:
        raise RuntimeError(f"{ctx}: solver_result missing mandatory boolean `converged_within_tol` (`Astra R10-3`)!")
    if sol["converged_within_tol"] is not cal_tol_ok:
        raise RuntimeError(
            f"{ctx}: solver_result.converged_within_tol={sol['converged_within_tol']} contradicts exact relative error {recomp_cal_rel:.8f} vs rel_tol={sol_tol_val} (`Astra R10-3/R11-4`)!"
        )
    if sol["converged_within_tol"] is True and not cal_5pct_ok:
        raise RuntimeError(f"{ctx}: solver_result claims converged_within_tol=True while calibration error {recomp_cal_rel:.8f} > 5% (`Astra R10-3`)!")
    if type(sol["converged_within_5pct"]) is not bool or sol["converged_within_5pct"] is not cal_5pct_ok:
        raise RuntimeError(
            f"{ctx}: solver_result.converged_within_5pct={sol.get('converged_within_5pct')!r} contradicts exact 5% check ({cal_5pct_ok}; `Astra R10-3/R11-4`)!"
        )

    raw_trace = sol.get("search_trace")
    if not isinstance(raw_trace, list) or len(raw_trace) == 0:
        raise RuntimeError(f"{ctx}: solver_result missing mandatory non-empty `search_trace` (`Astra R10-3`)!")
    _require_exact_int(sol, "iterations", len(raw_trace), f"{ctx} solver_result")
    parsed_trace: List[Tuple[Fraction, Fraction, Fraction]] = []
    matched_trace_indices: List[int] = []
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
        tl_r, tk_r = Fraction(str(tl_f)), Fraction(str(tk_f))
        if tl_r == Fraction(0) and tk_r != Fraction(0):
            raise RuntimeError(
                f"{ctx}: physical identity violation in search_trace[{t_i}]: KL(Orig || W_0) must equal exact 0.0 at lambda=0.0, got {tk_f!r} (`Astra R14-6A/R15-7B` fail-closed)!"
            )
        t_rel_r, _, _ = exact_kl_relative_error_and_within_tol(tk_f, kb_cal)
        parsed_trace.append((tl_r, tk_r, t_rel_r))
        if tl_r == sol_lam_r and tk_r == ach_cal_r:
            matched_trace_indices.append(t_i)
    if parsed_trace[0][0] != Fraction(0) or parsed_trace[0][1] != Fraction(0):
        raise RuntimeError(
            f"{ctx}: search_trace[0]={raw_trace[0]!r} must start at exact Orig point [0.0, 0.0] (`Astra R14-6A/R15-7B` fail-closed)!"
        )
    if sol_lam_r == Fraction(0) and ach_cal_r != Fraction(0):
        raise RuntimeError(
            f"{ctx}: impossible achieved_calibration_kl={ach_cal!r} != 0.0 at lambda_star=0.0 (`Astra R14-6A/R15-7B` fail-closed)!"
        )
    if not matched_trace_indices:
        raise RuntimeError(
            f"{ctx}: selected (lambda_star={sol_lam!r}, achieved_calibration_kl={ach_cal!r}) does NOT exactly match ANY measurement in solver_result.search_trace (`Astra R11-4`)!"
        )
    min_trace_rel_r = min(t[2] for t in parsed_trace)
    if sol["converged_within_tol"] is True:
        last_lam_r, last_kl_r, _ = parsed_trace[-1]
        if last_lam_r != sol_lam_r or last_kl_r != ach_cal_r:
            raise RuntimeError(
                f"{ctx}: converged solver_result selected ({sol_lam!r}, {ach_cal!r}) instead of terminal converged iterate ({float(last_lam_r)!r}, {float(last_kl_r)!r}) (`Astra R10-3/R11-4`)!"
            )
        if any(t[2] <= sol_tol_r for t in parsed_trace[:-1]):
            raise RuntimeError(
                f"{ctx}: non-terminal trace iterate already satisfied rel_tol={sol_tol_val} before terminal iterate (`Astra R11-4`)!"
            )
    else:
        if recomp_cal_rel_r != min_trace_rel_r:
            raise RuntimeError(
                f"{ctx}: non-converged solver_result selected suboptimal trace point (rel={float(recomp_cal_rel_r):.8f} != min={float(min_trace_rel_r):.8f}; `Astra R10-3/R11-4`)!"
            )
        if min_trace_rel_r <= sol_tol_r:
            raise RuntimeError(
                f"{ctx}: solver_result claims converged_within_tol=False despite trace achieving rel_err={float(min_trace_rel_r):.8f} <= rel_tol={sol_tol_val} (`Astra R10-3/R11-4`)!"
            )

    replay_cursor = [0]

    def _deterministic_trace_replay(req_lam: float) -> float:
        idx_c = replay_cursor[0]
        if idx_c >= len(raw_trace):
            raise RuntimeError(
                f"{ctx}: solver_result.search_trace ended prematurely at step {idx_c} before deterministic request lambda={req_lam!r} (`Astra R12-4`)!"
            )
        obs_lam_f = float(raw_trace[idx_c][0])
        obs_kl_f = float(raw_trace[idx_c][1])
        if Fraction(str(obs_lam_f)) != Fraction(str(float(req_lam))):
            raise RuntimeError(
                f"{ctx}: impossible solver trace at step {idx_c}: recorded lambda={obs_lam_f!r} != deterministic solver request {float(req_lam)!r} (`Astra R12-4`)!"
            )
        replay_cursor[0] += 1
        return obs_kl_f

    replayed_sol = solve_kl_matched_lambda(
        _deterministic_trace_replay,
        target_kl=kb_cal,
        rel_tol=0.005,
        upper_bound=1.25,
    )
    if replay_cursor[0] != len(raw_trace):
        raise RuntimeError(
            f"{ctx}: solver_result.search_trace contains {len(raw_trace) - replay_cursor[0]} impossible trailing/duplicate observations after deterministic solver termination (`Astra R12-4`)!"
        )
    if (
        Fraction(str(float(replayed_sol["lambda_star"]))) != sol_lam_r
        or Fraction(str(float(replayed_sol["achieved_calibration_kl"]))) != ach_cal_r
        or bool(replayed_sol["converged_within_tol"]) is not bool(sol["converged_within_tol"])
        or bool(replayed_sol["converged_within_5pct"]) is not bool(sol["converged_within_5pct"])
        or int(replayed_sol["iterations"]) != int(sol["iterations"])
    ):
        raise RuntimeError(
            f"{ctx}: solver_result fields contradict deterministic solver replay {replayed_sol!r} (`Astra R12-4`)!"
        )

    kc_ver = _require_finite_float_in(w_doc, "kchat_lambda_verification_kl", 0.0, 1e6, ctx)
    if sol_lam_r == Fraction(0) and Fraction(str(float(kc_ver))) != Fraction(0):
        raise RuntimeError(
            f"{ctx}: impossible kchat_lambda_verification_kl={kc_ver!r} != 0.0 at lambda_star=0.0 (`Astra R14-6A/R15-7B` fail-closed)!"
        )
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
        sc_fb_all = _verify_five_bucket_position_kl_gate_strict(
            sidecar_audit_metrics,
            expected_run_id=exp_run_id,
            is_zero_dose=(sol_lam_r == Fraction(0)),
            require_split_half=True,
            ctx=f"{ctx} sidecar",
        )
        sc_kl_verified = float(sc_fb_all["scalar_kl_full_vocab"])
        sc_non_mcq_tok = int(sc_fb_all["non_mcq_total_tokens"])
        if sc_non_mcq_tok != (n_cal_tok + n_ver_tok):
            raise RuntimeError(
                f"{ctx}: sidecar `non_mcq_total_tokens`={sc_non_mcq_tok!r} != calibration_non_mcq_tokens + verification_non_mcq_tokens ({n_cal_tok} + {n_ver_tok} = {n_cal_tok + n_ver_tok}; `Astra R13-6`)!"
            )
        sc_hist_non_mcq_kl = float(sc_fb_all["historical_non_mcq_probe_kl_full_vocab"])
        exp_non_mcq_probe_kl = ((float(n_cal_tok) * ach_cal) + (float(n_ver_tok) * kc_ver)) / float(n_cal_tok + n_ver_tok)
        if abs(sc_hist_non_mcq_kl - exp_non_mcq_probe_kl) > max(1e-7, 1e-6 * exp_non_mcq_probe_kl):
            raise RuntimeError(
                f"{ctx}: sidecar `historical_non_mcq_probe_kl_full_vocab`={sc_hist_non_mcq_kl:.8f} contradicts token-weighted calibration+verification probe KL {exp_non_mcq_probe_kl:.8f} (`Astra R13-6/R14-6B` fail-closed)!"
            )
        if int(sc_fb_all.get("calibration_non_mcq_tokens", -1)) != n_cal_tok or int(sc_fb_all.get("verification_non_mcq_tokens", -1)) != n_ver_tok:
            raise RuntimeError(f"{ctx}: W_lambda sidecar split-half token counts != ({n_cal_tok}, {n_ver_tok}) (`Astra R15-7B/R16-8`)!")
        sc_cal_half_kl = float(sc_fb_all["calibration_half_kl_full_vocab"])
        sc_ver_half_kl = float(sc_fb_all["verification_half_kl_full_vocab"])
        if abs(sc_cal_half_kl - ach_cal) > 1e-8 or abs(sc_ver_half_kl - kc_ver) > 1e-8:
            raise RuntimeError(
                f"{ctx}: W_lambda sidecar split-half KLs ({sc_cal_half_kl:.9f}, {sc_ver_half_kl:.9f}) contradict report ({ach_cal:.9f}, {kc_ver:.9f}; `Astra R15-7B/R16-8B` fail-closed)!"
            )
        if kbare_audit_metrics is None:
            raise RuntimeError(
                f"{ctx}: missing mandatory `kbare_audit_metrics` for K_bare probe KL reconciliation (`Astra R14-6B` fail-closed)!"
            )
        kb_fb_all = _verify_five_bucket_position_kl_gate_strict(
            kbare_audit_metrics,
            expected_run_id=exp_kb_id,
            is_zero_dose=False,
            require_split_half=True,
            ctx=f"{ctx} K_bare sidecar",
        )
        kb_non_mcq_tok = int(kb_fb_all["non_mcq_total_tokens"])
        if kb_non_mcq_tok != (n_cal_tok + n_ver_tok):
            raise RuntimeError(
                f"{ctx}: K_bare sidecar `non_mcq_total_tokens`={kb_non_mcq_tok!r} != {n_cal_tok + n_ver_tok} (`Astra R14-6B` fail-closed)!"
            )
        kb_hist_kl = _require_finite_float_in(
            kb_fb_all, "historical_non_mcq_probe_kl_full_vocab", 1e-12, 1e6, f"{ctx} K_bare historical_non_mcq_probe_kl_full_vocab"
        )
        exp_kb_non_mcq_kl = ((float(n_cal_tok) * kb_cal) + (float(n_ver_tok) * kb_ver)) / float(n_cal_tok + n_ver_tok)
        if abs(kb_hist_kl - exp_kb_non_mcq_kl) > max(1e-7, 1e-6 * exp_kb_non_mcq_kl):
            raise RuntimeError(
                f"{ctx}: K_bare sidecar `historical_non_mcq_probe_kl_full_vocab`={kb_hist_kl:.8f} contradicts token-weighted K_bare calibration+verification probe KL {exp_kb_non_mcq_kl:.8f} (`Astra R14-6B` fail-closed)!"
            )
        if int(kb_fb_all.get("calibration_non_mcq_tokens", -1)) != n_cal_tok or int(kb_fb_all.get("verification_non_mcq_tokens", -1)) != n_ver_tok:
            raise RuntimeError(f"{ctx}: K_bare sidecar split-half token counts != ({n_cal_tok}, {n_ver_tok}) (`Astra R15-7B/R16-8`)!")
        kb_sc_cal_kl = float(kb_fb_all["calibration_half_kl_full_vocab"])
        kb_sc_ver_kl = float(kb_fb_all["verification_half_kl_full_vocab"])
        if abs(kb_sc_cal_kl - kb_cal) > 1e-8 or abs(kb_sc_ver_kl - kb_ver) > 1e-8:
            raise RuntimeError(
                f"{ctx}: K_bare sidecar split-half KLs ({kb_sc_cal_kl:.9f}, {kb_sc_ver_kl:.9f}) contradict report ({kb_cal:.9f}, {kb_ver:.9f}; `Astra R15-7B/R16-8B` fail-closed)!"
            )
        _, _, sc_indep_cal_5pct_ok = exact_kl_relative_error_and_within_tol(sc_cal_half_kl, kb_sc_cal_kl)
        _, _, sc_indep_ver_5pct_ok = exact_kl_relative_error_and_within_tol(sc_ver_half_kl, kb_sc_ver_kl)
        if sc_indep_cal_5pct_ok is not cal_5pct_ok or sc_indep_ver_5pct_ok is not ver_5pct_ok:
            raise RuntimeError(
                f"{ctx}: W_lambda 5% adjudicability from independent sidecar split-half KLs ({sc_indep_cal_5pct_ok}, {sc_indep_ver_5pct_ok}) contradicts report ({cal_5pct_ok}, {ver_5pct_ok}; `Astra R16-8B` fail-closed)!"
            )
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
        kc_fb_all = _verify_five_bucket_position_kl_gate_strict(
            kchat_audit_metrics,
            expected_run_id=exp_kc_id,
            is_zero_dose=False,
            require_split_half=True,
            ctx=f"{ctx} K_chat sidecar",
        )
        kc_kl_verified = float(kc_fb_all["scalar_kl_full_vocab"])
        if int(kc_fb_all.get("calibration_non_mcq_tokens", -1)) != n_cal_tok or int(kc_fb_all.get("verification_non_mcq_tokens", -1)) != n_ver_tok:
            raise RuntimeError(f"{ctx}: K_chat sidecar split-half token counts != ({n_cal_tok}, {n_ver_tok}) (`Astra R16-8`)!")
        kc_sc_cal_kl = float(kc_fb_all["calibration_half_kl_full_vocab"])
        kc_sc_ver_kl = float(kc_fb_all["verification_half_kl_full_vocab"])
        _, _, kc_indep_tol_ok = exact_kl_relative_error_and_within_tol(kc_sc_cal_kl, kb_cal, tol_fraction=sol_tol_r)
        for t_idx_1, (tl_r_1, tk_r_1, _) in enumerate(parsed_trace):
            if tl_r_1 == Fraction(1):
                _, _, tr1_tol_ok = exact_kl_relative_error_and_within_tol(float(tk_r_1), kb_cal, tol_fraction=sol_tol_r)
                if abs(float(tk_r_1) - kc_sc_cal_kl) > 1e-8 or kc_indep_tol_ok is not tr1_tol_ok:
                    raise RuntimeError(
                        f"{ctx}: search_trace[{t_idx_1}] at lambda=1.0 ({float(tk_r_1):.9f}, tol_ok={tr1_tol_ok}) contradicts K_chat sidecar calibration_half_kl_full_vocab ({kc_sc_cal_kl:.9f}, tol_ok={kc_indep_tol_ok}; `Astra R16-8C/R17-8C` fail-closed)!"
                    )
        if kc_indep_tol_ok and sol_lam_r != Fraction(0) and sol_lam_r != Fraction(1):
            raise RuntimeError(
                f"{ctx}: independent K_chat sidecar calibration KL ({kc_sc_cal_kl:.9f}) already satisfies solver rel_tol={sol_tol_val} against target {kb_cal:.9f}, contradicting selected lambda_star={lam_star!r} != 1.0 (`Astra R17-8C` fail-closed)!"
            )
        if aligned_kchat_heldout_vec is None or len(aligned_kchat_heldout_vec) == 0:
            raise RuntimeError(f"{ctx}: missing mandatory aligned_kchat_heldout_vec (`Astra R9-3`)!")
        if sol_lam_r == Fraction(1):
            kc_w_sha = _require_hex64_sha256(kchat_audit_metrics.get("weights_sha256"), f"{ctx} K_chat weights_sha256")
            if exp_w_sha != kc_w_sha:
                raise RuntimeError(
                    f"{ctx}: lambda_star=1.0 W_lambda exported_weights_sha256 ({exp_w_sha}) != K_chat weights_sha256 ({kc_w_sha}; `Astra R15-7B` fail-closed)!"
                )
            if sc_kl_verified is not None and abs(sc_kl_verified - kc_kl_verified) > 1e-6:
                raise RuntimeError(
                    f"{ctx}: lambda_star=1.0 W_lambda scalar_kl ({sc_kl_verified:.8f}) != K_chat scalar_kl ({kc_kl_verified:.8f}; `Astra R15-7B` fail-closed)!"
                )
            if abs(kc_sc_cal_kl - ach_cal) > 1e-8 or abs(kc_sc_ver_kl - kc_ver) > 1e-8:
                raise RuntimeError(
                    f"{ctx}: lambda_star=1.0 W_lambda cal/ver KLs ({ach_cal}, {kc_ver}) != K_chat split-half KLs ({kc_sc_cal_kl}, {kc_sc_ver_kl}; `Astra R15-7B/R16-8C` fail-closed)!"
                )
            if aligned_kchat_selfterm_vec is not None and aligned_kchat_nateos_vec is not None:
                kc_st_lam1 = sum(aligned_kchat_selfterm_vec) / float(len(aligned_kchat_selfterm_vec))
                kc_nat_lam1 = sum(aligned_kchat_nateos_vec) / float(len(aligned_kchat_nateos_vec))
                if abs(recomp_w_st - kc_st_lam1) > 1e-6 or abs(recomp_w_nat - kc_nat_lam1) > 1e-6:
                    raise RuntimeError(
                        f"{ctx}: lambda_star=1.0 W_lambda GSM8K endpoints ({recomp_w_st:.6f}, {recomp_w_nat:.6f}) contradict K_chat ({kc_st_lam1:.6f}, {kc_nat_lam1:.6f}; `Astra R15-7B` fail-closed)!"
                    )
                if aligned_wlam_selfterm_vec is not None and list(aligned_wlam_selfterm_vec) != list(aligned_kchat_selfterm_vec):
                    raise RuntimeError(f"{ctx}: lambda_star=1.0 W_lambda GSM8K paired self_terminated vector != K_chat vector (`Astra R16-8C` fail-closed)!")
                if aligned_wlam_nateos_vec is not None and list(aligned_wlam_nateos_vec) != list(aligned_kchat_nateos_vec):
                    raise RuntimeError(f"{ctx}: lambda_star=1.0 W_lambda GSM8K paired natural_eos vector != K_chat vector (`Astra R16-8C` fail-closed)!")
            if aligned_wlam_heldout_vec is not None:
                w_h_lam1 = sum(aligned_wlam_heldout_vec) / float(len(aligned_wlam_heldout_vec))
                kc_h_lam1 = sum(aligned_kchat_heldout_vec) / float(len(aligned_kchat_heldout_vec))
                if abs(w_h_lam1 - kc_h_lam1) > 1e-6:
                    raise RuntimeError(
                        f"{ctx}: lambda_star=1.0 W_lambda Heldout ({w_h_lam1:.6f}) != K_chat Heldout ({kc_h_lam1:.6f}; `Astra R15-7B` fail-closed)!"
                    )
                if list(aligned_wlam_heldout_vec) != list(aligned_kchat_heldout_vec):
                    raise RuntimeError(f"{ctx}: lambda_star=1.0 W_lambda Heldout paired vector != K_chat vector (`Astra R16-8C` fail-closed)!")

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
        dose0_rid = f"p2_qwen3_1p7b_armKchat_doselam0p0_s{expected_seed}"
        if float(pt_by_rid[dose0_rid]["scalar_kl"]) != 0.0:
            raise RuntimeError(
                f"{ctx}: lambda=0 Orig dose point {dose0_rid} carries non-zero scalar_kl={pt_by_rid[dose0_rid]['scalar_kl']!r} != 0.0 (`Astra R13-6/R15-7B` fail-closed)!"
            )
        if sidecar_audit_metrics is not None:
            if doselam0_audit_metrics is None:
                raise RuntimeError(f"{ctx}: missing mandatory `doselam0_audit_metrics` for lambda=0 Orig identity verification (`Astra R13-6`)!")
            verify_orig_audit_metrics_identity_strict(
                doselam0_audit_metrics,
                expected_run_id=dose0_rid,
                expected_model_path="Qwen/Qwen3-1.7B-Base",
                ctx=f"{ctx} lambda=0 Orig identity",
            )
            _verify_five_bucket_position_kl_gate_strict(
                doselam0_audit_metrics,
                expected_run_id=dose0_rid,
                is_zero_dose=True,
                require_split_half=True,
                ctx=f"{ctx} doselam0p0",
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
                if "calibration_half_kl" in ev_int:
                    ev_cal_kl = float(ev_int["calibration_half_kl"])
                    _, _, ev_indep_tol_ok = exact_kl_relative_error_and_within_tol(ev_cal_kl, kb_cal, tol_fraction=sol_tol_r)
                    for t_idx_i, (tl_r_i, tk_r_i, _) in enumerate(parsed_trace):
                        if tl_r_i == Fraction(str(exp_int_lam)):
                            _, _, tr_i_tol_ok = exact_kl_relative_error_and_within_tol(float(tk_r_i), kb_cal, tol_fraction=sol_tol_r)
                            if abs(float(tk_r_i) - ev_cal_kl) > 1e-8 or ev_indep_tol_ok is not tr_i_tol_ok:
                                raise RuntimeError(
                                    f"{ctx}: search_trace[{t_idx_i}] at grid dose lambda={exp_int_lam} ({float(tk_r_i):.9f}, tol_ok={tr_i_tol_ok}) "
                                    f"contradicts {int_rid} sidecar calibration_half_kl_full_vocab ({ev_cal_kl:.9f}, tol_ok={ev_indep_tol_ok}; `Astra R17-8/R18` fail-closed)!"
                                )
                if Fraction(str(exp_int_lam)) == sol_lam_r:
                    if "calibration_half_kl" in ev_int and abs(float(ev_int["calibration_half_kl"]) - ach_cal) > 1e-8:
                        raise RuntimeError(
                            f"{ctx}: repeated dose {int_rid} (lambda={exp_int_lam}) calibration_half_kl={ev_int['calibration_half_kl']} != W_lambda achieved_calibration_kl={ach_cal} (`Astra R17-8D` fail-closed)!"
                        )
                    if "verification_half_kl" in ev_int and abs(float(ev_int["verification_half_kl"]) - kc_ver) > 1e-8:
                        raise RuntimeError(
                            f"{ctx}: repeated dose {int_rid} (lambda={exp_int_lam}) verification_half_kl={ev_int['verification_half_kl']} != W_lambda kchat_lambda_verification_kl={kc_ver} (`Astra R17-8D` fail-closed)!"
                        )
                    if sc_kl_verified is not None and abs(float(ev_int["scalar_kl"]) - sc_kl_verified) > 1e-8:
                        raise RuntimeError(
                            f"{ctx}: repeated dose {int_rid} (lambda={exp_int_lam}) scalar_kl={ev_int['scalar_kl']} != W_lambda scalar_kl={sc_kl_verified} (`Astra R17-8D` fail-closed)!"
                        )
                    if (
                        abs(float(ev_int["gsm8k_self_terminated_acc"]) - recomp_w_st) > 1e-6
                        or abs(float(ev_int["gsm8k_natural_eos_before_delim"]) - recomp_w_nat) > 1e-6
                    ):
                        raise RuntimeError(
                            f"{ctx}: repeated dose {int_rid} (lambda={exp_int_lam}) GSM8K endpoints contradict W_lambda (`Astra R17-8D` fail-closed)!"
                        )
                    if aligned_wlam_heldout_vec is not None and len(aligned_wlam_heldout_vec) > 0:
                        _rw_h_dup = sum(aligned_wlam_heldout_vec) / float(len(aligned_wlam_heldout_vec))
                        if abs(float(ev_int["heldout1600_fair_first_acc"]) - _rw_h_dup) > 1e-6:
                            raise RuntimeError(
                                f"{ctx}: repeated dose {int_rid} (lambda={exp_int_lam}) Heldout endpoint contradicts W_lambda (`Astra R17-8D` fail-closed)!"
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
    for int_k in ("target_steps", "completed_steps", "world_size", "samples_consumed", "effective_supervised_tokens"):
        if type(man[int_k]) is not int:
            raise RuntimeError(f"train_manifest.json on {rdir.name} field {int_k!r}={man[int_k]!r} must be exact integer (`Astra R16-6` fail-closed)!")
    if man["target_steps"] != STEP2_TARGET_STEPS or man["completed_steps"] != STEP2_TARGET_STEPS:
        raise RuntimeError(f"Step count mismatch on {rdir.name}: target={man['target_steps']}, completed={man['completed_steps']} != 625")
    if type(td.get("completed_steps")) is not int or td["completed_steps"] != STEP2_TARGET_STEPS:
        raise RuntimeError(f"TRAIN_DONE.json completed_steps ({td.get('completed_steps')!r}) != 625 on {rdir.name}")

    cfg = man["config"]
    if not isinstance(cfg, dict) or "per_device_batch_size" not in cfg or "grad_accum_steps" not in cfg:
        raise RuntimeError(f"train_manifest.json config missing batch/grad_accum fields on {rdir.name}")
    if type(cfg["per_device_batch_size"]) is not int or type(cfg["grad_accum_steps"]) is not int:
        raise RuntimeError(f"train_manifest.json config batch/grad_accum must be exact ints on {rdir.name} (`Astra R16-6`)!")
    if man["world_size"] != 1:
        raise RuntimeError(f"Expected world_size=1 on {rdir.name}, got {man['world_size']}")
    if cfg["per_device_batch_size"] != 4 or cfg["grad_accum_steps"] != 4:
        raise RuntimeError(f"Micro-batch/grad-accum drift on {rdir.name}: mb={cfg['per_device_batch_size']}, ga={cfg['grad_accum_steps']}")
    if man["samples_consumed"] != STEP2_REQUIRED_EXAMPLES:
        raise RuntimeError(f"Consumed examples ({man['samples_consumed']}) != {STEP2_REQUIRED_EXAMPLES} on {rdir.name}")
    if man["effective_supervised_tokens"] <= 0:
        raise RuntimeError(f"Invalid effective_supervised_tokens={man['effective_supervised_tokens']} on {rdir.name}")
    if str(man["probe_sha256"]) != str(expected_probe_sha):
        raise RuntimeError(f"Manifest probe_sha256 mismatch on {rdir.name}: {man['probe_sha256']} != {expected_probe_sha}")
    if expected_dataset_sha is not None and str(man["dataset_sha256"]) != str(expected_dataset_sha):
        raise RuntimeError(f"Manifest dataset_sha256 mismatch on {rdir.name}: {man['dataset_sha256']} != {expected_dataset_sha}")
    if str(td.get("probe_sha256") or "") != str(expected_probe_sha):
        raise RuntimeError(f"TRAIN_DONE.json probe_sha256 mismatch on {rdir.name}: {td.get('probe_sha256')} != {expected_probe_sha} (`Astra R16-6`)!")
    if expected_dataset_sha is not None and str(td.get("dataset_sha256") or "") != str(expected_dataset_sha):
        raise RuntimeError(f"TRAIN_DONE.json dataset_sha256 mismatch on {rdir.name}: {td.get('dataset_sha256')} != {expected_dataset_sha} (`Astra R16-6`)!")
    tgp_p = rdir / "training_gpu_provenance.json"
    if tgp_p.is_file():
        tgp_doc = json.loads(tgp_p.read_text(encoding="utf-8"))
        if not isinstance(tgp_doc, dict) or str(tgp_doc.get("probe_sha256") or "") != str(expected_probe_sha):
            raise RuntimeError(f"training_gpu_provenance.json probe_sha256 mismatch on {rdir.name} (`Astra R16-6` fail-closed)!")
        if expected_dataset_sha is not None and str(tgp_doc.get("dataset_sha256") or "") != str(expected_dataset_sha):
            raise RuntimeError(f"training_gpu_provenance.json dataset_sha256 mismatch on {rdir.name} (`Astra R16-6` fail-closed)!")
    return man


def _clone_identical_weight_sidecar_audit(
    res_audit_dir: Path,
    src_rid: str,
    dst_rid: str,
    expected_w_sha: str,
    *,
    include_code_and_mcq: bool,
) -> Dict[str, Any]:
    """
    Clone verified sidecar audit artifacts between two identical-weight evaluations (`lambda* == 1.0` vs `K_chat`,
    or `lambda* in {0.25, 0.50, 0.75, 1.25}` vs `doselam*`) so repeated-dose parity never jitters under duplicate
    vLLM scheduling while rewriting `run_id` and stripping training-only provenance (`Opus R18-B3 / R19-P2.1`).
    """
    src_am_p = res_audit_dir / f"audit_metrics_{src_rid}.json"
    src_am = json.loads(src_am_p.read_text(encoding="utf-8"))
    if str(src_am.get("weights_sha256") or "").strip() != expected_w_sha:
        raise RuntimeError(
            f"Refusing identical-weight sidecar clone {src_rid} -> {dst_rid}: weights_sha256 mismatch ({src_am.get('weights_sha256')} != {expected_w_sha})!"
        )
    req_paired_prefs = (
        "audit_gsm8k_paired_",
        "audit_heldout1600_paired_",
        *(("audit_code_grid_paired_", "audit_mcq_paired_") if include_code_and_mcq else ()),
    )
    for req_p in req_paired_prefs:
        if not (res_audit_dir / f"{req_p}{src_rid}.json").is_file():
            raise RuntimeError(
                f"Refusing identical-weight sidecar clone {src_rid} -> {dst_rid}: missing mandatory paired file {req_p}{src_rid}.json!"
            )
    dst_am = json.loads(json.dumps(src_am))
    dst_am["run_id"] = dst_rid
    dst_am.pop("training_hardware_and_stack", None)
    dst_am["cloned_from_identical_weight_run_id"] = src_rid
    (res_audit_dir / f"audit_metrics_{dst_rid}.json").write_text(json.dumps(dst_am, indent=2), encoding="utf-8")
    for pref_fn in (
        "audit_gsm8k_paired_",
        "audit_math500_paired_",
        "audit_math500_prefix_paired_",
        "audit_heldout1600_paired_",
        *(("audit_code_grid_paired_", "audit_mcq_paired_") if include_code_and_mcq else ()),
    ):
        src_pf = res_audit_dir / f"{pref_fn}{src_rid}.json"
        if src_pf.is_file():
            pf_obj = json.loads(src_pf.read_text(encoding="utf-8"))
            if isinstance(pf_obj, dict) and "run_id" in pf_obj:
                pf_obj["run_id"] = dst_rid
            (res_audit_dir / f"{pref_fn}{dst_rid}.json").write_text(json.dumps(pf_obj), encoding="utf-8")
    return dst_am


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

    raw_probe_b_w = probe_jsonl.read_bytes()
    probe_sha_w = hashlib.sha256(raw_probe_b_w).hexdigest()
    if probe_sha_w != CANONICAL_QWEN3_PROBE_SHA256:
        raise RuntimeError(f"W_lambda probe_jsonl SHA-256 mismatch: {probe_sha_w} != {CANONICAL_QWEN3_PROBE_SHA256}")
    p_rows = [json.loads(ln) for ln in raw_probe_b_w.decode("utf-8").splitlines() if ln.strip()]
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

    # Astra R16-9 Fix: Authenticate K_bare/K_chat bundle bytes + metadata into an immutable private snapshot AND
    # re-verify live bundle digests + registered metadata BEFORE every single merge (solver, lambda*, and intermediate doses)!
    imm_wlam_root = merged_dir / f"_imm_wlam_inputs_s{seed}_{uuid.uuid4().hex}"
    imm_wlam_root.mkdir(parents=True, exist_ok=True)
    imm_probe_p = imm_wlam_root / "qwen3_probe.jsonl"
    imm_probe_p.write_bytes(raw_probe_b_w)
    imm_bundle_map: Dict[str, Tuple[Path, Path, str, str, str]] = {}
    for src_bdir in (kb_bundle_dir, kc_bundle_dir):
        rid_b = src_bdir.name
        w_content_sha = _validate_registered_bundle_meta_strict(rid_b, src_bdir)
        raw_wb = (src_bdir / "adapter_weights.safetensors").read_bytes()
        raw_mb = (src_bdir / "adapter_meta.json").read_bytes()
        raw_w_sha = hashlib.sha256(raw_wb).hexdigest()
        raw_m_sha = hashlib.sha256(raw_mb).hexdigest()
        dst_bdir = imm_wlam_root / rid_b
        dst_bdir.mkdir(parents=True, exist_ok=True)
        (dst_bdir / "adapter_weights.safetensors").write_bytes(raw_wb)
        (dst_bdir / "adapter_meta.json").write_bytes(raw_mb)
        imm_bundle_map[rid_b] = (src_bdir, dst_bdir, w_content_sha, raw_w_sha, raw_m_sha)

    def _verified_wlam_merge(rid_m: str, out_d_m: Path, wise_lam_s: str) -> Path:
        src_bd, imm_bd, exp_wc, exp_rw, exp_rm = imm_bundle_map[rid_m]
        if (
            hashlib.sha256((src_bd / "adapter_weights.safetensors").read_bytes()).hexdigest() != exp_rw
            or hashlib.sha256((src_bd / "adapter_meta.json").read_bytes()).hexdigest() != exp_rm
            or hashlib.sha256((imm_bd / "adapter_weights.safetensors").read_bytes()).hexdigest() != exp_rw
            or hashlib.sha256((imm_bd / "adapter_meta.json").read_bytes()).hexdigest() != exp_rm
        ):
            raise RuntimeError(
                f"W_lambda bundle weight/metadata drift detected mid-evaluation on {rid_m} (`Astra R16-9` fail-closed)!"
            )
        if _validate_registered_bundle_meta_strict(rid_m, imm_bd) != exp_wc:
            raise RuntimeError(f"W_lambda immutable bundle content SHA-256 drift on {rid_m} (`Astra R16-9` fail-closed)!")
        if hashlib.sha256(imm_probe_p.read_bytes()).hexdigest() != probe_sha_w:
            raise RuntimeError(f"W_lambda immutable probe SHA-256 drift (`Astra R16-9` fail-closed)!")
        return merge_saved_bundle_to_export_dir(imm_bd, out_d_m, wise_ft_lambdas=wise_lam_s, bf16=True)[0][1]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    orig_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16).to(dev)
    orig_mod.eval()

    try:
        kb_exp = _verified_wlam_merge(kb_bundle_dir.name, merged_dir / f"_tmp_kb_{seed}", "1.0")
        kb_mod = AutoModelForCausalLM.from_pretrained(str(kb_exp), torch_dtype=torch.bfloat16).to(dev)
        kb_cal_res = compute_five_bucket_position_kl(orig_mod, kb_mod, calib_items, tok)
        kb_ver_res = compute_five_bucket_position_kl(orig_mod, kb_mod, verif_items, tok)
        kb_calib_kl = float(kb_cal_res["scalar_kl_full_vocab"])
        kb_verif_kl = float(kb_ver_res["scalar_kl_full_vocab"])
        calib_non_mcq_toks = int(kb_cal_res["non_mcq_total_tokens"])
        verif_non_mcq_toks = int(kb_ver_res["non_mcq_total_tokens"])
        del kb_mod
        shutil.rmtree(kb_exp, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def _eval_kc_kl(lam: float) -> float:
            tmp_d = merged_dir / f"_tmp_kc_lam_{seed}"
            shutil.rmtree(tmp_d, ignore_errors=True)
            exp_p = _verified_wlam_merge(kc_bundle_dir.name, tmp_d, f"{lam:.8f}")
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
        final_exp = _verified_wlam_merge(kc_bundle_dir.name, merged_dir / f"w_lambda_kchat_s{seed}", f"{lam_star:.8f}")
        w_sha = compute_model_dir_weights_sha256(final_exp)
        w_mod = AutoModelForCausalLM.from_pretrained(str(final_exp), torch_dtype=torch.bfloat16).to(dev)
        w_ver_res = compute_five_bucket_position_kl(orig_mod, w_mod, verif_items, tok)
        if int(w_ver_res["non_mcq_total_tokens"]) != verif_non_mcq_toks:
            raise RuntimeError(
                f"W_lambda verification token-count drift on seed {seed}: {w_ver_res['non_mcq_total_tokens']} != {verif_non_mcq_toks} (`Astra R13-6`)!"
            )
        kc_verif_kl = float(w_ver_res["scalar_kl_full_vocab"])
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
    kb_audit_p = res_audit_dir / f"audit_metrics_{kb_bundle_dir.name}.json"
    kc_audit_p = res_audit_dir / f"audit_metrics_{kc_bundle_dir.name}.json"
    w_run_id = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{seed}"
    try:
        if (
            Fraction(str(float(lam_star))) == Fraction(1)
            and kc_audit_p.is_file()
            and str(json.loads(kc_audit_p.read_text(encoding="utf-8")).get("weights_sha256") or "").strip() == w_sha
        ):
            # Opus R18-B3 Fix: Reuse verified identical-weight K_chat sidecar audit at lambda*=1.0 (zero duplicate vLLM jitter)!
            audit_res = _clone_identical_weight_sidecar_audit(
                res_audit_dir, kc_bundle_dir.name, w_run_id, w_sha, include_code_and_mcq=True
            )
        else:
            audit_res = _run_three_score_audit_in_subprocess(
                str(final_exp),
                run_id=w_run_id,
                out_dir=res_audit_dir,
                orig_model_path="Qwen/Qwen3-1.7B-Base",
                probe_jsonl=imm_probe_p,
                heldout_math_questions_jsonl=held_q,
                heldout_math_answers_jsonl=held_a,
                include_code_grid=True,
                include_mcq_cyclic=True,
            )
    finally:
        shutil.rmtree(final_exp, ignore_errors=True)

    kb_audit = json.loads(kb_audit_p.read_text(encoding="utf-8"))
    kc_audit = json.loads(kc_audit_p.read_text(encoding="utf-8"))
    w_nat_eos = float(audit_res["three_scores_summary"]["gsm8k_natural_eos_before_delim"])
    w_self_term = float(audit_res["three_scores_summary"]["gsm8k_self_terminated_acc"])
    kb_self_term = float(kb_audit["three_scores_summary"]["gsm8k_self_terminated_acc"])
    w_adv_over_kb = w_self_term - kb_self_term
    w_hypothesis_passed = kl_matched_ok and (w_nat_eos >= 0.80) and (w_adv_over_kb >= 0.25)

    # Complete 7-point zero-training pharmacological dose-response curve on seed 31001 (`lambda in {0, 0.25, 0.50, 0.75, lam*, 1.0, 1.25}`)
    dose_curve: List[Dict[str, Any]] = []
    orig_d_res: Optional[Dict[str, Any]] = None
    inshard_interm_ev: Optional[Dict[str, Dict[str, float]]] = None
    if int(seed) == 31001:
        inshard_interm_ev = {}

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
            probe_jsonl=imm_probe_p,
            heldout_math_questions_jsonl=held_q,
            heldout_math_answers_jsonl=held_a,
            include_code_grid=False,
            include_mcq_cyclic=False,
        )
        d0_pt = _extract_dose_point(0.0, orig_d_rid, orig_d_res)
        dose_curve.append(d0_pt)
        d0_fb = (orig_d_res.get("gates") or {}).get("five_bucket_position_kl_1c", {})
        inshard_interm_ev[orig_d_rid] = {
            **{k: float(d0_pt[k]) for k in ("scalar_kl", "gsm8k_natural_eos_before_delim", "gsm8k_self_terminated_acc", "heldout1600_fair_first_acc")},
            "calibration_half_kl": float(d0_fb.get("calibration_half_kl_full_vocab", 0.0)),
            "verification_half_kl": float(d0_fb.get("verification_half_kl_full_vocab", 0.0)),
        }

        for d_lam in (0.25, 0.50, 0.75, 1.25):
            d_tag = str(d_lam).replace(".", "p")
            d_rid = f"p2_qwen3_1p7b_armKchat_doselam{d_tag}_s{seed}"
            d_exp = _verified_wlam_merge(kc_bundle_dir.name, merged_dir / f"w_dose_{d_tag}_s{seed}", f"{d_lam:.8f}")
            try:
                if (
                    Fraction(str(float(d_lam))) == Fraction(str(float(lam_star)))
                    and compute_model_dir_weights_sha256(d_exp) == w_sha
                ):
                    # Opus R18-B3 Fix: Reuse verified identical-weight W_lambda sidecar audit on repeated grid dose!
                    d_res = _clone_identical_weight_sidecar_audit(
                        res_audit_dir, w_run_id, d_rid, w_sha, include_code_and_mcq=False
                    )
                else:
                    d_res = _run_three_score_audit_in_subprocess(
                        str(d_exp),
                        run_id=d_rid,
                        out_dir=res_audit_dir,
                        orig_model_path="Qwen/Qwen3-1.7B-Base",
                        probe_jsonl=imm_probe_p,
                        heldout_math_questions_jsonl=held_q,
                        heldout_math_answers_jsonl=held_a,
                        include_code_grid=False,
                        include_mcq_cyclic=False,
                    )
                d_pt_cur = _extract_dose_point(d_lam, d_rid, d_res)
                dose_curve.append(d_pt_cur)
                d_fb_cur = (d_res.get("gates") or {}).get("five_bucket_position_kl_1c", {})
                inshard_interm_ev[d_rid] = {
                    **{k: float(d_pt_cur[k]) for k in ("scalar_kl", "gsm8k_natural_eos_before_delim", "gsm8k_self_terminated_acc", "heldout1600_fair_first_acc")},
                    "calibration_half_kl": float(d_fb_cur.get("calibration_half_kl_full_vocab", d_pt_cur["scalar_kl"])),
                    "verification_half_kl": float(d_fb_cur.get("verification_half_kl_full_vocab", d_pt_cur["scalar_kl"])),
                }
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
        "calibration_non_mcq_tokens": calib_non_mcq_toks,
        "verification_non_mcq_tokens": verif_non_mcq_toks,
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
    hq_inshard_b = Path(held_q).read_bytes()
    ha_inshard_b = Path(held_a).read_bytes()
    hq_inshard_sha = hashlib.sha256(hq_inshard_b).hexdigest()
    ha_inshard_sha = hashlib.sha256(ha_inshard_b).hexdigest()
    ha_inshard_rows = [json.loads(ln) for ln in ha_inshard_b.decode("utf-8").splitlines() if ln.strip()]
    h_gold_sha_inshard = compute_heldout1600_normalized_gold_map_sha256(ha_inshard_rows)

    shutil.rmtree(imm_wlam_root, ignore_errors=True)
    # Astra R16-5 Fix: Strictly validate W_lambda MCQ & HumanEval+ paired/gate evidence in-shard too!
    verify_mcq_paired_and_audit_metrics_strict(
        json.loads((res_audit_dir / f"audit_mcq_paired_{w_run_id}.json").read_text(encoding="utf-8")),
        audit_res,
        expected_run_id=w_run_id,
        reference_ids=None,
        ctx=f"inshard_wlam_mcq_s{seed}",
    )
    verify_code_grid_paired_and_audit_metrics_strict(
        json.loads((res_audit_dir / f"audit_code_grid_paired_{w_run_id}.json").read_text(encoding="utf-8")),
        audit_res,
        expected_run_id=w_run_id,
        reference_ids=None,
        ctx=f"inshard_wlam_code_s{seed}",
    )
    # Opus R14-3 & Astra R15-7B Fix: Reconstruct ALL paired vectors (including intermediate doses!) from raw paired JSONs!
    inshard_gsm_gold_holder: List[Optional[Dict[str, str]]] = [None]
    inshard_gsm_ids, kb_st_inshard, _, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
        json.loads((res_audit_dir / f"audit_gsm8k_paired_{kb_bundle_dir.name}.json").read_text(encoding="utf-8")),
        kb_audit,
        expected_run_id=kb_bundle_dir.name,
        reference_gold_holder=inshard_gsm_gold_holder,
        ctx=f"inshard_wlam_kbare_s{seed}",
    )
    _, kc_st_inshard, kc_nat_inshard, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
        json.loads((res_audit_dir / f"audit_gsm8k_paired_{kc_bundle_dir.name}.json").read_text(encoding="utf-8")),
        kc_audit,
        expected_run_id=kc_bundle_dir.name,
        reference_ids=inshard_gsm_ids,
        reference_gold_holder=inshard_gsm_gold_holder,
        ctx=f"inshard_wlam_kchat_s{seed}",
    )
    _, w_st_inshard, w_nat_inshard, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
        json.loads((res_audit_dir / f"audit_gsm8k_paired_{w_run_id}.json").read_text(encoding="utf-8")),
        audit_res,
        expected_run_id=w_run_id,
        reference_ids=inshard_gsm_ids,
        reference_gold_holder=inshard_gsm_gold_holder,
        ctx=f"inshard_wlam_s{seed}",
    )
    w_held_doc_inshard = json.loads((res_audit_dir / f"audit_heldout1600_paired_{w_run_id}.json").read_text(encoding="utf-8"))
    kc_held_doc_inshard = json.loads((res_audit_dir / f"audit_heldout1600_paired_{kc_bundle_dir.name}.json").read_text(encoding="utf-8"))
    h_ref_ids, w_held_vec_inshard = verify_heldout1600_paired_and_audit_metrics_strict(
        w_held_doc_inshard,
        audit_res,
        expected_run_id=w_run_id,
        expected_q_sha=hq_inshard_sha,
        expected_a_sha=ha_inshard_sha,
        expected_gold_map_sha=h_gold_sha_inshard,
        reference_ids=None,
        ctx=f"inshard_wlam_held_s{seed}",
    )
    _, kc_held_vec_inshard = verify_heldout1600_paired_and_audit_metrics_strict(
        kc_held_doc_inshard,
        kc_audit,
        expected_run_id=kc_bundle_dir.name,
        expected_q_sha=hq_inshard_sha,
        expected_a_sha=ha_inshard_sha,
        expected_gold_map_sha=h_gold_sha_inshard,
        reference_ids=h_ref_ids,
        ctx=f"inshard_kc_held_s{seed}",
    )
    if int(seed) == 31001 and inshard_interm_ev is not None:
        inshard_interm_ev.clear()
        for _itag_in in ("0p0", "0p25", "0p5", "0p75", "1p25"):
            _irid_in = f"p2_qwen3_1p7b_armKchat_doselam{_itag_in}_s{seed}"
            _iam_in = json.loads((res_audit_dir / f"audit_metrics_{_irid_in}.json").read_text(encoding="utf-8"))
            _ifb_in = _verify_five_bucket_position_kl_gate_strict(
                _iam_in,
                expected_run_id=_irid_in,
                is_zero_dose=(_itag_in == "0p0"),
                require_split_half=True,
                ctx=f"inshard_interm_{_irid_in}",
            )
            _, _ist_in, _inat_in, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
                json.loads((res_audit_dir / f"audit_gsm8k_paired_{_irid_in}.json").read_text(encoding="utf-8")),
                _iam_in,
                expected_run_id=_irid_in,
                reference_ids=inshard_gsm_ids,
                reference_gold_holder=inshard_gsm_gold_holder,
                ctx=f"inshard_interm_gsm_{_irid_in}",
            )
            _, _ih_in = verify_heldout1600_paired_and_audit_metrics_strict(
                json.loads((res_audit_dir / f"audit_heldout1600_paired_{_irid_in}.json").read_text(encoding="utf-8")),
                _iam_in,
                expected_run_id=_irid_in,
                expected_q_sha=hq_inshard_sha,
                expected_a_sha=ha_inshard_sha,
                expected_gold_map_sha=h_gold_sha_inshard,
                reference_ids=h_ref_ids,
                ctx=f"inshard_interm_held_{_irid_in}",
            )
            inshard_interm_ev[_irid_in] = {
                "scalar_kl": float(_ifb_in["scalar_kl_full_vocab"]),
                "calibration_half_kl": float(_ifb_in["calibration_half_kl_full_vocab"]),
                "verification_half_kl": float(_ifb_in["verification_half_kl_full_vocab"]),
                "gsm8k_natural_eos_before_delim": sum(_inat_in) / float(len(_inat_in)),
                "gsm8k_self_terminated_acc": sum(_ist_in) / float(len(_ist_in)),
                "heldout1600_fair_first_acc": sum(_ih_in) / float(len(_ih_in)),
            }
    validate_w_lambda_report_strict(
        doc,
        expected_seed=int(seed),
        lr_s="2e-05",
        aligned_kbare_selfterm_vec=kb_st_inshard,
        aligned_wlam_selfterm_vec=w_st_inshard,
        aligned_wlam_nateos_vec=w_nat_inshard,
        sidecar_audit_metrics=audit_res,
        aligned_kchat_selfterm_vec=kc_st_inshard,
        aligned_kchat_nateos_vec=kc_nat_inshard,
        aligned_wlam_heldout_vec=w_held_vec_inshard,
        aligned_kchat_heldout_vec=kc_held_vec_inshard,
        kbare_audit_metrics=kb_audit,
        kchat_audit_metrics=kc_audit,
        interm_dose_verified_endpoints=inshard_interm_ev,
        doselam0_audit_metrics=orig_d_res,
    )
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


def _stage_and_authenticate_step2_assets_from_pinned_rev(
    *,
    api: Any,
    tok: str,
    work_dir: Path,
    inspected_rev: Optional[str] = None,
    remote_files: Optional[Set[str]] = None,
    ctx: str = "Step-2 pinned asset staging",
) -> Dict[str, Any]:
    """
    Shared fail-closed Step-2 asset staging & dataset/probe/common-prompt identity validator (`Astra R13-4` & `R13-5`):
      1. Downloads all 5 Step-2 corpora (`.jsonl` + `.meta.json`), both probes (`.jsonl` + `.meta.json`), and
         3 `MATH-Heldout-1600` files at an explicit pinned `revision` with `force_download=True` into a private
         per-launch snapshot directory (`work_dir/_step2_asset_snapshot_<pid>_<nonce>`);
      2. Rejects ANY conflicting pre-existing local file in `work_dir/data_cache` or `work_dir/heldout_math_1600`
         (never skipping existing local files);
      3. Runs `verify_heldout_manifest_and_corpus_digests`, 1,600-row Heldout question/answer/ID verification,
         full `validate_dataset_identity(..., expected_count=STEP2_REQUIRED_EXAMPLES, require_probe=True)` across all 5
         corpora + 2 probes (rejecting empty `{}` `.meta.json` or wrong row counts), dry-run stub rejection, AND
         exact ordered `(id, prompt)` common-prompt parity between `R` and `T` for both `Qwen3` and `OLMo-2`!
    """
    from huggingface_hub import hf_hub_download

    if inspected_rev is None:
        rev_sha = _verify_pinned_hf_client_signatures(api, hf_hub_download, ctx, refresh_repo_info=True)
    else:
        _verify_pinned_hf_client_signatures(api, hf_hub_download, ctx, refresh_repo_info=False)
        rev_sha = inspected_rev
    rset = (
        remote_files
        if remote_files is not None
        else set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=rev_sha))
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    shared_data_dir = work_dir / "data_cache"
    shared_held_dir = work_dir / "heldout_math_1600"
    shared_data_dir.mkdir(parents=True, exist_ok=True)
    shared_held_dir.mkdir(parents=True, exist_ok=True)

    snap_root = work_dir / f"_step2_asset_snapshot_{os.getpid()}_{uuid.uuid4().hex}"
    snap_data = snap_root / "data_cache"
    snap_held = snap_root / "heldout_math_1600"
    snap_dl = snap_root / "_hf_dl"
    for _sd in (snap_data, snap_held, snap_dl):
        _sd.mkdir(parents=True, exist_ok=True)

    try:
        def _dl_pinned_bytes(rel_hf_p: str) -> bytes:
            if rel_hf_p not in rset:
                raise RuntimeError(f"{ctx}: missing mandatory pinned Step-2 asset {rel_hf_p} @ {rev_sha[:12]} (`Astra R13-4/R13-5`)!")
            dl_p = hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=rel_hf_p,
                token=tok,
                revision=rev_sha,
                cache_dir=str(snap_dl),
                force_download=True,
            )
            return Path(dl_p).read_bytes()

        asset_specs: List[Tuple[Path, Path, str]] = []
        for hfn in ("math_heldout_1600_manifest.json", "math_heldout_1600_questions.jsonl", "math_heldout_1600_answers.jsonl"):
            asset_specs.append((snap_held / hfn, shared_held_dir / hfn, f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/{hfn}"))
        for cfn in (
            "qwen3_step2_source_r.jsonl",
            "qwen3_step2_teacher_t.jsonl",
            "qwen3_step2_nonmath_n.jsonl",
            "olmo2_step2_source_r.jsonl",
            "olmo2_step2_teacher_t.jsonl",
        ):
            for suf in ("", ".meta.json"):
                asset_specs.append((snap_data / f"{cfn}{suf}", shared_data_dir / f"{cfn}{suf}", f"{PRIVATE_HF_SUBDIR}/step2_corpora/{cfn}{suf}"))
        for pfn in ("qwen3_probe.jsonl", "qwen3_probe.jsonl.meta.json", "olmo2_probe.jsonl", "olmo2_probe.jsonl.meta.json"):
            asset_specs.append((snap_data / pfn, shared_data_dir / pfn, f"{PRIVATE_HF_SUBDIR}/data_cache/{pfn}"))

        pulled_triples: List[Tuple[Path, Path, bytes, str]] = []
        immutable_bytes_by_name: Dict[str, bytes] = {}
        immutable_sha_by_name: Dict[str, str] = {}
        for snap_p, shared_p, rel_p in asset_specs:
            raw_b = _dl_pinned_bytes(rel_p)
            rem_sha = hashlib.sha256(raw_b).hexdigest()
            if shared_p.is_file():
                loc_sha = hashlib.sha256(shared_p.read_bytes()).hexdigest()
                if loc_sha != rem_sha:
                    raise RuntimeError(
                        f"{ctx}: pre-existing local cached asset {shared_p} (sha={loc_sha[:12]}) contradicts pinned remote "
                        f"{rel_p} @ {rev_sha[:12]} (sha={rem_sha[:12]}; `Astra R12-6/R13-4/R13-5` fail-closed)!"
                    )
            pulled_triples.append((snap_p, shared_p, raw_b, rel_p))
            immutable_bytes_by_name[snap_p.name] = raw_b
            immutable_sha_by_name[snap_p.name] = rem_sha

        for snap_p, shared_p, raw_b, _ in pulled_triples:
            # Opus R14-5 & Astra R15-5 Fix: Write strictly into private `snap_root` AND derive all rows + SHA-256 digests
            # strictly from `immutable_bytes_by_name` / `immutable_sha_by_name` (eliminating any intra-staging parse-vs-hash race)!
            snap_p.write_bytes(raw_b)

        hman = verify_heldout_manifest_and_corpus_digests(snap_held, snap_data)
        if hman.get("questions_sha256") != immutable_sha_by_name["math_heldout_1600_questions.jsonl"] or hman.get("answers_sha256") != immutable_sha_by_name["math_heldout_1600_answers.jsonl"]:
            raise RuntimeError(f"{ctx}: MATH-Heldout-1600 manifest digest mismatch against immutable downloaded buffer (`Astra R15-5`)!")
        aud_map_hman = hman.get("audited_corpus_and_probe_sha256")
        if not isinstance(aud_map_hman, dict):
            raise RuntimeError(f"{ctx}: MATH-Heldout-1600 manifest missing audited_corpus_and_probe_sha256 (`Astra R15-5`)!")
        for req_aud_fn in (
            "qwen3_step2_source_r.jsonl",
            "qwen3_step2_teacher_t.jsonl",
            "qwen3_step2_nonmath_n.jsonl",
            "olmo2_step2_source_r.jsonl",
            "olmo2_step2_teacher_t.jsonl",
            "qwen3_probe.jsonl",
            "olmo2_probe.jsonl",
        ):
            if aud_map_hman.get(req_aud_fn) != immutable_sha_by_name[req_aud_fn]:
                raise RuntimeError(
                    f"{ctx}: audited_corpus_and_probe_sha256[{req_aud_fn!r}] contradicts immutable downloaded buffer (`Astra R15-5` fail-closed)!"
                )
        hq_rows = [json.loads(ln) for ln in immutable_bytes_by_name["math_heldout_1600_questions.jsonl"].decode("utf-8").splitlines() if ln.strip()]
        ha_rows = [json.loads(ln) for ln in immutable_bytes_by_name["math_heldout_1600_answers.jsonl"].decode("utf-8").splitlines() if ln.strip()]
        if len(hq_rows) != 1600 or len(ha_rows) != 1600:
            raise RuntimeError(f"{ctx}: MATH-Heldout-1600 expected 1600 question/answer rows (`Astra R13-4/R13-5`)!")
        hq_ids = [str(r.get("id") or "").strip() for r in hq_rows]
        ha_ids = [str(r.get("id") or "").strip() for r in ha_rows]
        if any(not x for x in hq_ids) or hq_ids != ha_ids or len(set(hq_ids)) != 1600:
            raise RuntimeError(f"{ctx}: MATH-Heldout-1600 1600-ID uniqueness/order mismatch (`Astra R13-4/R13-5`)!")
        if "selected_ids_sha256" in hman:
            if _canonical_hash(hq_ids) != _require_hex64_sha256(hman.get("selected_ids_sha256"), f"{ctx} selected_ids_sha256"):
                raise RuntimeError(f"{ctx}: MATH-Heldout-1600 selected_ids_sha256 mismatch (`Astra R13-4/R13-5`)!")
        heldout_gold_map_sha = compute_heldout1600_normalized_gold_map_sha256(ha_rows)

        corpus_identity_specs = (
            ("qwen3_step2_source_r.jsonl", "qwen3_step2_source_r", R_GENERATOR_ID, "qwen3", "qwen3_probe.jsonl", "qwen3_probe"),
            ("qwen3_step2_teacher_t.jsonl", "qwen3_step2_teacher_t", "Qwen/Qwen3-8B", "qwen3", "qwen3_probe.jsonl", "qwen3_probe"),
            ("qwen3_step2_nonmath_n.jsonl", "qwen3_step2_nonmath_n", "Qwen/Qwen3-8B", "qwen3", "qwen3_probe.jsonl", "qwen3_probe"),
            ("olmo2_step2_source_r.jsonl", "olmo2_step2_source_r", R_GENERATOR_ID, "olmo2", "olmo2_probe.jsonl", "olmo2_probe"),
            ("olmo2_step2_teacher_t.jsonl", "olmo2_step2_teacher_t", "allenai/OLMo-2-1124-7B-Instruct", "olmo2", "olmo2_probe.jsonl", "olmo2_probe"),
        )
        parsed_corpora: Dict[str, List[Dict[str, Any]]] = {}
        corpus_map_snap: Dict[str, Tuple[Path, Path]] = {}
        ds_sha_by_tag: Dict[str, str] = {}
        probe_sha_by_tag: Dict[str, str] = {}
        for c_fn, c_tag, c_gen, c_fam, p_fn, p_tag in corpus_identity_specs:
            c_path = snap_data / c_fn
            p_path = snap_data / p_fn
            validate_dataset_identity(
                c_path,
                p_path,
                expected_dataset_tag=c_tag,
                expected_probe_tag=p_tag,
                expected_generator_model=c_gen,
                expected_tokenizer_family=c_fam,
                expected_count=STEP2_REQUIRED_EXAMPLES,
                require_probe=True,
            )
            if hashlib.sha256(c_path.read_bytes()).hexdigest() != immutable_sha_by_name[c_fn] or hashlib.sha256(p_path.read_bytes()).hexdigest() != immutable_sha_by_name[p_fn]:
                raise RuntimeError(f"{ctx}: disk snapshot drift detected during staging of {c_fn} / {p_fn} (`Astra R15-5` fail-closed)!")
            c_rows = [json.loads(ln) for ln in immutable_bytes_by_name[c_fn].decode("utf-8").splitlines() if ln.strip()]
            for r_i, r_o in enumerate(c_rows):
                if not isinstance(r_o, dict):
                    raise RuntimeError(f"{ctx}: non-object JSONL row in {c_fn} at row {r_i} (`Astra R14-4B`)!")
                for req_str_k in ("id", "prompt", "response"):
                    raw_sv = r_o.get(req_str_k)
                    if type(raw_sv) is not str or not raw_sv.strip():
                        raise RuntimeError(
                            f"{ctx}: missing, null, non-string, or empty `{req_str_k}`={raw_sv!r} in {c_fn} at row {r_i} (`Astra R14-4B` fail-closed)!"
                        )
                resp_s = r_o["response"]
                if ("is_dry_run_stub" in r_o and r_o.get("is_dry_run_stub") is not False) or "stub dry-run" in resp_s.lower():
                    raise RuntimeError(f"{ctx}: placeholder dry-run stub detected in {c_fn} at row {r_i} (`Astra R13-4/R13-5`)!")
            parsed_corpora[c_tag] = c_rows
            corpus_map_snap[c_tag] = (c_path, p_path)
            ds_sha_by_tag[c_tag] = immutable_sha_by_name[c_fn]
            probe_sha_by_tag[c_tag] = immutable_sha_by_name[p_fn]

        for p_fn_chk in ("qwen3_probe.jsonl", "olmo2_probe.jsonl"):
            p_raw_b_chk = immutable_bytes_by_name[p_fn_chk]
            if hashlib.sha256((snap_data / p_fn_chk).read_bytes()).hexdigest() != immutable_sha_by_name[p_fn_chk]:
                raise RuntimeError(f"{ctx}: disk snapshot drift detected on {p_fn_chk} (`Astra R15-5` fail-closed)!")
            if p_fn_chk == "qwen3_probe.jsonl" and STEP2_REQUIRED_EXAMPLES == 10000 and CANONICAL_QWEN3_PROBE_SHA256:
                act_qpr_sha = immutable_sha_by_name[p_fn_chk]
                if act_qpr_sha != CANONICAL_QWEN3_PROBE_SHA256:
                    raise RuntimeError(
                        f"{ctx}: staged qwen3_probe.jsonl SHA-256 ({act_qpr_sha}) != pinned canonical {CANONICAL_QWEN3_PROBE_SHA256} (`Astra R14-5B` fail-closed)!"
                    )
            p_rows_chk = [json.loads(ln) for ln in p_raw_b_chk.decode("utf-8").splitlines() if ln.strip()]
            if STEP2_REQUIRED_EXAMPLES == 10000 and len(p_rows_chk) != 64:
                raise RuntimeError(f"{ctx}: expected 64 probe items in {p_fn_chk}, got {len(p_rows_chk)} (`Astra R13-4/R13-5`)!")
            for pr_i, pr_o in enumerate(p_rows_chk):
                if not isinstance(pr_o, dict):
                    raise RuntimeError(f"{ctx}: non-object JSONL row in {p_fn_chk} at row {pr_i} (`Astra R14-4B`)!")
                for req_p_k in ("id", "prompt", "response"):
                    raw_psv = pr_o.get(req_p_k)
                    if type(raw_psv) is not str or not raw_psv.strip():
                        raise RuntimeError(
                            f"{ctx}: missing, null, non-string, or empty `{req_p_k}`={raw_psv!r} in {p_fn_chk} at row {pr_i} (`Astra R14-4B` fail-closed)!"
                        )
                presp_s = pr_o["response"]
                if ("is_dry_run_stub" in pr_o and pr_o.get("is_dry_run_stub") is not False) or "stub dry-run" in presp_s.lower():
                    raise RuntimeError(f"{ctx}: placeholder dry-run stub detected in {p_fn_chk} at row {pr_i} (`Astra R13-4/R13-5`)!")

        for r_tag, t_tag, fam_lbl in (
            ("qwen3_step2_source_r", "qwen3_step2_teacher_t", "Qwen3"),
            ("olmo2_step2_source_r", "olmo2_step2_teacher_t", "OLMo-2"),
        ):
            r_list = parsed_corpora[r_tag]
            t_list = parsed_corpora[t_tag]
            r_pairs = [(x["id"], x["prompt"]) for x in r_list]
            t_pairs = [(x["id"], x["prompt"]) for x in t_list]
            if r_pairs != t_pairs:
                mismatch_idx = next((idx for idx, (a, b) in enumerate(zip(r_pairs, t_pairs)) if a != b), -1)
                raise RuntimeError(
                    f"{ctx}: {fam_lbl} paired common-prompt contract violated between {r_tag} and {t_tag} at row {mismatch_idx} (`Astra R13-4/R13-5` fail-closed)!"
                )

        shutil.rmtree(snap_dl, ignore_errors=True)
        return {
            "revision": rev_sha,
            "remote_files": rset,
            "snapshot_root": snap_root,
            "snap_data_dir": snap_data,
            "snap_held_dir": snap_held,
            "hman": hman,
            "heldout_gold_map_sha256": heldout_gold_map_sha,
            "heldout_ids_sorted": sorted(hq_ids),
            "corpus_map": corpus_map_snap,
            "ds_sha_by_tag": ds_sha_by_tag,
            "probe_sha_by_tag": probe_sha_by_tag,
        }
    except BaseException:
        shutil.rmtree(snap_root, ignore_errors=True)
        raise


def _build_registered_meta_trainable_shapes(cfg: TrainKDConfig) -> Dict[str, Tuple[int, ...]]:
    """
    Construct the exact `model.named_parameters()` trainable shape map on PyTorch `meta` device (zero VRAM/RAM,
    zero network download via registered architecture specs) so pre-CAS `validate_resume_checkpoint_payload`
    enforces full-model recoverability identical to `train_kd.py:2299-2310` (`Astra R18-3` fail-closed).
    """
    from transformers import AutoConfig, AutoModelForCausalLM, Olmo2Config, Qwen3Config

    m_id = str(cfg.student_model).strip()
    if m_id == "Qwen/Qwen3-1.7B-Base":
        arch_cfg = Qwen3Config(
            hidden_size=2048,
            intermediate_size=6144,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        )
    elif m_id == "Qwen/Qwen3-4B-Base":
        arch_cfg = Qwen3Config(
            hidden_size=2560,
            intermediate_size=9728,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        )
    elif m_id == "allenai/OLMo-2-0425-1B":
        arch_cfg = Olmo2Config(
            hidden_size=2048,
            intermediate_size=8192,
            num_hidden_layers=16,
            num_attention_heads=16,
            num_key_value_heads=16,
            vocab_size=100352,
        )
    else:
        try:
            arch_cfg = AutoConfig.from_pretrained(cfg.student_model, local_files_only=True)
        except Exception:
            arch_cfg = AutoConfig.from_pretrained(cfg.student_model)

    sc_spec = resolve_scaling_spec(
        cfg.parameterization,
        cfg.scaling_rule,
        lora_rank=cfg.lora_rank,
        ref_rank=cfg.ref_rank,
        ref_scaling=cfg.ref_scaling,
        init_lora_weights=cfg.init_lora_weights,
        target_modules=cfg.target_modules,
    )
    with torch.device("meta"):
        meta_stu = AutoModelForCausalLM.from_config(arch_cfg)
        meta_stu = apply_parameterization(
            meta_stu,
            mode=cfg.parameterization,
            spec=sc_spec,
            cast_lora_to_fp32=False,
            target_modules=cfg.target_modules,
        )
    return {k: tuple(p.shape) for k, p in meta_stu.named_parameters() if p.requires_grad}


def _verify_step2_training_provenance_corpus_digests_strict(
    thw_doc: Dict[str, Any],
    *,
    run_id: str,
    dataset_tag: str,
    audited_digests: Any,
    ctx: str,
) -> None:
    """Reconcile trainer-recorded `dataset_sha256` & `probe_sha256` against `MATH-Heldout-1600` audited digests (`Astra R13-5`)."""
    if not isinstance(audited_digests, dict):
        raise RuntimeError(f"{ctx}: Heldout manifest missing `audited_corpus_and_probe_sha256` dictionary (`Astra R13-5`)!")
    ds_fn = f"{dataset_tag}.jsonl"
    pr_fn = "olmo2_probe.jsonl" if "olmo2" in dataset_tag else "qwen3_probe.jsonl"
    exp_ds = _require_hex64_sha256(audited_digests.get(ds_fn), f"{ctx} audited digest {ds_fn}")
    exp_pr = _require_hex64_sha256(audited_digests.get(pr_fn), f"{ctx} audited digest {pr_fn}")
    obs_ds = _require_hex64_sha256(thw_doc.get("dataset_sha256"), f"{ctx} {run_id} training_hardware_and_stack.dataset_sha256")
    obs_pr = _require_hex64_sha256(thw_doc.get("probe_sha256"), f"{ctx} {run_id} training_hardware_and_stack.probe_sha256")
    if obs_ds != exp_ds:
        raise RuntimeError(
            f"{ctx}: trained run {run_id} `dataset_sha256`={obs_ds} != pinned audited {ds_fn} digest {exp_ds} (`Astra R13-5` fail-closed)!"
        )
    if obs_pr != exp_pr:
        raise RuntimeError(
            f"{ctx}: trained run {run_id} `probe_sha256`={obs_pr} != pinned audited {pr_fn} digest {exp_pr} (`Astra R13-5` fail-closed)!"
        )
    if pr_fn == "qwen3_probe.jsonl" and STEP2_REQUIRED_EXAMPLES == 10000 and CANONICAL_QWEN3_PROBE_SHA256:
        if exp_pr != CANONICAL_QWEN3_PROBE_SHA256 or obs_pr != CANONICAL_QWEN3_PROBE_SHA256:
            raise RuntimeError(
                f"{ctx}: trained run {run_id} / Heldout manifest `qwen3_probe.jsonl` SHA-256 ({obs_pr} / {exp_pr}) != canonical {CANONICAL_QWEN3_PROBE_SHA256} (`Astra R14-5B` fail-closed)!"
            )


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

    runs_dir = work_dir / f"runs_step2_s{shard_idx}"
    res_p0_dir = work_dir / f"results_step2_p0_s{shard_idx}"
    res_audit_dir = work_dir / f"results_step2_audit_s{shard_idx}"
    merged_dir = work_dir / f"merged_scratch_s{shard_idx}"
    log_dir = work_dir / "logs"
    for d in (runs_dir, res_p0_dir, res_audit_dir, merged_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage & authenticate ALL pinned Step-2 corpora, probes, Heldout-1600, Gate-1A, and OLMo-2 precondition from ONE pinned revision (`Astra R13-5`)!
    staged = _stage_and_authenticate_step2_assets_from_pinned_rev(
        api=api,
        tok=tok,
        work_dir=work_dir,
        ctx=f"step2_shard_{shard_idx} pinned preflight",
    )
    snap_root: Path = staged["snapshot_root"]
    data_dir: Path = staged["snap_data_dir"]
    held_dir: Path = staged["snap_held_dir"]
    shard_rev: str = staged["revision"]
    shard_rfiles: Set[str] = staged["remote_files"]
    shard_meta_dl = snap_root / "_meta_dl"
    shard_meta_dl.mkdir(parents=True, exist_ok=True)
    try:
        g1a_rel = f"{STEP1_AUDIT_HF_DIR}/audit_gate1a_execution_and_bf16_report.json"
        if g1a_rel not in shard_rfiles:
            raise RuntimeError(f"Step-2 shard refuses launch: missing {g1a_rel} @ {shard_rev[:12]}!")
        g1a_dl = hf_hub_download(
            repo_id=PRIVATE_HF_REPO,
            repo_type="model",
            filename=g1a_rel,
            token=tok,
            revision=shard_rev,
            cache_dir=str(shard_meta_dl),
            force_download=True,
        )
        g1a_rep = json.loads(Path(g1a_dl).read_text(encoding="utf-8"))
        validate_gate1a_report_strict(g1a_rep)

        olmo_pre_rel_s = f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json"
        shard_o_am = next(
            (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json") if c in shard_rfiles),
            None,
        )
        shard_o_gsm = next(
            (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json") if c in shard_rfiles),
            None,
        )
        if olmo_pre_rel_s not in shard_rfiles or shard_o_am is None or shard_o_gsm is None:
            raise RuntimeError("Step-2 shard refuses launch: missing independent OLMo-2 Orig precondition/audit_metrics/paired GSM8K on Private HF!")
        olmo_pre = json.loads(
            Path(
                hf_hub_download(
                    repo_id=PRIVATE_HF_REPO, repo_type="model", filename=olmo_pre_rel_s, token=tok,
                    revision=shard_rev, cache_dir=str(shard_meta_dl), force_download=True,
                )
            ).read_text(encoding="utf-8")
        )
        _s_oam = json.loads(
            Path(
                hf_hub_download(
                    repo_id=PRIVATE_HF_REPO, repo_type="model", filename=shard_o_am, token=tok,
                    revision=shard_rev, cache_dir=str(shard_meta_dl), force_download=True,
                )
            ).read_text(encoding="utf-8")
        )
        _s_ogsm = json.loads(
            Path(
                hf_hub_download(
                    repo_id=PRIVATE_HF_REPO, repo_type="model", filename=shard_o_gsm, token=tok,
                    revision=shard_rev, cache_dir=str(shard_meta_dl), force_download=True,
                )
            ).read_text(encoding="utf-8")
        )
        verify_olmo2_orig_precondition_strict(olmo_pre, _s_oam, _s_ogsm, ctx="step2_shard OLMo-2 precondition")
    except BaseException:
        shutil.rmtree(snap_root, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(shard_meta_dl, ignore_errors=True)

    hman = staged["hman"]

    all_specs = build_step2_specs(
        max_steps=STEP2_TARGET_STEPS,
        include_olmo2=bool(olmo_pre["olmo2_replication_enabled"]),
    )
    specs_by_id = {s.run_id: s for s in all_specs}
    sched = build_dual_stream_gpu_schedule(all_specs, num_cards=num_cards)[shard_idx]
    pri_q = list(sched["primary_kd_stream"])
    comp_q = list(sched["companion_ce_stream"])

    corpus_map: Dict[str, Tuple[Path, Path]] = dict(staged["corpus_map"])
    ds_sha_cache: Dict[str, str] = dict(staged["ds_sha_by_tag"])
    probe_sha_cache: Dict[str, str] = dict(staged["probe_sha_by_tag"])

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
        if hashlib.sha256(ds_p.read_bytes()).hexdigest() != ds_sha_cache[sp.dataset_tag]:
            raise RuntimeError(f"Private snapshot dataset_jsonl SHA-256 tamper detected before launching {rid} (`Astra R13-5`)!")
        if hashlib.sha256(pr_p.read_bytes()).hexdigest() != probe_sha_cache[sp.dataset_tag]:
            raise RuntimeError(f"Private snapshot probe_jsonl SHA-256 tamper detected before launching {rid} (`Astra R13-5`)!")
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

    # P0-06 & Astra R14-4A Fix: Preserve authenticated `staged["ds_sha_by_tag"]` directly (never re-reading unverified disk bytes into `ds_sha_cache`)!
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
        probe_sha = probe_sha_cache[sp.dataset_tag]
        if hashlib.sha256(pr_p.read_bytes()).hexdigest() != probe_sha:
            raise RuntimeError(f"Private snapshot probe_jsonl SHA-256 tamper detected on {rid} (`Astra R15-5`)!")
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
            _validate_registered_bundle_meta_strict(rid, rdir)
            _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
            _verify_625_step_train_manifest(rdir, sp.spec_hash, probe_sha, expected_dataset_sha=exp_ds_sha)
            print(f"[{tag}] ALREADY_VERIFIED_TRAINED {rid}", flush=True)
            return True

        # Astra R8-5, R9-4, & R15-5 Fix: Pass `--no_hf_sync` + authenticated dataset/probe SHA-256 expectations into trainer!
        if (rdir / "TRAIN_DONE.json").is_file():
            _verify_trainer_bound_gpu_provenance(rdir, cur_shard_gpu_pair, rid)
        cmd = _build_orch_cmd(rid, "--train_only_no_eval") + ["--no_hf_sync"]
        train_env = dict(base_env)
        train_env["NEO_EXPECTED_DATASET_SHA256"] = exp_ds_sha
        train_env["NEO_EXPECTED_PROBE_SHA256"] = probe_sha
        print(f"[{tag}] LAUNCH_TRAIN {rid} on phys_gpu={phys_gpu} (total_vram={total_vram_gib:.1f}GiB)", flush=True)
        with open(log_dir / f"train_{tag}_{rid}.log", "w") as lf:
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=train_env, stdout=lf, stderr=subprocess.STDOUT)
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

        _validate_registered_bundle_meta_strict(rid, rdir)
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
                _validate_registered_bundle_meta_strict(rid, rdir)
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
                p0_exported_sha = _extract_and_verify_p0_exported_weights_sha256(
                    p0_metrics,
                    expected_run_id=rid,
                    expected_probe_sha256=probe_sha,
                    ctx="step2_shard P0",
                )

                # B2. Standalone Contract-Audit Sidecar Three-Score + `MATH-Heldout-1600`
                is_olmo = "olmo2" in rid
                needs_code_and_mcq = (not is_olmo) and any(t in rid for t in ("_armT_", "_armKbare_", "_armKchat_"))
                _validate_registered_bundle_meta_strict(rid, rdir)
                exp_list = merge_saved_bundle_to_export_dir(rdir, merged_dir / rid, wise_ft_lambdas="1.0", bf16=True)
                m_path = str(exp_list[0][1])
                try:
                    sidecar_export_sha = compute_model_dir_weights_sha256(m_path)
                    if sidecar_export_sha != p0_exported_sha:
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
                    am_p_loc = res_audit_dir / f"audit_metrics_{rid}.json"
                    if not am_p_loc.is_file():
                        raise RuntimeError(f"Missing sidecar audit_metrics_{rid}.json after subprocess evaluation!")
                    am_loc_obj = json.loads(am_p_loc.read_text(encoding="utf-8"))
                    if _require_hex64_sha256(am_loc_obj.get("weights_sha256"), f"sidecar weights_sha256 on {rid}") != p0_exported_sha:
                        raise RuntimeError(
                            f"Sidecar audit_metrics weights_sha256 ({am_loc_obj.get('weights_sha256')}) contradicts P0 exported_weights_sha256 ({p0_exported_sha}) on {rid} (`Astra R14 §5.3`)!"
                        )
                    if (rdir / "training_gpu_provenance.json").is_file():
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
        # Opus R15-2 Fix: Always upload raw `doselam*` / `klmatched_wlam` evidence FIRST even if `$W_\lambda$` raises,
        # recording typed `eval_failures` rather than aborting Phase B before forensic upload!
        lr_s = "2e-05"
        for sd in STEP2_FACTORIAL_SEEDS:
            kb_id = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}"
            kc_id = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr{lr_s}_s{sd}"
            if kb_id in completed_ids and kc_id in completed_ids:
                w_exc_caught: Optional[Exception] = None
                w_doc_candidate: Optional[Dict[str, Any]] = None
                try:
                    w_doc_candidate = _run_kl_matched_w_lambda_evaluation(
                        seed=sd,
                        kb_bundle_dir=runs_dir / kb_id,
                        kc_bundle_dir=runs_dir / kc_id,
                        probe_jsonl=data_dir / "qwen3_probe.jsonl",
                        held_q=held_dir / "math_heldout_1600_questions.jsonl",
                        held_a=held_dir / "math_heldout_1600_answers.jsonl",
                        merged_dir=merged_dir,
                        res_audit_dir=res_audit_dir,
                    )
                except Exception as exc_wl:
                    w_exc_caught = exc_wl
                    print(f"[W_lambda] ERROR on seed {sd}: {type(exc_wl).__name__}: {exc_wl}", flush=True)
                    eval_failures.append(f"w_lambda_s{sd}:{type(exc_wl).__name__}:{exc_wl}")
                finally:
                    w_ops = [
                        CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{wf.name}", path_or_fileobj=str(wf))
                        for wf in sorted(res_audit_dir.glob(f"*s{sd}*.json"))
                        if ("klmatched_wlam" in wf.name or "doselam" in wf.name or wf.name == f"kl_matched_w_lambda_s{sd}.json")
                    ]
                    w_uploaded_ok = False
                    last_wup_exc: Optional[Exception] = None
                    if w_ops:
                        for _w_try in range(3):
                            try:
                                api.create_commit(
                                    repo_id=PRIVATE_HF_REPO,
                                    repo_type="model",
                                    operations=w_ops,
                                    commit_message=(
                                        f"[neo-step2-wlambda] Upload KL-matched W_lambda evaluation for seed {sd}"
                                        if w_exc_caught is None
                                        else f"[neo-step2-wlambda-forensic] Upload raw W_lambda evidence on error for seed {sd}"
                                    ),
                                )
                                w_uploaded_ok = True
                                break
                            except Exception as exc_wup:
                                last_wup_exc = exc_wup
                                print(f"[W_lambda] Upload attempt {_w_try + 1}/3 error on seed {sd}: {exc_wup}", flush=True)
                                if _w_try < 2:
                                    time.sleep(1.0 * (_w_try + 1))
                    if w_exc_caught is None:
                        if w_uploaded_ok and w_doc_candidate is not None:
                            w_lambda_docs.append(w_doc_candidate)
                        else:
                            eval_failures.append(
                                f"w_lambda_s{sd}_hf_upload_failed:{type(last_wup_exc).__name__ if last_wup_exc else 'NoFiles'}:{last_wup_exc}"
                            )

    # B5. Strict Artifact Checklist Gate BEFORE Writing `ALL_H200_DONE.json` (`P0-5`): never trigger reaper if any run is incomplete!
    shutil.rmtree(snap_root, ignore_errors=True)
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
    tr_ci_high = _finite_num(tr_obj, "ci_high")
    tr_holm = _finite_num(tr_obj, "holm_p_value")
    tost_low = _finite_num(tr_obj, "tost_90ci_low")
    tost_high = _finite_num(tr_obj, "tost_90ci_high")
    tost_margin = _finite_num(tr_obj, "tost_margin") if "tost_margin" in tr_obj else None
    if (
        stop_diff is None
        or stop_holm is None
        or tr_diff is None
        or tr_ci_low is None
        or tr_ci_high is None
        or tr_holm is None
        or tost_low is None
        or tost_high is None
        or tost_margin is None
        or Fraction(str(float(tost_margin))) != Fraction(1, 50)
        or tr_ci_low > tost_low + 1e-12
        or tost_low > tr_diff + 1e-9
        or tost_high < tr_diff - 1e-9
        or tost_high > tr_ci_high + 1e-12
    ):
        return False
    if "ci_low" in stop_obj or "ci_high" in stop_obj:
        s_ci_l = _finite_num(stop_obj, "ci_low")
        s_ci_h = _finite_num(stop_obj, "ci_high")
        if s_ci_l is None or s_ci_h is None or s_ci_l > stop_diff + 1e-9 or s_ci_h < stop_diff - 1e-9:
            return False
        if "tost_90ci_low" in stop_obj or "tost_90ci_high" in stop_obj:
            s_tl = _finite_num(stop_obj, "tost_90ci_low")
            s_th = _finite_num(stop_obj, "tost_90ci_high")
            if s_tl is None or s_th is None or s_ci_l > s_tl + 1e-12 or s_tl > stop_diff + 1e-9 or s_th < stop_diff - 1e-9 or s_th > s_ci_h + 1e-12:
                return False
    if "p_value" in tr_obj or "p_value" in stop_obj:
        tr_pv = _finite_num(tr_obj, "p_value")
        stop_pv = _finite_num(stop_obj, "p_value")
        if tr_pv is None or stop_pv is None or not (0.0 <= tr_pv <= 1.0) or not (0.0 <= stop_pv <= 1.0):
            return False
        recomp_holm = holm_bonferroni_adjust(
            {
                "co_primary_T_minus_R_math1600": tr_pv,
                "co_primary_Kchat_minus_Kbare_selfterm_gsm8k": stop_pv,
            }
        )
        if abs(recomp_holm["co_primary_T_minus_R_math1600"] - tr_holm) > 1e-9 or abs(recomp_holm["co_primary_Kchat_minus_Kbare_selfterm_gsm8k"] - stop_holm) > 1e-9:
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
    if abs((sum(stop_seeds) / 3.0) - stop_diff) > 1e-9 or abs((sum(tr_seeds) / 3.0) - tr_diff) > 1e-9:
        return False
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

    inspected_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, "s31004 extension")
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
    ext_hub_cache = work_dir / "_ext31004_hf_hub_cache"
    shutil.rmtree(ext_hub_cache, ignore_errors=True)
    ext_hub_cache.mkdir(parents=True, exist_ok=True)

    def _ext_pinned_dl(rel_p: str) -> Path:
        if rel_p not in remote_files:
            raise RuntimeError(f"Refusing s31004 extension: missing mandatory pinned 3-seed evidence {rel_p} on Private HF (`Astra R11-5/R11-6`)!")
        return Path(
            hf_hub_download(
                repo_id=PRIVATE_HF_REPO,
                repo_type="model",
                filename=rel_p,
                token=tok,
                revision=inspected_rev,
                cache_dir=str(ext_hub_cache),
                force_download=True,
            )
        )

    def _ext_pull_json(rel_p: str) -> Any:
        return json.loads(_ext_pinned_dl(rel_p).read_text(encoding="utf-8"))

    syn_3 = _ext_pull_json(syn_rel)
    out_3 = syn_3.get("outcome_tree") or {}
    recomp_elig_3 = is_eligible_for_one_time_31004_extension(out_3)
    if type(syn_3.get("eligible_for_one_time_31004_extension")) is not bool:
        raise RuntimeError(
            "Refusing s31004 extension: 3-seed synthesis lacks explicit boolean `eligible_for_one_time_31004_extension` (`Astra R10-5`)!"
        )
    if syn_3["eligible_for_one_time_31004_extension"] is not recomp_elig_3:
        raise RuntimeError(
            f"Refusing s31004 extension: stored eligible_for_one_time_31004_extension={syn_3['eligible_for_one_time_31004_extension']!r} "
            f"contradicts recomputed outcome_tree TOST/boundary eligibility={recomp_elig_3} (`Astra R10-5/R11-6`)!"
        )
    if not recomp_elig_3:
        raise RuntimeError(
            f"Refusing s31004 extension: 3-seed outcome_tree does not satisfy Addendum 3 §2.3 I/II boundary criteria: {out_3}"
        )
    if syn_3.get("outcome_tree_4seed_extension_31004") is not None:
        raise RuntimeError("Refusing s31004 extension: one-time extension was already adjudicated!")

    # Astra R11-5 Fix: Unconditionally require a verified active physical GPU BEFORE acquiring the one-time CAS lock
    # (never allowing CPU / missing-GPU sessions to consume STEP2_EXTENSION_31004_LOCK.json), and inspect any local bundles first!
    prelock_cur_gpu = _extract_gpu_pair_from_provenance_doc(
        _collect_hardware_and_stack_provenance(), "Refusing s31004 extension: ext31004_prelock_current_gpu"
    )
    ext_specs = build_step2_extension_31004_specs(max_steps=STEP2_TARGET_STEPS)
    runs_dir = work_dir / "runs_step2_ext31004"
    prelock_local_exists = any((runs_dir / sp.run_id).exists() for sp in ext_specs)
    if prelock_local_exists:
        if STEP2_REQUIRED_EXAMPLES == 10000 and CANONICAL_QWEN3_PROBE_SHA256:
            prelock_pr_sha = CANONICAL_QWEN3_PROBE_SHA256
        else:
            prelock_pr_dl = _ext_pinned_dl(f"{PRIVATE_HF_SUBDIR}/data_cache/qwen3_probe.jsonl")
            prelock_pr_sha = hashlib.sha256(prelock_pr_dl.read_bytes()).hexdigest()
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
                    require_complete_three_files=bool(_edone or (_erdir / "TRAIN_DONE.json").is_file()),
                )
                if _ep is not None and _ep != prelock_cur_gpu:
                    pre_foreign = True
            except BaseException:
                if _edone:
                    raise
                pre_foreign = True
        if pre_foreign:
            if pre_all_done:
                raise RuntimeError(
                    f"Refusing s31004 extension: Cross-GPU hardware mismatch on pre-existing completed s31004 bundles vs current GPU {prelock_cur_gpu}; "
                    "refusing lock acquisition and refusing to overwrite training_gpu_provenance.json (`Astra R9-4/R10-4`)!"
                )
            for sp in ext_specs:
                shutil.rmtree(runs_dir / sp.run_id, ignore_errors=True)

    # Astra R11-5 & R11-6 Fix: Require ALL 15 historical 3-seed Qwen core-arm records + Orig + MATH-Heldout-1600
    # and independently RECOMPUTE the entire 3-seed outcome_tree from pinned paired evidence BEFORE CAS acquisition!
    held_man_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_manifest.json"
    held_q_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_questions.jsonl"
    held_a_rel = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600/math_heldout_1600_answers.jsonl"
    hm_ext = _ext_pull_json(held_man_rel)
    if not isinstance(hm_ext, dict) or str(hm_ext.get("benchmark_name") or "") != "MATH-Heldout-1600":
        raise RuntimeError(f"Refusing s31004 extension: invalid MATH-Heldout-1600 manifest header: {hm_ext!r}!")
    hm_ext_sha = _require_hex64_sha256(hm_ext.get("manifest_body_sha256"), f"{held_man_rel} manifest_body_sha256")
    if _canonical_hash({k: v for k, v in hm_ext.items() if k != "manifest_body_sha256"}) != hm_ext_sha:
        raise RuntimeError("Refusing s31004 extension: MATH-Heldout-1600 manifest_body_sha256 authentication failed!")
    exp_ext_hq_sha = _require_hex64_sha256(hm_ext.get("questions_sha256"), held_man_rel)
    exp_ext_ha_sha = _require_hex64_sha256(hm_ext.get("answers_sha256"), held_man_rel)
    hq_ext_p = _ext_pinned_dl(held_q_rel)
    ha_ext_p = _ext_pinned_dl(held_a_rel)
    hq_ext_b = hq_ext_p.read_bytes()
    ha_ext_b = ha_ext_p.read_bytes()
    if hashlib.sha256(hq_ext_b).hexdigest() != exp_ext_hq_sha or hashlib.sha256(ha_ext_b).hexdigest() != exp_ext_ha_sha:
        raise RuntimeError("Refusing s31004 extension: MATH-Heldout-1600 question/answer raw SHA-256 mismatch!")
    hq_ext_rows = [json.loads(ln) for ln in hq_ext_b.decode("utf-8").splitlines() if ln.strip()]
    ha_ext_rows = [json.loads(ln) for ln in ha_ext_b.decode("utf-8").splitlines() if ln.strip()]
    if len(hq_ext_rows) != 1600 or len(ha_ext_rows) != 1600:
        raise RuntimeError("Refusing s31004 extension: MATH-Heldout-1600 expected 1600 question/answer rows!")
    hq_ext_ids = [str(r.get("id") or "").strip() for r in hq_ext_rows]
    ha_ext_ids = [str(r.get("id") or "").strip() for r in ha_ext_rows]
    if any(not x for x in hq_ext_ids) or hq_ext_ids != ha_ext_ids or len(set(hq_ext_ids)) != 1600:
        raise RuntimeError("Refusing s31004 extension: MATH-Heldout-1600 1600-ID uniqueness/order mismatch!")
    if "selected_ids_sha256" in hm_ext:
        if _canonical_hash(hq_ext_ids) != _require_hex64_sha256(hm_ext.get("selected_ids_sha256"), held_man_rel):
            raise RuntimeError("Refusing s31004 extension: MATH-Heldout-1600 selected_ids_sha256 mismatch!")
    exp_ext_gold_map_sha = compute_heldout1600_normalized_gold_map_sha256(ha_ext_rows)
    ext_math_ids: List[str] = sorted(hq_ext_ids)
    ext_gsm_ids: List[str] = sorted(CANONICAL_GSM8K_ITEM_IDS)

    orig_am_ext = _ext_pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json")
    verify_orig_audit_metrics_identity_strict(
        orig_am_ext,
        expected_run_id="orig_qwen3_1p7b_base",
        expected_model_path="Qwen/Qwen3-1.7B-Base",
        ctx="Refusing s31004 extension: Orig Qwen3 audit_metrics",
    )
    ext_mcq_ans_holder: List[Optional[Dict[str, Tuple[int, int]]]] = [None]
    o_mmlu_ids_e, o_mmlu_raw_e, o_mmlu_fair_e = verify_mcq_paired_and_audit_metrics_strict(
        _ext_pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"),
        orig_am_ext,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=None,
        reference_answer_idx_holder=ext_mcq_ans_holder,
        ctx="Refusing s31004 extension: Orig MMLU",
    )
    o_he_ids_e, o_he_raw_e, o_he_fair_e = verify_code_grid_paired_and_audit_metrics_strict(
        _ext_pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"),
        orig_am_ext,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=None,
        ctx="Refusing s31004 extension: Orig",
    )

    ext_gsm_gold_holder: List[Optional[Dict[str, str]]] = [None]
    orig_qwen_gsm_rel_e = f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_qwen3_1p7b_base.json"
    if orig_qwen_gsm_rel_e not in remote_files:
        raise RuntimeError(
            f"Refusing s31004 extension: missing mandatory Orig GSM8K paired file {orig_qwen_gsm_rel_e} on Private HF (`Astra R13 §5.2` fail-closed)!"
        )
    verify_gsm8k_paired_and_audit_metrics_strict(
        _ext_pull_json(orig_qwen_gsm_rel_e),
        orig_am_ext,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=ext_gsm_ids,
        reference_gold_holder=ext_gsm_gold_holder,
        ctx="ext_prelock_orig_qwen_gsm",
    )

    def _ext_verify_heldout(rid_e: str, am_e: Dict[str, Any]) -> List[float]:
        hd_e = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{rid_e}.json")
        _, vec_e = verify_heldout1600_paired_and_audit_metrics_strict(
            hd_e,
            am_e,
            expected_run_id=rid_e,
            expected_q_sha=exp_ext_hq_sha,
            expected_a_sha=exp_ext_ha_sha,
            expected_gold_map_sha=exp_ext_gold_map_sha,
            reference_ids=ext_math_ids,
            ctx=f"Refusing s31004 extension: Heldout {rid_e}",
        )
        return vec_e

    ext_t_m, ext_r_m, ext_n_m, ext_kc_m = [], [], [], []
    ext_kc_g, ext_kb_g, ext_t_g = [], [], []
    ext_rec_ratios: List[float] = []
    for sd_pre_chk in STEP2_CORE_SEEDS:
        sd_pre_gpus: Set[Tuple[str, str]] = set()
        sd_arms = {
            "R": f"p2_qwen3_1p7b_armR_source_sft_r8_lr2e-05_s{sd_pre_chk}",
            "N": f"p2_qwen3_1p7b_armN_nonmath_seqkd_r8_lr2e-05_s{sd_pre_chk}",
            "T": f"p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s{sd_pre_chk}",
            "K_bare": f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{sd_pre_chk}",
            "K_chat": f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{sd_pre_chk}",
        }
        sd_ams: Dict[str, Dict[str, Any]] = {}
        for arm_k_e, arm_tag_chk in sd_arms.items():
            am_pre_doc = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{arm_tag_chk}.json")
            if not isinstance(am_pre_doc, dict) or str(am_pre_doc.get("run_id") or "") != arm_tag_chk:
                raise RuntimeError(f"Refusing s31004 extension: invalid run_id in audit_metrics_{arm_tag_chk}.json!")
            a_p = _extract_gpu_pair_from_provenance_doc(am_pre_doc.get("hardware_and_stack"), f"ext_prelock_audit:{arm_tag_chk}")
            thw_p = am_pre_doc.get("training_hardware_and_stack")
            if not isinstance(thw_p, dict) or str(thw_p.get("run_id") or arm_tag_chk) != arm_tag_chk:
                raise RuntimeError(f"Refusing s31004 extension: missing or mismatched `training_hardware_and_stack` on {arm_tag_chk} (`Astra R10-4/R11-5`)!")
            t_p = _extract_gpu_pair_from_provenance_doc(thw_p, f"ext_prelock_train:{arm_tag_chk}", require_device_records=True)
            if t_p != a_p:
                raise RuntimeError(f"Refusing s31004 extension: training vs audit GPU mismatch on {arm_tag_chk} (`Astra R10-4`)!")
            _verify_host_provenance_history_strict(
                thw_p.get("host_provenance_history"),
                a_p,
                f"ext_prelock_history:{arm_tag_chk}",
                require_device_records=True,
            )
            _exp_tag_e = (
                "qwen3_step2_source_r"
                if arm_k_e == "R"
                else ("qwen3_step2_nonmath_n" if arm_k_e == "N" else "qwen3_step2_teacher_t")
            )
            _verify_step2_training_provenance_corpus_digests_strict(
                thw_p,
                run_id=arm_tag_chk,
                dataset_tag=_exp_tag_e,
                audited_digests=hm_ext.get("audited_corpus_and_probe_sha256"),
                ctx="Refusing s31004 extension",
            )
            _verify_five_bucket_position_kl_gate_strict(
                am_pre_doc,
                expected_run_id=arm_tag_chk,
                is_zero_dose=False,
                ctx="Refusing s31004 extension: 5-bucket KL",
            )
            p0_pre_doc = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{arm_tag_chk}.json")
            p0_pre_w_sha = _extract_and_verify_p0_exported_weights_sha256(
                p0_pre_doc,
                expected_run_id=arm_tag_chk,
                ctx="Refusing s31004 extension: P0",
            )
            am_pre_w_sha = _require_hex64_sha256(
                am_pre_doc.get("weights_sha256"),
                f"Refusing s31004 extension: sidecar weights_sha256 on {arm_tag_chk}",
            )
            if p0_pre_w_sha != am_pre_w_sha:
                raise RuntimeError(
                    f"Refusing s31004 extension: P0 exported_weights_sha256 ({p0_pre_w_sha}) contradicts sidecar weights_sha256 ({am_pre_w_sha}) on {arm_tag_chk} (`Astra R14 §5.3 / R15-8A` fail-closed)!"
                )
            sd_pre_gpus.add(a_p)
            sd_ams[arm_k_e] = am_pre_doc
        if len(sd_pre_gpus) != 1:
            raise RuntimeError(f"Refusing s31004 extension: cross-GPU confounding in 3-seed block s{sd_pre_chk}: {sd_pre_gpus} (`Astra R10-4/R11-5`)!")

        ext_t_m.append(_ext_verify_heldout(sd_arms["T"], sd_ams["T"]))
        ext_r_m.append(_ext_verify_heldout(sd_arms["R"], sd_ams["R"]))
        ext_n_m.append(_ext_verify_heldout(sd_arms["N"], sd_ams["N"]))
        ext_kc_m.append(_ext_verify_heldout(sd_arms["K_chat"], sd_ams["K_chat"]))
        _ = _ext_verify_heldout(sd_arms["K_bare"], sd_ams["K_bare"])

        for arm_g_k, g_dest in (("K_chat", ext_kc_g), ("K_bare", ext_kb_g), ("T", ext_t_g), ("R", None), ("N", None)):
            g_rid_e = sd_arms[arm_g_k]
            _, st_ve, _, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
                _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{g_rid_e}.json"),
                sd_ams[arm_g_k],
                expected_run_id=g_rid_e,
                reference_ids=ext_gsm_ids,
                reference_gold_holder=ext_gsm_gold_holder,
                ctx=f"ext_prelock_gsm:{g_rid_e}",
            )
            if g_dest is not None:
                g_dest.append(st_ve)

        _, kc_mr_e, kc_mf_e = verify_mcq_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{sd_arms['K_chat']}.json"),
            sd_ams["K_chat"],
            expected_run_id=sd_arms["K_chat"],
            reference_ids=o_mmlu_ids_e,
            reference_answer_idx_holder=ext_mcq_ans_holder,
            ctx=f"Refusing s31004 extension: K_chat s{sd_pre_chk} MMLU",
        )
        rec_m_e = compute_interface_recovery_ratio(
            o_mmlu_raw_e, kc_mr_e, o_mmlu_fair_e, kc_mf_e,
            ids_raw_orig=o_mmlu_ids_e, ids_raw_kd=o_mmlu_ids_e, ids_fair_orig=o_mmlu_ids_e, ids_fair_kd=o_mmlu_ids_e, is_code_domain=False,
        )
        _, kc_cr_e, kc_cf_e = verify_code_grid_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{sd_arms['K_chat']}.json"),
            sd_ams["K_chat"],
            expected_run_id=sd_arms["K_chat"],
            reference_ids=o_he_ids_e,
            ctx=f"Refusing s31004 extension: K_chat s{sd_pre_chk}",
        )
        rec_c_e = compute_interface_recovery_ratio(
            o_he_raw_e, kc_cr_e, o_he_fair_e, kc_cf_e,
            ids_raw_orig=o_he_ids_e, ids_raw_kd=o_he_ids_e, ids_fair_orig=o_he_ids_e, ids_fair_kd=o_he_ids_e, is_code_domain=True,
        )
        for r_oe in (rec_m_e, rec_c_e):
            if r_oe["applicable"] and r_oe["recovery_ratio_R"] is not None:
                ext_rec_ratios.append(float(r_oe["recovery_ratio_R"]))

    recomp_out_3_full = evaluate_step2_outcome_tree(
        heldout_math_T_per_seed=ext_t_m,
        heldout_math_R_per_seed=ext_r_m,
        heldout_math_N_per_seed=ext_n_m,
        gsm8k_self_term_Kchat_per_seed=ext_kc_g,
        gsm8k_self_term_Kbare_per_seed=ext_kb_g,
        heldout_math_Kchat_per_seed=ext_kc_m,
        gsm8k_self_term_T_per_seed=ext_t_g,
        max_interface_recovery_ratio=(max(ext_rec_ratios) if ext_rec_ratios else None),
        item_ids_math=ext_math_ids,
        item_ids_gsm=ext_gsm_ids,
    )
    if _canonical_hash(recomp_out_3_full) != _canonical_hash(out_3):
        raise RuntimeError(
            "Refusing s31004 extension: stored 3-seed `outcome_tree` contradicts independent recomputation from pinned paired evidence (`Astra R11-6` fail-closed)!"
        )
    if not is_eligible_for_one_time_31004_extension(recomp_out_3_full):
        raise RuntimeError(
            f"Refusing s31004 extension: recomputed 3-seed `outcome_tree` is ineligible for s31004 (`Astra R11-6`): {recomp_out_3_full.get('outcome')!r}"
        )

    # Astra R15-8A & R16-6 Fix: Validate the COMPLETE registered Step-2 matrix (including Arm P, Arm E, OLMo-2,
    # P0 paired archives + probe digests, training GPU provenance, W_lambda + MCQ/Code/doselam*, and shard markers) BEFORE CAS!
    ext_olmo_pre = _ext_pull_json(f"{PRIVATE_HF_SUBDIR}/step2_corpora/olmo2_orig_precondition.json")
    ext_o_am_rel = next(
        (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_metrics_orig_olmo2_0425_1b.json") if c in remote_files),
        None,
    )
    ext_o_gsm_rel = next(
        (c for c in (f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json", f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_olmo2_0425_1b.json") if c in remote_files),
        None,
    )
    if ext_o_am_rel is None or ext_o_gsm_rel is None:
        raise RuntimeError("Refusing s31004 extension: missing independent OLMo-2 Orig audit_metrics/GSM8K paired files on Private HF (`Astra R15-8A`)!")
    ext_olmo_en = verify_olmo2_orig_precondition_strict(
        ext_olmo_pre,
        _ext_pull_json(ext_o_am_rel),
        _ext_pull_json(ext_o_gsm_rel),
        reference_gold_holder=ext_gsm_gold_holder,
        ctx="Refusing s31004 extension: OLMo-2 Orig precondition",
    )
    if not ext_olmo_en:
        ext_orphan_olmo = sorted(rf for rf in remote_files if "p2_olmo2_1b_" in rf)
        if ext_orphan_olmo:
            raise RuntimeError(
                f"Refusing s31004 extension: OLMo-2 replication disabled (<0.80), yet orphan OLMo-2 artifacts exist on Private HF: {ext_orphan_olmo[:6]} (`Astra R16-6` fail-closed)!"
            )
    ext_expected_all_specs = build_step2_specs(max_steps=STEP2_TARGET_STEPS, include_olmo2=ext_olmo_en)
    ext_expected_ids_set = {sp.run_id for sp in ext_expected_all_specs}
    ext_expected_sched = build_dual_stream_gpu_schedule(ext_expected_all_specs, num_cards=3)
    ext_canonical_shard_markers = [f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{_ci}_DONE.json" for _ci in (0, 1, 2)]
    ext_any_shard_markers = sorted(rf for rf in remote_files if re.search(r"STEP2_SHARD_\d+_DONE\.json$", rf))
    if set(ext_any_shard_markers) != set(ext_canonical_shard_markers):
        raise RuntimeError(
            f"Refusing s31004 extension: shard completion markers {ext_any_shard_markers} != canonical 3-shard locations {ext_canonical_shard_markers} (`Astra R16-6/R17-6` fail-closed)!"
        )
    ext_shard_covered: Set[str] = set()
    for _ci_e, _esm_rel in enumerate(ext_canonical_shard_markers):
        _esm_doc = _ext_pull_json(_esm_rel)
        if not isinstance(_esm_doc, dict) or _esm_doc.get("status") != "done":
            raise RuntimeError(f"Refusing s31004 extension: shard marker {_esm_rel} status != 'done' (`Astra R16-6`)!")
        if _esm_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION or _esm_doc.get("bound_addendum3_sha256") != ext_bound_shas:
            raise RuntimeError(
                f"Refusing s31004 extension: shard marker {_esm_rel} implementation binding mismatch against {EXPECTED_ADDENDUM3_VERSION} (`Astra R16-6` fail-closed)!"
            )
        _exp_card_ids = set(ext_expected_sched[_ci_e]["primary_kd_stream"] + ext_expected_sched[_ci_e]["companion_ce_stream"])
        _obs_card_ids = {str(x) for x in (_esm_doc.get("runs_completed") or ())}
        if _obs_card_ids != _exp_card_ids:
            raise RuntimeError(
                f"Refusing s31004 extension: shard marker {_esm_rel} runs_completed != registered card-{_ci_e} assignment (`Astra R17-6` fail-closed)!"
            )
        ext_shard_covered.update(_obs_card_ids)
    if not ext_expected_ids_set.issubset(ext_shard_covered):
        raise RuntimeError(
            f"Refusing s31004 extension: shard completion markers do not cover all expected Step-2 runs: {sorted(ext_expected_ids_set - ext_shard_covered)[:6]} (`Astra R16-6`)!"
        )
    ext_gpu_by_fam_seed: Dict[Tuple[str, int], Tuple[str, str]] = {}
    ext_am_by_id: Dict[str, Dict[str, Any]] = {}
    ext_gsm_st_by_id: Dict[str, List[float]] = {}
    ext_gsm_nat_by_id: Dict[str, List[float]] = {}
    ext_held_by_id: Dict[str, List[float]] = {}
    ext_p0_stage_dir = ext_hub_cache / "_prelock_p0_stage"
    ext_p0_stage_dir.mkdir(parents=True, exist_ok=True)
    for sp_rem_chk in ext_expected_all_specs:
        am_rem_c = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_rem_chk.run_id}.json")
        if not isinstance(am_rem_c, dict) or str(am_rem_c.get("run_id") or "") != sp_rem_chk.run_id:
            raise RuntimeError(f"Refusing s31004 extension: invalid run_id in audit_metrics_{sp_rem_chk.run_id}.json (`Astra R16-6`)!")
        a_p_rem = _extract_gpu_pair_from_provenance_doc(am_rem_c.get("hardware_and_stack"), f"ext_prelock_full_audit:{sp_rem_chk.run_id}")
        thw_rem_c = am_rem_c.get("training_hardware_and_stack")
        if not isinstance(thw_rem_c, dict) or str(thw_rem_c.get("run_id") or sp_rem_chk.run_id) != sp_rem_chk.run_id:
            raise RuntimeError(f"Refusing s31004 extension: missing or mismatched `training_hardware_and_stack` on {sp_rem_chk.run_id} (`Astra R16-6` fail-closed)!")
        t_p_rem = _extract_gpu_pair_from_provenance_doc(thw_rem_c, f"ext_prelock_full_train:{sp_rem_chk.run_id}", require_device_records=True)
        if t_p_rem != a_p_rem:
            raise RuntimeError(f"Refusing s31004 extension: training vs audit GPU mismatch on {sp_rem_chk.run_id} (`Astra R16-6`)!")
        _verify_host_provenance_history_strict(
            thw_rem_c.get("host_provenance_history"),
            a_p_rem,
            f"ext_prelock_full_history:{sp_rem_chk.run_id}",
            require_device_records=True,
        )
        _verify_step2_training_provenance_corpus_digests_strict(
            thw_rem_c,
            run_id=sp_rem_chk.run_id,
            dataset_tag=sp_rem_chk.dataset_tag,
            audited_digests=hm_ext.get("audited_corpus_and_probe_sha256"),
            ctx="Refusing s31004 extension: full-matrix provenance",
        )
        _fam_rem = "olmo2" if "olmo2" in sp_rem_chk.run_id else "qwen3"
        _fs_key = (_fam_rem, int(sp_rem_chk.seed))
        if _fs_key in ext_gpu_by_fam_seed and ext_gpu_by_fam_seed[_fs_key] != a_p_rem:
            raise RuntimeError(f"Refusing s31004 extension: cross-GPU confounding in ({_fam_rem}, s{sp_rem_chk.seed}) (`Astra R16-6`)!")
        ext_gpu_by_fam_seed[_fs_key] = a_p_rem
        _verify_five_bucket_position_kl_gate_strict(
            am_rem_c,
            expected_run_id=sp_rem_chk.run_id,
            is_zero_dose=False,
            require_split_half=("p2_qwen3_" in sp_rem_chk.run_id),
            ctx="Refusing s31004 extension: full-matrix 5-bucket KL",
        )
        p0_rem_c = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_rem_chk.run_id}.json")
        p0_rem_w = _extract_and_verify_p0_exported_weights_sha256(
            p0_rem_c,
            expected_run_id=sp_rem_chk.run_id,
            expected_probe_sha256=str(thw_rem_c.get("probe_sha256") or ""),
            ctx="Refusing s31004 extension: full-matrix P0",
        )
        am_rem_w = _require_hex64_sha256(am_rem_c.get("weights_sha256"), f"Refusing s31004 extension: sidecar weights_sha256 on {sp_rem_chk.run_id}")
        if p0_rem_w != am_rem_w:
            raise RuntimeError(
                f"Refusing s31004 extension: P0 exported_weights_sha256 ({p0_rem_w}) contradicts sidecar weights_sha256 ({am_rem_w}) on {sp_rem_chk.run_id} (`Astra R15-8A` fail-closed)!"
            )
        _pf_ref_rem = str(p0_rem_c.get("paired_file") or "").strip()
        _pf_base_rem = Path(_pf_ref_rem).name if _pf_ref_rem else ""
        if _pf_base_rem not in {f"paired_{sp_rem_chk.run_id}.jsonl.zst", f"paired_{sp_rem_chk.run_id}.jsonl.gz", f"paired_{sp_rem_chk.run_id}.jsonl"}:
            raise RuntimeError(f"Refusing s31004 extension: invalid paired_file={_pf_ref_rem!r} on {sp_rem_chk.run_id} (`Astra R16-6`)!")
        _pf_rel_rem = f"{STEP2_AUDIT_HF_DIR}/p0/{_pf_base_rem}"
        if _pf_rel_rem not in remote_files:
            raise RuntimeError(f"Refusing s31004 extension: missing remote P0 paired archive {_pf_rel_rem} (`Astra R16-6` fail-closed)!")
        _dl_p0_rem = _ext_pinned_dl(_pf_rel_rem)
        verify_p0_paired_archive_file_strict(_dl_p0_rem, expected_run_id=sp_rem_chk.run_id)
        _st_mp_rem = ext_p0_stage_dir / f"metrics_{sp_rem_chk.run_id}.json"
        _st_mp_rem.write_text(json.dumps({**dict(p0_rem_c), "paired_file": str(_dl_p0_rem)}), encoding="utf-8")
        _strict_verify_metrics_and_paired(_st_mp_rem, expected_benchmarks=CORE6_BENCHMARK_NAMES, expected_run_id=sp_rem_chk.run_id)
        ext_held_by_id[sp_rem_chk.run_id] = _ext_verify_heldout(sp_rem_chk.run_id, am_rem_c)
        _, _st_rem_v, _nat_rem_v, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_rem_chk.run_id}.json"),
            am_rem_c,
            expected_run_id=sp_rem_chk.run_id,
            reference_ids=ext_gsm_ids,
            reference_gold_holder=ext_gsm_gold_holder,
            ctx=f"ext_prelock_full_gsm:{sp_rem_chk.run_id}",
        )
        ext_am_by_id[sp_rem_chk.run_id] = am_rem_c
        ext_gsm_st_by_id[sp_rem_chk.run_id] = _st_rem_v
        ext_gsm_nat_by_id[sp_rem_chk.run_id] = _nat_rem_v

    for _wsd_e in STEP2_FACTORIAL_SEEDS:
        _wrid_e = f"p2_qwen3_1p7b_armKchat_klmatched_wlam_s{_wsd_e}"
        _kbid_e = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s{_wsd_e}"
        _kcid_e = f"p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s{_wsd_e}"
        for _wreq_e in (
            f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{_wsd_e}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_wrid_e}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_wrid_e}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{_wrid_e}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{_wrid_e}.json",
            f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{_wrid_e}.json",
        ):
            if _wreq_e not in remote_files:
                raise RuntimeError(f"Refusing s31004 extension: missing mandatory W_lambda evidence {_wreq_e} (`Astra R16-5/R16-6` fail-closed)!")
        _wam_e = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_wrid_e}.json")
        if _extract_gpu_pair_from_provenance_doc(_wam_e.get("hardware_and_stack"), f"ext_wlam:{_wrid_e}") != ext_gpu_by_fam_seed[("qwen3", int(_wsd_e))]:
            raise RuntimeError(f"Refusing s31004 extension: W_lambda cross-GPU mismatch on seed {_wsd_e} (`Astra R16-6`)!")
        verify_mcq_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{_wrid_e}.json"),
            _wam_e,
            expected_run_id=_wrid_e,
            reference_ids=o_mmlu_ids_e,
            reference_answer_idx_holder=ext_mcq_ans_holder,
            ctx=f"Refusing s31004 extension: W_lambda s{_wsd_e} MMLU",
        )
        verify_code_grid_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{_wrid_e}.json"),
            _wam_e,
            expected_run_id=_wrid_e,
            reference_ids=o_he_ids_e,
            ctx=f"Refusing s31004 extension: W_lambda s{_wsd_e}",
        )
        _, _wst_e, _wnat_e, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_wrid_e}.json"),
            _wam_e,
            expected_run_id=_wrid_e,
            reference_ids=ext_gsm_ids,
            reference_gold_holder=ext_gsm_gold_holder,
            ctx=f"ext_prelock_wlam_gsm:{_wrid_e}",
        )
        _wheld_e = _ext_verify_heldout(_wrid_e, _wam_e)
        _interm_ev_e: Optional[Dict[str, Dict[str, float]]] = None
        _d0_am_e: Optional[Dict[str, Any]] = None
        if int(_wsd_e) == 31001:
            _interm_ev_e = {}
            for _it_e in ("0p0", "0p25", "0p5", "0p75", "1p25"):
                _ir_e = f"p2_qwen3_1p7b_armKchat_doselam{_it_e}_s31001"
                _iam_e = _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{_ir_e}.json")
                if _extract_gpu_pair_from_provenance_doc(_iam_e.get("hardware_and_stack"), f"ext_interm:{_ir_e}") != ext_gpu_by_fam_seed[("qwen3", 31001)]:
                    raise RuntimeError(
                        f"Refusing s31004 extension: cross-GPU confounding on intermediate dose {_ir_e} vs seed 31001 (`Astra R17-5` fail-closed)!"
                    )
                if _it_e == "0p0":
                    _d0_am_e = _iam_e
                _ifb_e = _verify_five_bucket_position_kl_gate_strict(
                    _iam_e,
                    expected_run_id=_ir_e,
                    is_zero_dose=(_it_e == "0p0"),
                    require_split_half=True,
                    ctx=f"ext_prelock_interm:{_ir_e}",
                )
                _, _ig_st_e, _ig_nat_e, _, _ = verify_gsm8k_paired_and_audit_metrics_strict(
                    _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{_ir_e}.json"),
                    _iam_e,
                    expected_run_id=_ir_e,
                    reference_ids=ext_gsm_ids,
                    reference_gold_holder=ext_gsm_gold_holder,
                    ctx=f"ext_prelock_interm_gsm:{_ir_e}",
                )
                _ih_e = _ext_verify_heldout(_ir_e, _iam_e)
                _interm_ev_e[_ir_e] = {
                    "scalar_kl": float(_ifb_e["scalar_kl_full_vocab"]),
                    "calibration_half_kl": float(_ifb_e["calibration_half_kl_full_vocab"]),
                    "verification_half_kl": float(_ifb_e["verification_half_kl_full_vocab"]),
                    "gsm8k_natural_eos_before_delim": sum(_ig_nat_e) / float(len(_ig_nat_e)),
                    "gsm8k_self_terminated_acc": sum(_ig_st_e) / float(len(_ig_st_e)),
                    "heldout1600_fair_first_acc": sum(_ih_e) / float(len(_ih_e)),
                }
        validate_w_lambda_report_strict(
            _ext_pull_json(f"{STEP2_AUDIT_HF_DIR}/kl_matched_w_lambda_s{_wsd_e}.json"),
            expected_seed=int(_wsd_e),
            lr_s="2e-05",
            aligned_kbare_selfterm_vec=ext_gsm_st_by_id[_kbid_e],
            aligned_wlam_selfterm_vec=_wst_e,
            aligned_wlam_nateos_vec=_wnat_e,
            sidecar_audit_metrics=_wam_e,
            aligned_kchat_selfterm_vec=ext_gsm_st_by_id[_kcid_e],
            aligned_kchat_nateos_vec=ext_gsm_nat_by_id[_kcid_e],
            aligned_wlam_heldout_vec=_wheld_e,
            aligned_kchat_heldout_vec=ext_held_by_id[_kcid_e],
            kbare_audit_metrics=ext_am_by_id[_kbid_e],
            kchat_audit_metrics=ext_am_by_id[_kcid_e],
            interm_dose_verified_endpoints=_interm_ev_e,
            doselam0_audit_metrics=_d0_am_e,
        )

    # Opus R15-3 Fix: Execute BOTH code sandbox preflights BEFORE acquiring the one-time CAS lock!
    verify_frozen_p0_code_sandbox_preflight()
    verify_sidecar_code_sandbox_preflight()

    # Astra R12-6 & R13-4 Fix: Stage, cryptographically authenticate, and validate full `.meta.json` dataset/probe/common-prompt
    # identity for ALL Step-2 corpora, probes, and `MATH-Heldout-1600` assets from `inspected_rev` into a private snapshot
    # directory BEFORE acquiring CAS, and consume strictly from that private snapshot post-CAS!
    ext_staged = _stage_and_authenticate_step2_assets_from_pinned_rev(
        api=api,
        tok=tok,
        work_dir=work_dir,
        inspected_rev=inspected_rev,
        remote_files=remote_files,
        ctx="Refusing s31004 extension: pre-CAS pinned asset staging",
    )
    ext_snap_root: Path = ext_staged["snapshot_root"]
    prelock_hman = ext_staged["hman"]
    if (
        prelock_hman.get("questions_sha256") != exp_ext_hq_sha
        or prelock_hman.get("answers_sha256") != exp_ext_ha_sha
        or prelock_hman.get("audited_corpus_and_probe_sha256") != hm_ext.get("audited_corpus_and_probe_sha256")
    ):
        shutil.rmtree(ext_snap_root, ignore_errors=True)
        raise RuntimeError("Refusing s31004 extension: pre-CAS staged Heldout/corpus digest mismatch against pinned remote manifest (`Astra R12-6`)!")

    # Astra R15-6 & R15-8B Fix: Validate `_validate_registered_bundle_meta_strict` AND `_verify_625_step_train_manifest`
    # (plus resumable checkpoint dataset/probe digests) on EVERY pre-existing local `s31004` bundle BEFORE consuming CAS!
    if any((runs_dir / sp.run_id).exists() for sp in ext_specs):
        try:
            for sp_loc_pre in ext_specs:
                _rdir_pre = runs_dir / sp_loc_pre.run_id
                if not _rdir_pre.exists():
                    continue
                _exp_ds_pre = ext_staged["ds_sha_by_tag"][sp_loc_pre.dataset_tag]
                _exp_pr_pre = ext_staged["probe_sha_by_tag"][sp_loc_pre.dataset_tag]
                _done_pre = is_train_completed(
                    sp_loc_pre.run_id,
                    runs_dir,
                    expected_spec_hash=sp_loc_pre.spec_hash,
                    require_steps_and_weights=True,
                    expected_probe_sha256=_exp_pr_pre,
                    require_probe_trace=True,
                    expected_target_steps=STEP2_TARGET_STEPS,
                )
                if _done_pre or (_rdir_pre / "TRAIN_DONE.json").is_file():
                    _validate_registered_bundle_meta_strict(sp_loc_pre.run_id, _rdir_pre)
                    _verify_625_step_train_manifest(_rdir_pre, sp_loc_pre.spec_hash, _exp_pr_pre, expected_dataset_sha=_exp_ds_pre)
                    _verify_full_local_bundle_gpu_agreement(_rdir_pre, sp_loc_pre.run_id, expected_gpu_pair=prelock_cur_gpu, require_complete_three_files=True)
                else:
                    _ckpt_cands = [
                        _cp
                        for _cp in (_rdir_pre / "resume_state.pt", _rdir_pre / "_prev_valid_local_resume_state.pt.bak")
                        if _cp.is_file()
                    ]
                    if _ckpt_cands:
                        _ds_f_pre = ext_staged["snap_data_dir"] / f"{sp_loc_pre.dataset_tag}.jsonl"
                        _pr_f_pre = ext_staged["snap_data_dir"] / f"{sp_loc_pre.probe_tag}.jsonl"
                        _cfg_pre = TrainKDConfig(
                            student_model=sp_loc_pre.student_model,
                            teacher_model=sp_loc_pre.teacher_model,
                            dataset_jsonl=str(_ds_f_pre),
                            probe_jsonl=str(_pr_f_pre),
                            output_dir=str(_rdir_pre),
                            run_id=sp_loc_pre.run_id,
                            parameterization=sp_loc_pre.parameterization,
                            scaling_rule=sp_loc_pre.scaling_rule,
                            lora_rank=sp_loc_pre.lora_rank,
                            ref_rank=sp_loc_pre.ref_rank,
                            ref_scaling=sp_loc_pre.ref_scaling,
                            amplitude_match_power=sp_loc_pre.amplitude_match_power,
                            ref_lr=sp_loc_pre.ref_lr,
                            loraplus_lr_ratio=sp_loc_pre.loraplus_lr_ratio,
                            init_lora_weights=sp_loc_pre.init_lora_weights,
                            target_modules=sp_loc_pre.target_modules,
                            objective=sp_loc_pre.objective,
                            on_policy_objective=sp_loc_pre.on_policy_objective,
                            on_policy_loss_type=sp_loc_pre.on_policy_loss_type,
                            on_policy_ce_ratio=sp_loc_pre.on_policy_ce_ratio,
                            offline_mixed_loss_control=sp_loc_pre.offline_mixed_loss_control,
                            kd_ratio=sp_loc_pre.kd_ratio,
                            skew_beta=sp_loc_pre.skew_beta,
                            eos_kd_mode=sp_loc_pre.eos_kd_mode,
                            teacher_chat_prefix_align=sp_loc_pre.teacher_chat_prefix_align,
                            teacher_tokenizer_name_or_path=sp_loc_pre.teacher_tokenizer_name_or_path,
                            on_policy_prob=sp_loc_pre.on_policy_prob,
                            use_intruder_damping=sp_loc_pre.use_intruder_damping,
                            damping_mode=sp_loc_pre.damping_mode,
                            use_seven_zone_weights=sp_loc_pre.use_seven_zone_weights,
                            seven_zone_format_weight=sp_loc_pre.seven_zone_format_weight,
                            token_weight_mode=sp_loc_pre.token_weight_mode,
                            weight_scope=sp_loc_pre.weight_scope,
                            cutoff_len=sp_loc_pre.cutoff_len,
                            learning_rate=sp_loc_pre.learning_rate,
                            num_epochs=sp_loc_pre.num_epochs,
                            max_steps=sp_loc_pre.max_steps,
                            per_device_batch_size=4,
                            grad_accum_steps=4,
                            disallow_oom_mb_backoff=True,
                            eval_probe_every=50,
                            seed=sp_loc_pre.seed,
                            dataset_tag=sp_loc_pre.dataset_tag,
                            probe_tag=sp_loc_pre.probe_tag,
                            remap_teacher_eos=sp_loc_pre.remap_teacher_eos,
                            spec_hash=sp_loc_pre.spec_hash,
                        )
                        _exp_tot_pre = int(sp_loc_pre.max_steps or STEP2_TARGET_STEPS)
                        _exp_th_pre = _compute_training_hash(_cfg_pre, _exp_ds_pre, _exp_tot_pre)
                        _exp_shapes_pre = _build_registered_meta_trainable_shapes(_cfg_pre)
                        for _ckpt_p in _ckpt_cands:
                            try:
                                _rs_pre = torch.load(str(_ckpt_p), map_location="cpu", weights_only=False)
                                validate_resume_checkpoint_payload(
                                    _rs_pre,
                                    _cfg_pre,
                                    expected_dataset_sha256=_exp_ds_pre,
                                    expected_total_steps=_exp_tot_pre,
                                    expected_training_hash=_exp_th_pre,
                                    expected_probe_sha256=_exp_pr_pre,
                                    expected_num_train_items=STEP2_REQUIRED_EXAMPLES,
                                    expected_trainable_shapes=_exp_shapes_pre,
                                    world_size=1,
                                    require_probe_history=True,
                                )
                            except Exception as _exc_ckpt:
                                raise RuntimeError(
                                    f"Refusing s31004 extension: incomplete, corrupt, or mismatched pre-existing {_ckpt_p.name} on {sp_loc_pre.run_id} ({_exc_ckpt}; `Opus N2 / Astra R17-5` fail-closed)!"
                                ) from _exc_ckpt
                    elif any(_rdir_pre.iterdir()):
                        raise RuntimeError(
                            f"Refusing s31004 extension: non-empty unverified directory {_rdir_pre} without TRAIN_DONE.json or valid resume checkpoint (`Astra R17-5` fail-closed)!"
                        )
        except BaseException:
            shutil.rmtree(ext_snap_root, ignore_errors=True)
            raise

    try:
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
            "addendum_version": EXPECTED_ADDENDUM3_VERSION,
            "bound_addendum3_sha256": ext_bound_shas,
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
        data_dir = ext_staged["snap_data_dir"]
        held_dir = ext_staged["snap_held_dir"]
        runs_dir = work_dir / "runs_step2_ext31004"
        res_p0_dir = work_dir / "results_step2_p0_ext31004"
        res_audit_dir = work_dir / "results_step2_audit_ext31004"
        merged_dir = work_dir / "merged_scratch_ext31004"
        log_dir = work_dir / "logs"
        for d in (runs_dir, res_p0_dir, res_audit_dir, merged_dir, log_dir):
            d.mkdir(parents=True, exist_ok=True)
        postlock_hman = verify_heldout_manifest_and_corpus_digests(held_dir, data_dir)
        if (
            postlock_hman.get("questions_sha256") != exp_ext_hq_sha
            or postlock_hman.get("answers_sha256") != exp_ext_ha_sha
            or postlock_hman.get("audited_corpus_and_probe_sha256") != hm_ext.get("audited_corpus_and_probe_sha256")
        ):
            raise RuntimeError("Post-CAS private snapshot Heldout/corpus digest drift detected (`Astra R12-6/R13-4` fail-closed)!")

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
            ds_p, pr_snap_p = ext_staged["corpus_map"][sp.dataset_tag]
            ds_sha = hashlib.sha256(ds_p.read_bytes()).hexdigest()
            pr_snap_sha = hashlib.sha256(pr_snap_p.read_bytes()).hexdigest()
            if ds_sha != ext_staged["ds_sha_by_tag"][sp.dataset_tag] or pr_snap_sha != ext_staged["probe_sha_by_tag"][sp.dataset_tag]:
                raise RuntimeError(f"Private snapshot SHA-256 tamper detected before launching {sp.run_id} (`Astra R13-4`)!")
            rdir_e = runs_dir / sp.run_id
            if (rdir_e / "TRAIN_DONE.json").is_file():
                _validate_registered_bundle_meta_strict(sp.run_id, rdir_e)
                _verify_full_local_bundle_gpu_agreement(rdir_e, sp.run_id, expected_gpu_pair=cur_ext_gpu_pair, require_complete_three_files=True)
            cmd_base = [
                sys.executable, "-m", "neo_modern.orchestrator", "--manifest", "stage2", "--single_run_id", sp.run_id,
                "--tier", sp.tier, "--spec_json", json.dumps(asdict(sp)), "--output_root", str(runs_dir),
                "--results_dir", str(res_p0_dir), "--save_every_steps", "100", "--dataset_jsonl", str(ds_p),
                "--probe_jsonl", str(pr_snap_p), "--require_probe",
            ]
            ext_train_env = dict(base_env)
            ext_train_env["NEO_EXPECTED_DATASET_SHA256"] = ds_sha
            ext_train_env["NEO_EXPECTED_PROBE_SHA256"] = pr_snap_sha
            with open(log_dir / f"train_ext31004_{sp.run_id}.log", "w") as lf:
                subprocess.run(cmd_base + ["--train_only_no_eval", "--no_hf_sync"], cwd=str(REPO_ROOT), env=ext_train_env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            _validate_registered_bundle_meta_strict(sp.run_id, rdir_e)
            _verify_625_step_train_manifest(rdir_e, sp.spec_hash, probe_sha, expected_dataset_sha=ds_sha)
            _verify_full_local_bundle_gpu_agreement(rdir_e, sp.run_id, expected_gpu_pair=cur_ext_gpu_pair, require_complete_three_files=True)

        with _exclusive_solo_eval_lock(work_dir / "solo_eval.lock"):
            verify_frozen_p0_code_sandbox_preflight()
            verify_sidecar_code_sandbox_preflight()
            p0_env = dict(base_env)
            p0_env["HF_TOKEN"] = ""
            p0_env.pop("HUGGING_FACE_HUB_TOKEN", None)
            for sp in ext_specs:
                ds_p, pr_snap_p = ext_staged["corpus_map"][sp.dataset_tag]
                if (
                    hashlib.sha256(ds_p.read_bytes()).hexdigest() != ext_staged["ds_sha_by_tag"][sp.dataset_tag]
                    or hashlib.sha256(pr_snap_p.read_bytes()).hexdigest() != ext_staged["probe_sha_by_tag"][sp.dataset_tag]
                ):
                    raise RuntimeError(f"Private snapshot SHA-256 tamper detected before evaluating {sp.run_id} (`Astra R13-4`)!")
                cmd_p0 = [
                    sys.executable, "-m", "neo_modern.orchestrator", "--manifest", "stage2", "--single_run_id", sp.run_id,
                    "--tier", sp.tier, "--spec_json", json.dumps(asdict(sp)), "--output_root", str(runs_dir),
                    "--results_dir", str(res_p0_dir), "--dataset_jsonl", str(ds_p), "--probe_jsonl", str(pr_snap_p),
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
                ext_p0_m = json.loads((res_p0_dir / f"metrics_{sp.run_id}.json").read_text(encoding="utf-8"))
                ext_p0_exp_sha = _extract_and_verify_p0_exported_weights_sha256(
                    ext_p0_m,
                    expected_run_id=sp.run_id,
                    expected_probe_sha256=probe_sha,
                    ctx="ext31004 P0",
                )
                needs_cm = any(t in sp.run_id for t in ("_armT_", "_armKbare_", "_armKchat_"))
                _validate_registered_bundle_meta_strict(sp.run_id, runs_dir / sp.run_id)
                m_path = str(merge_saved_bundle_to_export_dir(runs_dir / sp.run_id, merged_dir / sp.run_id, wise_ft_lambdas="1.0", bf16=True)[0][1])
                try:
                    ext_sidecar_exp_sha = compute_model_dir_weights_sha256(m_path)
                    if ext_sidecar_exp_sha != ext_p0_exp_sha:
                        raise RuntimeError(
                            f"Exported weights SHA-256 drift between P0 ({ext_p0_exp_sha}) and sidecar ({ext_sidecar_exp_sha}) on extension run {sp.run_id} (`Astra R14 §5.3`)!"
                        )
                    _run_three_score_audit_in_subprocess(
                        m_path, run_id=sp.run_id, out_dir=res_audit_dir, orig_model_path=sp.student_model, probe_jsonl=pr_snap_p,
                        heldout_math_questions_jsonl=held_dir / "math_heldout_1600_questions.jsonl",
                        heldout_math_answers_jsonl=held_dir / "math_heldout_1600_answers.jsonl",
                        include_code_grid=needs_cm, include_mcq_cyclic=needs_cm, env=base_env,
                    )
                    ext_am_p = res_audit_dir / f"audit_metrics_{sp.run_id}.json"
                    if not ext_am_p.is_file():
                        raise RuntimeError(f"Missing sidecar audit_metrics_{sp.run_id}.json on extension run {sp.run_id}!")
                    ext_am_obj = json.loads(ext_am_p.read_text(encoding="utf-8"))
                    if _require_hex64_sha256(ext_am_obj.get("weights_sha256"), f"ext31004 sidecar weights_sha256 on {sp.run_id}") != ext_p0_exp_sha:
                        raise RuntimeError(
                            f"Extension sidecar weights_sha256 ({ext_am_obj.get('weights_sha256')}) contradicts P0 exported_weights_sha256 ({ext_p0_exp_sha}) on {sp.run_id} (`Astra R14 §5.3`)!"
                        )
                    if (runs_dir / sp.run_id / "training_gpu_provenance.json").is_file():
                        ext_am_obj["training_hardware_and_stack"] = json.loads(
                            (runs_dir / sp.run_id / "training_gpu_provenance.json").read_text(encoding="utf-8")
                        )
                        ext_am_p.write_text(json.dumps(ext_am_obj, indent=2), encoding="utf-8")
                finally:
                    shutil.rmtree(m_path, ignore_errors=True)
                ops = []
                ext_rdir_v = runs_dir / sp.run_id
                ext_tar_p = work_dir / f"_ext31004_bundle_{sp.run_id}.tar.gz"
                with tarfile.open(ext_tar_p, "w:gz") as tf_ext:
                    for bfn_e in (
                        "adapter_weights.safetensors",
                        "adapter_meta.json",
                        "train_manifest.json",
                        "TRAIN_DONE.json",
                        "training_gpu_provenance.json",
                        "probe_trace.jsonl",
                        "train_metrics.jsonl",
                    ):
                        bp_e = ext_rdir_v / bfn_e
                        if bp_e.is_file():
                            tf_ext.add(str(bp_e), arcname=bfn_e)
                ext_vsha_p = work_dir / f"_ext31004_vsha_{sp.run_id}.json"
                ext_vsha_p.write_text(
                    json.dumps(
                        {
                            "run_id": sp.run_id,
                            "adapter_weights_sha256": hashlib.sha256((ext_rdir_v / "adapter_weights.safetensors").read_bytes()).hexdigest(),
                            "adapter_meta_sha256": hashlib.sha256((ext_rdir_v / "adapter_meta.json").read_bytes()).hexdigest(),
                            "bundle_tar_gz_sha256": hashlib.sha256(ext_tar_p.read_bytes()).hexdigest(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp.run_id}/adapter_bundle.tar.gz", path_or_fileobj=str(ext_tar_p)))
                ops.append(CommitOperationAdd(path_in_repo=f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp.run_id}/vault_sha256.json", path_or_fileobj=str(ext_vsha_p)))
                for p0_f in sorted(res_p0_dir.glob(f"*{sp.run_id}*")):
                    if p0_f.is_file() and not p0_f.name.endswith(".tmp"):
                        ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/p0/{p0_f.name}", path_or_fileobj=str(p0_f)))
                for af in sorted(res_audit_dir.glob(f"*{sp.run_id}*.json")):
                    ops.append(CommitOperationAdd(path_in_repo=f"{STEP2_AUDIT_HF_DIR}/{af.name}", path_or_fileobj=str(af)))
                api.create_commit(repo_id=PRIVATE_HF_REPO, repo_type="model", operations=ops, commit_message=f"[neo-step2-ext31004] Upload {sp.run_id}")
                ext_tar_p.unlink(missing_ok=True)
                ext_vsha_p.unlink(missing_ok=True)
    finally:
        shutil.rmtree(ext_snap_root, ignore_errors=True)

    ext_done_doc = {
        "seed": STEP2_EXTENSION_SEED,
        "status": "done",
        "launcher_nonce": launcher_nonce,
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

    # Astra Round-7 #3, Round-8 §5.1, & Round-11 §5 Fix: Require explicit keyword-accepting `revision`, `cache_dir`,
    # `force_download`, and `parent_commit` parameter kinds with ZERO silent compatibility fallbacks!
    inspected_rev = _verify_pinned_hf_client_signatures(api, hf_hub_download, "Step-2 synthesis")
    remote_files = set(api.list_repo_files(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev))

    isolated_hub_cache = dl_dir / "hf_hub_cache"
    isolated_hub_cache.mkdir(parents=True, exist_ok=True)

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

    # 1. Validate & align Orig MCQ (`MMLU-Strat2000`, full Gate-1D cyclic schema + argmax + summary/gate checks, `Astra R13-2`)
    # and BOTH Orig Code (`HumanEval+` raw & fair!) by canonical ID (`Astra P0-11`!)
    orig_am_rel = f"{STEP1_AUDIT_HF_DIR}/audit_metrics_orig_qwen3_1p7b_base.json"
    if orig_am_rel not in remote_files:
        raise RuntimeError(f"Missing mandatory Orig audit_metrics {orig_am_rel} on Private HF (`Astra Round-7 #2`)!")
    orig_am = _pull_json(orig_am_rel)
    verify_orig_audit_metrics_identity_strict(
        orig_am,
        expected_run_id="orig_qwen3_1p7b_base",
        expected_model_path="Qwen/Qwen3-1.7B-Base",
        ctx="Step-2 synthesis Orig Qwen3 audit_metrics",
    )
    canonical_mcq_answer_holder: List[Optional[Dict[str, Tuple[int, int]]]] = [None]
    orig_mmlu_ids, orig_mmlu_raw, orig_mmlu_fair = verify_mcq_paired_and_audit_metrics_strict(
        _pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_mcq_paired_orig_qwen3_1p7b_base.json"),
        orig_am,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=None,
        reference_answer_idx_holder=canonical_mcq_answer_holder,
        ctx="Orig MMLU",
    )
    orig_he_ids, orig_he_raw, orig_he_fair = verify_code_grid_paired_and_audit_metrics_strict(
        _pull_json(f"{STEP1_AUDIT_HF_DIR}/audit_code_grid_paired_orig_qwen3_1p7b_base.json"),
        orig_am,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=None,
        ctx="Orig",
    )

    am_cache: Dict[str, Dict[str, Any]] = {}

    def _pull_and_verify_audit_metrics(run_id_check: str) -> Dict[str, Any]:
        if run_id_check in am_cache:
            return am_cache[run_id_check]
        am_chk = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{run_id_check}.json")
        if not isinstance(am_chk, dict) or str(am_chk.get("run_id") or "") != run_id_check:
            raise RuntimeError(
                f"Embedded run_id mismatch in audit_metrics_{run_id_check}.json: got {am_chk.get('run_id') if isinstance(am_chk, dict) else am_chk!r} != {run_id_check!r}!"
            )
        if run_id_check.startswith("p2_"):
            _verify_five_bucket_position_kl_gate_strict(
                am_chk,
                expected_run_id=run_id_check,
                is_zero_dose=("doselam0p0" in run_id_check),
                require_split_half=("p2_qwen3_" in run_id_check),
                ctx="Step-2 synthesis 5-bucket KL",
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
    hq_dl_b = hq_dl_p.read_bytes()
    ha_dl_b = ha_dl_p.read_bytes()
    if hashlib.sha256(hq_dl_b).hexdigest() != exp_hq_sha:
        raise RuntimeError("MATH-Heldout-1600 questions.jsonl SHA-256 mismatch against authenticated manifest (`Astra R10-6`)!")
    if hashlib.sha256(ha_dl_b).hexdigest() != exp_ha_sha:
        raise RuntimeError("MATH-Heldout-1600 answers.jsonl SHA-256 mismatch against authenticated manifest (`Astra R10-6`)!")
    hq_rows = [json.loads(ln) for ln in hq_dl_b.decode("utf-8").splitlines() if ln.strip()]
    ha_rows = [json.loads(ln) for ln in ha_dl_b.decode("utf-8").splitlines() if ln.strip()]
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
    expected_heldout_gold_map_sha = compute_heldout1600_normalized_gold_map_sha256(ha_rows)

    def _pull_and_verify_heldout1600_paired(
        expected_rid: str,
        ref_ids: Optional[Sequence[str]],
        label: str,
    ) -> Tuple[List[str], List[float]]:
        h_doc = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{expected_rid}.json")
        am_doc = _pull_and_verify_audit_metrics(expected_rid)
        return verify_heldout1600_paired_and_audit_metrics_strict(
            h_doc,
            am_doc,
            expected_run_id=expected_rid,
            expected_q_sha=exp_hq_sha,
            expected_a_sha=exp_ha_sha,
            expected_gold_map_sha=expected_heldout_gold_map_sha,
            reference_ids=ref_ids,
            ctx=label,
        )

    canonical_gsm8k_gold_holder: List[Optional[Dict[str, str]]] = [None]
    orig_qwen_gsm_rel = f"{STEP1_AUDIT_HF_DIR}/audit_gsm8k_paired_orig_qwen3_1p7b_base.json"
    if orig_qwen_gsm_rel not in remote_files:
        raise RuntimeError(
            f"Missing mandatory Orig GSM8K paired file {orig_qwen_gsm_rel} on Private HF (`Astra R13 §5.2` fail-closed)!"
        )
    verify_gsm8k_paired_and_audit_metrics_strict(
        _pull_json(orig_qwen_gsm_rel),
        orig_am,
        expected_run_id="orig_qwen3_1p7b_base",
        reference_ids=sorted(CANONICAL_GSM8K_ITEM_IDS),
        reference_gold_holder=canonical_gsm8k_gold_holder,
        ctx="Orig_qwen3_gsm8k_paired",
    )

    def _pull_and_verify_gsm8k_paired(
        expected_rid: str,
        ref_ids: Optional[Sequence[str]],
        label: str,
    ) -> Tuple[List[str], List[float], List[float], List[float]]:
        """
        Enforce strictly typed underlying termination invariants (`final_natural_eos`, `continued_into_new_question`,
        `hit_delimiter`, `cap_exhausted`, `num_tokens`, `final_token_id`), canonical `gsm8k_0..gsm8k_1318` IDs,
        cross-arm GSM8K `(item_id -> normalized_gold)` parity (`Astra R12-3`), `three_scores_summary`, and
        `gates.gsm8k_termination_1b` across EVERY Step-2 GSM8K paired document (`Astra R10-2/R12-1/R12-3`).
        """
        g_rows = _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{expected_rid}.json")
        am_doc = _pull_and_verify_audit_metrics(expected_rid)
        aligned_ids, st_vec, nat_vec, fa_vec, _ = verify_gsm8k_paired_and_audit_metrics_strict(
            g_rows,
            am_doc,
            expected_run_id=expected_rid,
            reference_ids=ref_ids,
            reference_gold_holder=canonical_gsm8k_gold_holder,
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
        _, kc_m_raw, kc_m_fair = verify_mcq_paired_and_audit_metrics_strict(
            _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{ids_map['K_chat']}.json"),
            kc_am,
            expected_run_id=ids_map["K_chat"],
            reference_ids=orig_mmlu_ids,
            reference_answer_idx_holder=canonical_mcq_answer_holder,
            ctx=f"K_chat s{sd} MMLU",
        )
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
        _, kc_c_raw, kc_c_fair = verify_code_grid_paired_and_audit_metrics_strict(
            _pull_json(f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{ids_map['K_chat']}.json"),
            kc_am,
            expected_run_id=ids_map["K_chat"],
            reference_ids=orig_he_ids,
            ctx=f"K_chat s{sd}",
        )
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
        w_mcq_rel = f"{STEP2_AUDIT_HF_DIR}/audit_mcq_paired_{w_rid}.json"
        w_code_rel = f"{STEP2_AUDIT_HF_DIR}/audit_code_grid_paired_{w_rid}.json"
        if w_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda report {w_rel} on Private HF (`P0-12`)!")
        if w_gsm_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired GSM8K file {w_gsm_rel} on Private HF (`P0-12`)!")
        if w_held_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired Heldout-1600 file {w_held_rel} on Private HF (`Astra Round-7 #4`)!")
        if w_mcq_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired MCQ file {w_mcq_rel} on Private HF (`Astra R16-5` fail-closed)!")
        if w_code_rel not in remote_files:
            raise RuntimeError(f"Missing mandatory KL-matched W_lambda paired HumanEval+ file {w_code_rel} on Private HF (`Astra R16-5` fail-closed)!")
        w_doc = _pull_json(w_rel)
        w_am_doc = _pull_and_verify_audit_metrics(w_rid)
        verify_mcq_paired_and_audit_metrics_strict(
            _pull_json(w_mcq_rel),
            w_am_doc,
            expected_run_id=w_rid,
            reference_ids=orig_mmlu_ids,
            reference_answer_idx_holder=canonical_mcq_answer_holder,
            ctx=f"W_lambda s{sd} MMLU",
        )
        verify_code_grid_paired_and_audit_metrics_strict(
            _pull_json(w_code_rel),
            w_am_doc,
            expected_run_id=w_rid,
            reference_ids=orig_he_ids,
            ctx=f"W_lambda s{sd}",
        )
        kb_id_sd = f"p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr{lr_s}_s{sd}"
        kb_am_doc = _pull_and_verify_audit_metrics(kb_id_sd)
        kc_am_doc = _pull_and_verify_audit_metrics(kc_id_sd)
        _, w_gsm_self_vec, w_gsm_eos_vec, _ = _pull_and_verify_gsm8k_paired(w_rid, gsm_ids, f"Wlam_gsm_s{sd}")
        _, w_held_vec = _pull_and_verify_heldout1600_paired(w_rid, math_ids, f"Wlam_math_s{sd}")
        interm_verified_s1: Optional[Dict[str, Dict[str, float]]] = None
        doselam0_am_s1: Optional[Dict[str, Any]] = None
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
                if _itag == "0p0":
                    doselam0_am_s1 = _iam
                _ifb = (_iam.get("gates") or {}).get("five_bucket_position_kl_1c")
                if not isinstance(_ifb, dict) or "scalar_kl_full_vocab" not in _ifb:
                    raise RuntimeError(f"Intermediate dose {_irid} missing `gates.five_bucket_position_kl_1c.scalar_kl_full_vocab` (`Astra R9-3`)!")
                _ikl = _require_finite_float_in(_ifb, "scalar_kl_full_vocab", 0.0, 1e6, f"{_irid} scalar_kl")
                _, _ig_st, _ig_nat, _ = _pull_and_verify_gsm8k_paired(_irid, gsm_ids, f"{_irid}_gsm")
                _, _ih_vec = _pull_and_verify_heldout1600_paired(_irid, math_ids, f"{_irid}_math")
                interm_verified_s1[_irid] = {
                    "scalar_kl": _ikl,
                    "calibration_half_kl": float(_ifb["calibration_half_kl_full_vocab"]),
                    "verification_half_kl": float(_ifb["verification_half_kl_full_vocab"]),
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
            kbare_audit_metrics=kb_am_doc,
            kchat_audit_metrics=kc_am_doc,
            interm_dose_verified_endpoints=interm_verified_s1,
            doselam0_audit_metrics=doselam0_am_s1,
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
        exp_p0_probe_sha = (
            ((_pull_and_verify_audit_metrics(run_id_chk).get("training_hardware_and_stack") or {}).get("probe_sha256"))
            if isinstance(_pull_and_verify_audit_metrics(run_id_chk).get("training_hardware_and_stack"), dict)
            else None
        )
        p0_exp_w_sha = _extract_and_verify_p0_exported_weights_sha256(
            p0_m,
            expected_run_id=run_id_chk,
            expected_probe_sha256=(str(exp_p0_probe_sha) if exp_p0_probe_sha else None),
            ctx=p0_m_rel,
        )
        am_for_p0 = _pull_and_verify_audit_metrics(run_id_chk)
        am_exp_w_sha = _require_hex64_sha256(
            am_for_p0.get("weights_sha256"),
            f"audit_metrics_{run_id_chk}.json weights_sha256",
        )
        if p0_exp_w_sha != am_exp_w_sha:
            raise RuntimeError(
                f"P0 vs sidecar exported weights SHA-256 contradiction on {run_id_chk}: P0={p0_exp_w_sha} != sidecar={am_exp_w_sha} (`Astra R14 §5.3 / R15-8A` fail-closed)!"
            )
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
        ext_ordered_ids_expected = [sp.run_id for sp in ext_specs_expected]
        if (
            not isinstance(lock_doc, dict)
            or not isinstance(done_doc, dict)
            or type(lock_doc.get("seed")) is not int
            or lock_doc.get("seed") != STEP2_EXTENSION_SEED
            or type(done_doc.get("seed")) is not int
            or done_doc.get("seed") != STEP2_EXTENSION_SEED
            or type(lock_doc.get("parent_commit")) is not str
            or len(str(lock_doc.get("parent_commit")).strip()) < 7
            or len(set(str(lock_doc.get("parent_commit")).strip())) < 3
            or type(lock_doc.get("launcher_nonce")) is not str
            or re.fullmatch(r"[0-9a-f]{32}", str(lock_doc.get("launcher_nonce")).strip()) is None
            or type(done_doc.get("launcher_nonce")) is not str
            or str(done_doc.get("launcher_nonce")).strip() != str(lock_doc.get("launcher_nonce")).strip()
            or not isinstance(lock_doc.get("runs"), list)
            or list(lock_doc.get("runs")) != ext_ordered_ids_expected
            or lock_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION
            or lock_doc.get("bound_addendum3_sha256") != local_bound_shas
            or lock_doc.get("eligible_3seed_outcome_sha256") != exp_out3_sha
            or done_doc.get("eligible_3seed_outcome_sha256") != exp_out3_sha
            or done_doc.get("status") != "done"
            or set(done_doc.get("runs_completed") or ()) != ext_ids_expected
            or done_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION
            or done_doc.get("bound_addendum3_sha256") != local_bound_shas
        ):
            raise RuntimeError(
                f"s31004 extension lock/completion binding or Addendum-3 SHA-256 mismatch against freshly computed 3-seed outcome_tree ({exp_out3_sha}; `Astra R16-6/R17-6` fail-closed)!"
            )
        missing_ext_arts = [
            req_ext
            for sp_e in ext_specs_expected
            for req_ext in (
                f"{STEP2_AUDIT_HF_DIR}/p0/metrics_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_metrics_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_gsm8k_paired_{sp_e.run_id}.json",
                f"{STEP2_AUDIT_HF_DIR}/audit_heldout1600_paired_{sp_e.run_id}.json",
                f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp_e.run_id}/adapter_bundle.tar.gz",
                f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp_e.run_id}/vault_sha256.json",
            )
            if req_ext not in remote_files
        ]
        if missing_ext_arts:
            raise RuntimeError(f"Missing mandatory s31004 extension artifacts: {missing_ext_arts[:6]}")
        ext_remote_sibs: Dict[str, Any] = {}
        _ri_sig = inspect.signature(api.repo_info)
        _ri_accepts_meta = (
            "files_metadata" in _ri_sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _ri_sig.parameters.values())
        )
        if _ri_accepts_meta:
            _ext_ri_meta = api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model", revision=inspected_rev, files_metadata=True)
            for _sib in (getattr(_ext_ri_meta, "siblings", None) or ()):
                if getattr(_sib, "rfilename", None):
                    ext_remote_sibs[str(_sib.rfilename)] = _sib
        for sp_e in ext_specs_expected:
            _extract_verified_gpu_identity(sp_e.run_id, require_training_provenance=True)
            _ext_vsha_doc = _pull_json(f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp_e.run_id}/vault_sha256.json")
            if not isinstance(_ext_vsha_doc, dict) or str(_ext_vsha_doc.get("run_id") or "").strip() != sp_e.run_id:
                raise RuntimeError(f"s31004 {sp_e.run_id} invalid or mismatched vault_sha256.json run_id (`Astra R17-6/R18` fail-closed)!")
            _require_hex64_sha256(_ext_vsha_doc.get("adapter_weights_sha256"), f"s31004 {sp_e.run_id} vault adapter_weights_sha256")
            _require_hex64_sha256(_ext_vsha_doc.get("adapter_meta_sha256"), f"s31004 {sp_e.run_id} vault adapter_meta_sha256")
            _exp_tar_sha = _require_hex64_sha256(_ext_vsha_doc.get("bundle_tar_gz_sha256"), f"s31004 {sp_e.run_id} vault bundle_tar_gz_sha256")
            _tar_rel_e = f"{PRIVATE_HF_SUBDIR}/step2_runs/{sp_e.run_id}/adapter_bundle.tar.gz"
            _verified_via_lfs = False
            if _tar_rel_e in ext_remote_sibs:
                _sib_e = ext_remote_sibs[_tar_rel_e]
                _sib_sz = getattr(_sib_e, "size", None)
                if type(_sib_sz) is int and _sib_sz <= 0:
                    raise RuntimeError(f"s31004 {sp_e.run_id} empty remote adapter_bundle.tar.gz (size={_sib_sz}; `Astra R17-6/R18` fail-closed)!")
                _sib_lfs = getattr(_sib_e, "lfs", None)
                _lfs_sha = (
                    _sib_lfs.get("sha256")
                    if isinstance(_sib_lfs, dict)
                    else getattr(_sib_lfs, "sha256", None)
                )
                if type(_lfs_sha) is str and len(_lfs_sha.strip()) == 64 and all(ch in "0123456789abcdef" for ch in _lfs_sha.strip().lower()):
                    if _lfs_sha.strip().lower() != _exp_tar_sha:
                        raise RuntimeError(
                            f"s31004 {sp_e.run_id} remote LFS adapter_bundle.tar.gz SHA-256 ({_lfs_sha}) != vault_sha256.json ({_exp_tar_sha}; `Astra R17-6/R18/R19-4` fail-closed)!"
                        )
                    _verified_via_lfs = True
            if not _verified_via_lfs:
                # Astra R19-4 & Opus P2-4 Fix: NEVER skip when siblings/LFS metadata is absent — pin-download at `inspected_rev` and hash raw archive bytes!
                _tar_dl_p = _pinned_hf_download(_tar_rel_e)
                _tar_raw_b = _tar_dl_p.read_bytes()
                if len(_tar_raw_b) == 0:
                    raise RuntimeError(f"s31004 {sp_e.run_id} downloaded remote adapter_bundle.tar.gz is empty (`Astra R19-4` fail-closed)!")
                _act_tar_sha = hashlib.sha256(_tar_raw_b).hexdigest()
                if _act_tar_sha != _exp_tar_sha:
                    raise RuntimeError(
                        f"s31004 {sp_e.run_id} remote adapter_bundle.tar.gz SHA-256 ({_act_tar_sha}) != vault_sha256.json ({_exp_tar_sha}; `Astra R19-4` fail-closed)!"
                    )
            _verify_step2_training_provenance_corpus_digests_strict(
                (_pull_and_verify_audit_metrics(sp_e.run_id).get("training_hardware_and_stack") or {}),
                run_id=sp_e.run_id,
                dataset_tag=sp_e.dataset_tag,
                audited_digests=hm_remote.get("audited_corpus_and_probe_sha256"),
                ctx="Step-2 synthesis s31004 extension",
            )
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

    # 3. Leave-recipe-out 5-bucket KL predictor check across strictly registered & verified 3-seed Qwen3 arms
    # (`Fable P1-16` & `Astra R16-7`: NEVER glob arbitrary `remote_files` prefixes, excluding unregistered backups, W_lambda/doselam, and s31004!)
    lro_rows = []
    for sp_lro in build_step2_specs(max_steps=STEP2_TARGET_STEPS, include_olmo2=False):
        m_obj = _pull_and_verify_audit_metrics(sp_lro.run_id)
        fb = (m_obj.get("gates") or {}).get("five_bucket_position_kl_1c")
        ts = m_obj.get("three_scores_summary") or {}
        if fb and ts.get("gsm8k_natural_eos_before_delim") is not None:
            b_kl = fb["bucket_kl_full_vocab"]
            t_kl_v = _require_finite_float_in(b_kl, "terminal_eos_fence_delim", 0.0, 1e6, f"C1 {sp_lro.run_id} terminal_kl")
            m_b_kl = _require_finite_float_in(b_kl, "math_derivation_body", 0.0, 1e6, f"C1 {sp_lro.run_id} math_derivation_body")
            g_b_kl = _require_finite_float_in(b_kl, "general_code_body", 0.0, 1e6, f"C1 {sp_lro.run_id} general_code_body")
            eos_m_v = _require_finite_float_in(
                fb,
                "terminal_eos_vs_top_continuation_log_odds_median_stu",
                -1e6,
                1e6,
                f"C1 {sp_lro.run_id} terminal_eos_vs_top_continuation_log_odds_median_stu",
            )
            recipe_tag = sp_lro.run_id.split("_r8_")[0]
            lro_rows.append(
                {
                    "recipe": recipe_tag,
                    "scalar_kl": float(fb["scalar_kl_full_vocab"]),
                    "terminal_kl": t_kl_v,
                    "body_kl": (m_b_kl if m_b_kl > 0.0 else g_b_kl),
                    "eos_log_odds_margin": eos_m_v,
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
        olmo_pre_doc,
        _o_am,
        _o_gsm_rows,
        reference_gold_holder=canonical_gsm8k_gold_holder,
        ctx="step2_analyze OLMo-2 Orig precondition",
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
        _verify_step2_training_provenance_corpus_digests_strict(
            (_pull_and_verify_audit_metrics(sp.run_id).get("training_hardware_and_stack") or {}),
            run_id=sp.run_id,
            dataset_tag=sp.dataset_tag,
            audited_digests=hm_remote.get("audited_corpus_and_probe_sha256"),
            ctx="Step-2 synthesis",
        )
        _verify_remote_p0_metrics_and_paired_strict(sp.run_id)
        _pull_and_verify_heldout1600_paired(sp.run_id, math_ids, f"mandatory_held_{sp.run_id}")
        _pull_and_verify_gsm8k_paired(sp.run_id, gsm_ids, f"mandatory_gsm_{sp.run_id}")

    expected_sched_3 = build_dual_stream_gpu_schedule(expected_all_specs, num_cards=3)
    canonical_shard_markers = [f"{STEP2_AUDIT_HF_DIR}/STEP2_SHARD_{_ci}_DONE.json" for _ci in (0, 1, 2)]
    shard_marker_files = sorted(rf for rf in remote_files if re.search(r"STEP2_SHARD_\d+_DONE\.json$", rf))
    if not shard_marker_files:
        raise RuntimeError("Refusing global synthesis/completion: zero `STEP2_SHARD_*_DONE.json` shard completion markers found on Private HF!")
    if set(shard_marker_files) != set(canonical_shard_markers):
        raise RuntimeError(
            f"Refusing global synthesis/completion: shard completion markers {shard_marker_files} != canonical 3-shard locations {canonical_shard_markers} (`Astra R17-6` fail-closed)!"
        )
    shard_covered_ids: Set[str] = set()
    for _ci_s, sm_rel in enumerate(canonical_shard_markers):
        sm_doc = _pull_json(sm_rel)
        if sm_doc.get("status") != "done":
            raise RuntimeError(f"Shard marker {sm_rel} status={sm_doc.get('status')!r} != 'done'!")
        # Astra R8-4 Fix: Verify shard-reported `addendum_version` and `bound_addendum3_sha256` against local 12-file lock!
        if sm_doc.get("addendum_version") != EXPECTED_ADDENDUM3_VERSION or sm_doc.get("bound_addendum3_sha256") != local_bound_shas:
            raise RuntimeError(
                f"Shard marker {sm_rel} implementation binding mismatch against verified {EXPECTED_ADDENDUM3_VERSION} 12-file SHA-256 lock (`Astra R8-4`)!"
            )
        exp_card_ids_s = set(expected_sched_3[_ci_s]["primary_kd_stream"] + expected_sched_3[_ci_s]["companion_ce_stream"])
        obs_card_ids_s = {str(x) for x in (sm_doc.get("runs_completed") or ())}
        if obs_card_ids_s != exp_card_ids_s:
            raise RuntimeError(
                f"Shard marker {sm_rel} runs_completed != registered card-{_ci_s} assignment (`Astra R17-6` fail-closed)!"
            )
        shard_covered_ids.update(obs_card_ids_s)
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
