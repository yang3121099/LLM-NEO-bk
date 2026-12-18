"""Step-3 Large-Scale (`8B/14B <- 32B`) & Cross-Family (`Llama-3.1-8B`, `OLMo-2-7B`) `Fleet-v4.2` Runner.

Implements the pre-registered post-Step-2 `8xH200` (`141 GiB`) confirmatory extension (`v1.5`) while preserving
100% byte-for-byte immutability of all 12 `Addendum 3 v2.11` locked files (`eval_harness.py`,
`data_pipeline.py`, `contract_audit_eval.py`, `step2_supervision_matrix.py`, `train_kd.py`, etc.):

1. **`Fleet-v4.2` GPU Slice & `LOCAL_RANK` Governance (`Astra-L` & Round-1 Remediations)**:
   - Zero hardcoded physical GPU indices (`[0..7]` or `[2..7]` forbidden; no implicit 8-GPU fallback).
   - Strictly honors outer `CUDA_VISIBLE_DEVICES` (ordinals, `GPU-...` UUIDs, and `MIG-...` tokens);
     explicit empty `CUDA_VISIBLE_DEVICES=""` always fails closed even if `--probe_unmasked_device_count` is passed.
   - Reserves GPU/rank/path env keys in `build_sanitized_worker_env` so `extra_env` can never override slice bindings.
   - Rejects `/dev/shm` and `/run/shm` paths (including nonexistent paths beneath symlinked parents via `resolve(strict=False)`).

2. **`Fleet-v4.2` Zero-Trust Credential Isolation**:
   - Tracks all distinct scrubbed credential values from parent `os.environ` plus `PrivateHfCredentialBroker`'s token,
     blocking any secret key (`*_TOKEN`, `*_TOKEN_FILE`, `*_TOKEN_PATH`, `*_API_KEY`, etc.) or raw credential value
     from entering child `env` or `argv` (`HF_HUB_OFFLINE=1` during training & evaluation).

3. **4-Pillar, 21-Run Multi-Scale & Cross-Family Matrix (`625` Steps, `10,000` Common Prompts, `eff_bsz=16`)**:
   - `P1_QWEN3_8B_FROM_32B`: `Qwen/Qwen3-8B-Base <- Qwen/Qwen3-32B` (`6` runs)
   - `P2_QWEN3_14B_FROM_32B`: `Qwen/Qwen3-14B-Base <- Qwen/Qwen3-32B` (`5` runs)
   - `P3_LLAMA31_8B`: `meta-llama/Llama-3.1-8B <- meta-llama/Llama-3.1-8B-Instruct` (`5` runs: Split-EOS)
   - `P4_OLMO2_7B`: `allenai/OLMo-2-1124-7B <- allenai/OLMo-2-1124-7B-Instruct` (`5` runs: Shared-EOS)
   - Distinct pillar-scoped teacher audit IDs, rank-0 staging & single-coordinator HF commits with attempt-scoped
     barriers, preserved lexical local model aliases (`-Instruct` / `-Base`) with verified EOS sets across all 7 aliases,
     frozen manifest SHA-256 verification before training/eval, and real-schema `assigned_physical_gpu` UUID parity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple
import uuid

from .contract_audit_eval import (
    _collect_hardware_and_stack_provenance,
    load_benchmark_suites_from_hf,
    resolve_model_eos_id_set,
    verify_frozen_stage2_files_untouched,
)
from .data_pipeline import DEFAULT_SEED_SOURCES, _canonical_hash, _extract_prompt_from_hf_row
from .eval_harness import compute_model_dir_weights_sha256, paired_bootstrap_diff
from .orchestrator import (
    ExperimentSpec,
    _canonical_dedup_key,
    _lr_tag,
    _strict_verify_metrics_and_paired,
    compute_spec_hash,
    detect_hardware_profile,
)
from .scaling import compute_amplitude_matched_lr
from .step2_supervision_matrix import (
    FROZEN_TEACHER_DECODING_CONFIG,
    STEP2_LEARNING_RATE,
    STEP2_LORA_RANK,
    STEP2_REQUIRED_EXAMPLES,
    STEP2_TARGET_STEPS,
    _prompt_norm_sha256,
    enforce_exact_joint_valid_pair_count,
    extract_ground_truth_response_from_hf_row,
    filter_benchmark_contaminated_pairs,
    filter_benchmark_contaminated_rows,
    holm_bonferroni_adjust,
    stratify_reserve_prompts_by_domain,
)
from .tools.run_post_review_campaign import (
    compute_heldout1600_normalized_gold_map_sha256,
    verify_p0_paired_no_sandbox_infra_errors,
)
from .train_kd import merge_saved_bundle_to_export_dir, tokenize_and_validate_sft_examples

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STEP3_VERSION = "step3_8xh200_fleet_v42_v1.5_locked"
PRIVATE_HF_REPO = "yang31210999/gemini-icml2027-ops"
PRIVATE_HF_SUBDIR = "llm_neo_stage2_2027"
STEP2_CORPORA_HF_DIR = f"{PRIVATE_HF_SUBDIR}/step2_corpora"
STEP2_DATA_CACHE_HF_DIR = f"{PRIVATE_HF_SUBDIR}/data_cache"
STEP2_HELDOUT_HF_DIR = f"{PRIVATE_HF_SUBDIR}/heldout_math_1600"
STEP3_HF_ROOT = f"{PRIVATE_HF_SUBDIR}/step3_h200_scale_crossfamily_v1"
STEP3_CORPORA_HF_DIR = f"{STEP3_HF_ROOT}/corpora"
STEP3_RUNS_HF_DIR = f"{STEP3_HF_ROOT}/runs"
STEP3_RESULTS_HF_DIR = f"{STEP3_HF_ROOT}/results"

# Canonical remote Step-2 asset paths matching locked `run_post_review_campaign.py:5627-5639` (`Astra R3-P0` fix!)
STEP3_PINNED_STEP2_ASSET_MAP: Dict[str, str] = {
    f"{STEP2_CORPORA_HF_DIR}/qwen3_step2_source_r.jsonl": "base_common_r.jsonl",
    f"{STEP2_CORPORA_HF_DIR}/olmo2_step2_source_r.jsonl": "olmo2_step2_source_r.jsonl",
    f"{STEP2_CORPORA_HF_DIR}/olmo2_step2_teacher_t.jsonl": "olmo2_step2_teacher_t.jsonl",
    f"{STEP2_DATA_CACHE_HF_DIR}/qwen3_probe.jsonl": "qwen3_probe.jsonl",
    f"{STEP2_DATA_CACHE_HF_DIR}/olmo2_probe.jsonl": "olmo2_probe.jsonl",
    f"{STEP2_HELDOUT_HF_DIR}/math_heldout_1600_questions.jsonl": "math_heldout_1600_questions.jsonl",
    f"{STEP2_HELDOUT_HF_DIR}/math_heldout_1600_answers.jsonl": "math_heldout_1600_answers.jsonl",
    f"{STEP2_HELDOUT_HF_DIR}/math_heldout_1600_manifest.json": "math_heldout_1600_manifest.json",
}

CORE6_BENCHMARKS: Tuple[str, ...] = (
    "mmlu",
    "arc_challenge",
    "gsm8k",
    "math500",
    "humaneval_plus",
    "mbpp_plus",
)

STEP3_SEED: int = 31001
STEP3_HIGH_RANK: int = 64
STEP3_GAMMA05_LR: float = compute_amplitude_matched_lr(
    STEP3_HIGH_RANK,
    2.0,
    amplitude_match_power=0.5,
    ref_rank=STEP2_LORA_RANK,
    ref_lr=STEP2_LEARNING_RATE,
    ref_scaling=2.0,
)

SECRET_ENV_KEYS: Tuple[str, ...] = (
    "HF_TOKEN",
    "HF_TOKEN_PATH",
    "HF_TOKEN_FILE",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGING_FACE_TOKEN_PATH",
    "HF_HUB_TOKEN",
    "GH_TOKEN",
    "GH_TOKEN_FILE",
    "GITHUB_TOKEN",
    "WANDB_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

SECRET_ENV_SUFFIXES: Tuple[str, ...] = (
    "_API_KEY",
    "_AUTH_TOKEN",
    "_SECRET_KEY",
    "_TOKEN",
    "_TOKEN_FILE",
    "_TOKEN_PATH",
    "_KEY_FILE",
    "_PASSWORD",
    "_PASSPHRASE",
)

RESERVED_WORKER_ENV_KEYS: Tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "LOCAL_RANK",
    "RANK",
    "WORLD_SIZE",
    "PYTHONPATH",
    "NEO_REPO_ROOT",
    "NEO_MERGED_ROOT",
    "HF_HOME",
    "TMPDIR",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
)

_OBSERVED_PROCESS_SECRETS: Set[str] = set()

_VALID_CVD_TOKEN_RE = re.compile(r"^(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-(?:GPU-)?[A-Za-z0-9-]+(?:/[0-9]+/[0-9]+)?)$")

EXPECTED_ALIAS_EOS_SETS: Dict[str, Set[int]] = {
    "Qwen__Qwen3-32B-Instruct": {151643, 151645},
    "Qwen__Qwen3-8B-Base": {151643},
    "Qwen__Qwen3-14B-Base": {151643},
    "meta-llama__Llama-3.1-8B-Base": {128001},
    "meta-llama__Llama-3.1-8B-Instruct": {128001, 128008, 128009},
    "allenai__OLMo-2-1124-7B-Base": {100257},
    "allenai__OLMo-2-1124-7B-Instruct": {100257},
}


@dataclass(frozen=True)
class LogicalGpuSlot:
    """Logical GPU worker slot strictly bounded within outer `CUDA_VISIBLE_DEVICES`."""

    slot_index: int
    total_slots: int
    assigned_cvd_token: str
    preserve_outer_cvd_untouched: bool
    outer_cvd_raw: str


@dataclass(frozen=True)
class Step3PillarConfig:
    """Configuration of one Multi-Scale or Cross-Family Distillation Pillar."""

    pillar_id: str
    pillar_index: int
    family_kind: Literal["split_eos", "shared_eos"]
    student_repo_id: str
    teacher_repo_id: str
    student_local_alias: str
    teacher_local_alias: str
    orig_run_id: str
    teacher_audit_run_id: str
    source_r_dataset_tag: str
    teacher_t_dataset_tag: str
    probe_tag: str
    per_device_batch_size: int
    grad_accum_steps: int
    include_naive_r64_overshoot_control: bool = False


STEP3_PILLARS: Tuple[Step3PillarConfig, ...] = (
    Step3PillarConfig(
        pillar_id="P1_QWEN3_8B_FROM_32B",
        pillar_index=0,
        family_kind="split_eos",
        student_repo_id="Qwen/Qwen3-8B-Base",
        teacher_repo_id="Qwen/Qwen3-32B",
        student_local_alias="Qwen__Qwen3-8B-Base",
        teacher_local_alias="Qwen__Qwen3-32B-Instruct",
        orig_run_id="s3_orig_qwen3_8b_base",
        teacher_audit_run_id="s3_p1_teacher_qwen3_32b_instruct",
        source_r_dataset_tag="qwen3_32b_step3_source_r",
        teacher_t_dataset_tag="qwen3_32b_step3_teacher_t",
        probe_tag="qwen3_probe",
        per_device_batch_size=4,
        grad_accum_steps=4,
        include_naive_r64_overshoot_control=True,
    ),
    Step3PillarConfig(
        pillar_id="P2_QWEN3_14B_FROM_32B",
        pillar_index=1,
        family_kind="split_eos",
        student_repo_id="Qwen/Qwen3-14B-Base",
        teacher_repo_id="Qwen/Qwen3-32B",
        student_local_alias="Qwen__Qwen3-14B-Base",
        teacher_local_alias="Qwen__Qwen3-32B-Instruct",
        orig_run_id="s3_orig_qwen3_14b_base",
        teacher_audit_run_id="s3_p2_teacher_qwen3_32b_instruct",
        source_r_dataset_tag="qwen3_32b_step3_source_r",
        teacher_t_dataset_tag="qwen3_32b_step3_teacher_t",
        probe_tag="qwen3_probe",
        per_device_batch_size=2,
        grad_accum_steps=8,
        include_naive_r64_overshoot_control=False,
    ),
    Step3PillarConfig(
        pillar_id="P3_LLAMA31_8B",
        pillar_index=2,
        family_kind="split_eos",
        student_repo_id="meta-llama/Llama-3.1-8B",
        teacher_repo_id="meta-llama/Llama-3.1-8B-Instruct",
        student_local_alias="meta-llama__Llama-3.1-8B-Base",
        teacher_local_alias="meta-llama__Llama-3.1-8B-Instruct",
        orig_run_id="s3_orig_llama31_8b_base",
        teacher_audit_run_id="s3_p3_teacher_llama31_8b_instruct",
        source_r_dataset_tag="llama31_8b_step3_source_r",
        teacher_t_dataset_tag="llama31_8b_step3_teacher_t",
        probe_tag="llama31_probe",
        per_device_batch_size=4,
        grad_accum_steps=4,
        include_naive_r64_overshoot_control=False,
    ),
    Step3PillarConfig(
        pillar_id="P4_OLMO2_7B",
        pillar_index=3,
        family_kind="shared_eos",
        student_repo_id="allenai/OLMo-2-1124-7B",
        teacher_repo_id="allenai/OLMo-2-1124-7B-Instruct",
        student_local_alias="allenai__OLMo-2-1124-7B-Base",
        teacher_local_alias="allenai__OLMo-2-1124-7B-Instruct",
        orig_run_id="s3_orig_olmo2_7b_base",
        teacher_audit_run_id="s3_p4_teacher_olmo2_7b_instruct",
        source_r_dataset_tag="olmo2_step2_source_r",
        teacher_t_dataset_tag="olmo2_step2_teacher_t",
        probe_tag="olmo2_probe",
        per_device_batch_size=4,
        grad_accum_steps=4,
        include_naive_r64_overshoot_control=False,
    ),
)

PILLARS_BY_ID: Dict[str, Step3PillarConfig] = {p.pillar_id: p for p in STEP3_PILLARS}

MANDATORY_STEP3_CORPORA_FILES: Tuple[str, ...] = (
    "qwen3_32b_step3_source_r.jsonl",
    "qwen3_32b_step3_teacher_t.jsonl",
    "llama31_8b_step3_source_r.jsonl",
    "llama31_8b_step3_teacher_t.jsonl",
    "olmo2_step2_source_r.jsonl",
    "olmo2_step2_teacher_t.jsonl",
    "qwen3_probe.jsonl",
    "llama31_probe.jsonl",
    "olmo2_probe.jsonl",
    "math_heldout_1600_questions.jsonl",
    "math_heldout_1600_answers.jsonl",
    "math_heldout_1600_manifest.json",
)


# ==============================================================================
# 1. `Fleet-v4.2` Filesystem, GPU Slice (`CUDA_VISIBLE_DEVICES` / `LOCAL_RANK`),
#    and Zero-Trust Credential Broker Guards
# ==============================================================================


def assert_not_dev_shm_path(path: str | Path, label: str) -> Path:
    """
    Reject `/dev/shm` and `/run/shm` storage paths fail-closed, resolving symlinked
    parent directories unconditionally via `Path.resolve(strict=False)` (`Astra R1-8`).
    """
    raw_p = Path(path)
    resolved_p = raw_p.resolve(strict=False)
    for candidate in (str(raw_p), os.path.abspath(str(raw_p)), str(resolved_p)):
        norm = candidate.replace("\\", "/")
        if norm in ("/dev/shm", "/run/shm") or norm.startswith(("/dev/shm/", "/run/shm/")):
            raise ValueError(f"{label} must never reside on /dev/shm or /run/shm (got {path!r} -> {resolved_p!r})!")
    return resolved_p


def parse_outer_cuda_visible_devices(raw_cvd: Optional[str]) -> List[str]:
    """
    Parse and validate outer `CUDA_VISIBLE_DEVICES` without coercing UUID/MIG tokens
    to integers or hardcoding physical device numbers.
    """
    if raw_cvd is None or not str(raw_cvd).strip():
        raise ValueError(
            "Fleet-v4.2 requires explicit non-empty outer `CUDA_VISIBLE_DEVICES` "
            "(empty mask '' is strictly rejected; `--probe_unmasked_device_count` is permitted only when "
            "`CUDA_VISIBLE_DEVICES` is unset in environment)."
        )
    parts = [p.strip() for p in str(raw_cvd).split(",")]
    if any(not p for p in parts):
        raise ValueError(f"Malformed empty device entry in CUDA_VISIBLE_DEVICES={raw_cvd!r}!")
    seen: Set[str] = set()
    tokens: List[str] = []
    for tok in parts:
        if _VALID_CVD_TOKEN_RE.fullmatch(tok) is None:
            raise ValueError(
                f"Invalid device token {tok!r} in CUDA_VISIBLE_DEVICES={raw_cvd!r}; "
                "expected non-negative ordinal, GPU-<uuid>, or MIG-<id>."
            )
        if tok in seen:
            raise ValueError(f"Duplicate device token {tok!r} in CUDA_VISIBLE_DEVICES={raw_cvd!r}!")
        seen.add(tok)
        tokens.append(tok)
    return tokens


def resolve_fleet_v42_gpu_slots(
    *,
    execution_mode: Literal["node_pool", "per_rank"] = "node_pool",
    env: Optional[Mapping[str, str]] = None,
    probed_device_count: Optional[int] = None,
) -> List[LogicalGpuSlot]:
    """
    Resolve logical worker GPU slots strictly within the outer `CUDA_VISIBLE_DEVICES` boundary:
      - If `"CUDA_VISIBLE_DEVICES"` is present in `env` (even as `""`), it is ALWAYS authoritative and
        never bypassed by `probed_device_count` (`Astra R1-1` fix).
      - Never hardcodes physical GPU IDs or an implicit 8-GPU fallback.
    """
    src_env = dict(os.environ if env is None else env)
    if "CUDA_VISIBLE_DEVICES" in src_env:
        raw_cvd = src_env["CUDA_VISIBLE_DEVICES"]
        visible_tokens = parse_outer_cuda_visible_devices(raw_cvd)
        outer_raw = str(raw_cvd).strip()
    elif probed_device_count is not None:
        if int(probed_device_count) <= 0:
            raise ValueError(f"probed_device_count must be >= 1, got {probed_device_count!r}")
        visible_tokens = [str(i) for i in range(int(probed_device_count))]
        outer_raw = ",".join(visible_tokens)
    else:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES is not set in environment and no explicit `--probe_unmasked_device_count` was supplied!"
        )

    if execution_mode == "per_rank":
        if "LOCAL_RANK" not in src_env or "WORLD_SIZE" not in src_env:
            raise ValueError("execution_mode='per_rank' requires `LOCAL_RANK` and `WORLD_SIZE` in environment!")
        local_rank = int(src_env["LOCAL_RANK"])
        world_size = int(src_env["WORLD_SIZE"])
        if world_size <= 0 or not (0 <= local_rank < world_size):
            raise ValueError(f"Invalid LOCAL_RANK={local_rank} / WORLD_SIZE={world_size}!")
        if len(visible_tokens) == 1:
            return [
                LogicalGpuSlot(
                    slot_index=local_rank,
                    total_slots=world_size,
                    assigned_cvd_token=visible_tokens[0],
                    preserve_outer_cvd_untouched=True,
                    outer_cvd_raw=outer_raw,
                )
            ]
        if len(visible_tokens) != world_size:
            raise ValueError(
                f"Outer CUDA_VISIBLE_DEVICES count ({len(visible_tokens)}: {visible_tokens}) "
                f"must equal 1 (pre-isolated per rank) or WORLD_SIZE ({world_size})!"
            )
        return [
            LogicalGpuSlot(
                slot_index=local_rank,
                total_slots=world_size,
                assigned_cvd_token=visible_tokens[local_rank],
                preserve_outer_cvd_untouched=False,
                outer_cvd_raw=outer_raw,
            )
        ]

    if execution_mode == "node_pool":
        n_slots = len(visible_tokens)
        return [
            LogicalGpuSlot(
                slot_index=idx,
                total_slots=n_slots,
                assigned_cvd_token=tok,
                preserve_outer_cvd_untouched=(n_slots == 1),
                outer_cvd_raw=outer_raw,
            )
            for idx, tok in enumerate(visible_tokens)
        ]

    raise ValueError(f"Unsupported execution_mode={execution_mode!r}")


def _is_secret_env_key(key: str) -> bool:
    ku = str(key).upper()
    return (key in SECRET_ENV_KEYS) or ku.endswith(SECRET_ENV_SUFFIXES)


def scrub_process_secret_env(target_env: Optional[Dict[str, str]] = None) -> List[str]:
    """
    Remove all secret/token environment keys in-place, recording ALL non-empty raw secret values
    into `_OBSERVED_PROCESS_SECRETS` so child spawn checks catch every distinct credential (`Astra R2-P1-2`).
    """
    env_obj = os.environ if target_env is None else target_env
    removed: List[str] = []
    for k in list(env_obj.keys()):
        if _is_secret_env_key(k):
            val = str(env_obj.get(k) or "").strip()
            if val:
                _OBSERVED_PROCESS_SECRETS.add(val)
            env_obj.pop(k, None)
            removed.append(k)
    return sorted(removed)


def assert_mapping_and_cmd_free_of_observed_secrets(
    env: Mapping[str, str],
    cmd: Sequence[str],
    *,
    extra_secrets: Sequence[str] = (),
) -> None:
    """Fail closed if any secret key or ANY observed raw secret value leaks into child `env` or `cmd`."""
    tracked: Set[str] = set(_OBSERVED_PROCESS_SECRETS) | {s for s in extra_secrets if s}
    for k, v in env.items():
        if _is_secret_env_key(k):
            raise RuntimeError(f"Security violation: forbidden secret env key {k!r} present in worker env!")
        sv = str(v)
        for sec in tracked:
            if sec and sec in sv:
                raise RuntimeError(f"Security violation: raw credential value leaked into worker env[{k!r}]!")
    for idx, arg in enumerate(cmd):
        sa = str(arg)
        for sec in tracked:
            if sec and sec in sa:
                raise RuntimeError(f"Security violation: raw credential value leaked into worker argv[{idx}]!")


class PrivateHfCredentialBroker:
    """
    Parent-only Private HuggingFace credential broker (`Fleet-v4.2` Zero-Trust Isolation).

    Never exports `HF_TOKEN` to `os.environ` or child subprocesses, redacts string representations,
    verifies `private=True` on `PRIVATE_HF_REPO` fail-closed, and checks all observed secret values
    across child `(env, cmd)` before spawn.
    """

    __slots__ = ("_secret_token", "_repo_id", "_extra_secrets")

    def __init__(self, token_value: str, *, repo_id: str = PRIVATE_HF_REPO, scrub_os_env: bool = True) -> None:
        tok = str(token_value or "").strip()
        if len(tok) < 8 or any(ch.isspace() for ch in tok):
            raise ValueError("Invalid or empty HuggingFace credential supplied to PrivateHfCredentialBroker!")
        self._secret_token = tok
        self._repo_id = str(repo_id)
        _OBSERVED_PROCESS_SECRETS.add(tok)
        if scrub_os_env:
            scrub_process_secret_env()
        self._extra_secrets: Set[str] = set(_OBSERVED_PROCESS_SECRETS)

    @classmethod
    def from_token_file(
        cls,
        token_file: str | Path,
        *,
        repo_id: str = PRIVATE_HF_REPO,
        scrub_os_env: bool = True,
    ) -> "PrivateHfCredentialBroker":
        p = Path(token_file)
        if not p.is_file():
            raise FileNotFoundError(f"Missing private HF token file: {p}")
        return cls(p.read_text(encoding="utf-8").strip(), repo_id=repo_id, scrub_os_env=scrub_os_env)

    def __repr__(self) -> str:
        return f"<PrivateHfCredentialBroker repo={self._repo_id!r} token=REDACTED>"

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def repo_id(self) -> str:
        return self._repo_id

    def _all_tracked_secrets(self) -> Set[str]:
        return {self._secret_token} | self._extra_secrets | _OBSERVED_PROCESS_SECRETS

    def assert_env_and_cmd_free_of_secret(self, env: Mapping[str, str], cmd: Sequence[str]) -> None:
        """Fail closed if any secret key or ANY observed raw secret value leaks into child `env` or `cmd`."""
        assert_mapping_and_cmd_free_of_observed_secrets(
            env,
            cmd,
            extra_secrets=tuple(self._all_tracked_secrets()),
        )

    def verify_private_repo_and_get_revision(self) -> str:
        from huggingface_hub import HfApi

        api = HfApi(token=self._secret_token)
        info = api.repo_info(repo_id=self._repo_id, repo_type="model", files_metadata=False)
        if getattr(info, "private", None) is not True:
            raise RuntimeError(f"Privacy violation: {self._repo_id!r} is not verified `private=True`!")
        sha = str(getattr(info, "sha", "") or "").strip()
        if re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise RuntimeError(f"Invalid 40-hex revision SHA from {self._repo_id!r}: {sha!r}")
        return sha

    def list_repo_files(self, *, revision: str) -> Set[str]:
        from huggingface_hub import HfApi

        api = HfApi(token=self._secret_token)
        return set(api.list_repo_files(repo_id=self._repo_id, repo_type="model", revision=revision))

    def download_private_file(self, *, filename: str, revision: str, cache_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download

        assert_not_dev_shm_path(cache_dir, "download_private_file cache_dir")
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_p = hf_hub_download(
            repo_id=self._repo_id,
            repo_type="model",
            filename=filename,
            revision=revision,
            token=self._secret_token,
            cache_dir=str(cache_dir),
            force_download=True,
        )
        return Path(local_p)

    def snapshot_model_to_local_alias(self, *, model_repo_id: str, hf_cache_dir: Path, alias_dir: Path) -> Path:
        """Download a public/gated model snapshot in-process and expose a deterministic lexical symlink alias."""
        from huggingface_hub import snapshot_download

        assert_not_dev_shm_path(hf_cache_dir, "hf_cache_dir")
        assert_not_dev_shm_path(alias_dir, "alias_dir")
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        alias_dir.parent.mkdir(parents=True, exist_ok=True)
        snap_p = Path(
            snapshot_download(
                repo_id=model_repo_id,
                token=self._secret_token,
                cache_dir=str(hf_cache_dir),
            )
        ).resolve()
        tmp_link = alias_dir.parent / f".tmp_{alias_dir.name}_{os.getpid()}"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        tmp_link.symlink_to(snap_p, target_is_directory=True)
        if alias_dir.exists() and not alias_dir.is_symlink():
            shutil.rmtree(alias_dir)
        os.replace(str(tmp_link), str(alias_dir))
        return alias_dir

    def commit_files_atomic(self, *, operations: Sequence[Tuple[str, Path]], commit_message: str) -> str:
        from huggingface_hub import CommitOperationAdd, HfApi

        if not operations:
            return self.verify_private_repo_and_get_revision()
        self.verify_private_repo_and_get_revision()
        api = HfApi(token=self._secret_token)
        ops = [
            CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=str(local_path))
            for rel_path, local_path in operations
        ]
        res = api.create_commit(
            repo_id=self._repo_id,
            repo_type="model",
            operations=ops,
            commit_message=commit_message,
        )
        return str(res)


def build_sanitized_worker_env(
    *,
    work_dir: Path,
    slot: LogicalGpuSlot,
    repo_root: Path = REPO_ROOT,
    base_env: Optional[Mapping[str, str]] = None,
    offline: bool = True,
    vllm_v1_multiprocessing: Literal["0", "1"] = "1",
    orch_vllm_util: str = "0.50",
    broker: Optional[PrivateHfCredentialBroker] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """
    Construct a sanitized, `/dev/shm`-free, secret-free worker environment respecting `slot`:
      - Strips all secret keys/suffixes and forbids `extra_env` from touching `RESERVED_WORKER_ENV_KEYS`.
      - Preserves `CUDA_VISIBLE_DEVICES` byte-for-byte when `slot.preserve_outer_cvd_untouched` is True;
        otherwise narrows strictly to `slot.assigned_cvd_token` (verified member of `slot.outer_cvd_raw`).
    """
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    hf_home = assert_not_dev_shm_path(w_dir / "hf_cache", "HF_HOME")
    tmp_dir = assert_not_dev_shm_path(w_dir / "tmp", "TMPDIR")
    merged_root = assert_not_dev_shm_path(w_dir / f"merged_tmp_slot{slot.slot_index}", "NEO_MERGED_ROOT")

    outer_tokens = set(parse_outer_cuda_visible_devices(slot.outer_cvd_raw))
    if slot.assigned_cvd_token not in outer_tokens:
        raise ValueError(
            f"Slot {slot.slot_index} assigned_cvd_token={slot.assigned_cvd_token!r} escapes "
            f"outer CUDA_VISIBLE_DEVICES={slot.outer_cvd_raw!r}!"
        )

    env: Dict[str, str] = dict(os.environ if base_env is None else base_env)
    scrub_process_secret_env(env)

    if extra_env:
        for k, v in extra_env.items():
            sk = str(k)
            if _is_secret_env_key(sk):
                raise ValueError(f"Refusing to inject secret key {sk!r} via extra_env!")
            if sk in RESERVED_WORKER_ENV_KEYS:
                raise ValueError(f"Refusing to override reserved GPU/rank/path key {sk!r} via extra_env (`Astra R1-1`)!")
            env[sk] = str(v)

    if slot.preserve_outer_cvd_untouched:
        env["CUDA_VISIBLE_DEVICES"] = slot.outer_cvd_raw
    else:
        env["CUDA_VISIBLE_DEVICES"] = slot.assigned_cvd_token

    env.update(
        {
            "LOCAL_RANK": "0",
            "RANK": "0",
            "WORLD_SIZE": "1",
            "PYTHONPATH": str(repo_root),
            "NEO_REPO_ROOT": str(repo_root),
            "NEO_MERGED_ROOT": str(merged_root),
            "HF_HOME": str(hf_home),
            "TMPDIR": str(tmp_dir),
            "TORCH_COMPILE_DISABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ENABLE_V1_MULTIPROCESSING": str(vllm_v1_multiprocessing),
            "NEO_ORCH_VLLM_UTIL": str(orch_vllm_util),
            "NEO_EVAL_MAX_UTIL": str(orch_vllm_util),
            "NEO_CONSERVE_HF_COMMITS": "1",
        }
    )
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    else:
        for k_off in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            env.pop(k_off, None)

    if broker is not None:
        broker.assert_env_and_cmd_free_of_secret(env, ())
    return env


# ==============================================================================
# 2. Pre-Registration SHA-256 Lock & Staged EOS / Corpus Manifest Verifiers
# ==============================================================================


def verify_step3_preregistration_binding(
    step3_prereg_path: Path = REPO_ROOT / "docs" / "PREREGISTERED_STEP3_8XH200_SCALE_AND_CROSSFAMILY.md",
    addendum3_path: Path = REPO_ROOT / "docs" / "PREREGISTERED_STEP2_ADDENDUM_3.md",
    repo_root: Path = REPO_ROOT,
) -> Dict[str, str]:
    """
    Verify:
      1. All 12 `Addendum 3 v2.11` core & frozen files match their locked SHA-256 digests byte-for-byte.
      2. `docs/PREREGISTERED_STEP3_8XH200_SCALE_AND_CROSSFAMILY.md` binds all 13 implementation files
         (12 inherited + `neo_modern/step3_scale_crossfamily_fleet.py`) and matches disk byte-for-byte.
      3. Tracked git working tree has zero modifications (`git status --porcelain --untracked-files=no`).
    """
    from .tools.run_post_review_campaign import verify_addendum3_preregistration_binding

    verify_frozen_stage2_files_untouched(log_banner=False)
    inherited_12 = verify_addendum3_preregistration_binding(addendum3_path, repo_root=repo_root)

    if not step3_prereg_path.is_file():
        raise RuntimeError(f"Missing mandatory Step-3 pre-registration document: {step3_prereg_path}")
    txt = step3_prereg_path.read_text(encoding="utf-8")
    m = re.search(r"```json\s*(\{[^`]*?\"step3_implementation_sha256\"[^`]*?\})\s*```", txt, flags=re.DOTALL)
    if not m:
        raise RuntimeError(
            f"{step3_prereg_path} lacks machine-readable ```json {{\"step3_implementation_sha256\": ...}} ``` lock block!"
        )
    block = json.loads(m.group(1))
    if block.get("step3_version") != EXPECTED_STEP3_VERSION:
        raise RuntimeError(
            f"Step-3 pre-registration version mismatch: got {block.get('step3_version')!r}, expected {EXPECTED_STEP3_VERSION!r}"
        )
    declared = block.get("step3_implementation_sha256")
    if not isinstance(declared, dict):
        raise RuntimeError("Invalid `step3_implementation_sha256` dictionary in Step-3 pre-registration!")

    required_rels = list(inherited_12.keys()) + ["neo_modern/step3_scale_crossfamily_fleet.py"]
    if set(declared.keys()) != set(required_rels):
        raise RuntimeError(
            f"Step-3 lock file set mismatch: expected {sorted(required_rels)}, got {sorted(declared.keys())}"
        )

    verified: Dict[str, str] = {}
    for rel in required_rels:
        fp = repo_root / rel
        if not fp.is_file():
            raise RuntimeError(f"Missing Step-3 locked implementation file: {fp}")
        act = hashlib.sha256(fp.read_bytes()).hexdigest()
        exp = str(declared[rel]).strip().lower()
        if act != exp:
            raise RuntimeError(f"Step-3 SHA-256 lock mismatch on {rel}: disk={act} != prereg={exp}")
        if rel in inherited_12 and act != inherited_12[rel]:
            raise RuntimeError(f"Step-3 lock contradicts Addendum 3 v2.11 lock on {rel}!")
        verified[rel] = act

    if "PYTEST_CURRENT_TEST" not in os.environ:
        git_st = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = [
            ln
            for ln in git_st.stdout.splitlines()
            if ln.strip() and not ln.strip().endswith("docs/PREREGISTERED_STEP3_8XH200_SCALE_AND_CROSSFAMILY.md")
        ]
        if dirty:
            raise RuntimeError(f"Dirty tracked git working tree prohibited during Step-3 run: {dirty}")
    return verified


def verify_staged_local_model_eos_contracts(
    local_models_root: Path,
    *,
    load_tokenizers: bool = False,
) -> Dict[str, List[int]]:
    """
    Verify every staged lexical alias under `local_models_root` resolves to its exact pre-registered
    EOS token ID set via locked `contract_audit_eval.resolve_model_eos_id_set` (`Astra R1-4` & `Opus P1-5`).
    """
    from transformers import AutoTokenizer

    verified: Dict[str, List[int]] = {}
    for alias, exp_set in sorted(EXPECTED_ALIAS_EOS_SETS.items()):
        alias_p = local_models_root / alias
        if not alias_p.exists():
            raise FileNotFoundError(f"Missing staged local model alias directory: {alias_p}")
        tok = AutoTokenizer.from_pretrained(str(alias_p)) if load_tokenizers else None
        got = resolve_model_eos_id_set(alias_p, tok)
        if got != exp_set:
            raise RuntimeError(
                f"Staged model alias {alias!r} ({alias_p}) resolved EOS set {sorted(got)} != expected {sorted(exp_set)}!"
            )
        verified[alias] = sorted(got)
    return verified


def verify_step3_corpora_against_manifest(
    corp_dir: Path,
    *,
    expected_manifest_sha256: str = "",
) -> Dict[str, str]:
    """
    Authenticate every mandatory Step-3 corpus, probe, and Heldout-1600 file on disk against
    frozen `step3_corpora_manifest.json["corpora_sha256"]` (and optional pinned manifest SHA-256)
    before launch or resume (`Astra R1-6` & `Opus P2-c`).
    """
    man_p = corp_dir / "step3_corpora_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing frozen Step-3 corpora manifest: {man_p}")
    man_bytes = man_p.read_bytes()
    if expected_manifest_sha256.strip():
        act_m_sha = hashlib.sha256(man_bytes).hexdigest()
        if act_m_sha != expected_manifest_sha256.strip().lower():
            raise RuntimeError(
                f"step3_corpora_manifest.json SHA-256 mismatch: disk={act_m_sha} != expected={expected_manifest_sha256}!"
            )
    man = json.loads(man_bytes.decode("utf-8"))
    if man.get("step3_version") != EXPECTED_STEP3_VERSION:
        raise RuntimeError(
            f"Corpora manifest version mismatch: {man.get('step3_version')!r} != {EXPECTED_STEP3_VERSION!r}"
        )
    declared = man.get("corpora_sha256")
    if not isinstance(declared, dict):
        raise RuntimeError(f"Invalid corpora_sha256 mapping in {man_p}!")
    verified: Dict[str, str] = {}
    for req_fn in MANDATORY_STEP3_CORPORA_FILES:
        if req_fn not in declared:
            raise RuntimeError(f"step3_corpora_manifest.json missing mandatory digest for {req_fn!r}!")
        fp = corp_dir / req_fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Step-3 corpus/probe file on disk: {fp}")
        act_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        exp_sha = str(declared[req_fn]).strip().lower()
        if act_sha != exp_sha:
            raise RuntimeError(f"Step-3 corpus tamper/drift on {req_fn}: disk={act_sha} != manifest={exp_sha}!")
        verified[req_fn] = act_sha
    return verified


# ==============================================================================
# 3. Declarative 21-Run Step-3 Registry & Per-Pillar Single-Card Schedule
# ==============================================================================


def build_step3_orig_p0_spec(
    pil: Step3PillarConfig,
    *,
    local_models_root: Optional[Path] = None,
) -> ExperimentSpec:
    """Construct the canonical `Orig` Base P0 Core-6 anchor `ExperimentSpec` with deterministic `spec_hash`."""
    stu_ref = (
        os.path.abspath(str(local_models_root / pil.student_local_alias))
        if local_models_root is not None
        else pil.student_repo_id
    )
    tea_ref = (
        os.path.abspath(str(local_models_root / pil.teacher_local_alias))
        if local_models_root is not None
        else pil.teacher_repo_id
    )
    sp = ExperimentSpec(
        run_id=pil.orig_run_id,
        tier="tier1",
        stage="stage2_eval_only",
        batch_group=pil.pillar_id,
        dataset_tag=pil.source_r_dataset_tag,
        probe_tag=pil.probe_tag,
        teacher_model=tea_ref,
        student_model=stu_ref,
        eval_only_model_source=stu_ref,
        parameterization="full",
        scaling_rule="none",
        lora_rank=0,
        learning_rate=0.0,
        objective="ce",
        kd_ratio=0.0,
        include_zebralogic=False,
        notes=f"{pil.pillar_id} Orig Base P0 Core-6 anchor",
    )
    sp.spec_hash = compute_spec_hash(sp)
    return sp


def build_step3_specs(
    *,
    local_models_root: Optional[Path] = None,
    seed: int = STEP3_SEED,
    max_steps: int = STEP2_TARGET_STEPS,
) -> List[ExperimentSpec]:
    """
    Build the exact 21-run Step-3 specification list (`625` steps, `eff_bsz=16`, `cutoff_len=4096`).
    Preserves lexical alias paths (`str(local_models_root / alias)` WITHOUT `.resolve()`) so `-Instruct`
    and `-Base` hints remain intact for locked `resolve_model_eos_id_set` (`Astra R1-4` & `Opus P1-5`).
    """
    lr_r8_s = _lr_tag(STEP2_LEARNING_RATE)
    lr_g05_s = _lr_tag(round(STEP3_GAMMA05_LR, 8))
    specs: List[ExperimentSpec] = []
    seen_ids: Set[str] = set()
    seen_keys: Dict[Tuple[object, ...], str] = {}

    def _resolve_model_ref(repo_id: str, alias: str) -> str:
        if local_models_root is not None:
            return os.path.abspath(str(local_models_root / alias))
        return repo_id

    def _add(sp: ExperimentSpec) -> None:
        sp.spec_hash = compute_spec_hash(sp)
        key = _canonical_dedup_key(sp)
        if sp.run_id in seen_ids:
            raise ValueError(f"Duplicate Step-3 run_id: {sp.run_id}")
        if key in seen_keys:
            raise ValueError(f"Canonical Step-3 spec collision between {sp.run_id} and {seen_keys[key]}")
        seen_ids.add(sp.run_id)
        seen_keys[key] = sp.run_id
        specs.append(sp)

    pillar_slug_map = {
        "P1_QWEN3_8B_FROM_32B": "qwen3_8b_base_from32b",
        "P2_QWEN3_14B_FROM_32B": "qwen3_14b_base_from32b",
        "P3_LLAMA31_8B": "llama31_8b_base",
        "P4_OLMO2_7B": "olmo2_7b_base",
    }

    for pil in STEP3_PILLARS:
        slug = pillar_slug_map[pil.pillar_id]
        stu_ref = _resolve_model_ref(pil.student_repo_id, pil.student_local_alias)
        tea_ref = _resolve_model_ref(pil.teacher_repo_id, pil.teacher_local_alias)

        def _mk(
            *,
            arm_suffix: str,
            dataset_tag: str,
            objective: Literal["ce", "skl"],
            kd_ratio: float,
            prefix_align: bool,
            eos_mode: Literal["standard", "ce_only"],
            lora_rank: int,
            learning_rate: float,
            amplitude_match_power: Optional[float],
            ref_rank: int,
            ref_lr: Optional[float],
            notes: str,
        ) -> ExperimentSpec:
            return ExperimentSpec(
                run_id=f"s3_{slug}_{arm_suffix}_s{seed}",
                tier="tier1",
                stage="stage3_h200_scale_crossfamily",
                batch_group=pil.pillar_id,
                dataset_tag=dataset_tag,
                probe_tag=pil.probe_tag,
                teacher_model=tea_ref,
                student_model=stu_ref,
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=lora_rank,
                ref_rank=ref_rank,
                ref_scaling=2.0,
                learning_rate=learning_rate,
                amplitude_match_power=amplitude_match_power,
                ref_lr=ref_lr,
                objective=objective,
                kd_ratio=kd_ratio,
                skew_beta=0.1,
                cutoff_len=4096,
                seed=seed,
                max_steps=max_steps,
                num_epochs=1.0,
                eos_kd_mode=eos_mode,
                teacher_chat_prefix_align=prefix_align,
                remap_teacher_eos=True,
                retain_adapter=True,
                retain_lora_adapter=True,
                disallow_oom_mb_backoff=True,
                require_min_vram_gib=80,
                include_zebralogic=False,
                notes=notes,
            )

        _add(
            _mk(
                arm_suffix=f"armR_r8_lr{lr_r8_s}",
                dataset_tag=pil.source_r_dataset_tag,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                lora_rank=STEP2_LORA_RANK,
                learning_rate=STEP2_LEARNING_RATE,
                amplitude_match_power=None,
                ref_rank=64,
                ref_lr=None,
                notes=f"{pil.pillar_id} Arm R: Source ground-truth SFT on 10k common prompts",
            )
        )
        _add(
            _mk(
                arm_suffix=f"armT_r8_lr{lr_r8_s}",
                dataset_tag=pil.teacher_t_dataset_tag,
                objective="ce",
                kd_ratio=0.0,
                prefix_align=False,
                eos_mode="standard",
                lora_rank=STEP2_LORA_RANK,
                learning_rate=STEP2_LEARNING_RATE,
                amplitude_match_power=None,
                ref_rank=64,
                ref_lr=None,
                notes=f"{pil.pillar_id} Arm T: Hard-CE SeqKD on teacher trajectories (isolates T - R)",
            )
        )
        _add(
            _mk(
                arm_suffix=f"armKbare_r8_lr{lr_r8_s}",
                dataset_tag=pil.teacher_t_dataset_tag,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=False,
                eos_mode="standard",
                lora_rank=STEP2_LORA_RANK,
                learning_rate=STEP2_LEARNING_RATE,
                amplitude_match_power=None,
                ref_rank=64,
                ref_lr=None,
                notes=f"{pil.pillar_id} Arm K_bare: Unaligned bare-prompt teacher SKL + standard EOS",
            )
        )
        _add(
            _mk(
                arm_suffix=f"armKchat_r8_lr{lr_r8_s}",
                dataset_tag=pil.teacher_t_dataset_tag,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=True,
                eos_mode="ce_only",
                lora_rank=STEP2_LORA_RANK,
                learning_rate=STEP2_LEARNING_RATE,
                amplitude_match_power=None,
                ref_rank=64,
                ref_lr=None,
                notes=f"{pil.pillar_id} Arm K_chat (r=8): Chat-prefix aligned PA-KD + ce_only EOS",
            )
        )
        if pil.include_naive_r64_overshoot_control:
            _add(
                _mk(
                    arm_suffix=f"armKchat_r64_naive_lr{lr_r8_s}",
                    dataset_tag=pil.teacher_t_dataset_tag,
                    objective="skl",
                    kd_ratio=0.5,
                    prefix_align=True,
                    eos_mode="ce_only",
                    lora_rank=STEP3_HIGH_RANK,
                    learning_rate=STEP2_LEARNING_RATE,
                    amplitude_match_power=None,
                    ref_rank=64,
                    ref_lr=None,
                    notes=f"{pil.pillar_id} Arm K_chat (r=64 naive lr=2e-5): Unscaled alpha=2r overshoot control",
                )
            )
        _add(
            _mk(
                arm_suffix=f"armKchat_r64_gamma05_lr{lr_g05_s}",
                dataset_tag=pil.teacher_t_dataset_tag,
                objective="skl",
                kd_ratio=0.5,
                prefix_align=True,
                eos_mode="ce_only",
                lora_rank=STEP3_HIGH_RANK,
                learning_rate=STEP2_LEARNING_RATE,
                amplitude_match_power=0.5,
                ref_rank=STEP2_LORA_RANK,
                ref_lr=STEP2_LEARNING_RATE,
                notes=f"{pil.pillar_id} Arm K_chat (r=64, gamma=0.5): 1/sqrt(r) amplitude-matched Rank-LR frontier",
            )
        )
    return specs


def plan_step3_slot_assignments(
    specs: Sequence[ExperimentSpec],
    slots_or_total: Sequence[LogicalGpuSlot] | int,
) -> Dict[str, Any]:
    """
    Assign the 21 training jobs load-balanced across `total_slots`, while assigning each Pillar's
    ENTIRE paired evaluation cohort (`Orig` + `Teacher` + all Pillar students) to ONE dedicated
    `eval_slot = pillar_index % total_slots` for unconfounded single-card paired parity.
    """
    if isinstance(slots_or_total, int):
        n_slots = int(slots_or_total)
    else:
        if not slots_or_total:
            raise ValueError("slots must be non-empty")
        n_slots = int(slots_or_total[0].total_slots)
    if n_slots <= 0:
        raise ValueError(f"total_slots must be >= 1, got {n_slots}")
    train_queues: Dict[int, List[str]] = {i: [] for i in range(n_slots)}
    slot_load_est: Dict[int, float] = {i: 0.0 for i in range(n_slots)}

    def _cost_weight(sp: ExperimentSpec) -> float:
        base = 2.0 if "14b" in sp.run_id else (1.5 if "from32b" in sp.run_id else 1.0)
        if sp.objective != "ce":
            base *= 1.25
        return base

    ordered = sorted(specs, key=lambda s: (-_cost_weight(s), s.run_id))
    for sp in ordered:
        best_slot = min(range(n_slots), key=lambda idx: (slot_load_est[idx], idx))
        train_queues[best_slot].append(sp.run_id)
        slot_load_est[best_slot] += _cost_weight(sp)

    pillar_eval_slots: Dict[str, int] = {
        pil.pillar_id: (pil.pillar_index % n_slots) for pil in STEP3_PILLARS
    }
    return {
        "num_slots": n_slots,
        "train_queues": train_queues,
        "estimated_slot_loads": {k: round(v, 3) for k, v in slot_load_est.items()},
        "pillar_eval_slots": pillar_eval_slots,
    }


def _extract_single_assigned_gpu_uuid_from_hw(hw: Any, ctx: str) -> str:
    """
    Extract and authenticate the assigned physical GPU UUID from real `contract_audit_eval.py:3114`
    `hardware_and_stack` (`gpus` lists all 8 node GPUs from `nvidia-smi`, while `assigned_physical_gpu`
    and `cuda_runtime_device` record the actual bound card — `Opus P0-1` fix!).
    """
    if not isinstance(hw, Mapping):
        raise RuntimeError(f"{ctx}: missing hardware_and_stack object!")
    ag = hw.get("assigned_physical_gpu")
    cr = hw.get("cuda_runtime_device")
    ag_u = str(ag.get("uuid") or "").strip() if isinstance(ag, Mapping) else ""
    cr_u = str(cr.get("uuid") or "").strip() if isinstance(cr, Mapping) else ""
    if ag_u and cr_u and ag_u != cr_u:
        raise RuntimeError(f"{ctx}: assigned_physical_gpu.uuid ({ag_u}) != cuda_runtime_device.uuid ({cr_u})!")
    u = ag_u or cr_u
    if not u or u.lower() == "unknown":
        raise RuntimeError(f"{ctx}: missing or unknown assigned_physical_gpu.uuid / cuda_runtime_device.uuid!")
    return u


def verify_pillar_single_gpu_parity(
    pillar_id: str,
    audit_docs_by_run_id: Mapping[str, Mapping[str, Any]],
    p0_eval_provenance_by_run_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    required_p0_run_ids: Optional[Sequence[str]] = None,
) -> str:
    """
    Fail closed unless EVERY evaluated model in `pillar_id` (`Orig` + `Teacher` + all trained arms
    across Three-Score audit AND dedicated `p0_eval_gpu_provenance_<rid>.json` evaluation sidecars)
    executed on the EXACT SAME physical GPU UUID (`Astra R2-P0-4` & `Opus P2-a` fix: never confuses
    `metrics_<rid>.json["provenance"]` training GPU UUID with evaluation GPU UUID!).
    """
    if not audit_docs_by_run_id:
        raise RuntimeError(f"{pillar_id}: empty audit_docs_by_run_id!")
    observed_uuids: Dict[str, str] = {}
    for rid, doc in sorted(audit_docs_by_run_id.items()):
        hw = doc.get("hardware_and_stack") if isinstance(doc, Mapping) else None
        observed_uuids[f"audit:{rid}"] = _extract_single_assigned_gpu_uuid_from_hw(hw, f"{pillar_id} audit ({rid})")
    if required_p0_run_ids is not None:
        if p0_eval_provenance_by_run_id is None:
            raise RuntimeError(f"{pillar_id}: missing mandatory p0_eval_provenance_by_run_id mapping!")
        for rid in required_p0_run_ids:
            if rid not in p0_eval_provenance_by_run_id:
                raise RuntimeError(f"{pillar_id}: missing mandatory P0 evaluation GPU provenance for {rid!r}!")
            pdoc = p0_eval_provenance_by_run_id[rid]
            ehw = pdoc.get("eval_hardware_and_stack") if isinstance(pdoc, Mapping) else None
            observed_uuids[f"p0_eval:{rid}"] = _extract_single_assigned_gpu_uuid_from_hw(
                ehw, f"{pillar_id} P0 eval ({rid})"
            )
    elif p0_eval_provenance_by_run_id:
        for rid, pdoc in sorted(p0_eval_provenance_by_run_id.items()):
            ehw = pdoc.get("eval_hardware_and_stack") if isinstance(pdoc, Mapping) else None
            observed_uuids[f"p0_eval:{rid}"] = _extract_single_assigned_gpu_uuid_from_hw(
                ehw, f"{pillar_id} P0 eval ({rid})"
            )
    uniq = sorted(set(observed_uuids.values()))
    if len(uniq) != 1:
        raise RuntimeError(
            f"{pillar_id}: single-card evaluation parity violated across paired cohort! Observed GPU UUIDs: {observed_uuids}"
        )
    return uniq[0]


# ==============================================================================
# 4. Real-Schema Paired Readers & Pre-Registered Confirmatory Synthesis
# ==============================================================================


def normalize_gsm8k_paired_records(raw_doc: Any, *, ctx: str = "GSM8K paired") -> Dict[str, List[Any]]:
    """
    Normalize `audit_gsm8k_paired_<run_id>.json` produced by locked `contract_audit_eval.py:3470`
    (which writes a `list` of 1,319 per-item record dicts — `Opus P0-2` fix!).
    """
    if isinstance(raw_doc, list):
        ids: List[str] = []
        st_vec: List[float] = []
        fa_vec: List[float] = []
        for idx, rec in enumerate(raw_doc):
            if not isinstance(rec, Mapping) or "id" not in rec or "self_terminated_correct" not in rec:
                raise ValueError(f"{ctx}[{idx}]: malformed GSM8K paired item record {rec!r}")
            ids.append(str(rec["id"]))
            st_vec.append(float(rec["self_terminated_correct"]))
            if "first_answer_correct" in rec:
                fa_vec.append(float(rec["first_answer_correct"]))
        out: Dict[str, List[Any]] = {"ids": ids, "self_terminated_correct": st_vec}
        if len(fa_vec) == len(ids):
            out["first_answer_correct"] = fa_vec
        return out
    if isinstance(raw_doc, Mapping) and "ids" in raw_doc and "self_terminated_correct" in raw_doc:
        return {
            "ids": [str(x) for x in raw_doc["ids"]],
            "self_terminated_correct": [float(x) for x in raw_doc["self_terminated_correct"]],
        }
    raise ValueError(f"{ctx}: unsupported GSM8K paired structure ({type(raw_doc).__name__})!")


def load_p0_paired_archive_records(paired_path: Path) -> Dict[str, Dict[str, float]]:
    """
    Load per-benchmark `{benchmark: {item_id: binary_correct}}` from `paired_<rid>.jsonl{.zst,.gz,}`
    produced by locked `orchestrator.py`, failing closed on any `sandbox_error:*` or missing Core-6 benchmark.
    """
    if not paired_path.is_file():
        raise FileNotFoundError(f"Missing P0 paired archive: {paired_path}")
    if paired_path.name.endswith(".zst"):
        try:
            import zstandard as zstd  # type: ignore

            raw_txt = zstd.ZstdDecompressor().decompress(paired_path.read_bytes()).decode("utf-8")
        except ImportError:
            scrub_process_secret_env()
            env_z = {
                "PATH": str(os.environ.get("PATH") or "/usr/bin:/bin"),
                "LC_ALL": "C",
            }
            cmd_z = ["zstd", "-d", "-c", str(paired_path)]
            assert_mapping_and_cmd_free_of_observed_secrets(env_z, cmd_z)
            raw_txt = subprocess.run(
                cmd_z,
                check=True,
                capture_output=True,
                text=True,
                env=env_z,
            ).stdout
    elif paired_path.name.endswith(".gz"):
        with gzip.open(paired_path, "rt", encoding="utf-8") as gzf:
            raw_txt = gzf.read()
    else:
        raw_txt = paired_path.read_text(encoding="utf-8")

    by_bench: Dict[str, Dict[str, float]] = {b: {} for b in CORE6_BENCHMARKS}
    for ln in raw_txt.splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if not isinstance(rec, Mapping):
            raise ValueError(f"Non-object record in {paired_path}")
        exec_st = str(rec.get("exec_status") or "")
        if exec_st.startswith("sandbox_error:"):
            raise RuntimeError(f"Sandbox infrastructure failure {exec_st!r} in {paired_path}!")
        bname = str(rec.get("benchmark") or "")
        if bname not in by_bench:
            continue
        iid = str(rec.get("id"))
        if iid in by_bench[bname]:
            raise ValueError(f"Duplicate item id {iid!r} in benchmark {bname!r} ({paired_path})!")
        val = float(rec["correct"])
        if not math.isfinite(val) or val not in (0.0, 1.0):
            raise ValueError(f"Non-binary correct={val!r} on {bname}:{iid} in {paired_path}!")
        by_bench[bname][iid] = val

    for bname in CORE6_BENCHMARKS:
        if not by_bench[bname]:
            raise ValueError(f"Missing Core-6 benchmark {bname!r} records in {paired_path}!")
    return by_bench


def paired_bootstrap_core6_macro(
    bench_a: Mapping[str, Mapping[str, float]],
    bench_b: Mapping[str, Mapping[str, float]],
    *,
    num_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    ctx: str = "Core-6 Macro",
) -> Dict[str, float]:
    """
    Stratified paired bootstrap (`B=10,000`) for Core-6 Macro accuracy across all 6 Core-6 benchmarks (`Astra R1-9`).
    """
    aligned_pairs: List[Tuple[List[float], List[float]]] = []
    obs_means_a: List[float] = []
    obs_means_b: List[float] = []
    for bname in CORE6_BENCHMARKS:
        ma = bench_a.get(bname) or {}
        mb = bench_b.get(bname) or {}
        if not ma or set(ma.keys()) != set(mb.keys()):
            raise ValueError(f"{ctx}: benchmark {bname!r} item ID mismatch between paired Core-6 runs!")
        ordered_ids = sorted(ma.keys())
        va = [float(ma[i]) for i in ordered_ids]
        vb = [float(mb[i]) for i in ordered_ids]
        aligned_pairs.append((va, vb))
        obs_means_a.append(sum(va) / len(va))
        obs_means_b.append(sum(vb) / len(vb))

    mean_a = sum(obs_means_a) / len(CORE6_BENCHMARKS)
    mean_b = sum(obs_means_b) / len(CORE6_BENCHMARKS)
    obs_diff = mean_a - mean_b

    rng = random.Random(seed)
    boot_diffs: List[float] = []
    for _ in range(num_resamples):
        acc_d = 0.0
        for va, vb in aligned_pairs:
            n_b = len(va)
            s_d = 0.0
            for _ in range(n_b):
                k = rng.randrange(n_b)
                s_d += va[k] - vb[k]
            acc_d += s_d / n_b
        boot_diffs.append(acc_d / len(CORE6_BENCHMARKS))

    boot_diffs.sort()
    lo_idx = max(0, min(num_resamples - 1, int(math.floor((alpha / 2.0) * num_resamples))))
    hi_idx = max(0, min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1))
    le_zero = sum(1 for d in boot_diffs if d <= 0.0)
    ge_zero = sum(1 for d in boot_diffs if d >= 0.0)
    p_two = min(1.0, 2.0 * (min(le_zero, ge_zero) + 1.0) / (num_resamples + 1.0))
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": obs_diff,
        "ci_low": boot_diffs[lo_idx],
        "ci_high": boot_diffs[hi_idx],
        "p_value": p_two,
    }


def _extract_arm_lookup_for_pillar(
    pillar_id: str,
    specs: Sequence[ExperimentSpec],
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for sp in specs:
        if sp.batch_group != pillar_id:
            continue
        rid = sp.run_id
        if "_armR_" in rid:
            out["R"] = rid
        elif "_armT_" in rid:
            out["T"] = rid
        elif "_armKbare_" in rid:
            out["K_bare"] = rid
        elif "_armKchat_r8_" in rid:
            out["K_chat_r8"] = rid
        elif "_armKchat_r64_naive_" in rid:
            out["K_chat_r64_naive"] = rid
        elif "_armKchat_r64_gamma05_" in rid:
            out["K_chat_r64_gamma05"] = rid
    for req in ("R", "T", "K_bare", "K_chat_r8", "K_chat_r64_gamma05"):
        if req not in out:
            raise KeyError(f"Pillar {pillar_id} missing mandatory arm {req!r} in specs!")
    return out


def _align_binary_vectors(
    doc_a: Mapping[str, Any],
    doc_b: Mapping[str, Any],
    *,
    ids_key: str,
    scores_key: str,
    expected_count: int,
    ctx: str,
) -> Tuple[List[float], List[float]]:
    ids_a = list(doc_a.get(ids_key) or ())
    ids_b = list(doc_b.get(ids_key) or ())
    sc_a = [float(x) for x in (doc_a.get(scores_key) or ())]
    sc_b = [float(x) for x in (doc_b.get(scores_key) or ())]
    if len(ids_a) != expected_count or len(sc_a) != expected_count:
        raise ValueError(f"{ctx} (arm A): expected {expected_count} paired items, got ids={len(ids_a)}, scores={len(sc_a)}")
    if len(ids_b) != expected_count or len(sc_b) != expected_count:
        raise ValueError(f"{ctx} (arm B): expected {expected_count} paired items, got ids={len(ids_b)}, scores={len(sc_b)}")
    if len(set(ids_a)) != expected_count or set(ids_a) != set(ids_b):
        raise ValueError(f"{ctx}: item ID mismatch or duplicates between paired arms!")
    map_b = dict(zip(ids_b, sc_b))
    aligned_b = [map_b[i] for i in ids_a]
    for vec in (sc_a, aligned_b):
        if any(v not in (0.0, 1.0) for v in vec):
            raise ValueError(f"{ctx}: non-binary per-item correctness values detected!")
    return sc_a, aligned_b


def _assert_64hex(val: Any, label: str) -> str:
    s = str(val or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", s) is None:
        raise RuntimeError(f"Missing or malformed 64-hex digest for {label}: {val!r} (`Astra R4-P1-2`)!")
    return s


def _assert_spec_hash16(val: Any, label: str) -> str:
    s = str(val or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{16,64}", s) is None:
        raise RuntimeError(f"Missing or malformed spec_hash for {label}: {val!r} (`Astra R4-P1-2`)!")
    return s


def _extract_train_done_spec_hash(td_doc: Mapping[str, Any]) -> str:
    """
    Extract `spec_hash` from locked `train_kd.py:3107-3121` `TRAIN_DONE.json`, where `spec_hash` is recorded
    under `provenance.spec_hash` (`Astra R5-P0` fix!).
    """
    prov = td_doc.get("provenance") if isinstance(td_doc.get("provenance"), Mapping) else {}
    return str(prov.get("spec_hash") or td_doc.get("spec_hash") or "").strip()


def analyze_step3_paired_contrasts(
    *,
    specs: Sequence[ExperimentSpec],
    audit_metrics_by_run: Mapping[str, Mapping[str, Any]],
    heldout_paired_by_run: Mapping[str, Mapping[str, Any]],
    gsm8k_paired_by_run: Mapping[str, Any],
    p0_metrics_by_run: Mapping[str, Mapping[str, Any]],
    p0_paired_by_run: Mapping[str, Mapping[str, Mapping[str, float]]],
    p0_eval_provenance_by_run: Mapping[str, Mapping[str, Any]],
    pinned_provenance_by_run: Optional[Mapping[str, Mapping[str, str]]] = None,
    expected_heldout_q_sha: Optional[str] = None,
    expected_heldout_a_sha: Optional[str] = None,
    expected_heldout_gold_sha: Optional[str] = None,
    n_boot: int = 10000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Compute pre-registered paired bootstrap (`B=10,000`) differences, 95% CIs, and Holm-Bonferroni
    adjusted p-values across both Primary (`C1, C2`) and Secondary (`C3, C4` on Heldout-1600 & P0 Core-6 Macro)
    contrast families (`Orig` always Row 1; Teacher + dedicated P0 eval GPU UUIDs verified per Pillar).
    """
    pillar_reports: Dict[str, Any] = {}
    primary_pvals: Dict[str, float] = {}
    secondary_pvals: Dict[str, float] = {}

    norm_gsm8k: Dict[str, Dict[str, List[Any]]] = {
        rid: normalize_gsm8k_paired_records(raw, ctx=f"GSM8K paired ({rid})")
        for rid, raw in gsm8k_paired_by_run.items()
    }

    for pil in STEP3_PILLARS:
        pid = pil.pillar_id
        arms = _extract_arm_lookup_for_pillar(pid, specs)
        student_cohort_ids = [pil.orig_run_id] + list(arms.values())
        parity_cohort_ids = [pil.orig_run_id, pil.teacher_audit_run_id] + list(arms.values())

        cohort_audits = {rid: audit_metrics_by_run[rid] for rid in parity_cohort_ids}
        gpu_uuid = verify_pillar_single_gpu_parity(
            pid,
            cohort_audits,
            p0_eval_provenance_by_run_id=p0_eval_provenance_by_run,
            required_p0_run_ids=student_cohort_ids,
        )

        for rid_chk in parity_cohort_ids:
            am_chk = audit_metrics_by_run[rid_chk]
            if str(am_chk.get("run_id") or "") != rid_chk:
                raise RuntimeError(f"{pid} ({rid_chk}): audit_metrics run_id={am_chk.get('run_id')!r} mismatch!")
            aud_w_sha = _assert_64hex(am_chk.get("weights_sha256"), f"{pid} ({rid_chk}) audit_metrics.weights_sha256")
            if pinned_provenance_by_run is not None:
                if rid_chk not in pinned_provenance_by_run:
                    raise RuntimeError(f"{pid} ({rid_chk}): missing entry in pinned_provenance_by_run!")
                exp_aud_w = _assert_64hex(
                    pinned_provenance_by_run[rid_chk].get("expected_audit_weights_sha256"),
                    f"{pid} ({rid_chk}) pinned expected_audit_weights_sha256",
                )
                if aud_w_sha != exp_aud_w:
                    raise RuntimeError(
                        f"{pid} ({rid_chk}): audit_metrics weights_sha256 ({aud_w_sha}) != pinned ({exp_aud_w})!"
                    )
            h_doc = heldout_paired_by_run[rid_chk]
            if str(h_doc.get("run_id") or "") != rid_chk:
                raise RuntimeError(
                    f"{pid} ({rid_chk}): Heldout paired run_id={h_doc.get('run_id')!r} mismatch (`Astra R3-P1-2` swapped-file guard)!"
                )
            h_ids_chk = list(h_doc.get("ids") or ())
            h_sc_chk = [float(x) for x in (h_doc.get("fair_first_answer_correct") or ())]
            if len(h_ids_chk) != 1600 or len(set(h_ids_chk)) != 1600 or len(h_sc_chk) != 1600 or any(v not in (0.0, 1.0) for v in h_sc_chk):
                raise RuntimeError(f"{pid} ({rid_chk}): invalid Heldout-1600 paired IDs/scores!")
            exp_h_acc = ((am_chk.get("gates") or {}).get("math_heldout_1600") or {}).get(
                "contract_fair_concise_boxed_eos_only", {}
            ).get("first_answer_accuracy")
            if not isinstance(exp_h_acc, (int, float)) or not math.isclose(sum(h_sc_chk) / 1600.0, float(exp_h_acc), abs_tol=1e-9):
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout-1600 paired vector mean != audit_metrics summary accuracy!")
            if expected_heldout_q_sha and str(h_doc.get("questions_sha256") or "") != expected_heldout_q_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout questions_sha256 mismatch!")
            if expected_heldout_a_sha and str(h_doc.get("answers_sha256") or "") != expected_heldout_a_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout answers_sha256 mismatch!")
            if expected_heldout_gold_sha and str(h_doc.get("gold_map_sha256") or "") != expected_heldout_gold_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout gold_map_sha256 mismatch!")

            g_doc_chk = norm_gsm8k[rid_chk]
            g_ids_chk = list(g_doc_chk.get("ids") or ())
            g_sc_chk = [float(x) for x in (g_doc_chk.get("self_terminated_correct") or ())]
            if len(g_ids_chk) != 1319 or len(set(g_ids_chk)) != 1319 or len(g_sc_chk) != 1319 or any(v not in (0.0, 1.0) for v in g_sc_chk):
                raise RuntimeError(f"{pid} ({rid_chk}): invalid GSM8K paired IDs/scores!")
            exp_g_st = ((am_chk.get("gates") or {}).get("gsm8k_termination_1b") or {}).get("self_terminated_accuracy")
            if not isinstance(exp_g_st, (int, float)) or not math.isclose(sum(g_sc_chk) / 1319.0, float(exp_g_st), abs_tol=1e-9):
                raise RuntimeError(f"{pid} ({rid_chk}): GSM8K paired self_terminated mean != audit_metrics summary accuracy!")

        specs_map_local = {sp.run_id: sp for sp in specs}
        for rid_stu in student_cohort_ids:
            p0_m = p0_metrics_by_run[rid_stu]
            if str(p0_m.get("run_id") or "") != rid_stu:
                raise RuntimeError(f"{pid} ({rid_stu}): P0 metrics run_id mismatch!")
            p0_pr = p0_paired_by_run[rid_stu]
            calc_macro = sum(sum(m.values()) / len(m) for m in p0_pr.values()) / len(CORE6_BENCHMARKS)
            if not math.isclose(calc_macro, float(p0_m.get("macro_avg", -1.0)), abs_tol=1e-9):
                raise RuntimeError(f"{pid} ({rid_stu}): P0 paired Core-6 macro != metrics macro_avg!")
            p_side = p0_eval_provenance_by_run[rid_stu]
            if str(p_side.get("run_id") or "") != rid_stu:
                raise RuntimeError(f"{pid} ({rid_stu}): P0 eval provenance run_id mismatch!")

            m_prov = p0_m.get("provenance") if isinstance(p0_m.get("provenance"), Mapping) else {}
            m_sh = _assert_spec_hash16(
                m_prov.get("spec_hash") or p0_m.get("spec_hash"),
                f"{pid} ({rid_stu}) P0 metrics provenance.spec_hash",
            )
            side_sh = _assert_spec_hash16(
                p_side.get("spec_hash"),
                f"{pid} ({rid_stu}) p0_eval_provenance.spec_hash",
            )
            if m_sh != side_sh:
                raise RuntimeError(f"{pid} ({rid_stu}): P0 metrics spec_hash ({m_sh}) != provenance sidecar ({side_sh})!")

            m_sw = _assert_64hex(
                m_prov.get("source_weights_sha256"),
                f"{pid} ({rid_stu}) P0 metrics provenance.source_weights_sha256",
            )
            side_sw = _assert_64hex(
                p_side.get("source_weights_sha256"),
                f"{pid} ({rid_stu}) p0_eval_provenance.source_weights_sha256",
            )
            if m_sw != side_sw:
                raise RuntimeError(
                    f"{pid} ({rid_stu}): P0 metrics source_weights_sha256 ({m_sw}) != provenance sidecar ({side_sw})!"
                )
            if rid_stu == pil.orig_run_id:
                orig_aud_w = _assert_64hex(audit_metrics_by_run[rid_stu].get("weights_sha256"), f"{pid} Orig audit weights")
                if m_sw != orig_aud_w:
                    raise RuntimeError(f"{pid} ({rid_stu}): Orig P0 source_weights_sha256 ({m_sw}) != Orig audit weights_sha256 ({orig_aud_w})!")
            if pinned_provenance_by_run is not None:
                p_exp = pinned_provenance_by_run[rid_stu]
                exp_sh = _assert_spec_hash16(p_exp.get("expected_spec_hash"), f"{pid} ({rid_stu}) pinned spec_hash")
                exp_sw = _assert_64hex(
                    p_exp.get("expected_p0_source_weights_sha256"),
                    f"{pid} ({rid_stu}) pinned source_weights_sha256",
                )
                if m_sh != exp_sh:
                    raise RuntimeError(f"{pid} ({rid_stu}): P0 spec_hash ({m_sh}) != pinned ({exp_sh})!")
                if m_sw != exp_sw:
                    raise RuntimeError(f"{pid} ({rid_stu}): P0 source_weights_sha256 ({m_sw}) != pinned ({exp_sw})!")
            elif rid_stu in specs_map_local:
                exp_local_sh = _assert_spec_hash16(specs_map_local[rid_stu].spec_hash, f"{pid} ({rid_stu}) spec.spec_hash")
                if m_sh != exp_local_sh:
                    raise RuntimeError(f"{pid} ({rid_stu}): P0 spec_hash ({m_sh}) != spec.spec_hash ({exp_local_sh})!")
            elif rid_stu == pil.orig_run_id:
                exp_orig_sh = build_step3_orig_p0_spec(pil).spec_hash
                if m_sh != exp_orig_sh:
                    raise RuntimeError(f"{pid} ({rid_stu}): Orig P0 spec_hash ({m_sh}) != expected ({exp_orig_sh})!")

        def _held_boot(arm_hi: str, arm_lo: str, salt: int) -> Dict[str, Any]:
            va, vb = _align_binary_vectors(
                heldout_paired_by_run[arms[arm_hi]],
                heldout_paired_by_run[arms[arm_lo]],
                ids_key="ids",
                scores_key="fair_first_answer_correct",
                expected_count=1600,
                ctx=f"{pid} Heldout-1600 {arm_hi} vs {arm_lo}",
            )
            return paired_bootstrap_diff(va, vb, num_resamples=n_boot, seed=seed + salt)

        def _gsm_self_term_boot(arm_hi: str, arm_lo: str, salt: int) -> Dict[str, Any]:
            va, vb = _align_binary_vectors(
                norm_gsm8k[arms[arm_hi]],
                norm_gsm8k[arms[arm_lo]],
                ids_key="ids",
                scores_key="self_terminated_correct",
                expected_count=1319,
                ctx=f"{pid} GSM8K self_terminated {arm_hi} vs {arm_lo}",
            )
            return paired_bootstrap_diff(va, vb, num_resamples=n_boot, seed=seed + salt)

        def _core6_boot(arm_hi: str, arm_lo: str, salt: int) -> Dict[str, Any]:
            return paired_bootstrap_core6_macro(
                p0_paired_by_run[arms[arm_hi]],
                p0_paired_by_run[arms[arm_lo]],
                num_resamples=n_boot,
                seed=seed + salt,
                ctx=f"{pid} Core-6 Macro {arm_hi} vs {arm_lo}",
            )

        c1 = _held_boot("T", "R", pil.pillar_index * 100 + 1)
        c2_gsm = _gsm_self_term_boot("K_chat_r8", "K_bare", pil.pillar_index * 100 + 2)
        c3_held = _held_boot("K_chat_r8", "T", pil.pillar_index * 100 + 3)
        c3_core6 = _core6_boot("K_chat_r8", "T", pil.pillar_index * 100 + 4)
        c4_held = _held_boot("K_chat_r64_gamma05", "K_chat_r8", pil.pillar_index * 100 + 5)
        c4_core6 = _core6_boot("K_chat_r64_gamma05", "K_chat_r8", pil.pillar_index * 100 + 6)

        primary_pvals[f"{pid}::C1_T_minus_R_heldout1600"] = float(c1["p_value"])
        primary_pvals[f"{pid}::C2_Kchat_minus_Kbare_gsm8k_self_term"] = float(c2_gsm["p_value"])

        secondary_pvals[f"{pid}::C3_Kchat_minus_T_heldout1600"] = float(c3_held["p_value"])
        secondary_pvals[f"{pid}::C3_Kchat_minus_T_core6"] = float(c3_core6["p_value"])
        secondary_pvals[f"{pid}::C4_r64_gamma05_minus_r8_heldout1600"] = float(c4_held["p_value"])
        secondary_pvals[f"{pid}::C4_r64_gamma05_minus_r8_core6"] = float(c4_core6["p_value"])

        table_rows: List[Dict[str, Any]] = []
        ordered_rows = [("Orig", pil.orig_run_id)] + [(k, v) for k, v in arms.items()]
        for row_idx, (arm_label, rid) in enumerate(ordered_rows, start=1):
            am = audit_metrics_by_run[rid]
            gates = am.get("gates") or {}
            g_gsm = gates.get("gsm8k_termination_1b") or {}
            g_mh = (gates.get("math_heldout_1600") or {}).get("contract_fair_concise_boxed_eos_only") or {}
            p0_doc = p0_metrics_by_run[rid]
            nat_eos = g_gsm.get("natural_eos_before_next_question_rate")
            if not isinstance(nat_eos, (int, float)) or isinstance(nat_eos, bool) or not (0.0 <= float(nat_eos) <= 1.0):
                raise RuntimeError(
                    f"{pid} ({rid}): missing or invalid `natural_eos_before_next_question_rate`={nat_eos!r} (`Opus P1-1`)!"
                )
            p0_macro = p0_doc.get("macro_avg")
            if not isinstance(p0_macro, (int, float)) or isinstance(p0_macro, bool) or not (0.0 <= float(p0_macro) <= 1.0):
                raise RuntimeError(f"{pid} ({rid}): missing or invalid P0 `macro_avg`={p0_macro!r}!")
            table_rows.append(
                {
                    "row": row_idx,
                    "arm": arm_label,
                    "run_id": rid,
                    "p0_core6_macro": float(p0_macro),
                    "heldout1600_contract_fair_acc": g_mh.get("first_answer_accuracy"),
                    "gsm8k_first_answer_acc": g_gsm.get("first_answer_accuracy"),
                    "gsm8k_self_terminated_acc": g_gsm.get("self_terminated_accuracy"),
                    "gsm8k_natural_eos_before_next_question_rate": float(nat_eos),
                }
            )

        contrasts_out: Dict[str, Any] = {
            "C1_T_minus_R_heldout1600": c1,
            "C2_Kchat_minus_Kbare_gsm8k_self_terminated": c2_gsm,
            "C3_Kchat_minus_T_heldout1600": c3_held,
            "C3_Kchat_minus_T_core6": c3_core6,
            "C4_r64_gamma05_minus_r8_heldout1600": c4_held,
            "C4_r64_gamma05_minus_r8_core6": c4_core6,
        }
        if "K_chat_r64_naive" in arms:
            c4b_h = _held_boot("K_chat_r64_gamma05", "K_chat_r64_naive", pil.pillar_index * 100 + 7)
            c4b_c6 = _core6_boot("K_chat_r64_gamma05", "K_chat_r64_naive", pil.pillar_index * 100 + 8)
            contrasts_out["C4b_r64_gamma05_minus_r64_naive_heldout1600"] = c4b_h
            contrasts_out["C4b_r64_gamma05_minus_r64_naive_core6"] = c4b_c6
            secondary_pvals[f"{pid}::C4b_r64_gamma05_minus_r64_naive_heldout1600"] = float(c4b_h["p_value"])
            secondary_pvals[f"{pid}::C4b_r64_gamma05_minus_r64_naive_core6"] = float(c4b_c6["p_value"])

        pillar_reports[pid] = {
            "pillar_id": pid,
            "family_kind": pil.family_kind,
            "student_repo_id": pil.student_repo_id,
            "teacher_repo_id": pil.teacher_repo_id,
            "teacher_audit_run_id": pil.teacher_audit_run_id,
            "verified_single_eval_gpu_uuid": gpu_uuid,
            "rows_orig_first": table_rows,
            "contrasts": contrasts_out,
        }

    return {
        "step3_version": EXPECTED_STEP3_VERSION,
        "pillars": pillar_reports,
        "holm_adjusted_primary_p_values": holm_bonferroni_adjust(primary_pvals),
        "holm_adjusted_secondary_p_values": holm_bonferroni_adjust(secondary_pvals),
    }


# ==============================================================================
# 5. Live `8xH200` `Fleet-v4.2` Execution Phases (`prepare`, `run_fleet`, `analyze`)
# ==============================================================================


def _run_sanitized_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    broker: PrivateHfCredentialBroker,
    cwd: Path = REPO_ROOT,
    log_path: Optional[Path] = None,
) -> None:
    broker.assert_env_and_cmd_free_of_secret(env, cmd)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(list(cmd), cwd=str(cwd), env=dict(env), stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
            raise RuntimeError(f"Sanitized worker failed (rc={proc.returncode}, log={log_path}):\n{tail}")
    else:
        subprocess.run(list(cmd), cwd=str(cwd), env=dict(env), check=True)


def stage_step3_local_models_and_benchmarks(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slot0: LogicalGpuSlot,
) -> Path:
    """
    Pre-warm all 7 lexical model aliases, authenticate all 7 EOS contracts via
    `verify_staged_local_model_eos_contracts(..., load_tokenizers=True)`, and pre-cache Core-6 datasets.
    """
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    hf_cache = w_dir / "hf_cache"
    local_models = w_dir / "local_models"
    local_models.mkdir(parents=True, exist_ok=True)

    seen_aliases: Set[str] = set()
    for pil in STEP3_PILLARS:
        for repo_id, alias in (
            (pil.student_repo_id, pil.student_local_alias),
            (pil.teacher_repo_id, pil.teacher_local_alias),
        ):
            if alias in seen_aliases:
                continue
            broker.snapshot_model_to_local_alias(
                model_repo_id=repo_id,
                hf_cache_dir=hf_cache,
                alias_dir=local_models / alias,
            )
            seen_aliases.add(alias)

    verify_staged_local_model_eos_contracts(local_models, load_tokenizers=True)

    warm_env = build_sanitized_worker_env(
        work_dir=w_dir,
        slot=slot0,
        offline=False,
        vllm_v1_multiprocessing="1",
        broker=broker,
    )
    warm_cmd = [
        sys.executable,
        "-c",
        (
            "from neo_modern.contract_audit_eval import load_benchmark_suites_from_hf, load_stratified_mmlu_and_arc_suites; "
            "s = load_benchmark_suites_from_hf(names=['mmlu','arc_challenge','gsm8k','math500','humaneval_plus','mbpp_plus']); "
            "m = load_stratified_mmlu_and_arc_suites(mmlu_sample_size=2000, seed=42); "
            "assert len(s) == 6 and len(m) == 2"
        ),
    ]
    _run_sanitized_subprocess(warm_cmd, env=warm_env, broker=broker)
    return local_models


def _internal_vllm_teacher_shard_worker(worker_req_json: Path, worker_out_json: Path) -> None:
    """Offline, zero-token child worker generating a deterministic shard of teacher trajectories."""
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams  # type: ignore

    for k in list(os.environ.keys()):
        if _is_secret_env_key(k):
            raise RuntimeError(f"Secret key {k!r} must not exist inside _internal_vllm_teacher_shard_worker!")

    req = json.loads(worker_req_json.read_text(encoding="utf-8"))
    teacher_path = str(req["teacher_local_path"])
    prompts: List[Dict[str, Any]] = list(req["prompts"])
    dec = dict(FROZEN_TEACHER_DECODING_CONFIG)

    tok = AutoTokenizer.from_pretrained(teacher_path)
    cfg = AutoConfig.from_pretrained(teacher_path)
    vocab_n = int(getattr(cfg, "vocab_size", len(tok)))
    t_eos_set = resolve_model_eos_id_set(teacher_path, tok)

    prompt_token_inputs: List[Dict[str, List[int]]] = []
    kept_meta: List[Dict[str, Any]] = []
    for row in prompts:
        p_txt = str(row["prompt"])
        msgs = [{"role": "user", "content": p_txt}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = list(tok.encode(rendered, add_special_tokens=False))
        if 0 < len(p_ids) <= int(dec["max_prompt_tokens"]):
            prompt_token_inputs.append({"prompt_token_ids": p_ids})
            kept_meta.append(row)

    max_model_len = min(int(getattr(cfg, "max_position_embeddings", 4096)), int(dec["cutoff_len"]))
    llm = LLM(
        model=teacher_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=max_model_len,
        seed=int(dec["seed"]),
    )
    sp = SamplingParams(
        temperature=float(dec["temperature"]),
        top_p=float(dec["top_p"]),
        max_tokens=int(dec["max_new_tokens"]),
        seed=int(dec["seed"]),
    )
    outs = llm.generate(prompt_token_inputs, sp)

    records: List[Dict[str, Any]] = []
    for meta, out in zip(kept_meta, outs):
        comp = out.outputs[0]
        t_ids = [int(x) for x in comp.token_ids]
        if not t_ids or any((x < 0 or x >= vocab_n) for x in t_ids):
            continue
        raw_txt = str(comp.text)
        clean_txt = re.sub(r"^\s*<think>\s*</think>\s*", "", raw_txt).strip()
        if not clean_txt:
            continue
        fin = str(comp.finish_reason or "stop")
        if fin == "stop" and t_ids[-1] not in t_eos_set:
            continue
        rec = dict(meta)
        rec.update(
            {
                "response": clean_txt,
                "teacher_finish_reason": "length" if fin == "length" else "stop",
                "teacher_stop_reason": None,
                "teacher_raw_text_sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
            }
        )
        records.append(rec)
    worker_out_json.write_text(json.dumps(records), encoding="utf-8")


def verify_olmo2_7b_paired_corpora_strict(
    olmo_r_rows: Sequence[Mapping[str, Any]],
    olmo_t_rows: Sequence[Mapping[str, Any]],
    olmo_probe_rows: Sequence[Mapping[str, Any]],
    *,
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    required_count: int = STEP2_REQUIRED_EXAMPLES,
) -> None:
    """
    Verify pre-frozen OLMo-2 `R/T` corpora maintain 1-to-1 ordered ID & normalized prompt pairing
    plus `10,000 / 10,000` joint tokenization survival under `OLMo-2-1124-7B` (`Astra R1-5`).
    """
    if len(olmo_r_rows) != required_count or len(olmo_t_rows) != required_count:
        raise RuntimeError(
            f"OLMo-2-7B R/T count mismatch: len(R)={len(olmo_r_rows)}, len(T)={len(olmo_t_rows)} != {required_count}!"
        )
    r_ids = [str(r.get("id") or "") for r in olmo_r_rows]
    t_ids = [str(t.get("id") or "") for t in olmo_t_rows]
    if any(not x for x in r_ids) or len(set(r_ids)) != required_count or r_ids != t_ids:
        raise RuntimeError("OLMo-2-7B R/T paired row IDs are non-unique or misaligned!")
    for idx, (rr, tr) in enumerate(zip(olmo_r_rows, olmo_t_rows)):
        if _prompt_norm_sha256(str(rr.get("prompt", ""))) != _prompt_norm_sha256(str(tr.get("prompt", ""))):
            raise RuntimeError(f"OLMo-2-7B R/T normalized prompt mismatch at row {idx} (id={r_ids[idx]!r})!")

    for label, rows, exp_n in (
        ("olmo2_step2_source_r", olmo_r_rows, required_count),
        ("olmo2_step2_teacher_t", olmo_t_rows, required_count),
        ("olmo2_probe", olmo_probe_rows, 64),
    ):
        for align_flag in (False, True):
            items, _ = tokenize_and_validate_sft_examples(
                [dict(x) for x in rows],
                student_tokenizer,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=teacher_tokenizer,
                teacher_chat_prefix_align=align_flag,
            )
            if len(items) != exp_n:
                raise RuntimeError(f"{label} failed OLMo-2-1124-7B joint tokenization ({len(items)} != {exp_n}, align={align_flag})!")


def verify_qwen3_8b_14b_joint_token_parity(
    final_r: Sequence[Mapping[str, Any]],
    final_t: Sequence[Mapping[str, Any]],
    *,
    qwen8b_tokenizer: Any,
    qwen14b_tokenizer: Any,
    qwen32b_tokenizer: Any,
    required_count: int = STEP2_REQUIRED_EXAMPLES,
) -> None:
    """
    Verify BOTH `Qwen3-8B-Base` and `Qwen3-14B-Base` survive `10,000 / 10,000` joint tokenization
    against `Qwen3-32B` (`align=False` & `align=True`) with identical student token/label sequences (`Astra R1-5` & `Opus P2-3`).
    """
    for arm_name, rows in (("R", final_r), ("T", final_t)):
        for align_flag in (False, True):
            it_8, _ = tokenize_and_validate_sft_examples(
                [dict(x) for x in rows],
                qwen8b_tokenizer,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=qwen32b_tokenizer,
                teacher_chat_prefix_align=align_flag,
            )
            it_14, _ = tokenize_and_validate_sft_examples(
                [dict(x) for x in rows],
                qwen14b_tokenizer,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=qwen32b_tokenizer,
                teacher_chat_prefix_align=align_flag,
            )
            if len(it_8) != required_count or len(it_14) != required_count:
                raise RuntimeError(
                    f"Qwen3 8B/14B joint count mismatch on {arm_name} (align={align_flag}): 8B={len(it_8)}, 14B={len(it_14)} != {required_count}!"
                )
            for idx, (a8, a14) in enumerate(zip(it_8, it_14)):
                if a8["input_ids"] != a14["input_ids"] or a8["labels"] != a14["labels"]:
                    raise RuntimeError(f"Qwen3-8B-Base vs Qwen3-14B-Base token/label drift at {arm_name}[{idx}] (align={align_flag})!")


def verify_step2_pinned_assets_against_heldout_manifest(corp_dir: Path) -> Dict[str, Any]:
    """
    Authenticate `math_heldout_1600_manifest.json` (`manifest_body_sha256`, `questions_sha256`,
    `answers_sha256`) AND all five reused Step-2 corpus/probe files against
    `audited_corpus_and_probe_sha256` (`Astra R4-P1-3` fix!).
    """
    hman_p = corp_dir / "math_heldout_1600_manifest.json"
    if not hman_p.is_file():
        raise FileNotFoundError(f"Missing math_heldout_1600_manifest.json in {corp_dir}!")
    hman = json.loads(hman_p.read_text(encoding="utf-8"))
    hman_body = {k: v for k, v in hman.items() if k != "manifest_body_sha256"}
    if _canonical_hash(hman_body) != hman.get("manifest_body_sha256"):
        raise RuntimeError("MATH-Heldout-1600 manifest_body_sha256 tamper/mismatch (`Astra R4-P1-3`)!")
    act_hq_sha = hashlib.sha256((corp_dir / "math_heldout_1600_questions.jsonl").read_bytes()).hexdigest()
    act_ha_sha = hashlib.sha256((corp_dir / "math_heldout_1600_answers.jsonl").read_bytes()).hexdigest()
    if hman.get("questions_sha256") != act_hq_sha or hman.get("answers_sha256") != act_ha_sha:
        raise RuntimeError("MATH-Heldout-1600 questions/answers SHA-256 mismatch against manifest!")

    audited_map = hman.get("audited_corpus_and_probe_sha256")
    if not isinstance(audited_map, Mapping):
        raise RuntimeError("MATH-Heldout-1600 manifest lacks `audited_corpus_and_probe_sha256` dictionary!")
    reused_5_map = {
        "qwen3_step2_source_r.jsonl": corp_dir / "base_common_r.jsonl",
        "olmo2_step2_source_r.jsonl": corp_dir / "olmo2_step2_source_r.jsonl",
        "olmo2_step2_teacher_t.jsonl": corp_dir / "olmo2_step2_teacher_t.jsonl",
        "qwen3_probe.jsonl": corp_dir / "qwen3_probe.jsonl",
        "olmo2_probe.jsonl": corp_dir / "olmo2_probe.jsonl",
    }
    for canonical_name, local_fp in reused_5_map.items():
        exp_sha = _assert_64hex(audited_map.get(canonical_name), f"audited_corpus_and_probe_sha256[{canonical_name!r}]")
        if not local_fp.is_file():
            raise FileNotFoundError(f"Missing downloaded Step-2 asset {local_fp}!")
        act_sha = hashlib.sha256(local_fp.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(
                f"Reused Step-2 asset {canonical_name} ({local_fp.name}) SHA-256 ({act_sha}) != locked manifest ({exp_sha})!"
            )
    return hman


def phase_prepare_step3_assets(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slots: Sequence[LogicalGpuSlot],
    execution_mode: Literal["node_pool", "per_rank"] = "node_pool",
) -> Dict[str, Any]:
    """
    Prepare and freeze `Qwen3-32B` and `Llama-3.1-8B-Instruct` 10,000-row paired `R/T` corpora
    in `node_pool` mode ONLY (`Astra R1-3` & `Opus P1-4`: forbids multi-rank duplicate corpus commits).
    """
    if execution_mode != "node_pool":
        raise ValueError("`prepare_step3_assets` must execute strictly in `--execution_mode node_pool` (`Opus P1-4` & `Astra R1-3`)!")

    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer
    from .data_pipeline import _extract_prompt_from_hf_row
    from .step2_supervision_matrix import (
        extract_ground_truth_response_from_hf_row,
        filter_benchmark_contaminated_rows,
        stratify_reserve_prompts_by_domain,
    )

    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    local_models = stage_step3_local_models_and_benchmarks(work_dir=w_dir, broker=broker, slot0=slots[0])

    rev = broker.verify_private_repo_and_get_revision()
    rfiles = broker.list_repo_files(revision=rev)
    corp_dir = w_dir / "step3_corpora"
    dl_cache = w_dir / "tmp" / "_hf_dl"
    corp_dir.mkdir(parents=True, exist_ok=True)

    pinned_pulls = {rel_hf: (corp_dir / local_fn) for rel_hf, local_fn in STEP3_PINNED_STEP2_ASSET_MAP.items()}
    for rel_hf, dst_p in pinned_pulls.items():
        if rel_hf not in rfiles:
            raise RuntimeError(f"Missing mandatory pinned Step-2 asset on Private HF: {rel_hf} @ {rev[:12]}")
        src_p = broker.download_private_file(filename=rel_hf, revision=rev, cache_dir=dl_cache)
        shutil.copy2(src_p, dst_p)

    verify_step2_pinned_assets_against_heldout_manifest(corp_dir)

    common_r_rows = [json.loads(ln) for ln in (corp_dir / "base_common_r.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_suites = load_benchmark_suites_from_hf(
        names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"]
    )

    olmo_r_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_step2_source_r.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_t_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_step2_teacher_t.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    olmo_p_rows = [json.loads(ln) for ln in (corp_dir / "olmo2_probe.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    verify_olmo2_7b_paired_corpora_strict(
        olmo_r_rows,
        olmo_t_rows,
        olmo_p_rows,
        student_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Base")),
        teacher_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Instruct")),
    )

    used_ids = {str(r.get("id")) for r in common_r_rows}
    used_prompts = {str(r.get("prompt", "")).strip() for r in common_r_rows}
    raw_res_candidates: List[Dict[str, Any]] = []
    for src in DEFAULT_SEED_SOURCES:
        ds_iter = load_dataset(src.hf_id, src.subset, split=src.split, streaming=True)
        taken_src = 0
        for s_idx, row in enumerate(ds_iter):
            cid = f"{src.name}_{s_idx}"
            if cid in used_ids:
                continue
            p_txt = _extract_prompt_from_hf_row(row, src)
            g_txt = extract_ground_truth_response_from_hf_row(row, source_name=src.name)
            if not p_txt or not g_txt or p_txt.strip() in used_prompts:
                continue
            raw_res_candidates.append(
                {
                    "id": cid,
                    "prompt": p_txt.strip(),
                    "response": g_txt.strip(),
                    "domain": src.domain,
                    "source": src.name,
                    "teacher_finish_reason": "stop",
                    "teacher_stop_reason": None,
                }
            )
            used_ids.add(cid)
            used_prompts.add(p_txt.strip())
            taken_src += 1
            if taken_src >= 150:
                break
    clean_res_pool, _ = filter_benchmark_contaminated_rows(raw_res_candidates, bench_suites)
    reserve_r_rows = stratify_reserve_prompts_by_domain(clean_res_pool, per_domain_cap=250)

    q_probe_rows = [json.loads(ln) for ln in (corp_dir / "qwen3_probe.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    llama_stu_tok = AutoTokenizer.from_pretrained(str(local_models / "meta-llama__Llama-3.1-8B-Base"))
    llama_tea_tok = AutoTokenizer.from_pretrained(str(local_models / "meta-llama__Llama-3.1-8B-Instruct"))
    for align_flag in (False, True):
        tok_items, _ = tokenize_and_validate_sft_examples(
            q_probe_rows,
            llama_stu_tok,
            cutoff_len=4096,
            truncation_policy="drop",
            teacher_tokenizer=llama_tea_tok,
            teacher_chat_prefix_align=align_flag,
        )
        if len(tok_items) != len(q_probe_rows):
            raise RuntimeError(f"Llama-3.1 probe dropped rows ({len(tok_items)} != {len(q_probe_rows)}) at align={align_flag}!")
    (corp_dir / "llama31_probe.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in q_probe_rows) + "\n", encoding="utf-8"
    )

    def _generate_teacher_corpus_sharded(teacher_alias: str, tag_prefix: str) -> Tuple[Path, Path, Dict[str, Any]]:
        r_out = corp_dir / f"{tag_prefix}_source_r.jsonl"
        t_out = corp_dir / f"{tag_prefix}_teacher_t.jsonl"
        t_path = local_models / teacher_alias
        all_input_rows = list(common_r_rows) + list(reserve_r_rows)
        n_s = len(slots)
        shards = [all_input_rows[i::n_s] for i in range(n_s)]

        def _launch_shard(s_idx: int) -> List[Dict[str, Any]]:
            if not shards[s_idx]:
                return []
            req_f = w_dir / "tmp" / f"_gen_{tag_prefix}_req_{s_idx}.json"
            out_f = w_dir / "tmp" / f"_gen_{tag_prefix}_out_{s_idx}.json"
            req_f.parent.mkdir(parents=True, exist_ok=True)
            req_f.write_text(json.dumps({"teacher_local_path": str(t_path), "prompts": shards[s_idx]}), encoding="utf-8")
            env_w = build_sanitized_worker_env(
                work_dir=w_dir,
                slot=slots[s_idx],
                offline=True,
                vllm_v1_multiprocessing="0",
                broker=broker,
            )
            cmd_w = [
                sys.executable,
                "-u",
                "-m",
                "neo_modern.step3_scale_crossfamily_fleet",
                "--_internal_vllm_teacher_worker",
                "--worker_in",
                str(req_f),
                "--worker_out",
                str(out_f),
            ]
            _run_sanitized_subprocess(
                cmd_w,
                env=env_w,
                broker=broker,
                log_path=w_dir / "logs" / f"gen_{tag_prefix}_slot{s_idx}.log",
            )
            return json.loads(out_f.read_text(encoding="utf-8"))

        merged_t_by_id: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_s) as pool:
            futs = [pool.submit(_launch_shard, i) for i in range(n_s)]
            for f in futs:
                for rec in f.result():
                    merged_t_by_id[str(rec["id"])] = rec

        paired_r = [r for r in common_r_rows if str(r["id"]) in merged_t_by_id]
        paired_t = [merged_t_by_id[str(r["id"])] for r in paired_r]
        clean_r, clean_t, decon_rep = filter_benchmark_contaminated_pairs(paired_r, paired_t, bench_suites)

        res_paired_r = [r for r in reserve_r_rows if str(r["id"]) in merged_t_by_id]
        res_paired_t = [merged_t_by_id[str(r["id"])] for r in res_paired_r]
        clean_res_r, clean_res_t, _ = filter_benchmark_contaminated_pairs(res_paired_r, res_paired_t, bench_suites)

        is_q32 = "qwen3_32b" in tag_prefix
        stu_alias = "Qwen__Qwen3-14B-Base" if is_q32 else "meta-llama__Llama-3.1-8B-Base"
        s_tok = AutoTokenizer.from_pretrained(str(local_models / stu_alias))
        t_tok = AutoTokenizer.from_pretrained(str(t_path))
        final_r, final_t, joint_rep = enforce_exact_joint_valid_pair_count(
            clean_r,
            clean_t,
            s_tok,
            t_tok,
            reserve_r=clean_res_r,
            reserve_t=clean_res_t,
            required_count=STEP2_REQUIRED_EXAMPLES,
            cutoff_len=4096,
        )
        if is_q32:
            verify_qwen3_8b_14b_joint_token_parity(
                final_r,
                final_t,
                qwen8b_tokenizer=AutoTokenizer.from_pretrained(str(local_models / "Qwen__Qwen3-8B-Base")),
                qwen14b_tokenizer=s_tok,
                qwen32b_tokenizer=t_tok,
            )
        r_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_r) + "\n", encoding="utf-8")
        t_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_t) + "\n", encoding="utf-8")
        return r_out, t_out, {"decontamination": decon_rep, "joint_tokenization": joint_rep}

    _, _, q32_rep = _generate_teacher_corpus_sharded("Qwen__Qwen3-32B-Instruct", "qwen3_32b_step3")
    _, _, l31_rep = _generate_teacher_corpus_sharded("meta-llama__Llama-3.1-8B-Instruct", "llama31_8b_step3")
    (corp_dir / "base_common_r.jsonl").unlink(missing_ok=True)

    corpora_digests = {
        fn: hashlib.sha256((corp_dir / fn).read_bytes()).hexdigest() for fn in MANDATORY_STEP3_CORPORA_FILES
    }
    summary = {
        "step3_version": EXPECTED_STEP3_VERSION,
        "source_step2_revision": rev,
        "qwen3_32b_report": q32_rep,
        "llama31_8b_report": l31_rep,
        "corpora_sha256": corpora_digests,
    }
    sum_p = corp_dir / "step3_corpora_manifest.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    verify_step3_corpora_against_manifest(corp_dir)

    upload_ops = [(f"{STEP3_CORPORA_HF_DIR}/{p.name}", p) for p in sorted(corp_dir.glob("*.json*"))]
    commit_url = broker.commit_files_atomic(
        operations=upload_ops,
        commit_message=f"[neo-step3] Freeze authenticated 32B & Llama-3.1-8B paired corpora ({len(upload_ops)} files)",
    )
    summary["hf_commit"] = commit_url
    return summary


def _build_train_kd_cli_for_spec(
    sp: ExperimentSpec,
    *,
    pillar: Step3PillarConfig,
    dataset_jsonl: Path,
    probe_jsonl: Path,
    run_out_dir: Path,
) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "neo_modern.train_kd",
        "--student_model",
        sp.student_model,
        "--teacher_model",
        sp.teacher_model,
        "--dataset_jsonl",
        str(dataset_jsonl),
        "--probe_jsonl",
        str(probe_jsonl),
        "--require_probe",
        "--output_dir",
        str(run_out_dir),
        "--run_id",
        sp.run_id,
        "--spec_hash",
        sp.spec_hash,
        "--dataset_tag",
        sp.dataset_tag,
        "--probe_tag",
        sp.probe_tag,
        "--parameterization",
        sp.parameterization,
        "--scaling_rule",
        sp.scaling_rule,
        "--lora_rank",
        str(sp.lora_rank),
        "--ref_rank",
        str(sp.ref_rank),
        "--ref_scaling",
        str(sp.ref_scaling),
        "--learning_rate",
        str(sp.learning_rate),
        "--objective",
        sp.objective,
        "--kd_ratio",
        str(sp.kd_ratio),
        "--skew_beta",
        str(sp.skew_beta),
        "--eos_kd_mode",
        sp.eos_kd_mode,
        "--cutoff_len",
        str(sp.cutoff_len),
        "--truncation_policy",
        "drop",
        "--per_device_batch_size",
        str(pillar.per_device_batch_size),
        "--grad_accum_steps",
        str(pillar.grad_accum_steps),
        "--max_steps",
        str(sp.max_steps),
        "--num_epochs",
        "1.0",
        "--seed",
        str(sp.seed),
        "--eval_probe_every",
        "50",
        "--save_every_steps",
        "150",
        "--disallow_oom_mb_backoff",
    ]
    if sp.teacher_chat_prefix_align:
        cmd.append("--teacher_chat_prefix_align")
    if not sp.remap_teacher_eos:
        cmd.append("--no_remap_teacher_eos")
    if sp.amplitude_match_power is not None:
        cmd.extend(["--amplitude_match_power", str(sp.amplitude_match_power)])
    if sp.ref_lr is not None:
        cmd.extend(["--ref_lr", str(sp.ref_lr)])
    return cmd


def _collect_barrier_failures(fail_glob_dir: Path, extra_pattern: str = "") -> List[Path]:
    pats = ["*FAILED*.json", "ABORT_*.json"]
    if extra_pattern and extra_pattern not in pats:
        pats.append(extra_pattern)
    found: Dict[str, Path] = {}
    for pat in pats:
        for fp in fail_glob_dir.glob(pat):
            found[fp.name] = fp
    return [found[k] for k in sorted(found.keys())]


def _wait_for_barrier_file(
    target_file: Path,
    *,
    expected_attempt_id: str,
    expected_cohort_nonce: str = "",
    fail_glob_dir: Path,
    fail_glob_pattern: str = "",
    timeout_sec: float = 14400.0,
    poll_interval_sec: float = 1.0,
    label: str,
) -> Dict[str, Any]:
    t0 = time.time()
    while True:
        fails = _collect_barrier_failures(fail_glob_dir, fail_glob_pattern)
        if fails:
            raise RuntimeError(
                f"Aborting {label} due to peer rank failure/abort ({fails[0].name}): {fails[0].read_text(encoding='utf-8')}"
            )
        if target_file.is_file():
            doc = json.loads(target_file.read_text(encoding="utf-8"))
            if not isinstance(doc, Mapping) or doc.get("attempt_id") != expected_attempt_id:
                raise RuntimeError(
                    f"Stale or mismatched barrier file {target_file}: attempt_id={doc.get('attempt_id') if isinstance(doc, Mapping) else None!r} != {expected_attempt_id!r}!"
                )
            if expected_cohort_nonce and doc.get("cohort_nonce") != expected_cohort_nonce:
                raise RuntimeError(
                    f"Stale or mismatched barrier cohort_nonce in {target_file}: {doc.get('cohort_nonce')!r} != {expected_cohort_nonce!r}!"
                )
            return dict(doc)
        if time.time() - t0 > timeout_sec:
            raise TimeoutError(f"Timed out waiting for barrier {target_file} ({label})!")
        time.sleep(poll_interval_sec)


def _establish_step3_barrier_cohort(
    barrier_dir: Path,
    *,
    clean_attempt: str,
    slot_index: int,
    total_slots: int,
    is_per_rank: bool,
    timeout_sec: float = 900.0,
    poll_interval_sec: float = 0.25,
) -> str:
    """
    Two-phase all-rank barrier rendezvous (`Astra R3-P1-1` & `Opus P2-beta`):
      1. Rank 0 NEVER writes `COHORT_RENDEZVOUS.json` or `STAGE_READY.json` until ALL `RANK_INIT_{0..W-1}.json`
         exist. Thus, at entry BEFORE rank `slot_index` creates `RANK_INIT_{slot_index}.json`, ANY pre-existing
         non-`RANK_INIT_*` file (`STAGE_READY.json`, `COHORT_RENDEZVOUS.json`, `RANK_TRAIN_*`, `HF_*`, etc.) is
         100% proof of a reused `--attempt_id` (even after a partial crash where `slot_index` never previously ran!).
      2. Each rank atomically claims `RANK_INIT_{slot_index}.json` (`O_CREAT | O_EXCL`) with a fresh `rank_nonce`.
      3. Rank 0 collects all `W` `rank_nonce`s, mints `cohort_nonce`, and writes `COHORT_RENDEZVOUS.json`.
      4. Every rank verifies its own `rank_nonce` inside `COHORT_RENDEZVOUS.json` and requires `cohort_nonce`
         on every subsequent barrier file, while polling `*FAILED*.json` & `ABORT_*.json` on every wait.
    """
    if not is_per_rank:
        if barrier_dir.exists():
            shutil.rmtree(barrier_dir)
        barrier_dir.mkdir(parents=True, exist_ok=True)
        c_nonce = uuid.uuid4().hex
        (barrier_dir / "COHORT_RENDEZVOUS.json").write_text(
            json.dumps({"attempt_id": clean_attempt, "cohort_nonce": c_nonce, "ts": time.time()}),
            encoding="utf-8",
        )
        return c_nonce

    barrier_dir.mkdir(parents=True, exist_ok=True)
    stale_workflow_files = sorted(
        p.name for p in barrier_dir.glob("*.json") if not p.name.startswith("RANK_INIT_")
    )
    if stale_workflow_files:
        (barrier_dir / f"ABORT_REUSED_ATTEMPT_{slot_index}.json").write_text(
            json.dumps({"attempt_id": clean_attempt, "slot_index": slot_index, "stale_markers": stale_workflow_files[:5]}),
            encoding="utf-8",
        )
        raise RuntimeError(
            f"Refusing to reuse non-empty per_rank --attempt_id={clean_attempt!r} on slot {slot_index} "
            f"containing pre-existing barrier markers {stale_workflow_files[:5]} (`Astra R3-P1-1` & `Opus P2-beta`)! "
            "Supply a fresh --attempt_id."
        )

    my_nonce = uuid.uuid4().hex
    rank_claim_p = barrier_dir / f"RANK_INIT_{slot_index}.json"
    try:
        fd_claim = os.open(str(rank_claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc_claim:
        (barrier_dir / f"ABORT_REUSED_ATTEMPT_{slot_index}.json").write_text(
            json.dumps({"attempt_id": clean_attempt, "slot_index": slot_index, "stale_markers": [rank_claim_p.name]}),
            encoding="utf-8",
        )
        raise RuntimeError(
            f"Refusing to reuse non-empty per_rank --attempt_id={clean_attempt!r} on slot {slot_index} "
            f"({rank_claim_p.name} already exists; `Astra R3-P1-1` & `Opus P2-beta`)! Supply a fresh --attempt_id."
        ) from exc_claim
    with os.fdopen(fd_claim, "w", encoding="utf-8") as cf:
        cf.write(
            json.dumps(
                {"attempt_id": clean_attempt, "slot_index": slot_index, "rank_nonce": my_nonce, "ts": time.time()}
            )
        )

    rendezvous_p = barrier_dir / "COHORT_RENDEZVOUS.json"
    if slot_index == 0:
        rank_nonces: Dict[str, str] = {}
        for idx in range(total_slots):
            idoc = _wait_for_barrier_file(
                barrier_dir / f"RANK_INIT_{idx}.json",
                expected_attempt_id=clean_attempt,
                fail_glob_dir=barrier_dir,
                timeout_sec=timeout_sec,
                poll_interval_sec=poll_interval_sec,
                label=f"per_rank init rendezvous (slot {idx})",
            )
            r_n = str(idoc.get("rank_nonce") or "").strip()
            if len(r_n) < 16:
                raise RuntimeError(f"Malformed rank_nonce in RANK_INIT_{idx}.json!")
            rank_nonces[str(idx)] = r_n
        coord_salt = uuid.uuid4().hex
        c_nonce = hashlib.sha256(
            (coord_salt + "|" + "|".join(rank_nonces[str(i)] for i in range(total_slots))).encode("utf-8")
        ).hexdigest()
        tmp_rv = barrier_dir / f".COHORT_RENDEZVOUS.json.tmp_{os.getpid()}"
        tmp_rv.write_text(
            json.dumps(
                {"attempt_id": clean_attempt, "cohort_nonce": c_nonce, "rank_nonces": rank_nonces, "ts": time.time()}
            ),
            encoding="utf-8",
        )
        os.replace(str(tmp_rv), str(rendezvous_p))
    else:
        rv_doc = _wait_for_barrier_file(
            rendezvous_p,
            expected_attempt_id=clean_attempt,
            fail_glob_dir=barrier_dir,
            timeout_sec=timeout_sec,
            poll_interval_sec=poll_interval_sec,
            label="per_rank cohort rendezvous",
        )
        rec_nonces = rv_doc.get("rank_nonces")
        if not isinstance(rec_nonces, Mapping) or rec_nonces.get(str(slot_index)) != my_nonce:
            raise RuntimeError(
                f"Cohort rendezvous nonce mismatch on slot {slot_index}: expected {my_nonce!r}, got "
                f"{rec_nonces.get(str(slot_index)) if isinstance(rec_nonces, Mapping) else None!r}!"
            )
        c_nonce = str(rv_doc.get("cohort_nonce") or "").strip()
        if len(c_nonce) < 16:
            raise RuntimeError("Missing cohort_nonce in COHORT_RENDEZVOUS.json!")

    # Phase 3 (`Astra R4-P1-1`): Every rank MUST acknowledge the freshly minted `cohort_nonce` via `O_CREAT | O_EXCL`
    # `RANK_ACK_<slot>.json`, and Rank 0 waits for ALL `W` acknowledgments before entering staging — proving every peer
    # rank is LIVE right now rather than a timed-out leftover `RANK_INIT_<slot>.json` claim!
    ack_p = barrier_dir / f"RANK_ACK_{slot_index}.json"
    try:
        fd_ack = os.open(str(ack_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc_ack:
        (barrier_dir / f"ABORT_REUSED_ATTEMPT_{slot_index}.json").write_text(
            json.dumps({"attempt_id": clean_attempt, "slot_index": slot_index, "stale_markers": [ack_p.name]}),
            encoding="utf-8",
        )
        raise RuntimeError(f"Duplicate RANK_ACK_{slot_index}.json on reused --attempt_id={clean_attempt!r}!") from exc_ack
    with os.fdopen(fd_ack, "w", encoding="utf-8") as af:
        af.write(
            json.dumps(
                {
                    "attempt_id": clean_attempt,
                    "cohort_nonce": c_nonce,
                    "slot_index": slot_index,
                    "rank_nonce": my_nonce,
                    "ts": time.time(),
                }
            )
        )

    if slot_index == 0:
        rv_check = json.loads(rendezvous_p.read_text(encoding="utf-8"))
        exp_nonces = rv_check.get("rank_nonces") or {}
        for idx in range(total_slots):
            adoc = _wait_for_barrier_file(
                barrier_dir / f"RANK_ACK_{idx}.json",
                expected_attempt_id=clean_attempt,
                expected_cohort_nonce=c_nonce,
                fail_glob_dir=barrier_dir,
                timeout_sec=timeout_sec,
                poll_interval_sec=poll_interval_sec,
                label=f"per_rank live cohort ack (slot {idx})",
            )
            if adoc.get("rank_nonce") != exp_nonces.get(str(idx)):
                raise RuntimeError(f"RANK_ACK_{idx}.json rank_nonce mismatch against COHORT_RENDEZVOUS.json!")
    return c_nonce


def validate_step3_attempt_id(attempt_id: str, *, require_explicit: bool = False) -> str:
    """
    Validate `--attempt_id` against path traversal / dot-segment attacks (`.` and `..` forbidden;
    `Astra R2-P0-5`) and ensure deterministic alphanumeric/underscore/dash identifier.
    """
    clean = str(attempt_id or "").strip()
    if require_explicit and not clean:
        raise ValueError("`per_rank` mode requires an explicit non-empty `--attempt_id` (`Astra R1-3` & `Opus P1-3`)!")
    if not clean:
        clean = f"np_{int(time.time())}_{os.getpid()}"
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", clean) is None:
        raise ValueError(
            f"Invalid --attempt_id={clean!r}; must start with alphanumeric and contain only [A-Za-z0-9_-] (no dots or slashes)!"
        )
    return clean


def _locate_unique_p0_paired_file(res_p0_dir: Path, run_id: str) -> Optional[Path]:
    cands = [
        res_p0_dir / f"paired_{run_id}{ext}"
        for ext in (".jsonl.zst", ".jsonl.gz", ".jsonl")
        if (res_p0_dir / f"paired_{run_id}{ext}").is_file()
    ]
    return cands[0] if len(cands) == 1 else None


def _purge_stale_p0_eval_state(runs_dir: Path, res_p0_dir: Path, run_id: str) -> None:
    """
    Purge ALL evaluation-cache and partial-metrics artifacts for `run_id` (`<rid>_partial_metrics.json*`,
    `partial_metrics_<rid>*.json*`, `metrics_<rid>*.json`, `paired_<rid>*`, `p0_eval_gpu_provenance_<rid>.json`,
    plus `runs_dir/<rid>/{EVAL_DONE.json, VERIFIED.json, *partial_metrics*}`) without touching training weights
    (`Astra R3-P1-3` fix: prevents cross-GPU partial-metrics reuse!).
    """
    if res_p0_dir.is_dir():
        exact_names = {
            f"metrics_{run_id}.json",
            f"p0_eval_gpu_provenance_{run_id}.json",
            f"paired_{run_id}.jsonl",
            f"paired_{run_id}.jsonl.gz",
            f"paired_{run_id}.jsonl.zst",
            f"{run_id}_partial_metrics.json",
            f"{run_id}_partial_metrics.json.auth.json",
            f"partial_metrics_{run_id}.json",
            f"partial_metrics_{run_id}.json.auth.json",
            f"{run_id}_partial_metrics_{run_id}.json",
            f"{run_id}_partial_metrics_{run_id}.json.auth.json",
        }
        for fn in exact_names:
            (res_p0_dir / fn).unlink(missing_ok=True)
        for pat in (
            f"metrics_{run_id}_lam*.json",
            f"paired_{run_id}_lam*.jsonl*",
            f"{run_id}_partial_metrics*.json*",
            f"partial_metrics_{run_id}*.json*",
            f"_summary_*{run_id}*",
        ):
            for fp in res_p0_dir.glob(pat):
                if fp.is_file():
                    fp.unlink(missing_ok=True)
    rdir = runs_dir / run_id
    if rdir.is_dir():
        for mk in (
            "EVAL_DONE.json",
            "VERIFIED.json",
            ".eval_cache_invalidation_pending.marker",
            "partial_metrics.json",
            "partial_metrics.json.auth.json",
        ):
            (rdir / mk).unlink(missing_ok=True)
        for fp in rdir.glob("*partial_metrics*.json*"):
            if fp.is_file():
                fp.unlink(missing_ok=True)


def _is_valid_cached_p0_eval(
    res_p0_dir: Path,
    spec_obj: ExperimentSpec,
    *,
    expected_source_weights_sha256: str = "",
    expected_eval_gpu_uuid: str = "",
) -> bool:
    """
    Cryptographically authenticate cached P0 evaluation metrics, unique paired archive, non-empty `spec_hash`,
    current `source_weights_sha256`, paired-to-summary macro consistency, and `p0_eval_gpu_provenance_<rid>.json`
    (`Astra R3-P1-2/P1-3` & `Opus P2-alpha`).
    """
    rid = spec_obj.run_id
    mp = res_p0_dir / f"metrics_{rid}.json"
    prov_p = res_p0_dir / f"p0_eval_gpu_provenance_{rid}.json"
    paired_p = _locate_unique_p0_paired_file(res_p0_dir, rid)
    if not mp.is_file() or not prov_p.is_file() or paired_p is None:
        return False
    if not spec_obj.spec_hash:
        return False
    try:
        exp_b_counts = (
            {b: int(spec_obj.eval_limit) for b in CORE6_BENCHMARKS}
            if spec_obj.eval_limit is not None
            else None
        )
        _strict_verify_metrics_and_paired(
            mp,
            expected_benchmarks=CORE6_BENCHMARKS,
            expected_run_id=rid,
            expected_benchmark_counts=exp_b_counts,
        )
        verify_p0_paired_no_sandbox_infra_errors(res_p0_dir, rid)
        mp_bytes = mp.read_bytes()
        pr_bytes = paired_p.read_bytes()
        m_doc = json.loads(mp_bytes.decode("utf-8"))
        if str(m_doc.get("run_id") or "") != rid:
            return False
        m_prov = m_doc.get("provenance") if isinstance(m_doc.get("provenance"), Mapping) else {}
        got_sh = str(m_prov.get("spec_hash") or m_doc.get("spec_hash") or "").strip()
        if got_sh != spec_obj.spec_hash:
            return False
        if expected_source_weights_sha256:
            got_sw = str(m_prov.get("source_weights_sha256") or "").strip()
            if got_sw != expected_source_weights_sha256:
                return False
        paired_by_bench = load_p0_paired_archive_records(paired_p)
        calc_macro = sum(sum(bm.values()) / len(bm) for bm in paired_by_bench.values()) / len(CORE6_BENCHMARKS)
        if not math.isclose(calc_macro, float(m_doc.get("macro_avg", -1.0)), abs_tol=1e-9):
            return False

        p_doc = json.loads(prov_p.read_text(encoding="utf-8"))
        if (
            str(p_doc.get("run_id") or "") != rid
            or str(p_doc.get("spec_hash") or "") != spec_obj.spec_hash
            or str(p_doc.get("metrics_sha256") or "") != hashlib.sha256(mp_bytes).hexdigest()
            or str(p_doc.get("paired_sha256") or "") != hashlib.sha256(pr_bytes).hexdigest()
        ):
            return False
        if expected_source_weights_sha256 and str(p_doc.get("source_weights_sha256") or "") != expected_source_weights_sha256:
            return False
        ev_uuid = _extract_single_assigned_gpu_uuid_from_hw(p_doc.get("eval_hardware_and_stack"), f"cached P0 ({rid})")
        if expected_eval_gpu_uuid and ev_uuid != expected_eval_gpu_uuid:
            return False
        return True
    except Exception:
        return False


def _is_valid_cached_audit_eval(
    res_dir: Path,
    run_id: str,
    *,
    expected_q_sha: str,
    expected_a_sha: str,
    expected_gold_sha: str,
    expected_weights_sha256: str = "",
    expected_eval_gpu_uuid: str = "",
) -> bool:
    """
    Authenticate cached Three-Score audit metrics, embedded `run_id`, unique 1600-item Heldout & 1319-item GSM8K
    paired vectors, paired-to-summary accuracy agreement, `weights_sha256`, and eval GPU UUID (`Astra R3-P1-2` & `Opus P2-alpha`).
    """
    am_p = res_dir / f"audit_metrics_{run_id}.json"
    hp_p = res_dir / f"audit_heldout1600_paired_{run_id}.json"
    gp_p = res_dir / f"audit_gsm8k_paired_{run_id}.json"
    if not (am_p.is_file() and hp_p.is_file() and gp_p.is_file()):
        return False
    try:
        am_doc = json.loads(am_p.read_text(encoding="utf-8"))
        if str(am_doc.get("run_id") or "") != run_id:
            return False
        if expected_weights_sha256 and str(am_doc.get("weights_sha256") or "") != expected_weights_sha256:
            return False
        ev_uuid = _extract_single_assigned_gpu_uuid_from_hw(am_doc.get("hardware_and_stack"), f"cached audit ({run_id})")
        if expected_eval_gpu_uuid and ev_uuid != expected_eval_gpu_uuid:
            return False

        hp_doc = json.loads(hp_p.read_text(encoding="utf-8"))
        hp_ids = list(hp_doc.get("ids") or ())
        hp_scores = [float(x) for x in (hp_doc.get("fair_first_answer_correct") or ())]
        if (
            str(hp_doc.get("run_id") or "") != run_id
            or len(hp_ids) != 1600
            or len(set(hp_ids)) != 1600
            or len(hp_scores) != 1600
            or any(v not in (0.0, 1.0) for v in hp_scores)
            or hp_doc.get("questions_sha256") != expected_q_sha
            or hp_doc.get("answers_sha256") != expected_a_sha
            or hp_doc.get("gold_map_sha256") != expected_gold_sha
        ):
            return False
        exp_h_acc = ((am_doc.get("gates") or {}).get("math_heldout_1600") or {}).get(
            "contract_fair_concise_boxed_eos_only", {}
        ).get("first_answer_accuracy")
        if not isinstance(exp_h_acc, (int, float)) or not math.isclose(sum(hp_scores) / 1600.0, float(exp_h_acc), abs_tol=1e-9):
            return False

        gp_norm = normalize_gsm8k_paired_records(json.loads(gp_p.read_text(encoding="utf-8")), ctx=f"cached GSM8K ({run_id})")
        gp_ids = list(gp_norm.get("ids") or ())
        gp_st = [float(x) for x in (gp_norm.get("self_terminated_correct") or ())]
        if len(gp_ids) != 1319 or len(set(gp_ids)) != 1319 or len(gp_st) != 1319 or any(v not in (0.0, 1.0) for v in gp_st):
            return False
        exp_g_st = ((am_doc.get("gates") or {}).get("gsm8k_termination_1b") or {}).get("self_terminated_accuracy")
        if not isinstance(exp_g_st, (int, float)) or not math.isclose(sum(gp_st) / 1319.0, float(exp_g_st), abs_tol=1e-9):
            return False
        return True
    except Exception:
        return False


def phase_run_step3_fleet(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slots: Sequence[LogicalGpuSlot],
    attempt_id: str = "",
    expected_corpora_manifest_sha256: str = "",
) -> Dict[str, Any]:
    """
    Execute the 21 Step-3 training runs across `slots`, archive all verified bundles via a single
    rank-0 commit coordinator (`Astra R1-3`, `Opus P1-2, P1-3`), and run unconfounded single-card
    paired evaluations per Pillar.
    """
    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    total_slots = slots[0].total_slots
    is_per_rank = (len(slots) == 1) and (total_slots > 1)
    is_coordinator = (not is_per_rank) or (slots[0].slot_index == 0)

    clean_attempt = validate_step3_attempt_id(attempt_id, require_explicit=is_per_rank)
    barriers_root = (w_dir / "barriers_step3").resolve()
    barriers_root.mkdir(parents=True, exist_ok=True)
    barrier_dir = (barriers_root / clean_attempt).resolve()
    if barrier_dir.parent != barriers_root:
        raise RuntimeError(f"Path traversal blocked on barrier_dir={barrier_dir} (parent != {barriers_root})!")
    cohort_nonce = _establish_step3_barrier_cohort(
        barrier_dir,
        clean_attempt=clean_attempt,
        slot_index=slots[0].slot_index,
        total_slots=total_slots,
        is_per_rank=is_per_rank,
    )

    corp_dir = w_dir / "step3_corpora"
    local_models = w_dir / "local_models"

    # Rank-0 Staging Coordinator (`Opus P1-2`: prevents multi-rank symlink races on `local_models/`)
    if is_coordinator:
        try:
            local_models = stage_step3_local_models_and_benchmarks(work_dir=w_dir, broker=broker, slot0=slots[0])
            if not (corp_dir / "step3_corpora_manifest.json").is_file():
                rev = broker.verify_private_repo_and_get_revision()
                rfiles = broker.list_repo_files(revision=rev)
                corp_dir.mkdir(parents=True, exist_ok=True)
                for rel in sorted(f for f in rfiles if f.startswith(f"{STEP3_CORPORA_HF_DIR}/")):
                    src = broker.download_private_file(filename=rel, revision=rev, cache_dir=w_dir / "tmp" / "_hf_dl")
                    shutil.copy2(src, corp_dir / Path(rel).name)
            verify_step3_corpora_against_manifest(corp_dir, expected_manifest_sha256=expected_corpora_manifest_sha256)
            (barrier_dir / "STAGE_READY.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "ts": time.time()}),
                encoding="utf-8",
            )
        except Exception as exc_st:
            (barrier_dir / "STAGE_FAILED.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "error": repr(exc_st)}),
                encoding="utf-8",
            )
            raise
    else:
        _wait_for_barrier_file(
            barrier_dir / "STAGE_READY.json",
            expected_attempt_id=clean_attempt,
            expected_cohort_nonce=cohort_nonce,
            fail_glob_dir=barrier_dir,
            fail_glob_pattern="STAGE_FAILED*.json",
            label="rank-0 model/corpora staging",
        )
        verify_staged_local_model_eos_contracts(local_models, load_tokenizers=True)

    verified_corp_shas = verify_step3_corpora_against_manifest(
        corp_dir, expected_manifest_sha256=expected_corpora_manifest_sha256
    )

    specs = build_step3_specs(local_models_root=local_models)
    specs_by_id = {sp.run_id: sp for sp in specs}
    plan = plan_step3_slot_assignments(specs, total_slots)
    runs_dir = w_dir / "runs_step3"
    res_dir = w_dir / "results_step3"
    res_p0_dir = w_dir / "results_step3_p0"
    for d in (runs_dir, res_dir, res_p0_dir):
        d.mkdir(parents=True, exist_ok=True)

    dataset_file_map = {
        "qwen3_32b_step3_source_r": corp_dir / "qwen3_32b_step3_source_r.jsonl",
        "qwen3_32b_step3_teacher_t": corp_dir / "qwen3_32b_step3_teacher_t.jsonl",
        "llama31_8b_step3_source_r": corp_dir / "llama31_8b_step3_source_r.jsonl",
        "llama31_8b_step3_teacher_t": corp_dir / "llama31_8b_step3_teacher_t.jsonl",
        "olmo2_step2_source_r": corp_dir / "olmo2_step2_source_r.jsonl",
        "olmo2_step2_teacher_t": corp_dir / "olmo2_step2_teacher_t.jsonl",
    }
    probe_file_map = {
        "qwen3_probe": corp_dir / "qwen3_probe.jsonl",
        "llama31_probe": corp_dir / "llama31_probe.jsonl",
        "olmo2_probe": corp_dir / "olmo2_probe.jsonl",
    }
    hq_p = corp_dir / "math_heldout_1600_questions.jsonl"
    ha_p = corp_dir / "math_heldout_1600_answers.jsonl"

    # 1. Parallel Training Across All Visible Slots
    def _train_slot_worker(slot: LogicalGpuSlot) -> List[str]:
        s_idx = slot.slot_index
        done_ids: List[str] = []
        try:
            for rid in plan["train_queues"][s_idx]:
                sp = specs_by_id[rid]
                pil = PILLARS_BY_ID[sp.batch_group]
                rdir = runs_dir / rid
                ds_p = dataset_file_map[sp.dataset_tag]
                pr_p = probe_file_map[sp.probe_tag]
                exp_ds_sha = verified_corp_shas[ds_p.name]
                exp_pr_sha = verified_corp_shas[pr_p.name]

                td_p = rdir / "TRAIN_DONE.json"
                w_p = rdir / "adapter_weights.safetensors"
                b_dig_p = rdir / "step3_bundle_digests.json"
                if td_p.is_file() and w_p.is_file():
                    td_doc = json.loads(td_p.read_text(encoding="utf-8"))
                    act_file_w = compute_model_dir_weights_sha256(w_p)
                    if (
                        int(td_doc.get("completed_steps", 0)) == int(sp.max_steps or 625)
                        and _extract_train_done_spec_hash(td_doc) == sp.spec_hash
                        and td_doc.get("dataset_sha256") == exp_ds_sha
                        and td_doc.get("probe_sha256") == exp_pr_sha
                        and act_file_w == str(td_doc.get("weights_sha256") or "")
                    ):
                        (rdir / "resume_state.pt").unlink(missing_ok=True)
                        b_dig_p.write_text(
                            json.dumps(
                                {
                                    "run_id": rid,
                                    "spec_hash": sp.spec_hash,
                                    "dataset_sha256": exp_ds_sha,
                                    "probe_sha256": exp_pr_sha,
                                    "adapter_file_weights_sha256": act_file_w,
                                    "bundle_dir_weights_sha256": compute_model_dir_weights_sha256(rdir),
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                        done_ids.append(rid)
                        continue
                env_tr = build_sanitized_worker_env(
                    work_dir=w_dir,
                    slot=slot,
                    offline=True,
                    vllm_v1_multiprocessing="1",
                    broker=broker,
                    extra_env={
                        "NEO_EXPECTED_DATASET_SHA256": exp_ds_sha,
                        "NEO_EXPECTED_PROBE_SHA256": exp_pr_sha,
                    },
                )
                cmd_tr = _build_train_kd_cli_for_spec(sp, pillar=pil, dataset_jsonl=ds_p, probe_jsonl=pr_p, run_out_dir=rdir)
                _run_sanitized_subprocess(
                    cmd_tr,
                    env=env_tr,
                    broker=broker,
                    log_path=w_dir / "logs" / f"train_{rid}_slot{s_idx}.log",
                )
                w_sha = compute_model_dir_weights_sha256(w_p)
                td_doc = json.loads(td_p.read_text(encoding="utf-8"))
                exp_w = _assert_64hex(td_doc.get("weights_sha256"), f"TRAIN_DONE[{rid}].weights_sha256")
                if exp_w != w_sha:
                    raise RuntimeError(f"Post-train weights_sha256 mismatch on {rid}: {w_sha} != {exp_w}")
                if _extract_train_done_spec_hash(td_doc) != sp.spec_hash:
                    raise RuntimeError(
                        f"Post-train provenance.spec_hash mismatch on {rid}: {_extract_train_done_spec_hash(td_doc)!r} != {sp.spec_hash!r}"
                    )
                if td_doc.get("dataset_sha256") != exp_ds_sha or td_doc.get("probe_sha256") != exp_pr_sha:
                    raise RuntimeError(f"Post-train dataset/probe SHA mismatch in TRAIN_DONE.json on {rid}!")
                (rdir / "resume_state.pt").unlink(missing_ok=True)
                b_dig_p.write_text(
                    json.dumps(
                        {
                            "run_id": rid,
                            "spec_hash": sp.spec_hash,
                            "dataset_sha256": exp_ds_sha,
                            "probe_sha256": exp_pr_sha,
                            "adapter_file_weights_sha256": w_sha,
                            "bundle_dir_weights_sha256": compute_model_dir_weights_sha256(rdir),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                done_ids.append(rid)
            (barrier_dir / f"RANK_TRAIN_DONE_{s_idx}.json").write_text(
                json.dumps(
                    {
                        "attempt_id": clean_attempt,
                        "cohort_nonce": cohort_nonce,
                        "slot_index": s_idx,
                        "done_ids": done_ids,
                        "ts": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            return done_ids
        except Exception as exc_tr:
            (barrier_dir / f"RANK_TRAIN_FAILED_{s_idx}.json").write_text(
                json.dumps(
                    {
                        "attempt_id": clean_attempt,
                        "cohort_nonce": cohort_nonce,
                        "slot_index": s_idx,
                        "error": repr(exc_tr),
                        "ts": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futs = [pool.submit(_train_slot_worker, sl) for sl in slots]
        trained_local = [rid for f in futs for rid in f.result()]

    if is_per_rank:
        for idx in range(total_slots):
            _wait_for_barrier_file(
                barrier_dir / f"RANK_TRAIN_DONE_{idx}.json",
                expected_attempt_id=clean_attempt,
                expected_cohort_nonce=cohort_nonce,
                fail_glob_dir=barrier_dir,
                fail_glob_pattern="RANK_TRAIN_FAILED_*.json",
                label="per_rank training completion",
            )

    if is_coordinator:
        try:
            train_upload_ops: List[Tuple[str, Path]] = []
            for sp in specs:
                rdir = runs_dir / sp.run_id
                for fn in (
                    "adapter_weights.safetensors",
                    "adapter_meta.json",
                    "train_manifest.json",
                    "TRAIN_DONE.json",
                    "step3_bundle_digests.json",
                    "probe_trace.jsonl",
                    "dataset_integrity.json",
                    "training_gpu_provenance.json",
                ):
                    fp = rdir / fn
                    if fp.is_file():
                        train_upload_ops.append((f"{STEP3_RUNS_HF_DIR}/{sp.run_id}/{fn}", fp))
            pinned_models_doc = {
                "step3_version": EXPECTED_STEP3_VERSION,
                "alias_weights_sha256": {
                    alias: compute_model_dir_weights_sha256(local_models / alias)
                    for alias in sorted(EXPECTED_ALIAS_EOS_SETS.keys())
                },
                "orig_p0_spec_hash": {
                    pil.orig_run_id: build_step3_orig_p0_spec(pil, local_models_root=local_models).spec_hash
                    for pil in STEP3_PILLARS
                },
            }
            pinned_models_p = w_dir / "step3_pinned_model_digests.json"
            pinned_models_p.write_text(json.dumps(pinned_models_doc, indent=2) + "\n", encoding="utf-8")
            train_upload_ops.append((f"{STEP3_RESULTS_HF_DIR}/step3_pinned_model_digests.json", pinned_models_p))
            broker.commit_files_atomic(
                operations=train_upload_ops,
                commit_message=f"[neo-step3] Archive all {len(specs)} trained bundles ({len(train_upload_ops)} files)",
            )
            (barrier_dir / "HF_TRAIN_COMMITTED.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "ts": time.time()}),
                encoding="utf-8",
            )
        except Exception as exc_tc:
            (barrier_dir / "HF_TRAIN_COMMIT_FAILED.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "error": repr(exc_tc)}),
                encoding="utf-8",
            )
            raise
    else:
        _wait_for_barrier_file(
            barrier_dir / "HF_TRAIN_COMMITTED.json",
            expected_attempt_id=clean_attempt,
            expected_cohort_nonce=cohort_nonce,
            fail_glob_dir=barrier_dir,
            fail_glob_pattern="HF_TRAIN_COMMIT_FAILED*.json",
            label="rank-0 training HF commit",
        )

    # 2. Single-Card Per-Pillar Paired Evaluation (`eval_slot = pillar_index % total_slots`)
    pillars_for_slot: Dict[int, List[Step3PillarConfig]] = {i: [] for i in range(total_slots)}
    for pil in STEP3_PILLARS:
        pillars_for_slot[plan["pillar_eval_slots"][pil.pillar_id]].append(pil)

    exp_hq_sha = verified_corp_shas[hq_p.name]
    exp_ha_sha = verified_corp_shas[ha_p.name]
    exp_hgold_sha = compute_heldout1600_normalized_gold_map_sha256(
        [json.loads(ln) for ln in ha_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )

    def _probe_slot_gpu_uuid(slot: LogicalGpuSlot) -> str:
        out_u = w_dir / "tmp" / f"_slot_gpu_uuid_{slot.slot_index}_{os.getpid()}.json"
        out_u.parent.mkdir(parents=True, exist_ok=True)
        env_u = build_sanitized_worker_env(
            work_dir=w_dir,
            slot=slot,
            offline=True,
            vllm_v1_multiprocessing="1",
            broker=broker,
        )
        code_u = (
            "import json, sys; from pathlib import Path; "
            "from neo_modern.contract_audit_eval import _collect_hardware_and_stack_provenance; "
            "Path(sys.argv[1]).write_text(json.dumps(_collect_hardware_and_stack_provenance()))"
        )
        _run_sanitized_subprocess([sys.executable, "-u", "-c", code_u, str(out_u)], env=env_u, broker=broker)
        hw_doc = json.loads(out_u.read_text(encoding="utf-8"))
        out_u.unlink(missing_ok=True)
        return _extract_single_assigned_gpu_uuid_from_hw(hw_doc, f"eval slot {slot.slot_index} probe")

    def _eval_one_p0_subprocess(
        *,
        slot: LogicalGpuSlot,
        slot_gpu_uuid: str,
        spec_obj: ExperimentSpec,
        expected_source_weights_sha256: str,
        dataset_jsonl: Optional[Path],
        probe_jsonl: Optional[Path],
        is_orig_eval_only: bool,
    ) -> None:
        if _is_valid_cached_p0_eval(
            res_p0_dir,
            spec_obj,
            expected_source_weights_sha256=expected_source_weights_sha256,
            expected_eval_gpu_uuid=slot_gpu_uuid,
        ):
            return
        _purge_stale_p0_eval_state(runs_dir, res_p0_dir, spec_obj.run_id)
        env_p0 = build_sanitized_worker_env(
            work_dir=w_dir,
            slot=slot,
            offline=True,
            vllm_v1_multiprocessing="1",
            orch_vllm_util="0.50",
            broker=broker,
            extra_env={"NEO_ALLOW_80G_ALL_STAGE2": "1", "NEO_ALLOW_94G_FOR_130G_SPECS": "1"},
        )
        payload = json.dumps(
            {
                "spec": asdict(spec_obj),
                "runs_dir": str(runs_dir),
                "res_p0_dir": str(res_p0_dir),
                "dataset_jsonl": str(dataset_jsonl) if dataset_jsonl else "",
                "probe_jsonl": str(probe_jsonl) if probe_jsonl else None,
                "is_orig": bool(is_orig_eval_only),
                "expected_source_weights_sha256": expected_source_weights_sha256,
            }
        )
        code = (
            "import hashlib, json, sys; from pathlib import Path; "
            "from neo_modern.contract_audit_eval import _collect_hardware_and_stack_provenance; "
            "from neo_modern.orchestrator import ExperimentSpec, detect_hardware_profile, run_single_experiment; "
            "from neo_modern.step3_scale_crossfamily_fleet import _locate_unique_p0_paired_file, assert_not_dev_shm_path; "
            "kw = json.loads(sys.argv[1]); "
            "sp = ExperimentSpec(**kw['spec']); "
            "prof = detect_hardware_profile(); "
            "assert_not_dev_shm_path(prof.merged_temp_root, 'profile.merged_temp_root'); "
            "run_single_experiment("
            "sp, dataset_jsonl=kw['dataset_jsonl'], probe_jsonl=kw['probe_jsonl'], "
            "output_root=kw['runs_dir'], results_dir=kw['res_p0_dir'], profile=prof, "
            "eval_pending_only=(not kw['is_orig']), skip_blind_freeze_barrier=True, hf_sync=False); "
            "hw_ev = _collect_hardware_and_stack_provenance(); "
            "res_d = Path(kw['res_p0_dir']); "
            "mp = res_d / f'metrics_{sp.run_id}.json'; "
            "pp = _locate_unique_p0_paired_file(res_d, sp.run_id); "
            "assert mp.is_file() and pp is not None, f'Missing metrics/paired output for {sp.run_id}'; "
            "(res_d / f'p0_eval_gpu_provenance_{sp.run_id}.json').write_text("
            "json.dumps({"
            "'run_id': sp.run_id, "
            "'spec_hash': sp.spec_hash, "
            "'source_weights_sha256': kw['expected_source_weights_sha256'], "
            "'metrics_sha256': hashlib.sha256(mp.read_bytes()).hexdigest(), "
            "'paired_sha256': hashlib.sha256(pp.read_bytes()).hexdigest(), "
            "'eval_hardware_and_stack': hw_ev"
            "}, indent=2))"
        )
        _run_sanitized_subprocess(
            [sys.executable, "-u", "-c", code, payload],
            env=env_p0,
            broker=broker,
            log_path=w_dir / "logs" / f"eval_p0_{spec_obj.run_id}_slot{slot.slot_index}.log",
        )
        if not _is_valid_cached_p0_eval(
            res_p0_dir,
            spec_obj,
            expected_source_weights_sha256=expected_source_weights_sha256,
            expected_eval_gpu_uuid=slot_gpu_uuid,
        ):
            raise RuntimeError(f"Post-eval P0 artifact/provenance validation failed for {spec_obj.run_id}!")

    def _eval_one_audit_subprocess(
        *,
        slot: LogicalGpuSlot,
        slot_gpu_uuid: str,
        model_path: Path,
        run_id: str,
        expected_weights_sha256: str,
        orig_path: Optional[Path],
        probe_path: Optional[Path],
        peft_dir: Optional[Path] = None,
        bundle_dir_for_runtime: Optional[Path] = None,
        max_lora_rank: int = 64,
    ) -> None:
        if _is_valid_cached_audit_eval(
            res_dir,
            run_id,
            expected_q_sha=exp_hq_sha,
            expected_a_sha=exp_ha_sha,
            expected_gold_sha=exp_hgold_sha,
            expected_weights_sha256=expected_weights_sha256,
            expected_eval_gpu_uuid=slot_gpu_uuid,
        ):
            return
        for stale_a in res_dir.glob(f"audit_*_{run_id}.json"):
            if stale_a.is_file():
                stale_a.unlink(missing_ok=True)
        env_ev = build_sanitized_worker_env(
            work_dir=w_dir,
            slot=slot,
            offline=True,
            vllm_v1_multiprocessing="1",
            broker=broker,
        )
        payload = json.dumps(
            {
                "model_path": str(model_path),
                "run_id": run_id,
                "out_dir": str(res_dir),
                "orig_model_path": str(orig_path) if orig_path else None,
                "probe_jsonl": str(probe_path) if probe_path else None,
                "hq": str(hq_p),
                "ha": str(ha_p),
                "peft_dir": str(peft_dir) if peft_dir else None,
                "bundle_dir": str(bundle_dir_for_runtime) if bundle_dir_for_runtime else None,
                "max_lora_rank": int(max_lora_rank),
            }
        )
        code = (
            "import json, sys; from pathlib import Path; "
            "from neo_modern.contract_audit_eval import run_three_score_model_audit; "
            "kw = json.loads(sys.argv[1]); "
            "doc = run_three_score_model_audit("
            "kw['model_path'], run_id=kw['run_id'], out_dir=Path(kw['out_dir']), "
            "orig_model_path=kw['orig_model_path'], "
            "probe_jsonl=Path(kw['probe_jsonl']) if kw['probe_jsonl'] else None, "
            "heldout_math_questions_jsonl=Path(kw['hq']), heldout_math_answers_jsonl=Path(kw['ha']), "
            "peft_lora_dir=Path(kw['peft_dir']) if kw['peft_dir'] else None, "
            "bundle_dir_for_runtime=Path(kw['bundle_dir']) if kw['bundle_dir'] else None, "
            "max_lora_rank=int(kw['max_lora_rank']), include_code_grid=True, include_mcq_cyclic=True); "
            "(Path(kw['out_dir']) / f\"audit_metrics_{kw['run_id']}.json\").write_text(json.dumps(doc, indent=2))"
        )
        _run_sanitized_subprocess(
            [sys.executable, "-u", "-c", code, payload],
            env=env_ev,
            broker=broker,
            log_path=w_dir / "logs" / f"eval_{run_id}_slot{slot.slot_index}.log",
        )
        if not _is_valid_cached_audit_eval(
            res_dir,
            run_id,
            expected_q_sha=exp_hq_sha,
            expected_a_sha=exp_ha_sha,
            expected_gold_sha=exp_hgold_sha,
            expected_weights_sha256=expected_weights_sha256,
            expected_eval_gpu_uuid=slot_gpu_uuid,
        ):
            raise RuntimeError(f"Post-eval Three-Score/Heldout-1600 validation failed for {run_id}!")

    def _eval_slot_worker(slot: LogicalGpuSlot) -> List[str]:
        s_idx = slot.slot_index
        evaluated: List[str] = []
        try:
            if not pillars_for_slot[s_idx]:
                (barrier_dir / f"RANK_EVAL_DONE_{s_idx}.json").write_text(
                    json.dumps(
                        {
                            "attempt_id": clean_attempt,
                            "cohort_nonce": cohort_nonce,
                            "slot_index": s_idx,
                            "evaluated": [],
                            "ts": time.time(),
                        }
                    ),
                    encoding="utf-8",
                )
                return []
            slot_gpu_uuid = _probe_slot_gpu_uuid(slot)
            for pil in pillars_for_slot[s_idx]:
                stu_base_p = local_models / pil.student_local_alias
                tea_p = local_models / pil.teacher_local_alias
                pr_p = probe_file_map[pil.probe_tag]
                orig_w_sha = compute_model_dir_weights_sha256(stu_base_p)
                tea_w_sha = compute_model_dir_weights_sha256(tea_p)

                orig_p0_spec = build_step3_orig_p0_spec(pil, local_models_root=local_models)
                _eval_one_p0_subprocess(
                    slot=slot,
                    slot_gpu_uuid=slot_gpu_uuid,
                    spec_obj=orig_p0_spec,
                    expected_source_weights_sha256=orig_w_sha,
                    dataset_jsonl=None,
                    probe_jsonl=None,
                    is_orig_eval_only=True,
                )

                _eval_one_audit_subprocess(
                    slot=slot,
                    slot_gpu_uuid=slot_gpu_uuid,
                    model_path=stu_base_p,
                    run_id=pil.orig_run_id,
                    expected_weights_sha256=orig_w_sha,
                    orig_path=stu_base_p,
                    probe_path=pr_p,
                )
                evaluated.append(pil.orig_run_id)

                _eval_one_audit_subprocess(
                    slot=slot,
                    slot_gpu_uuid=slot_gpu_uuid,
                    model_path=tea_p,
                    run_id=pil.teacher_audit_run_id,
                    expected_weights_sha256=tea_w_sha,
                    orig_path=None,
                    probe_path=None,
                )
                evaluated.append(pil.teacher_audit_run_id)

                for sp in [x for x in specs if x.batch_group == pil.pillar_id]:
                    bundle_dir = runs_dir / sp.run_id
                    # `Astra R4-P0` fix: locked `train_kd.py` & `orchestrator.py` hash the `adapter_weights.safetensors` FILE
                    # for P0 `source_weights_sha256`, while `contract_audit_eval.py` hashes `bundle_dir` for Audit `weights_sha256`!
                    stu_adapter_file_w_sha = compute_model_dir_weights_sha256(bundle_dir / "adapter_weights.safetensors")
                    stu_bundle_dir_w_sha = compute_model_dir_weights_sha256(bundle_dir)
                    _eval_one_p0_subprocess(
                        slot=slot,
                        slot_gpu_uuid=slot_gpu_uuid,
                        spec_obj=sp,
                        expected_source_weights_sha256=stu_adapter_file_w_sha,
                        dataset_jsonl=dataset_file_map[sp.dataset_tag],
                        probe_jsonl=pr_p,
                        is_orig_eval_only=False,
                    )
                    if _is_valid_cached_audit_eval(
                        res_dir,
                        sp.run_id,
                        expected_q_sha=exp_hq_sha,
                        expected_a_sha=exp_ha_sha,
                        expected_gold_sha=exp_hgold_sha,
                        expected_weights_sha256=stu_bundle_dir_w_sha,
                        expected_eval_gpu_uuid=slot_gpu_uuid,
                    ):
                        evaluated.append(sp.run_id)
                        continue
                    merged_tmp = w_dir / "tmp" / f"_merged_{sp.run_id}"
                    shutil.rmtree(merged_tmp, ignore_errors=True)
                    exp_list = merge_saved_bundle_to_export_dir(bundle_dir, merged_tmp, wise_ft_lambdas="1.0", bf16=True)
                    m_dir = Path(exp_list[0][1])
                    try:
                        _eval_one_audit_subprocess(
                            slot=slot,
                            slot_gpu_uuid=slot_gpu_uuid,
                            model_path=m_dir,
                            run_id=sp.run_id,
                            expected_weights_sha256=stu_bundle_dir_w_sha,
                            orig_path=stu_base_p,
                            probe_path=pr_p,
                            bundle_dir_for_runtime=bundle_dir,
                            max_lora_rank=sp.lora_rank,
                        )
                        evaluated.append(sp.run_id)
                    finally:
                        shutil.rmtree(merged_tmp, ignore_errors=True)
            (barrier_dir / f"RANK_EVAL_DONE_{s_idx}.json").write_text(
                json.dumps(
                    {
                        "attempt_id": clean_attempt,
                        "cohort_nonce": cohort_nonce,
                        "slot_index": s_idx,
                        "evaluated": evaluated,
                        "ts": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            return evaluated
        except Exception as exc_ev:
            (barrier_dir / f"RANK_EVAL_FAILED_{s_idx}.json").write_text(
                json.dumps(
                    {
                        "attempt_id": clean_attempt,
                        "cohort_nonce": cohort_nonce,
                        "slot_index": s_idx,
                        "error": repr(exc_ev),
                        "ts": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futs_ev = [pool.submit(_eval_slot_worker, sl) for sl in slots]
        evaluated_local = [rid for f in futs_ev for rid in f.result()]

    if is_per_rank:
        for idx in range(total_slots):
            _wait_for_barrier_file(
                barrier_dir / f"RANK_EVAL_DONE_{idx}.json",
                expected_attempt_id=clean_attempt,
                expected_cohort_nonce=cohort_nonce,
                fail_glob_dir=barrier_dir,
                fail_glob_pattern="RANK_EVAL_FAILED_*.json",
                label="per_rank evaluation completion",
            )

    commit_ev = ""
    if is_coordinator:
        try:
            eval_ops = [(f"{STEP3_RESULTS_HF_DIR}/{p.name}", p) for p in sorted(res_dir.glob("*.json"))]
            eval_ops.extend(
                (f"{STEP3_RESULTS_HF_DIR}/p0/{p.name}", p)
                for p in sorted(res_p0_dir.iterdir())
                if p.is_file()
                and (
                    p.name.startswith("metrics_")
                    or p.name.startswith("paired_")
                    or p.name.startswith("p0_eval_gpu_provenance_")
                )
            )
            if eval_ops:
                commit_ev = broker.commit_files_atomic(
                    operations=eval_ops,
                    commit_message=f"[neo-step3] Upload single-card per-pillar P0 + Three-Score + Heldout-1600 ({len(eval_ops)} files)",
                )
            (barrier_dir / "HF_EVAL_COMMITTED.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "commit": commit_ev, "ts": time.time()}),
                encoding="utf-8",
            )
        except Exception as exc_ec:
            (barrier_dir / "HF_EVAL_COMMIT_FAILED.json").write_text(
                json.dumps({"attempt_id": clean_attempt, "cohort_nonce": cohort_nonce, "error": repr(exc_ec)}),
                encoding="utf-8",
            )
            raise
    else:
        _wait_for_barrier_file(
            barrier_dir / "HF_EVAL_COMMITTED.json",
            expected_attempt_id=clean_attempt,
            expected_cohort_nonce=cohort_nonce,
            fail_glob_dir=barrier_dir,
            fail_glob_pattern="HF_EVAL_COMMIT_FAILED*.json",
            label="rank-0 evaluation HF commit",
        )

    return {
        "status": "step3_fleet_completed",
        "attempt_id": clean_attempt,
        "trained_runs_local": len(trained_local),
        "evaluated_targets_local": len(set(evaluated_local)),
        "results_hf_commit": commit_ev,
    }


def phase_analyze_step3(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
) -> Dict[str, Any]:
    """Download all Step-3 paired results from one pinned Private HF revision and synthesize contrasts."""
    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    rev = broker.verify_private_repo_and_get_revision()
    rfiles = broker.list_repo_files(revision=rev)
    dl_dir = w_dir / "step3_analysis_pinned"
    dl_dir.mkdir(parents=True, exist_ok=True)

    corp_man_rel = f"{STEP3_CORPORA_HF_DIR}/step3_corpora_manifest.json"
    pinned_mod_rel = f"{STEP3_RESULTS_HF_DIR}/step3_pinned_model_digests.json"
    for req_meta in (corp_man_rel, pinned_mod_rel):
        if req_meta not in rfiles:
            raise RuntimeError(f"Missing mandatory Step-3 pinned provenance manifest on Private HF: {req_meta} @ {rev[:12]}")
    corp_man_doc = json.loads(
        broker.download_private_file(filename=corp_man_rel, revision=rev, cache_dir=dl_dir).read_text(encoding="utf-8")
    )
    corpora_shas = corp_man_doc.get("corpora_sha256") or {}
    pinned_mod_doc = json.loads(
        broker.download_private_file(filename=pinned_mod_rel, revision=rev, cache_dir=dl_dir).read_text(encoding="utf-8")
    )
    alias_w_map = pinned_mod_doc.get("alias_weights_sha256") or {}
    orig_sh_map = pinned_mod_doc.get("orig_p0_spec_hash") or {}

    hq_lp = broker.download_private_file(
        filename=f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_questions.jsonl", revision=rev, cache_dir=dl_dir
    )
    ha_lp = broker.download_private_file(
        filename=f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_answers.jsonl", revision=rev, cache_dir=dl_dir
    )
    exp_q_sha = hashlib.sha256(hq_lp.read_bytes()).hexdigest()
    exp_a_sha = hashlib.sha256(ha_lp.read_bytes()).hexdigest()
    if corpora_shas.get("math_heldout_1600_questions.jsonl") != exp_q_sha or corpora_shas.get("math_heldout_1600_answers.jsonl") != exp_a_sha:
        raise RuntimeError("Remote Heldout-1600 SHA-256 mismatch against step3_corpora_manifest.json!")
    ha_rows = [json.loads(ln) for ln in ha_lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    exp_gold_sha = compute_heldout1600_normalized_gold_map_sha256(ha_rows)

    specs = build_step3_specs()
    pinned_prov_by_run: Dict[str, Dict[str, str]] = {}
    for pil in STEP3_PILLARS:
        stu_w = _assert_64hex(alias_w_map.get(pil.student_local_alias), f"alias_weights_sha256[{pil.student_local_alias}]")
        tea_w = _assert_64hex(alias_w_map.get(pil.teacher_local_alias), f"alias_weights_sha256[{pil.teacher_local_alias}]")
        orig_sh = _assert_spec_hash16(orig_sh_map.get(pil.orig_run_id), f"orig_p0_spec_hash[{pil.orig_run_id}]")
        pinned_prov_by_run[pil.orig_run_id] = {
            "expected_spec_hash": orig_sh,
            "expected_p0_source_weights_sha256": stu_w,
            "expected_audit_weights_sha256": stu_w,
        }
        pinned_prov_by_run[pil.teacher_audit_run_id] = {
            "expected_audit_weights_sha256": tea_w,
        }

    for sp in specs:
        rel_td = f"{STEP3_RUNS_HF_DIR}/{sp.run_id}/TRAIN_DONE.json"
        rel_bd = f"{STEP3_RUNS_HF_DIR}/{sp.run_id}/step3_bundle_digests.json"
        for req_r in (rel_td, rel_bd):
            if req_r not in rfiles:
                raise RuntimeError(f"Missing mandatory Step-3 training provenance file on Private HF: {req_r} @ {rev[:12]}")
        td_doc = json.loads(broker.download_private_file(filename=rel_td, revision=rev, cache_dir=dl_dir).read_text(encoding="utf-8"))
        bd_doc = json.loads(broker.download_private_file(filename=rel_bd, revision=rev, cache_dir=dl_dir).read_text(encoding="utf-8"))
        if int(td_doc.get("completed_steps", 0)) != int(sp.max_steps or 625):
            raise RuntimeError(f"Remote TRAIN_DONE completed_steps != {sp.max_steps} for {sp.run_id}!")
        exp_ds_fn = f"{sp.dataset_tag}.jsonl"
        exp_pr_fn = f"{sp.probe_tag}.jsonl"
        man_ds_sha = _assert_64hex(corpora_shas.get(exp_ds_fn), f"step3_corpora_manifest[{exp_ds_fn!r}]")
        man_pr_sha = _assert_64hex(corpora_shas.get(exp_pr_fn), f"step3_corpora_manifest[{exp_pr_fn!r}]")
        td_ds_sha = _assert_64hex(td_doc.get("dataset_sha256"), f"TRAIN_DONE[{sp.run_id}].dataset_sha256")
        td_pr_sha = _assert_64hex(td_doc.get("probe_sha256"), f"TRAIN_DONE[{sp.run_id}].probe_sha256")
        bd_ds_sha = _assert_64hex(bd_doc.get("dataset_sha256"), f"step3_bundle_digests[{sp.run_id}].dataset_sha256")
        bd_pr_sha = _assert_64hex(bd_doc.get("probe_sha256"), f"step3_bundle_digests[{sp.run_id}].probe_sha256")
        if td_ds_sha != man_ds_sha or bd_ds_sha != man_ds_sha or td_pr_sha != man_pr_sha or bd_pr_sha != man_pr_sha:
            raise RuntimeError(f"Remote TRAIN_DONE / bundle_digests dataset or probe SHA mismatch on {sp.run_id} (`Astra R5-P1`)!")
        td_sh = _assert_spec_hash16(_extract_train_done_spec_hash(td_doc), f"TRAIN_DONE[{sp.run_id}].provenance.spec_hash")
        bd_sh = _assert_spec_hash16(bd_doc.get("spec_hash"), f"step3_bundle_digests[{sp.run_id}].spec_hash")
        td_fw = _assert_64hex(td_doc.get("weights_sha256"), f"TRAIN_DONE[{sp.run_id}].weights_sha256")
        bd_fw = _assert_64hex(bd_doc.get("adapter_file_weights_sha256"), f"step3_bundle_digests[{sp.run_id}].adapter_file_weights_sha256")
        bd_dw = _assert_64hex(bd_doc.get("bundle_dir_weights_sha256"), f"step3_bundle_digests[{sp.run_id}].bundle_dir_weights_sha256")
        if td_sh != bd_sh or td_fw != bd_fw:
            raise RuntimeError(f"TRAIN_DONE vs step3_bundle_digests contradiction on {sp.run_id}!")
        pinned_prov_by_run[sp.run_id] = {
            "expected_spec_hash": td_sh,
            "expected_p0_source_weights_sha256": td_fw,
            "expected_audit_weights_sha256": bd_dw,
        }
    audit_by_run: Dict[str, Dict[str, Any]] = {}
    held_by_run: Dict[str, Dict[str, Any]] = {}
    gsm_by_run: Dict[str, Any] = {}
    p0_by_run: Dict[str, Dict[str, Any]] = {}
    p0_paired_by_run: Dict[str, Dict[str, Dict[str, float]]] = {}
    p0_eval_prov_by_run: Dict[str, Dict[str, Any]] = {}

    student_ids = {pil.orig_run_id for pil in STEP3_PILLARS} | {sp.run_id for sp in specs}
    teacher_ids = {pil.teacher_audit_run_id for pil in STEP3_PILLARS}

    for rid in sorted(student_ids | teacher_ids):
        for kind, target_dict in (
            (f"audit_metrics_{rid}.json", audit_by_run),
            (f"audit_heldout1600_paired_{rid}.json", held_by_run),
            (f"audit_gsm8k_paired_{rid}.json", gsm_by_run),
        ):
            rel = f"{STEP3_RESULTS_HF_DIR}/{kind}"
            if rel not in rfiles:
                raise RuntimeError(f"Missing mandatory Step-3 artifact on Private HF: {rel} @ {rev[:12]}")
            lp = broker.download_private_file(filename=rel, revision=rev, cache_dir=dl_dir)
            target_dict[rid] = json.loads(lp.read_text(encoding="utf-8"))

    for rid in sorted(student_ids):
        rel_m = f"{STEP3_RESULTS_HF_DIR}/p0/metrics_{rid}.json"
        rel_prov = f"{STEP3_RESULTS_HF_DIR}/p0/p0_eval_gpu_provenance_{rid}.json"
        for req_rel in (rel_m, rel_prov):
            if req_rel not in rfiles:
                raise RuntimeError(f"Missing mandatory Step-3 P0 artifact on Private HF: {req_rel} @ {rev[:12]}")
        lp_m = broker.download_private_file(filename=rel_m, revision=rev, cache_dir=dl_dir)
        m_bytes = lp_m.read_bytes()
        p0_by_run[rid] = json.loads(m_bytes.decode("utf-8"))
        lp_prov = broker.download_private_file(filename=rel_prov, revision=rev, cache_dir=dl_dir)
        prov_doc = json.loads(lp_prov.read_text(encoding="utf-8"))
        p0_eval_prov_by_run[rid] = prov_doc

        paired_candidates = [
            f"{STEP3_RESULTS_HF_DIR}/p0/paired_{rid}{ext}" for ext in (".jsonl.zst", ".jsonl.gz", ".jsonl")
            if f"{STEP3_RESULTS_HF_DIR}/p0/paired_{rid}{ext}" in rfiles
        ]
        if len(paired_candidates) != 1:
            raise RuntimeError(f"Expected exactly 1 remote P0 paired archive for {rid}, found {paired_candidates}!")
        lp_pr = broker.download_private_file(filename=paired_candidates[0], revision=rev, cache_dir=dl_dir)
        pr_bytes = lp_pr.read_bytes()
        if str(prov_doc.get("metrics_sha256") or "") != hashlib.sha256(m_bytes).hexdigest():
            raise RuntimeError(f"Remote P0 provenance metrics_sha256 mismatch on {rid}!")
        if str(prov_doc.get("paired_sha256") or "") != hashlib.sha256(pr_bytes).hexdigest():
            raise RuntimeError(f"Remote P0 provenance paired_sha256 mismatch on {rid}!")
        p0_paired_by_run[rid] = load_p0_paired_archive_records(lp_pr)

    report = analyze_step3_paired_contrasts(
        specs=specs,
        audit_metrics_by_run=audit_by_run,
        heldout_paired_by_run=held_by_run,
        gsm8k_paired_by_run=gsm_by_run,
        p0_metrics_by_run=p0_by_run,
        p0_paired_by_run=p0_paired_by_run,
        p0_eval_provenance_by_run=p0_eval_prov_by_run,
        pinned_provenance_by_run=pinned_prov_by_run,
        expected_heldout_q_sha=exp_q_sha,
        expected_heldout_a_sha=exp_a_sha,
        expected_heldout_gold_sha=exp_gold_sha,
    )
    report["pinned_hf_revision"] = rev
    out_p = w_dir / "STEP3_CONFIRMATORY_SYNTHESIS_REPORT.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    broker.commit_files_atomic(
        operations=[(f"{STEP3_RESULTS_HF_DIR}/STEP3_CONFIRMATORY_SYNTHESIS_REPORT.json", out_p)],
        commit_message="[neo-step3] Publish confirmatory multi-scale & cross-family synthesis report",
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Step-3 8xH200 Fleet-v4.2 Large-Scale & Cross-Family Runner")
    p.add_argument(
        "--phase",
        choices=["prepare_step3_assets", "run_step3_fleet", "analyze_step3", "print_plan"],
        default="print_plan",
    )
    p.add_argument("--work_dir", default="/var/tmp/neo_step3_h200")
    p.add_argument("--hf_token_file", default="")
    p.add_argument("--execution_mode", choices=["node_pool", "per_rank"], default="node_pool")
    p.add_argument("--attempt_id", default="")
    p.add_argument("--expected_corpora_manifest_sha256", default="")
    p.add_argument("--probe_unmasked_device_count", type=int, default=None)
    p.add_argument("--_internal_vllm_teacher_worker", action="store_true")
    p.add_argument("--worker_in", default="")
    p.add_argument("--worker_out", default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args._internal_vllm_teacher_worker:
        _internal_vllm_teacher_shard_worker(Path(args.worker_in), Path(args.worker_out))
        return 0

    w_dir = assert_not_dev_shm_path(args.work_dir, "--work_dir")
    if args.phase == "print_plan":
        slots = resolve_fleet_v42_gpu_slots(
            execution_mode=args.execution_mode,
            probed_device_count=args.probe_unmasked_device_count,
        )
        specs = build_step3_specs()
        plan = plan_step3_slot_assignments(specs, slots)
        print(
            json.dumps(
                {
                    "step3_version": EXPECTED_STEP3_VERSION,
                    "total_specs": len(specs),
                    "gamma05_lr": STEP3_GAMMA05_LR,
                    "slots": [asdict(s) for s in slots],
                    "plan": plan,
                },
                indent=2,
            )
        )
        return 0

    tok_file = Path(args.hf_token_file) if args.hf_token_file else (w_dir / ".hf_token_stage2")
    broker = PrivateHfCredentialBroker.from_token_file(tok_file)

    if args.phase == "analyze_step3":
        res = phase_analyze_step3(work_dir=w_dir, broker=broker)
        print(json.dumps({"status": "analyzed", "revision": res["pinned_hf_revision"]}))
        return 0

    slots = resolve_fleet_v42_gpu_slots(
        execution_mode=args.execution_mode,
        probed_device_count=args.probe_unmasked_device_count,
    )
    if args.phase == "prepare_step3_assets":
        res = phase_prepare_step3_assets(
            work_dir=w_dir,
            broker=broker,
            slots=slots,
            execution_mode=args.execution_mode,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.phase == "run_step3_fleet":
        res = phase_run_step3_fleet(
            work_dir=w_dir,
            broker=broker,
            slots=slots,
            attempt_id=args.attempt_id,
            expected_corpora_manifest_sha256=args.expected_corpora_manifest_sha256,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
