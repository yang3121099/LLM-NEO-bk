"""Step-3 Large-Scale (`8B/14B <- 32B`) & Cross-Family (`Llama-3.1-8B`, `OLMo-2-7B`) `Fleet-v4.2` Runner.

Implements the pre-registered post-Step-2 `8xH200` (`141 GiB`) confirmatory extension while preserving
100% byte-for-byte immutability of all 12 `Addendum 3 v2.11` locked files (`eval_harness.py`,
`data_pipeline.py`, `contract_audit_eval.py`, `step2_supervision_matrix.py`, `train_kd.py`, etc.):

1. **`Fleet-v4.2` GPU Slice & `LOCAL_RANK` Governance (`Astra-L` Remediation #1)**:
   - Zero hardcoded physical GPU indices (`[0..7]` or `[2..7]` forbidden).
   - Strictly honors outer `CUDA_VISIBLE_DEVICES` (integer ordinals or `GPU-...`/`MIG-...` UUID tokens).
   - Supports both `per_rank` (`LOCAL_RANK` / `WORLD_SIZE` from `Fleet-v4.2` / `torchrun`, leaving
     `CUDA_VISIBLE_DEVICES` untouched byte-for-byte when 1 GPU is visible per worker) and `node_pool`
     (mapping logical slots `0..N-1` strictly within the outer `CUDA_VISIBLE_DEVICES` subset).
   - Rejects `/dev/shm` paths fail-closed across `work_dir`, `HF_HOME`, and `TMPDIR`.

2. **`Fleet-v4.2` Zero-Trust Credential Isolation (`Astra-L` Remediation #2)**:
   - Private HF credentials live strictly inside `PrivateHfCredentialBroker` in the parent process,
     redacted in `__repr__`/`__str__`, and scrubbed immediately from `os.environ`.
   - Zero `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `GH_TOKEN` propagation into child `vLLM`, `train_kd`,
     `eval_harness`, `evalplus`, or `contract_audit_eval` worker processes (`assert_env_and_cmd_free_of_secret`
     enforced fail-closed before every `subprocess.run`, with `HF_HUB_OFFLINE=1` on pre-staged local aliases).

3. **4-Pillar, 21-Run Multi-Scale & Cross-Family Matrix (`625` Steps, `10,000` Common Prompts, `eff_bsz=16`)**:
   - `P1_QWEN3_8B_FROM_32B`: `Qwen/Qwen3-8B-Base <- Qwen/Qwen3-32B` (`6` runs: `R, T, K_bare, K_chat_r8, K_chat_r64_naive, K_chat_r64_gamma05`)
   - `P2_QWEN3_14B_FROM_32B`: `Qwen/Qwen3-14B-Base <- Qwen/Qwen3-32B` (`5` runs: `R, T, K_bare, K_chat_r8, K_chat_r64_gamma05`)
   - `P3_LLAMA31_8B`: `meta-llama/Llama-3.1-8B <- meta-llama/Llama-3.1-8B-Instruct` (`5` runs: Split-EOS `<|eot_id|> 128009` vs `<|end_of_text|> 128001`)
   - `P4_OLMO2_7B`: `allenai/OLMo-2-1124-7B <- allenai/OLMo-2-1124-7B-Instruct` (`5` runs: Shared-EOS `100257` pure prefix-conditioning control)
   - Enforces **Single-Card Per-Pillar Paired Evaluation Parity** (`gpu_uuid` verified identical across
     `Orig` and all trained arms within each Pillar).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from .contract_audit_eval import (
    export_peft_adapter_dir_from_bundle,
    load_benchmark_suites_from_hf,
    resolve_model_eos_id_set,
    verify_frozen_stage2_files_untouched,
)
from .data_pipeline import DEFAULT_SEED_SOURCES, _canonical_hash, verify_zero_benchmark_contamination
from .eval_harness import compute_model_dir_weights_sha256, paired_bootstrap_diff
from .orchestrator import ExperimentSpec, _canonical_dedup_key, _lr_tag, compute_spec_hash
from .scaling import compute_amplitude_matched_lr
from .step2_supervision_matrix import (
    FROZEN_TEACHER_DECODING_CONFIG,
    STEP2_LEARNING_RATE,
    STEP2_LORA_RANK,
    STEP2_REQUIRED_EXAMPLES,
    STEP2_TARGET_STEPS,
    enforce_exact_joint_valid_pair_count,
    filter_benchmark_contaminated_pairs,
    holm_bonferroni_adjust,
)
from .train_kd import merge_saved_bundle_to_export_dir, tokenize_and_validate_sft_examples

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STEP3_VERSION = "step3_8xh200_fleet_v42_v1.0_locked"
PRIVATE_HF_REPO = "yang31210999/gemini-icml2027-ops"
PRIVATE_HF_SUBDIR = "llm_neo_stage2_2027"
STEP2_CORPORA_HF_DIR = f"{PRIVATE_HF_SUBDIR}/step2_corpora"
STEP3_HF_ROOT = f"{PRIVATE_HF_SUBDIR}/step3_h200_scale_crossfamily_v1"
STEP3_CORPORA_HF_DIR = f"{STEP3_HF_ROOT}/corpora"
STEP3_RUNS_HF_DIR = f"{STEP3_HF_ROOT}/runs"
STEP3_RESULTS_HF_DIR = f"{STEP3_HF_ROOT}/results"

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
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "WANDB_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

_VALID_CVD_TOKEN_RE = re.compile(r"^(?:[0-9]+|(?:GPU|MIG)-[A-Za-z0-9-]+)$")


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
        # Alias includes `-Instruct` so locked `contract_audit_eval.resolve_model_eos_id_set`
        # resolves Qwen3 Chat Teacher EOS `{151643, 151645}` cleanly with zero edits to locked files.
        teacher_local_alias="Qwen__Qwen3-32B-Instruct",
        orig_run_id="s3_orig_qwen3_8b_base",
        teacher_audit_run_id="s3_teacher_qwen3_32b_instruct",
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
        teacher_audit_run_id="s3_teacher_qwen3_32b_instruct",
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
        teacher_audit_run_id="s3_teacher_llama31_8b_instruct",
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
        teacher_audit_run_id="s3_teacher_olmo2_7b_instruct",
        source_r_dataset_tag="olmo2_step2_source_r",
        teacher_t_dataset_tag="olmo2_step2_teacher_t",
        probe_tag="olmo2_probe",
        per_device_batch_size=4,
        grad_accum_steps=4,
        include_naive_r64_overshoot_control=False,
    ),
)

PILLARS_BY_ID: Dict[str, Step3PillarConfig] = {p.pillar_id: p for p in STEP3_PILLARS}


# ==============================================================================
# 1. `Fleet-v4.2` Filesystem, GPU Slice (`CUDA_VISIBLE_DEVICES` / `LOCAL_RANK`),
#    and Zero-Trust Credential Broker Guards
# ==============================================================================


def assert_not_dev_shm_path(path: str | Path, label: str) -> Path:
    """Reject `/dev/shm` storage paths fail-closed per workspace and `Fleet-v4.2` policy."""
    raw_p = Path(path)
    resolved_str = str(raw_p.resolve()) if raw_p.exists() else os.path.abspath(str(raw_p))
    for candidate in (str(raw_p), resolved_str):
        norm = candidate.replace("\\", "/")
        if norm == "/dev/shm" or norm.startswith("/dev/shm/") or norm.startswith("/run/shm/"):
            raise ValueError(f"{label} must never reside on /dev/shm (got {path!r} -> {resolved_str!r})!")
    return Path(resolved_str)


def parse_outer_cuda_visible_devices(raw_cvd: Optional[str]) -> List[str]:
    """
    Parse and validate outer `CUDA_VISIBLE_DEVICES` without coercing UUID tokens to integers
    or hardcoding physical device numbers.
    """
    if raw_cvd is None or not str(raw_cvd).strip():
        raise ValueError(
            "Fleet-v4.2 requires explicit non-empty outer `CUDA_VISIBLE_DEVICES` "
            "(or explicit `--probe_unmasked_device_count` on dedicated bare-metal nodes)."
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
                "expected non-negative ordinal or GPU-/MIG- UUID."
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
      - Never hardcodes physical GPU IDs (`[0..7]` / `[2..7]`).
      - In `per_rank` mode (`LOCAL_RANK`, `WORLD_SIZE`), returns the single `LogicalGpuSlot` owned
        by this rank; if `len(visible_tokens) == 1`, `preserve_outer_cvd_untouched=True` leaves
        `CUDA_VISIBLE_DEVICES` completely untouched byte-for-byte.
      - In `node_pool` mode, returns `len(visible_tokens)` logical slots (`0..N-1`), each bound
        strictly to `visible_tokens[slot_idx]`.
    """
    src_env = dict(os.environ if env is None else env)
    raw_cvd = src_env.get("CUDA_VISIBLE_DEVICES")
    if (raw_cvd is None or not raw_cvd.strip()) and probed_device_count is not None:
        if int(probed_device_count) <= 0:
            raise ValueError(f"probed_device_count must be >= 1, got {probed_device_count!r}")
        visible_tokens = [str(i) for i in range(int(probed_device_count))]
        outer_raw = ",".join(visible_tokens)
    else:
        visible_tokens = parse_outer_cuda_visible_devices(raw_cvd)
        outer_raw = str(raw_cvd).strip()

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


def scrub_process_secret_env(target_env: Optional[Dict[str, str]] = None) -> List[str]:
    """Remove all secret/token environment keys in-place and return removed key names."""
    env_obj = os.environ if target_env is None else target_env
    removed: List[str] = []
    for k in list(env_obj.keys()):
        if k in SECRET_ENV_KEYS or k.upper().endswith(("_API_KEY", "_AUTH_TOKEN", "_SECRET_KEY")):
            env_obj.pop(k, None)
            removed.append(k)
    return sorted(removed)


class PrivateHfCredentialBroker:
    """
    Parent-only Private HuggingFace credential broker (`Fleet-v4.2` Zero-Trust Isolation).

    Never exports `HF_TOKEN` to `os.environ` or child subprocesses, redacts string representations,
    verifies `private=True` on `PRIVATE_HF_REPO` fail-closed, and validates child `(env, cmd)` before spawn.
    """

    __slots__ = ("_secret_token", "_repo_id")

    def __init__(self, token_value: str, *, repo_id: str = PRIVATE_HF_REPO, scrub_os_env: bool = True) -> None:
        tok = str(token_value or "").strip()
        if len(tok) < 8 or any(ch.isspace() for ch in tok):
            raise ValueError("Invalid or empty HuggingFace credential supplied to PrivateHfCredentialBroker!")
        self._secret_token = tok
        self._repo_id = str(repo_id)
        if scrub_os_env:
            scrub_process_secret_env()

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

    def assert_env_and_cmd_free_of_secret(self, env: Mapping[str, str], cmd: Sequence[str]) -> None:
        """Fail closed if any secret key or secret token value leaks into child `env` or `cmd`."""
        for k, v in env.items():
            if k in SECRET_ENV_KEYS:
                raise RuntimeError(f"Security violation: forbidden secret env key {k!r} present in worker env!")
            if self._secret_token in str(v):
                raise RuntimeError(f"Security violation: raw HF credential value leaked into worker env[{k!r}]!")
        for idx, arg in enumerate(cmd):
            if self._secret_token in str(arg):
                raise RuntimeError(f"Security violation: raw HF credential value leaked into worker argv[{idx}]!")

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
        """Download a public/gated model snapshot in-process and expose a deterministic local directory alias."""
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
        if alias_dir.is_symlink() or alias_dir.exists():
            if alias_dir.is_symlink():
                alias_dir.unlink()
            else:
                shutil.rmtree(alias_dir)
        alias_dir.symlink_to(snap_p, target_is_directory=True)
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
      - Strips all `SECRET_ENV_KEYS` and `*_(API_KEY|AUTH_TOKEN|SECRET_KEY)`.
      - Preserves `CUDA_VISIBLE_DEVICES` byte-for-byte when `slot.preserve_outer_cvd_untouched` is True;
        otherwise narrows strictly to `slot.assigned_cvd_token` (verified member of `slot.outer_cvd_raw`).
      - Binds single-GPU child worker logical rank `LOCAL_RANK=0, RANK=0, WORLD_SIZE=1`.
    """
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    hf_home = assert_not_dev_shm_path(w_dir / "hf_cache", "HF_HOME")
    tmp_dir = assert_not_dev_shm_path(w_dir / "tmp", "TMPDIR")

    outer_tokens = set(parse_outer_cuda_visible_devices(slot.outer_cvd_raw))
    if slot.assigned_cvd_token not in outer_tokens:
        raise ValueError(
            f"Slot {slot.slot_index} assigned_cvd_token={slot.assigned_cvd_token!r} escapes "
            f"outer CUDA_VISIBLE_DEVICES={slot.outer_cvd_raw!r}!"
        )

    env: Dict[str, str] = dict(os.environ if base_env is None else base_env)
    scrub_process_secret_env(env)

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
            "HF_HOME": str(hf_home),
            "TMPDIR": str(tmp_dir),
            "TORCH_COMPILE_DISABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ENABLE_V1_MULTIPROCESSING": str(vllm_v1_multiprocessing),
            "NEO_ORCH_VLLM_UTIL": str(orch_vllm_util),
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

    if extra_env:
        for k, v in extra_env.items():
            if k in SECRET_ENV_KEYS:
                raise ValueError(f"Refusing to inject secret key {k!r} via extra_env!")
            env[str(k)] = str(v)

    if broker is not None:
        broker.assert_env_and_cmd_free_of_secret(env, ())
    return env


# ==============================================================================
# 2. Pre-Registration SHA-256 Lock Verification (12 Inherited + Step-3 Module)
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


# ==============================================================================
# 3. Declarative 21-Run Step-3 Registry & Per-Pillar Single-Card Schedule
# ==============================================================================


def build_step3_specs(
    *,
    local_models_root: Optional[Path] = None,
    seed: int = STEP3_SEED,
    max_steps: int = STEP2_TARGET_STEPS,
) -> List[ExperimentSpec]:
    """
    Build the exact 21-run Step-3 specification list (`625` steps, `eff_bsz=16`, `cutoff_len=4096`):
      - `P1_QWEN3_8B_FROM_32B`: 6 runs (`armR, armT, armKbare, armKchat_r8, armKchat_r64_naive, armKchat_r64_gamma05`)
      - `P2_QWEN3_14B_FROM_32B`: 5 runs (`armR, armT, armKbare, armKchat_r8, armKchat_r64_gamma05`)
      - `P3_LLAMA31_8B`: 5 runs (`armR, armT, armKbare, armKchat_r8, armKchat_r64_gamma05`)
      - `P4_OLMO2_7B`: 5 runs (`armR, armT, armKbare, armKchat_r8, armKchat_r64_gamma05`)
    """
    lr_r8_s = _lr_tag(STEP2_LEARNING_RATE)
    lr_g05_s = _lr_tag(round(STEP3_GAMMA05_LR, 8))
    specs: List[ExperimentSpec] = []
    seen_ids: Set[str] = set()
    seen_keys: Dict[Tuple[object, ...], str] = {}

    def _resolve_model_ref(repo_id: str, alias: str) -> str:
        if local_models_root is not None:
            return str((local_models_root / alias).resolve())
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
    Assign the 21 training jobs load-balanced across `total_slots` (works identically in `node_pool`
    where `len(slots) == total_slots` AND in `per_rank` where `len(slots) == 1` with `slot.total_slots == WORLD_SIZE`),
    while assigning each Pillar's ENTIRE paired evaluation cohort (`Orig` + all Pillar students + Teacher)
    to ONE dedicated `eval_slot = pillar_index % total_slots` for unconfounded single-card paired parity.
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


def verify_pillar_single_gpu_parity(
    pillar_id: str,
    audit_docs_by_run_id: Mapping[str, Mapping[str, Any]],
) -> str:
    """
    Fail closed unless every evaluated model in `pillar_id` (`Orig` + all trained arms)
    executed on the EXACT SAME physical GPU UUID (`hardware_and_stack.gpus[0].uuid`).
    """
    if not audit_docs_by_run_id:
        raise RuntimeError(f"{pillar_id}: empty audit_docs_by_run_id!")
    observed_uuids: Dict[str, str] = {}
    for rid, doc in sorted(audit_docs_by_run_id.items()):
        hw = doc.get("hardware_and_stack") if isinstance(doc, Mapping) else None
        gpus = hw.get("gpus") if isinstance(hw, Mapping) else None
        if not isinstance(gpus, list) or len(gpus) != 1 or not isinstance(gpus[0], Mapping):
            raise RuntimeError(f"{pillar_id} ({rid}): expected exactly 1 visible GPU in hardware_and_stack, got {gpus!r}")
        u = str(gpus[0].get("uuid") or "").strip()
        if not u or u.lower() == "unknown":
            raise RuntimeError(f"{pillar_id} ({rid}): missing or unknown physical GPU UUID in audit report!")
        observed_uuids[rid] = u
    uniq = sorted(set(observed_uuids.values()))
    if len(uniq) != 1:
        raise RuntimeError(
            f"{pillar_id}: single-card evaluation parity violated across paired arms! Observed GPU UUIDs: {observed_uuids}"
        )
    return uniq[0]


# ==============================================================================
# 4. Pre-Registered Paired Bootstrap & Holm-Bonferroni Confirmatory Synthesis
# ==============================================================================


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


def analyze_step3_paired_contrasts(
    *,
    specs: Sequence[ExperimentSpec],
    audit_metrics_by_run: Mapping[str, Mapping[str, Any]],
    heldout_paired_by_run: Mapping[str, Mapping[str, Any]],
    gsm8k_paired_by_run: Mapping[str, Mapping[str, Any]],
    p0_metrics_by_run: Optional[Mapping[str, Mapping[str, Any]]] = None,
    expected_heldout_q_sha: Optional[str] = None,
    expected_heldout_a_sha: Optional[str] = None,
    expected_heldout_gold_sha: Optional[str] = None,
    n_boot: int = 10000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """
    Compute pre-registered paired bootstrap (`B=10,000`) differences, 95% CIs, and within-family
    Holm-Bonferroni adjusted p-values across all 4 Pillars (`Orig` always Row 1 in pillar tables):
      - `C1_T_minus_R`: Trajectory Transfer (`MATH-Heldout-1600` contract-fair & `GSM8K` first-answer)
      - `C2_Kchat_minus_Kbare`: Interface-Contract Alignment (`GSM8K` self-terminated accuracy & natural EOS rate;
        contrasting Split-EOS `[P1, P2, P3]` vs Shared-EOS `[P4 OLMo-2-7B]`)
      - `C3_Kchat_minus_T`: Soft-Logit Gain Beyond Hard Trajectory (`MATH-Heldout-1600` contract-fair)
      - `C4_r64_gamma05_minus_r8`: Rank-LR `1/sqrt(r)` Capability Frontier (`MATH-Heldout-1600` contract-fair)
    """
    pillar_reports: Dict[str, Any] = {}
    primary_pvals: Dict[str, float] = {}

    for pil in STEP3_PILLARS:
        pid = pil.pillar_id
        arms = _extract_arm_lookup_for_pillar(pid, specs)
        cohort_ids = [pil.orig_run_id] + list(arms.values())
        cohort_audits = {rid: audit_metrics_by_run[rid] for rid in cohort_ids}
        gpu_uuid = verify_pillar_single_gpu_parity(pid, cohort_audits)

        for rid_chk in cohort_ids:
            h_doc = heldout_paired_by_run[rid_chk]
            if expected_heldout_q_sha and str(h_doc.get("questions_sha256") or "") != expected_heldout_q_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout questions_sha256 mismatch!")
            if expected_heldout_a_sha and str(h_doc.get("answers_sha256") or "") != expected_heldout_a_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout answers_sha256 mismatch!")
            if expected_heldout_gold_sha and str(h_doc.get("gold_map_sha256") or "") != expected_heldout_gold_sha:
                raise RuntimeError(f"{pid} ({rid_chk}): Heldout gold_map_sha256 mismatch!")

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
                gsm8k_paired_by_run[arms[arm_hi]],
                gsm8k_paired_by_run[arms[arm_lo]],
                ids_key="ids",
                scores_key="self_terminated_correct",
                expected_count=1319,
                ctx=f"{pid} GSM8K self_terminated {arm_hi} vs {arm_lo}",
            )
            return paired_bootstrap_diff(va, vb, num_resamples=n_boot, seed=seed + salt)

        c1 = _held_boot("T", "R", pil.pillar_index * 100 + 1)
        c2_gsm = _gsm_self_term_boot("K_chat_r8", "K_bare", pil.pillar_index * 100 + 2)
        c3 = _held_boot("K_chat_r8", "T", pil.pillar_index * 100 + 3)
        c4 = _held_boot("K_chat_r64_gamma05", "K_chat_r8", pil.pillar_index * 100 + 4)

        primary_pvals[f"{pid}::C1_T_minus_R_heldout1600"] = float(c1["p_value"])
        primary_pvals[f"{pid}::C2_Kchat_minus_Kbare_gsm8k_self_term"] = float(c2_gsm["p_value"])

        table_rows: List[Dict[str, Any]] = []
        ordered_rows = [("Orig", pil.orig_run_id)] + [(k, v) for k, v in arms.items()]
        for row_idx, (arm_label, rid) in enumerate(ordered_rows, start=1):
            am = audit_metrics_by_run[rid]
            gates = am.get("gates") or {}
            g_gsm = gates.get("gsm8k_termination_1b") or {}
            g_mh = (gates.get("math_heldout_1600") or {}).get("contract_fair_concise_boxed_eos_only") or {}
            p0_doc = (p0_metrics_by_run or {}).get(rid) or {}
            table_rows.append(
                {
                    "row": row_idx,
                    "arm": arm_label,
                    "run_id": rid,
                    "p0_core6_macro": p0_doc.get("core6_macro_accuracy", p0_doc.get("macro_accuracy")),
                    "heldout1600_contract_fair_acc": g_mh.get("first_answer_accuracy"),
                    "gsm8k_first_answer_acc": g_gsm.get("first_answer_accuracy"),
                    "gsm8k_self_terminated_acc": g_gsm.get("self_terminated_accuracy"),
                    "gsm8k_natural_eos_before_delim": g_gsm.get("natural_eos_before_delimiter_rate"),
                }
            )

        contrasts_out: Dict[str, Any] = {
            "C1_T_minus_R_heldout1600": c1,
            "C2_Kchat_minus_Kbare_gsm8k_self_terminated": c2_gsm,
            "C3_Kchat_minus_T_heldout1600": c3,
            "C4_r64_gamma05_minus_r8_heldout1600": c4,
        }
        if "K_chat_r64_naive" in arms:
            contrasts_out["C4b_r64_gamma05_minus_r64_naive_heldout1600"] = _held_boot(
                "K_chat_r64_gamma05", "K_chat_r64_naive", pil.pillar_index * 100 + 5
            )

        pillar_reports[pid] = {
            "pillar_id": pid,
            "family_kind": pil.family_kind,
            "student_repo_id": pil.student_repo_id,
            "teacher_repo_id": pil.teacher_repo_id,
            "verified_single_eval_gpu_uuid": gpu_uuid,
            "rows_orig_first": table_rows,
            "contrasts": contrasts_out,
        }

    holm_adj = holm_bonferroni_adjust(primary_pvals)
    return {
        "step3_version": EXPECTED_STEP3_VERSION,
        "pillars": pillar_reports,
        "holm_adjusted_primary_p_values": holm_adj,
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
    """Pre-warm all 7 model aliases + Core-6 benchmark caches before launching offline workers."""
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

    # Pre-cache public Core-6 benchmark datasets with zero HF_TOKEN in child env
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

    for k in SECRET_ENV_KEYS:
        if k in os.environ:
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


def phase_prepare_step3_assets(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slots: Sequence[LogicalGpuSlot],
) -> Dict[str, Any]:
    """
    Prepare and freeze `Qwen3-32B` and `Llama-3.1-8B-Instruct` 10,000-row paired `R/T` corpora
    (and verify pre-frozen `OLMo-2-7B` `R/T` corpora) across all visible `Fleet-v4.2` GPU slots.
    """
    from transformers import AutoTokenizer

    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    local_models = stage_step3_local_models_and_benchmarks(work_dir=w_dir, broker=broker, slot0=slots[0])

    rev = broker.verify_private_repo_and_get_revision()
    rfiles = broker.list_repo_files(revision=rev)
    corp_dir = w_dir / "step3_corpora"
    dl_cache = w_dir / "tmp" / "_hf_dl"
    corp_dir.mkdir(parents=True, exist_ok=True)

    # Pull frozen Step-2 common-prompt source R, OLMo R/T, probes, and MATH-Heldout-1600
    pinned_pulls = {
        f"{STEP2_CORPORA_HF_DIR}/qwen_r.jsonl": corp_dir / "base_common_r.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/olmo_r.jsonl": corp_dir / "olmo2_step2_source_r.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/olmo_t.jsonl": corp_dir / "olmo2_step2_teacher_t.jsonl",
        f"{PRIVATE_HF_SUBDIR}/data_cache/qwen3_probe.jsonl": corp_dir / "qwen3_probe.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/olmo_probe.jsonl": corp_dir / "olmo2_probe.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/math_heldout_1600_questions.jsonl": corp_dir / "math_heldout_1600_questions.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/math_heldout_1600_answers.jsonl": corp_dir / "math_heldout_1600_answers.jsonl",
        f"{STEP2_CORPORA_HF_DIR}/math_heldout_1600_manifest.json": corp_dir / "math_heldout_1600_manifest.json",
    }
    for rel_hf, dst_p in pinned_pulls.items():
        if rel_hf not in rfiles:
            raise RuntimeError(f"Missing mandatory pinned Step-2 asset on Private HF: {rel_hf} @ {rev[:12]}")
        src_p = broker.download_private_file(filename=rel_hf, revision=rev, cache_dir=dl_cache)
        shutil.copy2(src_p, dst_p)

    common_r_rows = [json.loads(ln) for ln in (corp_dir / "base_common_r.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_suites = load_benchmark_suites_from_hf(
        names=["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"]
    )

    # Verify pre-frozen OLMo-2-7B 10,000-row paired R/T corpora & 64-item probe survive OLMo-2-1124-7B joint tokenization
    olmo_stu_tok = AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Base"))
    olmo_tea_tok = AutoTokenizer.from_pretrained(str(local_models / "allenai__OLMo-2-1124-7B-Instruct"))
    for olmo_fn in ("olmo2_step2_source_r.jsonl", "olmo2_step2_teacher_t.jsonl", "olmo2_probe.jsonl"):
        o_rows = [json.loads(ln) for ln in (corp_dir / olmo_fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
        exp_o_n = 64 if "probe" in olmo_fn else STEP2_REQUIRED_EXAMPLES
        for align_flag in (False, True):
            o_tok_items, _ = tokenize_and_validate_sft_examples(
                o_rows,
                olmo_stu_tok,
                cutoff_len=4096,
                truncation_policy="drop",
                teacher_tokenizer=olmo_tea_tok,
                teacher_chat_prefix_align=align_flag,
            )
            if len(o_tok_items) != exp_o_n:
                raise RuntimeError(
                    f"Pre-frozen {olmo_fn} failed OLMo-2-1124-7B joint tokenization ({len(o_tok_items)} != {exp_o_n}, align={align_flag})!"
                )

    # Build domain-stratified reserve ground-truth pool (~800 rows) from pinned seed datasets
    # so any long-trajectory (>4096 tok) or response-13gram drops replenish like-for-like to exact 10,000 rows!
    from .step2_supervision_matrix import (
        extract_ground_truth_response_from_hf_row,
        filter_benchmark_contaminated_rows,
        stratify_reserve_prompts_by_domain,
    )
    from .data_pipeline import _extract_prompt_from_hf_row
    from datasets import load_dataset  # type: ignore

    used_ids = {str(r.get("id")) for r in common_r_rows}
    used_prompts = {str(r.get("prompt", "")).strip() for r in common_r_rows}
    raw_res_candidates: List[Dict[str, Any]] = []
    for src in DEFAULT_SEED_SOURCES:
        ds_iter = load_dataset(src.hf_path, src.subset, split=src.split, streaming=True)
        taken_src = 0
        for s_idx, row in enumerate(ds_iter):
            cid = f"{src.name}_{s_idx}"
            if cid in used_ids:
                continue
            p_txt = _extract_prompt_from_hf_row(row)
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

    # Build Llama-3.1 probe from the 64 decontaminated Qwen probe pairs & verify 64/64 joint tokenization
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

        stu_alias = "Qwen__Qwen3-14B-Base" if "qwen3_32b" in tag_prefix else "meta-llama__Llama-3.1-8B-Base"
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
        r_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_r) + "\n", encoding="utf-8")
        t_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_t) + "\n", encoding="utf-8")
        return r_out, t_out, {"decontamination": decon_rep, "joint_tokenization": joint_rep}

    _, _, q32_rep = _generate_teacher_corpus_sharded("Qwen__Qwen3-32B-Instruct", "qwen3_32b_step3")
    _, _, l31_rep = _generate_teacher_corpus_sharded("meta-llama__Llama-3.1-8B-Instruct", "llama31_8b_step3")

    summary = {
        "step3_version": EXPECTED_STEP3_VERSION,
        "source_step2_revision": rev,
        "qwen3_32b_report": q32_rep,
        "llama31_8b_report": l31_rep,
        "corpora_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(corp_dir.glob("*.json*"))
        },
    }
    sum_p = corp_dir / "step3_corpora_manifest.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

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


def phase_run_step3_fleet(
    *,
    work_dir: Path,
    broker: PrivateHfCredentialBroker,
    slots: Sequence[LogicalGpuSlot],
) -> Dict[str, Any]:
    """
    Execute the 21 Step-3 training runs across `slots` in parallel, archive all verified bundles
    to Private HF, and run unconfounded single-card paired evaluations per Pillar.
    """
    verify_step3_preregistration_binding()
    w_dir = assert_not_dev_shm_path(work_dir, "work_dir")
    local_models = stage_step3_local_models_and_benchmarks(work_dir=w_dir, broker=broker, slot0=slots[0])

    corp_dir = w_dir / "step3_corpora"
    if not (corp_dir / "step3_corpora_manifest.json").is_file():
        rev = broker.verify_private_repo_and_get_revision()
        rfiles = broker.list_repo_files(revision=rev)
        corp_dir.mkdir(parents=True, exist_ok=True)
        for rel in sorted(f for f in rfiles if f.startswith(f"{STEP3_CORPORA_HF_DIR}/")):
            src = broker.download_private_file(filename=rel, revision=rev, cache_dir=w_dir / "tmp" / "_hf_dl")
            shutil.copy2(src, corp_dir / Path(rel).name)

    specs = build_step3_specs(local_models_root=local_models)
    specs_by_id = {sp.run_id: sp for sp in specs}
    total_slots = slots[0].total_slots
    is_per_rank = (len(slots) == 1) and (total_slots > 1)
    plan = plan_step3_slot_assignments(specs, total_slots)
    runs_dir = w_dir / "runs_step3"
    res_dir = w_dir / "results_step3"
    res_p0_dir = w_dir / "results_step3_p0"
    barrier_dir = w_dir / "barriers_step3"
    for d in (runs_dir, res_dir, res_p0_dir, barrier_dir):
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

    # 1. Parallel Training Across All Visible Slots (`node_pool` threads OR `per_rank` independent rank workers)
    def _train_slot_worker(slot: LogicalGpuSlot) -> List[str]:
        s_idx = slot.slot_index
        done_ids: List[str] = []
        try:
            for rid in plan["train_queues"][s_idx]:
                sp = specs_by_id[rid]
                pil = PILLARS_BY_ID[sp.batch_group]
                rdir = runs_dir / rid
                td_p = rdir / "TRAIN_DONE.json"
                w_p = rdir / "adapter_weights.safetensors"
                if td_p.is_file() and w_p.is_file():
                    td_doc = json.loads(td_p.read_text(encoding="utf-8"))
                    if int(td_doc.get("completed_steps", 0)) == int(sp.max_steps or 625):
                        done_ids.append(rid)
                        continue
                ds_p = dataset_file_map[sp.dataset_tag]
                pr_p = probe_file_map[sp.probe_tag]
                env_tr = build_sanitized_worker_env(
                    work_dir=w_dir,
                    slot=slot,
                    offline=True,
                    vllm_v1_multiprocessing="1",
                    broker=broker,
                    extra_env={
                        "NEO_EXPECTED_DATASET_SHA256": hashlib.sha256(ds_p.read_bytes()).hexdigest(),
                        "NEO_EXPECTED_PROBE_SHA256": hashlib.sha256(pr_p.read_bytes()).hexdigest(),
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
                exp_w = str(td_doc.get("weights_sha256") or "")
                if exp_w and exp_w != w_sha:
                    raise RuntimeError(f"Post-train weights_sha256 mismatch on {rid}: {w_sha} != {exp_w}")
                (rdir / "resume_state.pt").unlink(missing_ok=True)
                done_ids.append(rid)
            (barrier_dir / f"RANK_TRAIN_DONE_{s_idx}.json").write_text(
                json.dumps({"slot_index": s_idx, "done_ids": done_ids, "ts": time.time()}), encoding="utf-8"
            )
            return done_ids
        except Exception as exc_tr:
            (barrier_dir / f"RANK_TRAIN_FAILED_{s_idx}.json").write_text(
                json.dumps({"slot_index": s_idx, "error": repr(exc_tr), "ts": time.time()}), encoding="utf-8"
            )
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futs = [pool.submit(_train_slot_worker, sl) for sl in slots]
        trained_all = [rid for f in futs for rid in f.result()]

    if is_per_rank:
        t_wait0 = time.time()
        while True:
            fails = list(barrier_dir.glob("RANK_TRAIN_FAILED_*.json"))
            if fails:
                raise RuntimeError(f"Aborting per_rank barrier due to peer rank failure: {fails[0].read_text(encoding='utf-8')}")
            if all((barrier_dir / f"RANK_TRAIN_DONE_{idx}.json").is_file() for idx in range(total_slots)):
                break
            if time.time() - t_wait0 > 14400.0:
                raise TimeoutError("Timed out waiting at Step-3 per_rank training barrier!")
            time.sleep(5.0)

    # Archive trained bundles owned by `slots` atomically to Private HF before evaluation
    train_upload_ops: List[Tuple[str, Path]] = []
    for rid in sorted(trained_all):
        rdir = runs_dir / rid
        for fn in ("adapter_weights.safetensors", "adapter_meta.json", "train_manifest.json", "TRAIN_DONE.json", "probe_trace.jsonl", "dataset_integrity.json", "training_gpu_provenance.json"):
            fp = rdir / fn
            if fp.is_file():
                train_upload_ops.append((f"{STEP3_RUNS_HF_DIR}/{rid}/{fn}", fp))
    if train_upload_ops:
        broker.commit_files_atomic(
            operations=train_upload_ops,
            commit_message=f"[neo-step3] Archive {len(trained_all)} trained bundles ({len(train_upload_ops)} files)",
        )

    # 2. Single-Card Per-Pillar Paired Evaluation (`eval_slot = pillar_index % total_slots`)
    pillars_for_slot: Dict[int, List[Step3PillarConfig]] = {i: [] for i in range(total_slots)}
    for pil in STEP3_PILLARS:
        pillars_for_slot[plan["pillar_eval_slots"][pil.pillar_id]].append(pil)

    def _eval_one_p0_subprocess(
        *,
        slot: LogicalGpuSlot,
        spec_obj: ExperimentSpec,
        dataset_jsonl: Optional[Path],
        probe_jsonl: Optional[Path],
        is_orig_eval_only: bool,
    ) -> None:
        if (res_p0_dir / f"metrics_{spec_obj.run_id}.json").is_file():
            return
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
                "dataset_jsonl": str(dataset_jsonl) if dataset_jsonl else None,
                "probe_jsonl": str(probe_jsonl) if probe_jsonl else None,
                "is_orig": bool(is_orig_eval_only),
            }
        )
        code = (
            "import json, sys; "
            "from neo_modern.orchestrator import ExperimentSpec, run_single_experiment; "
            "kw = json.loads(sys.argv[1]); "
            "sp = ExperimentSpec(**kw['spec']); "
            "run_single_experiment("
            "sp, dataset_jsonl=kw['dataset_jsonl'], probe_jsonl=kw['probe_jsonl'], "
            "output_root=kw['runs_dir'], results_dir=kw['res_p0_dir'], "
            "eval_pending_only=(not kw['is_orig']), skip_blind_freeze_barrier=True, hf_sync=False)"
        )
        _run_sanitized_subprocess(
            [sys.executable, "-u", "-c", code, payload],
            env=env_p0,
            broker=broker,
            log_path=w_dir / "logs" / f"eval_p0_{spec_obj.run_id}_slot{slot.slot_index}.log",
        )

    def _eval_one_audit_subprocess(
        *,
        slot: LogicalGpuSlot,
        model_path: Path,
        run_id: str,
        orig_path: Optional[Path],
        probe_path: Optional[Path],
        peft_dir: Optional[Path] = None,
        max_lora_rank: int = 64,
    ) -> None:
        if (res_dir / f"audit_metrics_{run_id}.json").is_file():
            return
        env_ev = build_sanitized_worker_env(
            work_dir=w_dir,
            slot=slot,
            offline=True,
            # Critical lesson from Card #2: multiprocess EngineCore (`"1"`) releases 100% of vLLM
            # CUDA Graph memory on teardown before PyTorch MMLU `batch_size=32` forward pass!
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
            "max_lora_rank=int(kw['max_lora_rank']), include_code_grid=True, include_mcq_cyclic=True); "
            "(Path(kw['out_dir']) / f\"audit_metrics_{kw['run_id']}.json\").write_text(json.dumps(doc, indent=2))"
        )
        _run_sanitized_subprocess(
            [sys.executable, "-u", "-c", code, payload],
            env=env_ev,
            broker=broker,
            log_path=w_dir / "logs" / f"eval_{run_id}_slot{slot.slot_index}.log",
        )

    def _eval_slot_worker(slot: LogicalGpuSlot) -> List[str]:
        s_idx = slot.slot_index
        evaluated: List[str] = []
        for pil in pillars_for_slot[s_idx]:
            stu_base_p = local_models / pil.student_local_alias
            tea_p = local_models / pil.teacher_local_alias
            pr_p = probe_file_map[pil.probe_tag]

            orig_p0_spec = ExperimentSpec(
                run_id=pil.orig_run_id,
                tier="tier1",
                stage="stage2_eval_only",
                batch_group=pil.pillar_id,
                dataset_tag=pil.source_r_dataset_tag,
                probe_tag=pil.probe_tag,
                teacher_model=str(tea_p),
                student_model=str(stu_base_p),
                parameterization="full",
                scaling_rule="none",
                lora_rank=0,
                learning_rate=0.0,
                objective="ce",
                kd_ratio=0.0,
                include_zebralogic=False,
                notes=f"{pil.pillar_id} Orig Base P0 Core-6 anchor",
            )
            orig_p0_spec.spec_hash = compute_spec_hash(orig_p0_spec)
            _eval_one_p0_subprocess(
                slot=slot,
                spec_obj=orig_p0_spec,
                dataset_jsonl=None,
                probe_jsonl=None,
                is_orig_eval_only=True,
            )

            # Orig Base Student & Teacher Three-Score + Heldout-1600 on the SAME physical card
            _eval_one_audit_subprocess(
                slot=slot,
                model_path=stu_base_p,
                run_id=pil.orig_run_id,
                orig_path=stu_base_p,
                probe_path=pr_p,
            )
            evaluated.append(pil.orig_run_id)

            _eval_one_audit_subprocess(
                slot=slot,
                model_path=tea_p,
                run_id=pil.teacher_audit_run_id,
                orig_path=None,
                probe_path=None,
            )
            evaluated.append(pil.teacher_audit_run_id)

            for sp in [x for x in specs if x.batch_group == pil.pillar_id]:
                _eval_one_p0_subprocess(
                    slot=slot,
                    spec_obj=sp,
                    dataset_jsonl=dataset_file_map[sp.dataset_tag],
                    probe_jsonl=pr_p,
                    is_orig_eval_only=False,
                )
                merged_tmp = w_dir / "tmp" / f"_merged_{sp.run_id}"
                shutil.rmtree(merged_tmp, ignore_errors=True)
                exp_list = merge_saved_bundle_to_export_dir(runs_dir / sp.run_id, merged_tmp, wise_ft_lambdas="1.0", bf16=True)
                m_dir = Path(exp_list[0][1])
                try:
                    _eval_one_audit_subprocess(
                        slot=slot,
                        model_path=m_dir,
                        run_id=sp.run_id,
                        orig_path=stu_base_p,
                        probe_path=pr_p,
                        max_lora_rank=sp.lora_rank,
                    )
                    evaluated.append(sp.run_id)
                finally:
                    shutil.rmtree(merged_tmp, ignore_errors=True)
        return evaluated

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futs_ev = [pool.submit(_eval_slot_worker, sl) for sl in slots]
        evaluated_all = [rid for f in futs_ev for rid in f.result()]

    eval_ops = [(f"{STEP3_RESULTS_HF_DIR}/{p.name}", p) for p in sorted(res_dir.glob("*.json"))]
    eval_ops.extend((f"{STEP3_RESULTS_HF_DIR}/p0/{p.name}", p) for p in sorted(res_p0_dir.glob("*.json")))
    commit_ev = ""
    if eval_ops:
        commit_ev = broker.commit_files_atomic(
            operations=eval_ops,
            commit_message=f"[neo-step3] Upload single-card per-pillar P0 + Three-Score + Heldout-1600 ({len(eval_ops)} files)",
        )
    return {
        "status": "step3_fleet_completed",
        "trained_runs": len(trained_all),
        "evaluated_targets": len(set(evaluated_all)),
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

    from .tools.run_post_review_campaign import compute_authenticated_heldout_gold_map_sha256

    hq_lp = broker.download_private_file(
        filename=f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_questions.jsonl", revision=rev, cache_dir=dl_dir
    )
    ha_lp = broker.download_private_file(
        filename=f"{STEP3_CORPORA_HF_DIR}/math_heldout_1600_answers.jsonl", revision=rev, cache_dir=dl_dir
    )
    exp_q_sha = hashlib.sha256(hq_lp.read_bytes()).hexdigest()
    exp_a_sha = hashlib.sha256(ha_lp.read_bytes()).hexdigest()
    exp_gold_sha = compute_authenticated_heldout_gold_map_sha256(ha_lp)

    specs = build_step3_specs()
    audit_by_run: Dict[str, Dict[str, Any]] = {}
    held_by_run: Dict[str, Dict[str, Any]] = {}
    gsm_by_run: Dict[str, Dict[str, Any]] = {}
    p0_by_run: Dict[str, Dict[str, Any]] = {}

    needed_ids = {pil.orig_run_id for pil in STEP3_PILLARS} | {sp.run_id for sp in specs}
    for rid in sorted(needed_ids):
        for kind, target_dict in (
            (f"audit_metrics_{rid}.json", audit_by_run),
            (f"audit_heldout1600_paired_{rid}.json", held_by_run),
            (f"audit_gsm8k_paired_{rid}.json", gsm_by_run),
            (f"p0/metrics_{rid}.json", p0_by_run),
        ):
            rel = f"{STEP3_RESULTS_HF_DIR}/{kind}"
            if rel not in rfiles:
                raise RuntimeError(f"Missing mandatory Step-3 artifact on Private HF: {rel} @ {rev[:12]}")
            lp = broker.download_private_file(filename=rel, revision=rev, cache_dir=dl_dir)
            target_dict[rid] = json.loads(lp.read_text(encoding="utf-8"))

    report = analyze_step3_paired_contrasts(
        specs=specs,
        audit_metrics_by_run=audit_by_run,
        heldout_paired_by_run=held_by_run,
        gsm8k_paired_by_run=gsm_by_run,
        p0_metrics_by_run=p0_by_run,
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
            probed_device_count=args.probe_unmasked_device_count or (None if os.environ.get("CUDA_VISIBLE_DEVICES") else 8),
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
        res = phase_prepare_step3_assets(work_dir=w_dir, broker=broker, slots=slots)
        print(json.dumps(res, indent=2))
        return 0
    if args.phase == "run_step3_fleet":
        res = phase_run_step3_fleet(work_dir=w_dir, broker=broker, slots=slots)
        print(json.dumps(res, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
