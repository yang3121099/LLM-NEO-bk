"""Cross-GPU adaptive orchestrator, idempotent resume, OOM-safe companion eval, and private HF sync."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import torch

from .contract_audit_eval import install_hardened_p0_code_sandbox_wrapper
from .data_pipeline import (
    CodeEvalProtocol,
    _read_paired_records_compressed,
    infer_tokenizer_family,
    run_full_benchmark_suite,
    validate_dataset_identity,
    verify_eval_outputs,
    write_eval_and_verified_markers,
)

install_hardened_p0_code_sandbox_wrapper()
from .eval_harness import (
    EvalConfig,
    compute_core6_eval_protocol_hash,
    compute_eval_protocol_hash,
    compute_model_dir_weights_sha256,
    compute_zebralogic_eval_hash,
)
from .encrypted_ckpt_transport import (
    compute_bytes_sha256,
    decrypt_and_verify_file_aes256_etm,
    encrypt_file_aes256_etm,
)
from .losses import DistillationObjective, EosKdMode, WeightScope
from .scaling import ParameterizationMode, ScalingRule, compute_amplitude_matched_lr
from .train_kd import TrainKDConfig, merge_saved_bundle_to_export_dir, run_training
from .zebralogic_csp import ZEBRALOGIC_CSP_500_SHA256

TierName = Literal["tier0", "tier1", "tier2", "tier3"]
DEFAULT_HF_PRIVATE_REPO = "yang31210999/gemini-icml2027-ops"
DEFAULT_HF_SUBDIR = os.environ.get("NEO_HF_SUBDIR", "llm_neo_2027")


def _is_hf_commit_conservation_enabled() -> bool:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return os.environ.get("NEO_CONSERVE_HF_COMMITS") == "1"
    raw = os.environ.get("NEO_CONSERVE_HF_COMMITS")
    if raw is not None:
        return raw == "1"
    return os.environ.get("NEO_HF_SUBDIR") == "llm_neo_stage2_2027"
DEFAULT_LRS: Tuple[float, ...] = (2e-5, 7e-5, 2e-4, 6e-4)
MAX_HF_ADAPTER_BUNDLE_BYTES = 2048 * 1024 * 1024
MAX_RETAINED_HF_ADAPTER_BUNDLE_BYTES = 2048 * 1024 * 1024

_OOM_SIGNATURES = (
    "out of memory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "no available memory for the cache blocks",
    "insufficient memory",
)


@dataclass(frozen=True)
class GPUDeviceSpec:
    """Normalized GPU hardware descriptor."""

    index: int
    name: str
    vram_gb: float
    major: int
    minor: int

    @property
    def sm_arch(self) -> str:
        return f"sm_{self.major}{self.minor}"

    @property
    def arch_family(self) -> str:
        if self.major >= 10:
            return "blackwell"
        if self.major == 9:
            return "hopper"
        if self.major == 8:
            return "ampere"
        return f"sm_{self.major}{self.minor}"


@dataclass(frozen=True)
class BatchSchedule:
    """Mathematically invariant batch schedule preserving `mb * ga * world_size == target_micro_sequences`."""

    per_device_batch_size: int
    grad_accum_steps: int
    world_size: int
    target_micro_sequences_per_step: int
    gradient_checkpointing: bool
    companion_vllm_gpu_mem_util: float


@dataclass
class HardwareProfile:
    """Detected GPU, PyTorch CUDA architecture compatibility, storage headroom, and batch schedule."""

    cuda_available: bool
    gpu_count: int
    devices: List[GPUDeviceSpec]
    cuda_arch_list: List[str]
    arch_supported: bool
    upgrade_hint: Optional[str]
    shm_free_gb: float
    var_tmp_free_gb: float
    merged_temp_root: str
    shm_fallback_used: bool
    batch_schedule: BatchSchedule


def _is_arch_supported(devices: Sequence[GPUDeviceSpec], arch_list: Sequence[str]) -> Tuple[bool, Optional[str]]:
    if not devices:
        return True, None
    arch_set = {a.lower() for a in arch_list}
    for dev in devices:
        if dev.major >= 10:
            blackwell_arches = {"sm_100", "sm_100a", "sm_103", "sm_120", "compute_100", "compute_120"}
            if arch_set and not (arch_set & blackwell_arches):
                hint = (
                    f"Detected Blackwell GPU {dev.name!r} ({dev.sm_arch}), but current PyTorch "
                    f"arch_list={sorted(arch_set)} lacks sm_100/sm_120 support. Upgrade PyTorch to CUDA 12.8+: "
                    "uv pip install --pre torch --index-url https://download.pytorch.org/whl/cu128"
                )
                return False, hint
    return True, None


def resolve_batch_schedule(
    vram_gb: float,
    *,
    target_micro_sequences_per_step: int = 16,
    world_size: int = 1,
) -> BatchSchedule:
    """
    Map single-GPU VRAM tier (`40G / 80G / 94G / 140G+`) to `(mb, ga, grad_ckpt)` while
    strictly preserving `mb * ga * world_size == target_micro_sequences_per_step`.
    """
    if target_micro_sequences_per_step <= 0 or world_size <= 0:
        raise ValueError("target_micro_sequences_per_step and world_size must be positive.")
    if target_micro_sequences_per_step % world_size != 0:
        raise ValueError(
            f"target_micro_sequences_per_step ({target_micro_sequences_per_step}) must be divisible by world_size ({world_size})."
        )
    per_rank_seq = target_micro_sequences_per_step // world_size

    if vram_gb < 48.0:
        # 40G class (A100-40G)
        desired_mb = 1
        grad_ckpt = True
        companion_util = 0.0
    elif vram_gb < 90.0:
        # 80G class (A100-80G / H100-80G)
        desired_mb = 4
        grad_ckpt = True
        companion_util = 0.22
    elif vram_gb < 130.0:
        # 94G-96G class (H100-NVL 94G / RTX PRO 6000 96G)
        desired_mb = 4
        grad_ckpt = False
        companion_util = 0.28
    elif vram_gb < 170.0:
        # 141G class (H200-141G)
        desired_mb = 8
        grad_ckpt = False
        companion_util = 0.38
    else:
        # 180G+ class (B200-180G / B300-288G)
        desired_mb = 8
        grad_ckpt = False
        companion_util = 0.44

    mb = desired_mb
    while mb > 1 and per_rank_seq % mb != 0:
        mb //= 2
    if mb > per_rank_seq:
        mb = per_rank_seq
    while mb > 1 and per_rank_seq % mb != 0:
        mb -= 1
    ga = per_rank_seq // mb

    assert mb * ga * world_size == target_micro_sequences_per_step
    return BatchSchedule(
        per_device_batch_size=mb,
        grad_accum_steps=ga,
        world_size=world_size,
        target_micro_sequences_per_step=target_micro_sequences_per_step,
        gradient_checkpointing=grad_ckpt,
        companion_vllm_gpu_mem_util=companion_util,
    )


def backoff_batch_schedule(sched: BatchSchedule) -> BatchSchedule:
    """Halve `per_device_batch_size` and double `grad_accum_steps` on OOM while preserving global step size."""
    if sched.per_device_batch_size <= 1:
        return BatchSchedule(
            per_device_batch_size=1,
            grad_accum_steps=sched.grad_accum_steps,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=0.0,
        )
    new_mb = sched.per_device_batch_size // 2
    new_ga = sched.grad_accum_steps * 2
    assert new_mb * new_ga * sched.world_size == sched.target_micro_sequences_per_step
    return BatchSchedule(
        per_device_batch_size=new_mb,
        grad_accum_steps=new_ga,
        world_size=sched.world_size,
        target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
        gradient_checkpointing=True,
        companion_vllm_gpu_mem_util=sched.companion_vllm_gpu_mem_util,
    )


def _disk_free_gb(path: str) -> float:
    p = Path(path)
    probe = p if p.exists() else p.parent
    usage = shutil.disk_usage(str(probe))
    return usage.free / (1024.0**3)


def detect_hardware_profile(
    *,
    target_micro_sequences_per_step: int = 16,
    world_size: int = 1,
    min_shm_gb: float = 16.0,
    strict_arch_check: bool = False,
    mock_devices: Optional[Sequence[GPUDeviceSpec]] = None,
    mock_arch_list: Optional[Sequence[str]] = None,
    mock_shm_free_gb: Optional[float] = None,
    mock_var_tmp_free_gb: Optional[float] = None,
) -> HardwareProfile:
    """
    Detect GPU VRAM / Compute Capability, verify Blackwell sm_100+ PyTorch support, resolve
    `/dev/shm` vs `/var/tmp/neo_merged` staging root, and compute invariant `(mb, ga)` schedule.
    """
    if mock_devices is not None:
        devices = list(mock_devices)
        cuda_ok = len(devices) > 0
        arch_list = list(mock_arch_list or [])
    else:
        cuda_ok = torch.cuda.is_available()
        devices = []
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    GPUDeviceSpec(
                        index=idx,
                        name=str(props.name),
                        vram_gb=float(props.total_memory) / (1024.0**3),
                        major=int(props.major),
                        minor=int(props.minor),
                    )
                )
            arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
        else:
            arch_list = []

    arch_ok, upgrade_hint = _is_arch_supported(devices, arch_list)
    if strict_arch_check and not arch_ok:
        raise RuntimeError(upgrade_hint or "Unsupported CUDA architecture.")

    shm_free = float(mock_shm_free_gb) if mock_shm_free_gb is not None else (
        _disk_free_gb("/dev/shm") if Path("/dev/shm").exists() else 0.0
    )
    var_tmp_free = float(mock_var_tmp_free_gb) if mock_var_tmp_free_gb is not None else _disk_free_gb("/var/tmp")

    if mock_shm_free_gb is None and os.environ.get("NEO_MERGED_ROOT"):
        merged_root = str(os.environ["NEO_MERGED_ROOT"]).strip()
        shm_fallback = not merged_root.startswith("/dev/shm")
    elif shm_free >= min_shm_gb:
        merged_root = "/dev/shm/neo_merged"
        shm_fallback = False
    else:
        merged_root = "/var/tmp/neo_merged"
        shm_fallback = True

    min_vram = min((d.vram_gb for d in devices), default=40.0)
    sched = resolve_batch_schedule(
        min_vram,
        target_micro_sequences_per_step=target_micro_sequences_per_step,
        world_size=world_size,
    )

    return HardwareProfile(
        cuda_available=cuda_ok,
        gpu_count=len(devices),
        devices=devices,
        cuda_arch_list=arch_list,
        arch_supported=arch_ok,
        upgrade_hint=upgrade_hint,
        shm_free_gb=round(shm_free, 2),
        var_tmp_free_gb=round(var_tmp_free, 2),
        merged_temp_root=merged_root,
        shm_fallback_used=shm_fallback,
        batch_schedule=sched,
    )


def is_oom_exception(exc: BaseException | str) -> bool:
    """Return True if exception or stderr message indicates GPU OOM."""
    msg = str(exc).lower()
    return isinstance(exc, torch.OutOfMemoryError) or any(sig in msg for sig in _OOM_SIGNATURES)


def execute_companion_with_oom_backoff(
    task_fn: Callable[[float], Dict[str, Any]],
    initial_gpu_mem_util: float,
    *,
    min_util: float = 0.14,
    backoff_factor: float = 0.75,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Execute a secondary companion task (`vLLM` eval or lightweight `SeqKD`) with automatic OOM
    memory-utilization backoff. Never raises into or aborts the primary training process.
    """
    if initial_gpu_mem_util <= 0.0:
        return {"status": "deferred_no_headroom", "attempts": 0}

    util = float(initial_gpu_mem_util)
    last_err = ""
    attempts = 0
    for attempt in range(max_retries + 1):
        if util < min_util:
            break
        attempts = attempt + 1
        try:
            res = task_fn(round(util, 4))
            return {"status": "completed", "attempts": attempts, "used_util": round(util, 4), "result": res}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if not is_oom_exception(exc):
                return {"status": "failed_non_oom", "attempts": attempts, "used_util": round(util, 4), "error": last_err}
            util = util * backoff_factor
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception as cc_exc:
                    return {
                        "status": "failed_non_oom",
                        "attempts": attempts,
                        "used_util": round(util, 4),
                        "error": f"{last_err}; empty_cache_error={type(cc_exc).__name__}: {cc_exc}",
                    }

    return {"status": "deferred_oom", "attempts": attempts, "last_error": last_err}


@dataclass
class ExperimentSpec:
    """Single deterministic training + evaluation unit in the priority manifest."""

    run_id: str
    tier: TierName
    stage: str
    teacher_model: Optional[str]
    student_model: str
    parameterization: ParameterizationMode
    scaling_rule: Optional[ScalingRule]
    lora_rank: int
    learning_rate: float
    objective: DistillationObjective
    kd_ratio: float = 0.5
    skew_beta: float = 0.1
    cutoff_len: int = 4096
    seed: int = 42
    max_steps: Optional[int] = None
    num_epochs: float = 1.0
    wise_ft_lambdas: str = "1.0"
    ref_rank: int = 64
    ref_scaling: float = 2.0
    amplitude_match_power: Optional[float] = None
    ref_lr: Optional[float] = None
    loraplus_lr_ratio: Optional[float] = None
    init_lora_weights: Optional[str] = None
    on_policy_prob: float = 0.0
    on_policy_objective: DistillationObjective = "srkl"
    on_policy_loss_type: Optional[DistillationObjective] = None
    on_policy_ce_ratio: float = 0.0
    offline_mixed_loss_control: bool = False
    eos_kd_mode: EosKdMode = "standard"
    teacher_chat_prefix_align: bool = False
    teacher_tokenizer_name_or_path: Optional[str] = None
    use_intruder_damping: bool = False
    damping_mode: Literal["intruder", "global_norm", "random_layer"] = "intruder"
    use_seven_zone_weights: bool = False
    seven_zone_format_weight: float = 0.5
    token_weight_mode: Literal["seven_zone", "dft", "random_permute"] = "seven_zone"
    weight_scope: WeightScope = "kd_only"
    eval_limit: Optional[int] = None
    cleanup_model_cache: bool = False
    retain_lora_adapter: bool = False
    code_eval_protocol: CodeEvalProtocol = "P0_default"
    include_zebralogic: bool = False
    zebralogic_cache_jsonl: Optional[str] = None
    target_modules: Optional[List[str]] = None
    dataset_tag: str = "qwen3_8b_10k"
    probe_tag: str = "default"
    batch_group: str = ""
    remap_teacher_eos: bool = True
    retain_adapter: bool = False
    disallow_oom_mb_backoff: bool = False
    require_min_vram_gib: int = 0
    spec_hash: str = ""
    target_benchmarks: Optional[List[str]] = None
    eval_only_model_source: Optional[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.retain_adapter or self.retain_lora_adapter:
            self.retain_adapter = True
            self.retain_lora_adapter = True
        if self.target_benchmarks is not None and not isinstance(self.target_benchmarks, list):
            self.target_benchmarks = list(self.target_benchmarks)
        if self.target_modules is not None and not isinstance(self.target_modules, list):
            self.target_modules = list(self.target_modules)
        recomputed = compute_spec_hash(self)
        if self.spec_hash and self.spec_hash != recomputed:
            raise ValueError(f"Spec hash mismatch for {self.run_id!r}: passed={self.spec_hash!r} != recomputed={recomputed!r}")
        self.spec_hash = recomputed


def compute_spec_hash(spec: ExperimentSpec) -> str:
    """Compute canonical SHA-256 hash of an `ExperimentSpec` excluding non-functional env/annotation fields."""
    d = asdict(spec)
    for k in ("spec_hash", "notes", "tier", "zebralogic_cache_jsonl"):
        d.pop(k, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]


def _lr_tag(lr: float) -> str:
    return f"{lr:.6g}".replace(".", "p").replace("+", "")


def _effective_rule(param: ParameterizationMode, rule: Optional[ScalingRule]) -> Optional[str]:
    if param in ("full", "same_module_dense"):
        return None
    if param == "rslora":
        return "rslora"
    if param == "fixed_alpha":
        return "fixed_alpha"
    return rule or "alpha_2r"


def _effective_scaling_value(spec: ExperimentSpec) -> float:
    eff_rule = _effective_rule(spec.parameterization, spec.scaling_rule)
    if eff_rule is None:
        return 1.0
    if eff_rule == "rslora":
        return float(spec.ref_scaling) * math.sqrt(float(spec.ref_rank) / float(max(spec.lora_rank, 1)))
    if eff_rule == "fixed_alpha":
        return float(spec.ref_scaling) * (float(spec.ref_rank) / float(max(spec.lora_rank, 1)))
    return float(spec.ref_scaling)


def _effective_lr_value(spec: ExperimentSpec) -> float:
    if spec.amplitude_match_power is not None and spec.parameterization not in ("full", "same_module_dense"):
        anchor_lr = float(spec.ref_lr if spec.ref_lr is not None else spec.learning_rate)
        return compute_amplitude_matched_lr(
            spec.lora_rank,
            _effective_scaling_value(spec),
            amplitude_match_power=float(spec.amplitude_match_power),
            ref_rank=spec.ref_rank,
            ref_lr=anchor_lr,
            ref_scaling=spec.ref_scaling,
        )
    return float(spec.learning_rate)


def _canonical_dedup_key(spec: ExperimentSpec) -> Tuple[Any, ...]:
    """
    Canonical equivalence key ensuring mathematically identical configurations
    (e.g., `r=64` with `s=2.0` across `alpha_2r/rslora/fixed_alpha`) deduplicate cleanly,
    while distinct Stage-2 dataset_tag, amplitude, seed, protocol, and target sets never collide.
    """
    eff_s = _effective_scaling_value(spec)
    eff_lr = _effective_lr_value(spec)
    eff_param = "lora_anchor_compatible" if (
        spec.parameterization in ("lora", "rslora", "fixed_alpha") and spec.init_lora_weights is None
    ) else spec.parameterization
    return (
        spec.stage == "stage2_eval_only",
        spec.eval_only_model_source,
        spec.dataset_tag,
        spec.probe_tag,
        spec.teacher_model,
        spec.student_model,
        eff_param,
        round(eff_s, 8),
        spec.lora_rank if eff_param != "full" else 0,
        round(eff_lr, 14),
        spec.objective,
        round(spec.kd_ratio, 6),
        round(spec.skew_beta, 6),
        spec.eos_kd_mode,
        spec.remap_teacher_eos,
        spec.teacher_chat_prefix_align,
        spec.teacher_tokenizer_name_or_path,
        spec.offline_mixed_loss_control,
        spec.cutoff_len,
        spec.seed,
        spec.max_steps,
        round(spec.num_epochs, 6),
        spec.loraplus_lr_ratio,
        spec.init_lora_weights,
        round(spec.on_policy_prob, 6),
        (spec.on_policy_loss_type or spec.on_policy_objective) if spec.on_policy_prob > 0 else None,
        round(spec.on_policy_ce_ratio, 6) if (spec.on_policy_prob > 0 or spec.offline_mixed_loss_control) else 0.0,
        spec.use_intruder_damping,
        spec.damping_mode if spec.use_intruder_damping else None,
        spec.use_seven_zone_weights,
        round(spec.seven_zone_format_weight, 6) if spec.use_seven_zone_weights else None,
        spec.token_weight_mode if spec.use_seven_zone_weights else None,
        spec.weight_scope if spec.use_seven_zone_weights else None,
        tuple(spec.target_modules) if spec.target_modules else None,
        spec.wise_ft_lambdas if spec.stage.startswith("stage2") else None,
        spec.code_eval_protocol,
        spec.include_zebralogic,
        tuple(spec.target_benchmarks) if spec.target_benchmarks else None,
    )


def build_experiment_manifest(
    *,
    tiers: Optional[Sequence[TierName]] = None,
    lrs: Sequence[float] = DEFAULT_LRS,
    seed: int = 42,
    node_shard: Optional[str] = None,
    teacher_qwen3: str = "Qwen/Qwen3-8B",
    student_qwen3_1p7b: str = "Qwen/Qwen3-1.7B-Base",
    student_qwen3_1p7b_inst: str = "Qwen/Qwen3-1.7B",
    student_qwen3_4b: str = "Qwen/Qwen3-4B-Base",
    teacher_llama: str = "meta-llama/Llama-3.1-8B-Instruct",
    student_llama_pruned: str = "princeton-nlp/Llama-3-pruned-1B",
    teacher_olmo: str = "allenai/OLMo-2-1124-7B-Instruct",
    student_olmo: str = "allenai/OLMo-2-0425-1B",
    teacher_qwen35: str = "Qwen/Qwen3.5-9B",
    student_qwen35: str = "Qwen/Qwen3.5-2B",
) -> List[ExperimentSpec]:
    """
    Build the deterministic 1-seed (`seed=42`) priority manifest across Tiers 0–3,
    deduplicating shared `r=64` anchors (`s=2.0`) and optionally slicing `--node_shard idx/N`.
    """
    selected_tiers: Set[TierName] = set(tiers) if tiers else {"tier0", "tier1", "tier2", "tier3"}
    all_specs: List[ExperimentSpec] = []
    seen_keys: Set[Tuple[Any, ...]] = set()
    seen_ids: Set[str] = set()

    def _add(spec: ExperimentSpec) -> None:
        key = _canonical_dedup_key(spec)
        if key in seen_keys:
            return
        if spec.run_id in seen_ids:
            raise ValueError(f"Duplicate run_id generated: {spec.run_id}")
        seen_keys.add(key)
        seen_ids.add(spec.run_id)
        all_specs.append(spec)

    # --- Tier-0: Stage-0.5 Canary + 4B VRAM/Throughput Calibration ---
    _add(
        ExperimentSpec(
            run_id="t0_canary_qwen3_1p7b_5steps",
            tier="tier0",
            stage="stage05_canary",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_1p7b,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=2e-4,
            objective="skl",
            kd_ratio=0.5,
            max_steps=5,
            eval_limit=20,
            seed=seed,
            notes="5-step E2E smoke gate + /dev/shm FP32 merge + 20-item eval",
        )
    )
    _add(
        ExperimentSpec(
            run_id="t0_calib_qwen3_4b_50steps",
            tier="tier0",
            stage="stage05_canary",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_4b,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=2e-4,
            objective="skl",
            kd_ratio=0.5,
            max_steps=50,
            eval_limit=0,
            cleanup_model_cache=True,
            seed=seed,
            notes="50-step 4B peak VRAM & throughput calibration; auto-cleans 4B cache",
        )
    )

    # --- Tier-1: Stage-1 Scaling Frontier (72 unique runs, zero duplicate r=64 anchors) ---
    # 1A: alpha_2r x {8, 32, 64, 128, 512} x 4 LRs (20 runs)
    for rank in (8, 32, 64, 128, 512):
        for lr in lrs:
            wise = "0.25,0.5,0.75,1.0" if rank == 64 else "1.0"
            _add(
                ExperimentSpec(
                    run_id=f"t1_skl_alpha2r_r{rank}_lr{_lr_tag(lr)}",
                    tier="tier1",
                    stage="stage1_scaling_frontier",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=rank,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    wise_ft_lambdas=wise,
                    seed=seed,
                )
            )

    # 1B: rslora & fixed_alpha x {8, 128, 512} x 4 LRs (24 runs, reusing r=64 anchor from 1A)
    for rule_name, param_mode in (("rslora", "rslora"), ("fixed_alpha", "fixed_alpha")):
        for rank in (8, 64, 128, 512):
            for lr in lrs:
                _add(
                    ExperimentSpec(
                        run_id=f"t1_skl_{rule_name}_r{rank}_lr{_lr_tag(lr)}",
                        tier="tier1",
                        stage="stage1_scaling_frontier",
                        teacher_model=teacher_qwen3,
                        student_model=student_qwen3_1p7b,
                        parameterization=param_mode,  # type: ignore[arg-type]
                        scaling_rule=rule_name,  # type: ignore[arg-type]
                        lora_rank=rank,
                        learning_rate=lr,
                        objective="skl",
                        kd_ratio=0.5,
                        seed=seed,
                    )
                )

    # 1C: Same-trajectory teacher-free SeqKD (CE) x {8, 64, 512} x 4 LRs x {alpha_2r, fixed_alpha} (20 runs)
    for rule_name, param_mode in (("alpha_2r", "lora"), ("fixed_alpha", "fixed_alpha")):
        for rank in (8, 64, 512):
            for lr in lrs:
                _add(
                    ExperimentSpec(
                        run_id=f"t1_seqkd_{rule_name.replace('_', '')}_r{rank}_lr{_lr_tag(lr)}",
                        tier="tier1",
                        stage="stage1_scaling_frontier",
                        teacher_model=None,
                        student_model=student_qwen3_1p7b,
                        parameterization=param_mode,  # type: ignore[arg-type]
                        scaling_rule=rule_name,  # type: ignore[arg-type]
                        lora_rank=rank,
                        learning_rate=lr,
                        objective="ce",
                        kd_ratio=0.0,
                        seed=seed,
                    )
                )

    # 1D: Fair full-parameter baselines (4 Full-KD + 4 Same-Module Dense-KD) + zero-cost WiSE-FT
    for param_mode, tag in (("full", "fullkd"), ("same_module_dense", "densekd")):
        for lr in lrs:
            _add(
                ExperimentSpec(
                    run_id=f"t1_skl_{tag}_lr{_lr_tag(lr)}",
                    tier="tier1",
                    stage="stage1_scaling_frontier",
                    teacher_model=teacher_qwen3,
                    student_model=student_qwen3_1p7b,
                    parameterization=param_mode,  # type: ignore[arg-type]
                    scaling_rule=None,
                    lora_rank=0,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    wise_ft_lambdas="0.25,0.5,0.75,1.0",
                    seed=seed,
                )
            )

    # --- Tier-2: Objectives, Parameterizations, Method A & Method B + Controls ---
    anchor_lr = 2e-4
    for obj in ("fkl", "rkl", "skl", "srkl"):
        _add(
            ExperimentSpec(
                run_id=f"t2_obj_{obj}_r64",
                tier="tier2",
                stage="stage2_objectives_and_methods",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=anchor_lr,
                objective=obj,  # type: ignore[arg-type]
                kd_ratio=0.5,
                seed=seed,
            )
        )
    _add(
        ExperimentSpec(
            run_id="t2_obj_onpolicy_gkd_r64",
            tier="tier2",
            stage="stage2_objectives_and_methods",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_1p7b,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            on_policy_objective="srkl",
            on_policy_prob=0.5,
            kd_ratio=0.5,
            seed=seed,
        )
    )
    _add(
        ExperimentSpec(
            run_id="t2_param_dora_r64",
            tier="tier2",
            stage="stage2_objectives_and_methods",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_1p7b,
            parameterization="dora",
            scaling_rule="alpha_2r",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            seed=seed,
        )
    )
    _add(
        ExperimentSpec(
            run_id="t2_param_loraplus_r64",
            tier="tier2",
            stage="stage2_objectives_and_methods",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_1p7b,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            loraplus_lr_ratio=8.0,
            objective="skl",
            seed=seed,
        )
    )
    _add(
        ExperimentSpec(
            run_id="t2_param_pissa_r64",
            tier="tier2",
            stage="stage2_objectives_and_methods",
            teacher_model=teacher_qwen3,
            student_model=student_qwen3_1p7b,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            init_lora_weights="pissa",
            objective="skl",
            seed=seed,
        )
    )
    # Method A + equal-norm / random-layer controls
    for dmode in ("intruder", "global_norm", "random_layer"):
        _add(
            ExperimentSpec(
                run_id=f"t2_method_a_{dmode}_r64",
                tier="tier2",
                stage="stage2_objectives_and_methods",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=anchor_lr,
                objective="skl",
                use_intruder_damping=True,
                damping_mode=dmode,  # type: ignore[arg-type]
                seed=seed,
            )
        )
    # Method B + DFT / random-permute controls
    for wmode, wscope in (("seven_zone", "kd_only"), ("dft", "both"), ("random_permute", "kd_only")):
        _add(
            ExperimentSpec(
                run_id=f"t2_method_b_{wmode}_r64",
                tier="tier2",
                stage="stage2_objectives_and_methods",
                teacher_model=teacher_qwen3,
                student_model=student_qwen3_1p7b,
                parameterization="rslora",
                scaling_rule="rslora",
                lora_rank=64,
                learning_rate=anchor_lr,
                objective="skl",
                use_seven_zone_weights=True,
                seven_zone_format_weight=0.5,
                token_weight_mode=wmode,  # type: ignore[arg-type]
                weight_scope=wscope,  # type: ignore[arg-type]
                seed=seed,
            )
        )

    # --- Tier-3: Pruning Recovery, Cross-Family Architectures & 2x2 Boundary ---
    # Llama-3.1-8B-Instruct -> Llama-3-pruned-1B
    _add(
        ExperimentSpec(
            run_id="t3_llama_pruned_ce_r64",
            tier="tier3",
            stage="stage3_pruned_and_arch",
            teacher_model=None,
            student_model=student_llama_pruned,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="ce",
            kd_ratio=0.0,
            seed=seed,
        )
    )
    _add(
        ExperimentSpec(
            run_id="t3_llama_pruned_skl_r64",
            tier="tier3",
            stage="stage3_pruned_and_arch",
            teacher_model=teacher_llama,
            student_model=student_llama_pruned,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            seed=seed,
        )
    )
    _add(
        ExperimentSpec(
            run_id="t3_llama_pruned_method_ab_r64",
            tier="tier3",
            stage="stage3_pruned_and_arch",
            teacher_model=teacher_llama,
            student_model=student_llama_pruned,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            use_intruder_damping=True,
            use_seven_zone_weights=True,
            seed=seed,
        )
    )
    # OLMo-2/3 slice
    _add(
        ExperimentSpec(
            run_id="t3_olmo_skl_r64",
            tier="tier3",
            stage="stage3_pruned_and_arch",
            teacher_model=teacher_olmo,
            student_model=student_olmo,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            seed=seed,
        )
    )
    # Qwen3.5 hybrid Gated DeltaNet slice
    qwen35_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"]
    _add(
        ExperimentSpec(
            run_id="t3_qwen35_hybrid_skl_r64",
            tier="tier3",
            stage="stage3_pruned_and_arch",
            teacher_model=teacher_qwen35,
            student_model=student_qwen35,
            parameterization="rslora",
            scaling_rule="rslora",
            lora_rank=64,
            learning_rate=anchor_lr,
            objective="skl",
            target_modules=qwen35_targets,
            seed=seed,
        )
    )
    # 2x2 Base vs Instruct x cutoff_len {512, 4096} boundary diagnostic
    for stu_tag, stu_id in (("base", student_qwen3_1p7b), ("instruct", student_qwen3_1p7b_inst)):
        for clen in (512, 4096):
            _add(
                ExperimentSpec(
                    run_id=f"t3_boundary_{stu_tag}_cut{clen}_r64",
                    tier="tier3",
                    stage="stage3_pruned_and_arch",
                    teacher_model=teacher_qwen3,
                    student_model=stu_id,
                    parameterization="rslora",
                    scaling_rule="rslora",
                    lora_rank=64,
                    learning_rate=anchor_lr,
                    objective="skl",
                    cutoff_len=clen,
                    seed=seed,
                )
            )

    filtered = [s for s in all_specs if s.tier in selected_tiers]

    if node_shard is not None:
        parts = node_shard.split("/")
        if len(parts) != 2:
            raise ValueError(f"node_shard must be 'idx/total', got {node_shard!r}")
        shard_idx, num_shards = int(parts[0]), int(parts[1])
        if num_shards <= 0 or not (0 <= shard_idx < num_shards):
            raise ValueError(f"Invalid node_shard {node_shard!r}: require 0 <= idx < total.")
        filtered = [s for i, s in enumerate(filtered) if (i % num_shards) == shard_idx]

    return filtered


def is_train_completed(
    run_id: str,
    output_root: str | Path,
    *,
    expected_spec_hash: Optional[str] = None,
    require_steps_and_weights: bool = False,
    expected_probe_sha256: Optional[str] = None,
    require_probe_trace: bool = False,
    expected_target_steps: Optional[int] = None,
    expected_training_hash: Optional[str] = None,
) -> bool:
    """
    Return True ONLY when `TRAIN_DONE.json`, `train_manifest.json`, and `adapter_meta.json` exist
    with matching `target_steps == completed_steps > 0`, non-empty matching `training_hash` &
    `dataset_sha256` across ALL 3 files, non-empty matching `weights_sha256` across `TRAIN_DONE` /
    `adapter_meta` / physical weights file on disk, and matching `spec_hash` when specified.
    """
    rdir = Path(output_root) / run_id
    cand = rdir / "TRAIN_DONE.json"
    if not cand.is_file():
        return False
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") not in ("train_completed", "completed"):
            return False
        prov = data.get("provenance") or {}
        if data.get("run_id") != run_id:
            return False
        raw_td_t = data.get("target_steps") if "target_steps" in data else prov.get("target_steps")
        raw_td_c = data.get("completed_steps") if "completed_steps" in data else data.get("steps")
        if type(raw_td_t) is not int or type(raw_td_c) is not int:
            return False
        t_steps = raw_td_t
        c_steps = raw_td_c
        if t_steps <= 0 or c_steps != t_steps:
            return False
        if expected_target_steps is not None and (t_steps != int(expected_target_steps) or c_steps != int(expected_target_steps)):
            return False

        tm_p = rdir / "train_manifest.json"
        meta_p = rdir / "adapter_meta.json"
        if not tm_p.is_file() or not meta_p.is_file():
            return False
        tm = json.loads(tm_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if tm.get("run_id") != run_id:
            return False
        if meta.get("run_id") not in (None, run_id):
            return False
        raw_tm_t = tm.get("target_steps")
        raw_tm_c = tm.get("completed_steps")
        if type(raw_tm_t) is not int or raw_tm_t <= 0 or raw_tm_t != t_steps:
            return False
        if raw_tm_c is not None and (type(raw_tm_c) is not int or raw_tm_c != c_steps):
            return False

        if expected_spec_hash:
            got_sh = str(prov.get("spec_hash") or "")
            tm_sh = str(tm.get("spec_hash") or "")
            am_sh = str(meta.get("spec_hash") or "")
            if not got_sh or got_sh != expected_spec_hash or tm_sh != expected_spec_hash or am_sh != expected_spec_hash:
                return False

        tm_th = str(tm.get("training_hash") or "")
        td_th = str(data.get("training_hash") or "")
        prov_th = str(prov.get("training_hash") or "")
        am_th = str(meta.get("training_hash") or "")
        if not tm_th or not td_th or tm_th != td_th or tm_th != am_th or (prov_th and prov_th != td_th):
            return False
        if expected_training_hash and tm_th != str(expected_training_hash).strip():
            return False

        tm_ds = str(tm.get("dataset_sha256") or "")
        td_ds = str(data.get("dataset_sha256") or "")
        prov_ds = str(prov.get("dataset_sha256") or "")
        am_ds = str(meta.get("dataset_sha256") or "")
        if not tm_ds or not td_ds or tm_ds != td_ds or tm_ds != am_ds or (prov_ds and prov_ds != td_ds):
            return False

        w_name = str(meta.get("weights_file") or "")
        if not w_name or Path(w_name).name != w_name or w_name in (".", ".."):
            return False
        w_fp = rdir / w_name
        if not w_fp.is_file():
            return False
        td_w_sha = str(data.get("weights_sha256") or "")
        prov_w_sha = str(prov.get("weights_sha256") or "")
        meta_w_sha = str(meta.get("weights_sha256") or "")
        tm_w_sha = str(tm.get("weights_sha256") or "")
        if not td_w_sha or not meta_w_sha or not tm_w_sha or td_w_sha != meta_w_sha or td_w_sha != tm_w_sha or (prov_w_sha and prov_w_sha != td_w_sha):
            return False
        actual_w_sha = compute_model_dir_weights_sha256(w_fp)
        if actual_w_sha != td_w_sha:
            return False
        tm_psha = str(tm.get("probe_sha256") or "").strip()
        td_psha = str(data.get("probe_sha256") or "").strip()
        prov_psha = str(prov.get("probe_sha256") or "").strip()
        am_psha = str(meta.get("probe_sha256") or "").strip()
        tm_pt_sha = str(tm.get("probe_trace_sha256") or "").strip()
        td_pt_sha = str(data.get("probe_trace_sha256") or "").strip()
        prov_pt_sha = str(prov.get("probe_trace_sha256") or "").strip()
        am_pt_sha = str(meta.get("probe_trace_sha256") or "").strip()
        present_pshas = {x for x in (tm_psha, td_psha, prov_psha, am_psha) if x}
        present_pt_shas = {x for x in (tm_pt_sha, td_pt_sha, prov_pt_sha, am_pt_sha) if x}
        if len(present_pshas) > 1 or len(present_pt_shas) > 1:
            return False
        is_blind_cohort = run_id.startswith(("s2d1_", "s2d2_")) or str(tm.get("batch_group") or "") in ("2D.1", "2D.2")
        must_check_probe = bool(
            expected_probe_sha256 is not None
            or require_probe_trace
            or is_blind_cohort
            or bool(present_pt_shas)
        )
        if must_check_probe:
            if not isinstance(data.get("provenance"), dict):
                return False
            # Require finalized 3-file + TRAIN_DONE.provenance probe_sha256 & probe_trace_sha256 copies
            for req_psha in (tm_psha, td_psha, prov_psha, am_psha):
                if len(req_psha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in req_psha):
                    return False
            if len({tm_psha, td_psha, prov_psha, am_psha}) != 1:
                return False
            if expected_probe_sha256 and tm_psha != str(expected_probe_sha256).strip():
                return False
            pt_p = rdir / "probe_trace.jsonl"
            if not pt_p.is_file():
                return False
            pt_bytes = pt_p.read_bytes()
            actual_pt_sha = hashlib.sha256(pt_bytes).hexdigest()
            for req_pt_sha in (tm_pt_sha, td_pt_sha, prov_pt_sha, am_pt_sha):
                if len(req_pt_sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in req_pt_sha):
                    return False
            if len({tm_pt_sha, td_pt_sha, prov_pt_sha, am_pt_sha}) != 1:
                return False
            if actual_pt_sha != tm_pt_sha:
                return False
            pt_rows = [json.loads(ln) for ln in pt_bytes.decode("utf-8", errors="strict").splitlines() if ln.strip()]
            if not pt_rows:
                return False
            seen_st: set[int] = set()
            for r_pt in pt_rows:
                if not isinstance(r_pt, dict) or r_pt.get("run_id") != run_id:
                    return False
                st_pt = r_pt.get("step")
                if type(st_pt) is not int or st_pt < 0 or st_pt > c_steps or st_pt in seen_st:
                    return False
                if "probe/ce" not in r_pt or not math.isfinite(float(r_pt["probe/ce"])):
                    return False
                seen_st.add(st_pt)
            probe_every = int(((tm.get("config") or {}) if isinstance(tm.get("config"), dict) else {}).get("eval_probe_every") or 100)
            req_milestones = {0, c_steps} | set(range(max(1, probe_every), c_steps + 1, max(1, probe_every)))
            if not req_milestones.issubset(seen_st):
                return False
        elif present_pshas:
            only_psha = next(iter(present_pshas))
            if len(only_psha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in only_psha):
                return False
        return True
    except Exception:
        return False


def validate_export_probe_gate_evidence(
    gate_dict: Any,
    *,
    expected_probe_sha256: Optional[str] = None,
    expected_completed_steps: Optional[int] = None,
    train_manifest_path: Optional[Path] = None,
    probe_trace_path: Optional[Path] = None,
    expected_run_id: Optional[str] = None,
    expected_exported_weights_sha256: Optional[str] = None,
    expected_source_weights_sha256: Optional[str] = None,
    expected_training_hash: Optional[str] = None,
    require_identity_fields: bool = True,
    max_allowed_ce_diff: float = 0.01,
) -> bool:
    """Strict shared validator for live, cached, and completed `export_probe_consistency_gate` evidence."""
    if not isinstance(gate_dict, dict) or gate_dict.get("passed") is not True:
        return False
    for _key, _exp in (
        ("run_id", expected_run_id),
        ("exported_weights_sha256", expected_exported_weights_sha256),
        ("source_weights_sha256", expected_source_weights_sha256),
        ("training_hash", expected_training_hash),
    ):
        if _exp:
            _got = str(gate_dict.get(_key) or "").strip()
            if (require_identity_fields or _got) and _got != str(_exp).strip():
                return False
    p_sha = str(gate_dict.get("probe_sha256") or "").strip()
    if len(p_sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in p_sha):
        return False
    if expected_probe_sha256 and p_sha != str(expected_probe_sha256).strip():
        return False
    raw_final_step = gate_dict.get("inproc_final_step")
    if type(raw_final_step) is not int or raw_final_step <= 0:
        return False
    final_step = raw_final_step
    try:
        exp_ce = float(gate_dict["exported_probe_ce"])
        inp_ce = float(gate_dict["inproc_final_probe_ce"])
        exp_toks = float(gate_dict["exported_valid_tokens"])
        inp_toks = float(gate_dict["inproc_valid_tokens"])
        rec_diff = float(gate_dict["abs_probe_ce_diff"])
    except Exception:
        return False
    if expected_completed_steps is not None:
        if type(expected_completed_steps) is not int or expected_completed_steps <= 0 or final_step != expected_completed_steps:
            return False
    if not (
        math.isfinite(exp_ce)
        and math.isfinite(inp_ce)
        and math.isfinite(exp_toks)
        and math.isfinite(inp_toks)
        and math.isfinite(rec_diff)
    ):
        return False
    if exp_toks <= 0.0 or inp_toks <= 0.0 or abs(exp_toks - inp_toks) > 1e-3:
        return False
    recomp_diff = abs(exp_ce - inp_ce)
    if recomp_diff > max_allowed_ce_diff or abs(rec_diff - recomp_diff) > 1e-5:
        return False

    if train_manifest_path is not None or probe_trace_path is not None:
        if train_manifest_path is None or probe_trace_path is None:
            return False
        if not (train_manifest_path.is_file() and probe_trace_path.is_file()):
            return False
        try:
            tm_obj = json.loads(train_manifest_path.read_text(encoding="utf-8"))
            if not isinstance(tm_obj, dict):
                return False
            tm_rid = str(tm_obj.get("run_id") or "").strip()
            if not tm_rid:
                return False
            if expected_run_id and tm_rid != str(expected_run_id).strip():
                return False
            if expected_source_weights_sha256:
                tm_w_sha = str(tm_obj.get("weights_sha256") or "").strip()
                if tm_w_sha != str(expected_source_weights_sha256).strip():
                    return False
            if expected_training_hash:
                tm_tr_h = str(tm_obj.get("training_hash") or "").strip()
                if tm_tr_h != str(expected_training_hash).strip():
                    return False
            comp_s = tm_obj.get("completed_steps")
            targ_s = tm_obj.get("target_steps")
            if type(comp_s) is not int or type(targ_s) is not int:
                return False
            if comp_s <= 0 or targ_s <= 0 or comp_s != targ_s or final_step != comp_s:
                return False
            tm_psha = str(tm_obj.get("probe_sha256") or "").strip()
            if len(tm_psha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in tm_psha):
                return False
            if p_sha != tm_psha:
                return False
            if expected_probe_sha256 and tm_psha != str(expected_probe_sha256).strip():
                return False
            pt_bytes = probe_trace_path.read_bytes()
            actual_pt_sha = hashlib.sha256(pt_bytes).hexdigest()
            tm_pt_sha = str(tm_obj.get("probe_trace_sha256") or "").strip()
            sib_td_p = train_manifest_path.parent / "TRAIN_DONE.json"
            sib_am_p = train_manifest_path.parent / "adapter_meta.json"
            expected_pt_shas: set[str] = set()
            if tm_pt_sha:
                expected_pt_shas.add(tm_pt_sha)
            if sib_td_p.is_file():
                sib_td = json.loads(sib_td_p.read_text(encoding="utf-8"))
                if not isinstance(sib_td, dict):
                    return False
                for _k_td in (
                    str(sib_td.get("probe_trace_sha256") or "").strip(),
                    str(((sib_td.get("provenance") or {}) if isinstance(sib_td.get("provenance"), dict) else {}).get("probe_trace_sha256") or "").strip(),
                ):
                    if _k_td:
                        expected_pt_shas.add(_k_td)
            if sib_am_p.is_file():
                sib_am = json.loads(sib_am_p.read_text(encoding="utf-8"))
                if isinstance(sib_am, dict):
                    _am_pts = str(sib_am.get("probe_trace_sha256") or "").strip()
                    if _am_pts:
                        expected_pt_shas.add(_am_pts)
            if len(expected_pt_shas) > 1:
                return False
            if expected_pt_shas:
                only_exp_pt = next(iter(expected_pt_shas))
                if len(only_exp_pt) != 64 or actual_pt_sha != only_exp_pt:
                    return False
            pt_lines = [
                json.loads(ln)
                for ln in pt_bytes.decode("utf-8", errors="strict").splitlines()
                if ln.strip()
            ]
            if not pt_lines:
                return False
            seen_gate_steps: set[int] = set()
            for row_pt in pt_lines:
                if not isinstance(row_pt, dict):
                    return False
                r_rid = row_pt.get("run_id")
                if not isinstance(r_rid, str) or not r_rid.strip() or r_rid.strip() != tm_rid:
                    return False
                r_st = row_pt.get("step")
                if type(r_st) is not int or r_st < 0 or r_st > comp_s or r_st in seen_gate_steps:
                    return False
                if "probe/ce" not in row_pt or not math.isfinite(float(row_pt["probe/ce"])):
                    return False
                seen_gate_steps.add(r_st)
            probe_ev = int(((tm_obj.get("config") or {}) if isinstance(tm_obj.get("config"), dict) else {}).get("eval_probe_every") or 100)
            req_gate_milestones = {0, comp_s} | set(range(max(1, probe_ev), comp_s + 1, max(1, probe_ev)))
            if not req_gate_milestones.issubset(seen_gate_steps):
                return False
            last_pt = pt_lines[-1]
            if not isinstance(last_pt, dict):
                return False
            pt_rid = last_pt.get("run_id")
            if not isinstance(pt_rid, str) or not pt_rid.strip() or pt_rid.strip() != tm_rid:
                return False
            if expected_run_id and pt_rid.strip() != str(expected_run_id).strip():
                return False
            pt_step = last_pt.get("step")
            if type(pt_step) is not int or pt_step != comp_s:
                return False
            tr_ce = float(last_pt["probe/ce"])
            tr_toks = float(last_pt["probe/valid_tokens"])
            if not (math.isfinite(tr_ce) and math.isfinite(tr_toks) and tr_toks > 0.0):
                return False
            if abs(tr_ce - inp_ce) > 1e-5 or abs(tr_toks - inp_toks) > 1e-3:
                return False
            if abs(exp_ce - tr_ce) > max_allowed_ce_diff:
                return False
        except Exception:
            return False
    return True


CANONICAL_BENCHMARK_ITEM_COUNTS: Dict[str, int] = {
    "mmlu": 14042,
    "arc_challenge": 1172,
    "gsm8k": 1319,
    "math500": 500,
    "humaneval_plus": 164,
    "mbpp_plus": 378,
    "zebralogic": 500,
}
CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256: Dict[str, str] = {
    "mmlu": "a261770e5f6eff0e9beaeafbd56f554f98d18936240d898f5f0ee021dcf93a28",
    "arc_challenge": "d5a3c69ca548f65231314e8a6bc7eb42c247626297ba6ba9cf4226300c5e5dd9",
    "gsm8k": "46634dd693c455ff72d314e78dd814d5ce143062a178bc418a116c6f76b83626",
    "math500": "c8781412615bb1bf2fb3435138cd637b3bec0997806e3fb429a855560d192d6f",
    "humaneval_plus": "8c4a9413be6b6b793de94b702ab733ca734db2f5d6bca361605f1d7f71dd9ebe",
    "mbpp_plus": "3de794768dcec000edaad8c3749ace0be1ad59e6ab9a93c05acf0583ad8b8497",
    "zebralogic": "f856b3f2abeae732caab13431bd56f2a325c9109f1c87bcb801e0f4e92b10b37",
}
CORE6_BENCHMARK_NAMES: Tuple[str, ...] = (
    "mmlu",
    "arc_challenge",
    "gsm8k",
    "math500",
    "humaneval_plus",
    "mbpp_plus",
)


def _compute_item_id_set_sha256(item_ids: Sequence[str]) -> str:
    return hashlib.sha256(
        json.dumps(sorted(str(x).strip() for x in item_ids), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _expected_benchmark_item_ids_for_suites(
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    eval_limit: Optional[int],
) -> Optional[Dict[str, Set[str]]]:
    if benchmark_suites is None:
        return None
    out: Dict[str, Set[str]] = {}
    for bname, suite in benchmark_suites.items():
        sliced = list(suite)[: int(eval_limit)] if (eval_limit is not None and int(eval_limit) > 0) else list(suite)
        out[str(bname)] = {str(it.get("id") or "").strip() for it in sliced if isinstance(it, dict) and str(it.get("id") or "").strip()}
    return out


def _canonical_partial_paired_sha256(p_by_b: Any) -> str:
    return hashlib.sha256(
        json.dumps(p_by_b or {}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def validate_authenticated_partial_metrics_files(
    part_p: Path,
    auth_p: Path,
    *,
    expected_run_id: str,
    expected_eval_limit: Optional[int],
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_benchmark_counts: Optional[Dict[str, int]] = None,
    expected_benchmark_item_ids: Optional[Dict[str, Set[str]]] = None,
    expected_weights_sha256: Optional[str] = None,
    expected_source_weights_sha256: Optional[str] = None,
    expected_training_hash: Optional[str] = None,
    expected_spec_hash: Optional[str] = None,
    expected_eval_hash: Optional[str] = None,
    expected_core6_eval_hash: Optional[str] = None,
    require_all_identity_fields: bool = False,
) -> bool:
    """Shared strict validator for partial evaluation caches + `.auth.json` sidecars across in-process, eval-only, and CLI subprocess paths."""
    if not (part_p.is_file() and auth_p.is_file()):
        return False
    try:
        p_bytes = part_p.read_bytes()
        p_sha = hashlib.sha256(p_bytes).hexdigest()
        p_obj = json.loads(p_bytes.decode("utf-8", errors="strict"), parse_constant=_reject_nonfinite_json_constant)
        a_obj = json.loads(auth_p.read_text(encoding="utf-8"))
        if not isinstance(p_obj, dict) or not isinstance(a_obj, dict):
            return False
        if a_obj.get("run_id") != expected_run_id or p_obj.get("run_id") != expected_run_id:
            return False
        if "eval_limit" not in a_obj or a_obj.get("eval_limit") != expected_eval_limit:
            return False
        if a_obj.get("partial_sha256") != p_sha:
            return False
        if require_all_identity_fields:
            for req_id_k in ("weights_sha256", "source_weights_sha256", "training_hash", "spec_hash", "eval_hash", "core6_eval_hash"):
                id_v = a_obj.get(req_id_k)
                if not isinstance(id_v, str) or not id_v.strip():
                    return False
        for exp_k, exp_v in (
            ("weights_sha256", expected_weights_sha256),
            ("source_weights_sha256", expected_source_weights_sha256),
            ("training_hash", expected_training_hash),
            ("spec_hash", expected_spec_hash),
            ("eval_hash", expected_eval_hash),
            ("core6_eval_hash", expected_core6_eval_hash),
        ):
            if exp_v:
                got_v = a_obj.get(exp_k)
                if not isinstance(got_v, str) or got_v.strip() != str(exp_v).strip():
                    return False
        p_paired = p_obj.get("paired_by_benchmark")
        if not isinstance(p_paired, dict):
            return False
        if a_obj.get("paired_by_benchmark_sha256") != _canonical_partial_paired_sha256(p_paired):
            return False
        p_benches = p_obj.get("benchmarks")
        if not isinstance(p_benches, dict) or set(p_benches.keys()) != set(p_paired.keys()):
            return False
        if expected_benchmarks and not set(p_benches.keys()).issubset(set(expected_benchmarks)):
            return False
        eff_counts = CANONICAL_BENCHMARK_ITEM_COUNTS if expected_benchmark_counts is None else expected_benchmark_counts
        for _bn, _bi in p_benches.items():
            if not isinstance(_bi, dict):
                return False
            _nit = _bi.get("n_items")
            _acc = _bi.get("accuracy")
            if type(_nit) is not int or _nit <= 0:
                return False
            if _bn in eff_counts and _nit != int(eff_counts[_bn]):
                return False
            if isinstance(_acc, bool) or not isinstance(_acc, (int, float)) or not math.isfinite(float(_acc)) or not (0.0 <= float(_acc) <= 1.0):
                return False
            _brows = p_paired.get(_bn)
            if not isinstance(_brows, list) or len(_brows) != _nit:
                return False
            _bids = [str(r.get("id") or "").strip() for r in _brows if isinstance(r, dict)]
            if len(_bids) != _nit or any(not i for i in _bids) or len(set(_bids)) != _nit:
                return False
            if expected_benchmark_item_ids is not None and _bn in expected_benchmark_item_ids:
                if set(_bids) != set(expected_benchmark_item_ids[_bn]):
                    return False
            elif (
                _bn in CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256
                and _nit == int(CANONICAL_BENCHMARK_ITEM_COUNTS[_bn])
                and (expected_benchmark_counts is None or expected_benchmark_counts.get(_bn) == CANONICAL_BENCHMARK_ITEM_COUNTS[_bn])
            ):
                if _compute_item_id_set_sha256(_bids) != CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256[_bn]:
                    return False
            _hits = 0.0
            for _r in _brows:
                if str(_r.get("exec_status") or "").startswith("sandbox_error:"):
                    return False
                _cv = _r.get("correct")
                if isinstance(_cv, bool) or not isinstance(_cv, (int, float)) or not math.isfinite(float(_cv)) or not (0.0 <= float(_cv) <= 1.0):
                    return False
                _hits += float(_cv)
            if abs(_hits - float(_acc) * _nit) > 1e-4:
                return False
        return True
    except Exception:
        return False


def _reject_nonfinite_json_constant(const_str: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {const_str!r} is forbidden in evaluation metrics!")


def _strict_verify_metrics_and_paired(
    metrics_path: str | Path,
    *,
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_run_id: Optional[str] = None,
    expected_benchmark_counts: Optional[Dict[str, int]] = None,
    expected_benchmark_item_ids: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Any]:
    """
    Hardened orchestration wrapper around frozen `verify_eval_outputs`:
      - Rejects JSON `NaN`/`Infinity`, string `"NaN"`, `bool`, and non-integer `n_items` (e.g. `500.9`),
      - Enforces exact canonical / `eval_limit`-bound benchmark item counts (`expected_benchmark_counts`),
      - Independently recomputes and verifies `macro_avg` (and `macro_avg_all` when present),
      - Rejects non-finite or non-numeric `correct` fields inside compressed paired archives,
      - Returns authenticated `metrics_sha256` alongside `paired_sha256` without modifying frozen `data_pipeline.py`.
    """
    mp = Path(metrics_path)
    raw_bytes = mp.read_bytes()
    mdata = json.loads(raw_bytes.decode("utf-8", errors="strict"), parse_constant=_reject_nonfinite_json_constant)
    if not isinstance(mdata, dict):
        raise ValueError(f"Metrics file {mp} is not a JSON object.")
    if "macro_avg" not in mdata:
        raise ValueError(f"Metrics file {mp} missing mandatory macro_avg.")
    ma = mdata["macro_avg"]
    if isinstance(ma, bool) or not isinstance(ma, (int, float)) or not math.isfinite(float(ma)) or not (0.0 <= float(ma) <= 1.0):
        raise ValueError(f"Metrics file {mp} has invalid non-finite or out-of-range macro_avg={ma!r}")
    benches = mdata.get("benchmarks")
    if not isinstance(benches, dict) or not benches:
        raise ValueError(f"Metrics file {mp} missing non-empty benchmarks object.")
    if expected_benchmarks is not None and set(benches.keys()) != set(expected_benchmarks):
        raise ValueError(
            f"Metrics file {mp} benchmark keys {sorted(benches.keys())} != expected {sorted(set(expected_benchmarks))}"
        )
    eff_counts = CANONICAL_BENCHMARK_ITEM_COUNTS if expected_benchmark_counts is None else expected_benchmark_counts
    for bname, binfo in benches.items():
        if not isinstance(binfo, dict):
            raise ValueError(f"Benchmark {bname!r} in {mp} is not a dict.")
        n_it = binfo.get("n_items")
        if type(n_it) is not int or n_it <= 0:
            raise ValueError(f"Benchmark {bname!r} in {mp} must have exact integer n_items > 0, got {n_it!r}")
        if bname in eff_counts and n_it != int(eff_counts[bname]):
            raise ValueError(
                f"Benchmark {bname!r} in {mp} expected exact canonical n_items={eff_counts[bname]}, got {n_it!r}"
            )
        acc = binfo.get("accuracy")
        if isinstance(acc, bool) or not isinstance(acc, (int, float)) or not math.isfinite(float(acc)) or not (0.0 <= float(acc) <= 1.0):
            raise ValueError(f"Benchmark {bname!r} in {mp} must have finite numeric accuracy in [0, 1], got {acc!r}")
    core6_accs = [float(benches[b]["accuracy"]) for b in CORE6_BENCHMARK_NAMES if b in benches]
    all_accs = [float(binfo["accuracy"]) for binfo in benches.values()]
    recomp_macro = (sum(core6_accs) / len(core6_accs)) if core6_accs else (sum(all_accs) / len(all_accs))
    if abs(float(ma) - recomp_macro) > 1e-6:
        raise ValueError(
            f"Metrics file {mp} macro_avg={ma!r} does not match recomputed benchmark average {recomp_macro:.8f}"
        )
    if "macro_avg_all" in mdata:
        maa = mdata["macro_avg_all"]
        if isinstance(maa, bool) or not isinstance(maa, (int, float)) or not math.isfinite(float(maa)) or not (0.0 <= float(maa) <= 1.0):
            raise ValueError(f"Metrics file {mp} has invalid macro_avg_all={maa!r}")
        recomp_all = sum(all_accs) / len(all_accs)
        if abs(float(maa) - recomp_all) > 1e-6:
            raise ValueError(
                f"Metrics file {mp} macro_avg_all={maa!r} does not match recomputed all-benchmark average {recomp_all:.8f}"
            )
    v_res = verify_eval_outputs(mp, expected_benchmarks=expected_benchmarks, expected_run_id=expected_run_id)
    pf = Path(str(mdata["paired_file"]))
    p_rows = _read_paired_records_compressed(pf)
    paired_ids_by_b: Dict[str, List[str]] = {}
    for prow in p_rows:
        if not isinstance(prow, dict):
            raise ValueError(f"Non-object paired record in {pf}")
        exec_st = str(prow.get("exec_status") or "")
        if exec_st.startswith("sandbox_error:"):
            raise RuntimeError(
                f"Frozen P0 code evaluation sandbox infrastructure error ({exec_st!r}) detected on item {prow.get('id')!r} in {pf}; "
                "refusing to record infrastructure failure as 0.0 model accuracy!"
            )
        cv = prow.get("correct")
        if isinstance(cv, bool) or not isinstance(cv, (int, float)) or not math.isfinite(float(cv)) or not (0.0 <= float(cv) <= 1.0):
            raise ValueError(f"Invalid non-finite or non-numeric paired `correct`={cv!r} in {pf}")
        p_bn = str(prow.get("benchmark") or "").strip()
        p_id = str(prow.get("id") or "").strip()
        if not p_bn or not p_id:
            raise ValueError(f"Paired record missing benchmark or id in {pf}")
        paired_ids_by_b.setdefault(p_bn, []).append(p_id)
    for bname, binfo in benches.items():
        b_ids = paired_ids_by_b.get(bname, [])
        n_it = int(binfo["n_items"])
        if len(b_ids) != n_it or len(set(b_ids)) != n_it:
            raise ValueError(f"Paired record item-ID count/uniqueness mismatch on {bname!r} in {pf}: got {len(b_ids)} ({len(set(b_ids))} unique) != {n_it}")
        if expected_benchmark_item_ids is not None and bname in expected_benchmark_item_ids:
            if set(b_ids) != set(expected_benchmark_item_ids[bname]):
                raise ValueError(f"Paired item IDs on {bname!r} in {pf} do not match expected benchmark suite item IDs!")
        elif (
            bname in CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256
            and n_it == int(CANONICAL_BENCHMARK_ITEM_COUNTS[bname])
            and (expected_benchmark_counts is None or expected_benchmark_counts.get(bname) == CANONICAL_BENCHMARK_ITEM_COUNTS[bname])
        ):
            got_id_sha = _compute_item_id_set_sha256(b_ids)
            if got_id_sha != CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256[bname]:
                raise ValueError(
                    f"Paired item-ID population digest mismatch on canonical {bname!r} ({n_it} items) in {pf}: "
                    f"{got_id_sha} != {CANONICAL_BENCHMARK_ITEM_ID_SET_SHA256[bname]}"
                )
    out_res = dict(v_res)
    out_res["metrics_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return out_res


def _stamp_metrics_sha256_into_verified_marker(
    verified_f: Path,
    variant_metrics_paths: Sequence[Path],
    *,
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_benchmark_counts: Optional[Dict[str, int]] = None,
) -> None:
    """Validate all variant metrics via `_strict_verify_metrics_and_paired` and record `metrics_sha256` inside `VERIFIED.json`."""
    vf_obj = json.loads(verified_f.read_text(encoding="utf-8"))
    if not isinstance(vf_obj, dict) or not isinstance(vf_obj.get("variants"), list):
        raise ValueError(f"Malformed VERIFIED.json at {verified_f}")
    msha_by_mp: Dict[str, str] = {}
    for mp in variant_metrics_paths:
        strict_res = _strict_verify_metrics_and_paired(
            mp,
            expected_benchmarks=expected_benchmarks,
            expected_benchmark_counts=expected_benchmark_counts,
        )
        msha_by_mp[str(mp)] = str(strict_res["metrics_sha256"])
    for ve in vf_obj["variants"]:
        if isinstance(ve, dict):
            m_key = str(ve.get("metrics_file") or "")
            if m_key in msha_by_mp:
                ve["metrics_sha256"] = msha_by_mp[m_key]
    tmp_vf = Path(f"{verified_f}.tmp")
    tmp_vf.write_text(json.dumps(vf_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp_vf), str(verified_f))


def is_eval_completed(
    run_id: str,
    results_dir: str | Path,
    output_root: str | Path,
    *,
    expected_spec_hash: Optional[str] = None,
    expected_eval_hash: Optional[str] = None,
    expected_core6_eval_hash: Optional[str] = None,
    wise_ft_lambdas: str = "1.0",
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_benchmark_counts: Optional[Dict[str, int]] = None,
    eval_only_source: Optional[str] = None,
    require_export_probe_gate: bool = False,
    expected_probe_sha256: Optional[str] = None,
) -> bool:
    """
    Return True when evaluation completed cleanly.
    When strict verification is enabled (`expected_spec_hash` / `expected_eval_hash` /
    `expected_core6_eval_hash` provided), requires non-empty matching `eval_hash`, `core6_eval_hash`,
    `spec_hash`, `training_hash`, `source_weights_sha256`, `weights_sha256` across markers and
    every `metrics_*.json`, verified `paired_*.jsonl.zst/.gz`, and live weight / `WEIGHTS_REAPED.json`
    integrity (or explicit `eval_only_source` integrity).
    """
    eval_done_p = Path(output_root) / run_id / "EVAL_DONE.json"
    verified_p = Path(output_root) / run_id / "VERIFIED.json"
    rdir_cand = Path(output_root) / run_id
    has_stage2_or_strict_artifacts = (
        run_id.startswith("s2")
        or (rdir_cand / "train_manifest.json").is_file()
        or (rdir_cand / "TRAIN_DONE.json").is_file()
        or (rdir_cand / "adapter_meta.json").is_file()
    )
    if (
        expected_spec_hash is not None
        or expected_eval_hash is not None
        or expected_core6_eval_hash is not None
        or has_stage2_or_strict_artifacts
    ):
        if not (eval_done_p.is_file() and verified_p.is_file()):
            return False
        try:
            ed = json.loads(eval_done_p.read_text(encoding="utf-8"))
            vf = json.loads(verified_p.read_text(encoding="utf-8"))
            if ed.get("status") != "completed" or vf.get("status") != "verified":
                return False
            if ed.get("run_id") != run_id or vf.get("run_id") != run_id:
                return False
            prov = ed.get("provenance") or {}
            vf_prov = vf.get("provenance") or {}
            ed_c6 = str(ed.get("core6_eval_hash") or prov.get("core6_eval_hash") or "")
            vf_c6 = str(vf.get("core6_eval_hash") or vf_prov.get("core6_eval_hash") or "")
            if not ed_c6 or not vf_c6 or ed_c6 != vf_c6:
                return False
            if expected_core6_eval_hash is not None and vf_c6 != expected_core6_eval_hash:
                return False
            got_eh = str(ed.get("eval_hash") or prov.get("eval_hash") or "")
            v_eh = str(vf.get("eval_hash") or vf_prov.get("eval_hash") or "")
            if not got_eh or not v_eh or got_eh != v_eh:
                return False
            if expected_eval_hash is not None and v_eh != expected_eval_hash:
                return False
            ed_sh = str(ed.get("spec_hash") or prov.get("spec_hash") or "")
            vf_sh = str(vf.get("spec_hash") or vf_prov.get("spec_hash") or "")
            if expected_spec_hash:
                if ed_sh != expected_spec_hash or vf_sh != expected_spec_hash:
                    return False

            ed_th = str(ed.get("training_hash") or "")
            vf_th = str(vf.get("training_hash") or "")
            ed_sw = str(ed.get("source_weights_sha256") or "")
            vf_sw = str(vf.get("source_weights_sha256") or "")
            ed_w = str(ed.get("weights_sha256") or "")
            vf_w = str(vf.get("weights_sha256") or "")
            if not (ed_th and vf_th and ed_sw and vf_sw and ed_w and vf_w):
                return False
            if ed_th != vf_th or ed_sw != vf_sw or ed_w != vf_w:
                return False
            for p_obj, top_vals in (
                (prov, (ed_th, ed_sw, ed_w)),
                (vf_prov, (vf_th, vf_sw, vf_w)),
            ):
                for p_key, t_val in zip(("training_hash", "source_weights_sha256", "weights_sha256"), top_vals):
                    p_val = str(p_obj.get(p_key) or "")
                    if p_val and p_val != t_val:
                        return False

            vf_variants = vf.get("variants")
            if not isinstance(vf_variants, list) or not vf_variants:
                return False
            vf_by_metrics = {
                str(v.get("metrics_file")): v
                for v in vf_variants
                if isinstance(v, dict)
            }
            lambdas = [float(x.strip()) for x in wise_ft_lambdas.split(",") if x.strip()]
            variant_ids = [run_id] if len(lambdas) <= 1 else [f"{run_id}_lam{lam:g}" for lam in lambdas]
            eff_expected_benches: Optional[Sequence[str]] = expected_benchmarks
            if eff_expected_benches is None:
                _vf_cp = str(
                    vf.get("code_eval_protocol")
                    or vf_prov.get("code_eval_protocol")
                    or ed.get("code_eval_protocol")
                    or prov.get("code_eval_protocol")
                    or ""
                )
                _vf_zl = str(
                    vf.get("zebralogic_eval_hash")
                    or vf_prov.get("zebralogic_eval_hash")
                    or ed.get("zebralogic_eval_hash")
                    or prov.get("zebralogic_eval_hash")
                    or ""
                )
                if run_id.startswith("s2eval_code_") or (_vf_cp and _vf_cp != "P0_default"):
                    eff_expected_benches = ("humaneval_plus", "mbpp_plus")
                elif _vf_zl:
                    eff_expected_benches = (*CORE6_BENCHMARK_NAMES, "zebralogic")
                else:
                    eff_expected_benches = CORE6_BENCHMARK_NAMES
            variant_w_by_id: Dict[str, str] = {}
            for vid in variant_ids:
                mp = Path(results_dir) / f"metrics_{vid}.json"
                if not mp.is_file():
                    return False
                v_res = _strict_verify_metrics_and_paired(
                    mp,
                    expected_benchmarks=eff_expected_benches,
                    expected_run_id=vid,
                    expected_benchmark_counts=expected_benchmark_counts,
                )
                v_entry = vf_by_metrics.get(str(mp))
                if not isinstance(v_entry, dict) or v_entry.get("run_id") != vid:
                    return False
                rec_sha = str(v_entry.get("paired_sha256") or "")
                if not rec_sha or rec_sha != v_res["paired_sha256"]:
                    return False
                rec_m_sha = str(v_entry.get("metrics_sha256") or "").strip()
                if len(rec_m_sha) != 64 or rec_m_sha != v_res["metrics_sha256"]:
                    return False
                v_w = str(v_entry.get("weights_sha256") or "")
                v_sw = str(v_entry.get("source_weights_sha256") or "")
                v_th = str(v_entry.get("training_hash") or "")
                v_sh = str(v_entry.get("spec_hash") or "")
                if not (v_w and v_sw and v_th) or v_sw != vf_sw or v_th != vf_th:
                    return False

                cand_m = json.loads(mp.read_text(encoding="utf-8"))
                if cand_m.get("run_id") != vid:
                    return False
                m_prov = cand_m.get("provenance") or {}
                if not isinstance(m_prov, dict):
                    return False

                def _nonconflicting_str(k: str) -> str:
                    tv = str(cand_m.get(k) or "").strip()
                    pv = str(m_prov.get(k) or "").strip()
                    if tv and pv and tv != pv:
                        return ""
                    return tv or pv

                m_c6 = _nonconflicting_str("core6_eval_hash")
                if not m_c6 or m_c6 != vf_c6 or (expected_core6_eval_hash is not None and m_c6 != expected_core6_eval_hash):
                    return False
                m_eh = _nonconflicting_str("eval_hash")
                if not m_eh or m_eh != v_eh:
                    return False
                m_sh = _nonconflicting_str("spec_hash")
                if expected_spec_hash and (m_sh != expected_spec_hash or v_sh != expected_spec_hash):
                    return False
                m_w = _nonconflicting_str("weights_sha256")
                m_sw = _nonconflicting_str("source_weights_sha256")
                m_th = _nonconflicting_str("training_hash")
                if not (m_w and m_sw and m_th):
                    return False
                if m_w != v_w or m_sw != vf_sw or m_th != vf_th:
                    return False
                if require_export_probe_gate and eval_only_source is None:
                    is_lam1_var = (
                        (len(lambdas) == 1 and abs(float(lambdas[0]) - 1.0) < 1e-9)
                        or vid.endswith("_lam1")
                        or vid.endswith("_lam1.0")
                    )
                    if is_lam1_var:
                        epg = m_prov.get("export_probe_consistency_gate") or cand_m.get("export_probe_consistency_gate")
                        man_check_p = Path(output_root) / run_id / "train_manifest.json"
                        pt_check_p = Path(output_root) / run_id / "probe_trace.jsonl"
                        if not validate_export_probe_gate_evidence(
                            epg,
                            expected_probe_sha256=expected_probe_sha256,
                            train_manifest_path=man_check_p,
                            probe_trace_path=pt_check_p,
                            expected_run_id=run_id,
                            expected_exported_weights_sha256=v_w,
                            expected_source_weights_sha256=vf_sw,
                            expected_training_hash=vf_th,
                        ):
                            return False
                variant_w_by_id[vid] = v_w

            lam1_vid = next((vid for vid in variant_ids if vid.endswith("_lam1") or vid.endswith("_lam1.0")), variant_ids[0])
            allowed_top_w = {variant_w_by_id[variant_ids[0]], variant_w_by_id[lam1_vid]}
            if vf_w not in allowed_top_w:
                return False

            rdir = Path(output_root) / run_id
            has_local_train_dir = any(
                (rdir / fn).is_file()
                for fn in (
                    "TRAIN_DONE.json",
                    "train_manifest.json",
                    "adapter_meta.json",
                    "adapter_weights.safetensors",
                    "tuned_weights.safetensors",
                    "WEIGHTS_REAPED.json",
                )
            ) or any(
                (p.name != "resume_state.pt") and (p.suffix.lower() in (".safetensors", ".bin", ".pt"))
                for p in (rdir.iterdir() if rdir.is_dir() else ())
                if p.is_file()
            )
            if eval_only_source is not None and not has_local_train_dir:
                if "/" not in eval_only_source:
                    src_dir = Path(output_root) / eval_only_source
                    if not is_train_completed(eval_only_source, output_root, require_steps_and_weights=True):
                        return False
                    src_td = json.loads((src_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
                    src_prov = src_td.get("provenance") or {}
                    src_w = str(src_td.get("weights_sha256") or "")
                    src_th = str(src_td.get("training_hash") or "")
                    if not src_w or not src_th or src_w != vf_sw or src_th != vf_th:
                        return False
                    if (src_prov.get("weights_sha256") and src_prov.get("weights_sha256") != src_w) or (
                        src_prov.get("training_hash") and src_prov.get("training_hash") != src_th
                    ):
                        return False
                else:
                    exp_hf_w = compute_model_dir_weights_sha256(eval_only_source)
                    if vf_th != "eval_only_hf_repo" or vf_sw != exp_hf_w or vf_w != exp_hf_w:
                        return False
            else:
                if vf_th == "eval_only_hf_repo":
                    return False
                td_p = rdir / "TRAIN_DONE.json"
                tm_p = rdir / "train_manifest.json"
                am_p = rdir / "adapter_meta.json"
                if not (td_p.is_file() and tm_p.is_file() and am_p.is_file()):
                    return False
                td_j = json.loads(td_p.read_text(encoding="utf-8"))
                tm_j = json.loads(tm_p.read_text(encoding="utf-8"))
                am_j = json.loads(am_p.read_text(encoding="utf-8"))
                td_prov = td_j.get("provenance") or {}
                td_th = str(td_j.get("training_hash") or "")
                tm_th = str(tm_j.get("training_hash") or "")
                am_th = str(am_j.get("training_hash") or "")
                if not td_th or td_th != tm_th or td_th != am_th or td_th != vf_th:
                    return False
                if td_prov.get("training_hash") and td_prov.get("training_hash") != td_th:
                    return False
                td_ds = str(td_j.get("dataset_sha256") or "")
                tm_ds = str(tm_j.get("dataset_sha256") or "")
                am_ds = str(am_j.get("dataset_sha256") or "")
                if not td_ds or td_ds != tm_ds or td_ds != am_ds:
                    return False
                if td_prov.get("dataset_sha256") and td_prov.get("dataset_sha256") != td_ds:
                    return False
                td_w_sha = str(td_j.get("weights_sha256") or "")
                am_w_sha = str(am_j.get("weights_sha256") or "")
                tm_w_sha = str(tm_j.get("weights_sha256") or "")
                if not td_w_sha or not am_w_sha or not tm_w_sha or td_w_sha != am_w_sha or td_w_sha != tm_w_sha or td_w_sha != vf_sw:
                    return False
                if td_prov.get("weights_sha256") and td_prov.get("weights_sha256") != td_w_sha:
                    return False
                if expected_spec_hash:
                    if (
                        str(td_prov.get("spec_hash") or "") != expected_spec_hash
                        or str(tm_j.get("spec_hash") or "") != expected_spec_hash
                        or str(am_j.get("spec_hash") or "") != expected_spec_hash
                    ):
                        return False
                w_name = str(am_j.get("weights_file") or "")
                if not w_name or Path(w_name).name != w_name or w_name in (".", ".."):
                    return False
                w_fp = rdir / w_name
                has_any_weight_file = any(
                    (p.name != "resume_state.pt") and (p.suffix.lower() in (".safetensors", ".bin", ".pt"))
                    for p in rdir.iterdir()
                    if p.is_file()
                )
                reap_p = rdir / "WEIGHTS_REAPED.json"
                if w_fp.is_file() or has_any_weight_file:
                    if reap_p.is_file() or not w_fp.is_file():
                        return False
                    if not is_train_completed(
                        run_id,
                        output_root,
                        expected_spec_hash=expected_spec_hash,
                        require_steps_and_weights=True,
                        expected_probe_sha256=expected_probe_sha256,
                        require_probe_trace=bool(require_export_probe_gate or expected_probe_sha256 is not None),
                    ):
                        return False
                else:
                    if not reap_p.is_file():
                        return False
                    reap_j = json.loads(reap_p.read_text(encoding="utf-8"))
                    if reap_j.get("run_id") != run_id or reap_j.get("status") != "weights_reaped":
                        return False
                    if str(reap_j.get("reaped_file") or "") != w_name:
                        return False
                    if str(reap_j.get("reaped_weights_sha256") or "") != vf_sw:
                        return False
                    if str(reap_j.get("training_hash") or "") != vf_th:
                        return False
                    if str(reap_j.get("dataset_sha256") or "") != td_ds:
                        return False
                    if expected_spec_hash and str(reap_j.get("spec_hash") or "") != expected_spec_hash:
                        return False
                    if require_export_probe_gate or expected_probe_sha256 is not None:
                        pt_reap_p = rdir / "probe_trace.jsonl"
                        if not pt_reap_p.is_file():
                            return False
                        reap_pt_sha = hashlib.sha256(pt_reap_p.read_bytes()).hexdigest()
                        for _doc_p in (tm_j, td_j, am_j):
                            _ps = str(_doc_p.get("probe_sha256") or "").strip()
                            _pts = str(_doc_p.get("probe_trace_sha256") or "").strip()
                            if len(_ps) != 64 or len(_pts) != 64 or _pts != reap_pt_sha:
                                return False
                            if expected_probe_sha256 and _ps != str(expected_probe_sha256).strip():
                                return False
            return True
        except Exception:
            return False

    for cand in (
        Path(results_dir) / f"metrics_{run_id}.json",
        eval_done_p,
    ):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("status") == "completed":
                    return True
            except Exception:
                continue
    return False


def is_run_verified(run_id: str, output_root: str | Path) -> bool:
    """Return True when `VERIFIED.json` exists with `status == 'verified'`."""
    cand = Path(output_root) / run_id / "VERIFIED.json"
    if cand.exists():
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("status") == "verified":
                return True
        except Exception:
            pass
    return False


def is_run_completed(
    run_id: str,
    results_dir: str | Path,
    output_root: str | Path,
    *,
    require_eval: bool = True,
    expected_spec_hash: Optional[str] = None,
    expected_eval_hash: Optional[str] = None,
    expected_core6_eval_hash: Optional[str] = None,
    wise_ft_lambdas: str = "1.0",
    expected_benchmarks: Optional[Sequence[str]] = None,
    expected_benchmark_counts: Optional[Dict[str, int]] = None,
    eval_only_source: Optional[str] = None,
    require_export_probe_gate: bool = False,
    expected_probe_sha256: Optional[str] = None,
) -> bool:
    """
    Idempotent lifecycle completion check strictly separating `TRAIN_DONE.json` vs `EVAL_DONE.json`.
    NEVER mistakes a `TRAIN_DONE.json`-only directory as evaluation-completed when `require_eval=True`.
    """
    if require_eval:
        return is_eval_completed(
            run_id,
            results_dir,
            output_root,
            expected_spec_hash=expected_spec_hash,
            expected_eval_hash=expected_eval_hash,
            expected_core6_eval_hash=expected_core6_eval_hash,
            wise_ft_lambdas=wise_ft_lambdas,
            expected_benchmarks=expected_benchmarks,
            expected_benchmark_counts=expected_benchmark_counts,
            eval_only_source=eval_only_source,
            require_export_probe_gate=require_export_probe_gate,
            expected_probe_sha256=expected_probe_sha256,
        )
    return is_train_completed(
        run_id,
        output_root,
        expected_spec_hash=expected_spec_hash,
        require_steps_and_weights=True,
        expected_probe_sha256=expected_probe_sha256,
        require_probe_trace=bool(require_export_probe_gate or expected_probe_sha256 is not None),
    )


def _pack_bundle_tar_zst(files: Sequence[Path], out_archive: Path) -> Path:
    """Pack run artifacts into a zstd-compressed tar archive (gzip fallback if zstandard absent)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for fp in files:
            if fp.exists():
                tf.add(str(fp), arcname=fp.name)
    raw = buf.getvalue()
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{out_archive}.tmp")
    try:
        import zstandard as zstd  # type: ignore

        cctx = zstd.ZstdCompressor(level=3)
        tmp.write_bytes(cctx.compress(raw))
    except ImportError:
        import gzip

        tmp.write_bytes(gzip.compress(raw, compresslevel=5))
    os.replace(str(tmp), str(out_archive))
    return out_archive


def _unpack_bundle_tar_zst(archive_path: Path, dest_dir: Path) -> None:
    """Extract a `.tar.zst` (or gzip fallback) bundle safely into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw = archive_path.read_bytes()
    tar_bytes: bytes
    if raw[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard as zstd  # type: ignore

        tar_bytes = zstd.ZstdDecompressor().decompress(raw)
    elif raw[:2] == b"\x1f\x8b":
        import gzip

        tar_bytes = gzip.decompress(raw)
    else:
        tar_bytes = raw
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_dir.resolve())):
                raise ValueError(f"Unsafe tar path traversal detected: {member.name!r}")
        try:
            tf.extractall(path=str(dest_dir), filter="data")
        except TypeError:
            tf.extractall(path=str(dest_dir))


class PrivateHFSyncClient:
    """Private-only HuggingFace Hub sync & rolling-checkpoint cleanup client."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_HF_PRIVATE_REPO,
        subdir: str = DEFAULT_HF_SUBDIR,
        hf_api_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.repo_id = repo_id
        self.subdir = subdir
        self._hf_api_factory = hf_api_factory
        self._api: Any = None
        self._verified_private = False

    def _get_api(self) -> Any:
        if self._api is not None:
            return self._api
        if self._hf_api_factory is not None:
            self._api = self._hf_api_factory()
            return self._api
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token  # type: ignore

                token = get_token()
            except Exception:
                token = None
        if not token:
            return None
        from huggingface_hub import HfApi  # type: ignore

        self._api = HfApi(token=token)
        return self._api

    @property
    def available(self) -> bool:
        return self._get_api() is not None

    def ensure_private(self) -> Any:
        api = self._get_api()
        if api is None:
            return None
        if not self._verified_private:
            info = api.repo_info(repo_id=self.repo_id, repo_type="model")
            if not bool(getattr(info, "private", False)):
                raise PermissionError(
                    f"Refusing to access or upload to non-private HuggingFace repo {self.repo_id!r}!"
                )
            self._verified_private = True
        return api

    def list_remote_files(self, prefix: Optional[str] = None) -> Set[str]:
        try:
            api = self.ensure_private()
            if api is None:
                return set()
            info = api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True)
            siblings = getattr(info, "siblings", []) or []
            names = {str(getattr(s, "rfilename", "")) for s in siblings if getattr(s, "rfilename", None)}
            if prefix:
                return {n for n in names if n.startswith(prefix)}
            return names
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal list_remote_files failure: {exc}")
            return set()

    def file_exists(
        self,
        remote_path: str,
        *,
        revision: Optional[str] = None,
        require_revision: bool = False,
    ) -> bool:
        try:
            api = self.ensure_private()
            if api is None:
                return False
            import inspect as _insp

            def _accepts_kw(fn: Any, kw_name: str) -> bool:
                try:
                    sig = _insp.signature(fn)
                    return kw_name in sig.parameters or any(
                        p.kind == _insp.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                except Exception:
                    return False

            if hasattr(api, "get_paths_info"):
                kw_p: Dict[str, Any] = {"repo_id": self.repo_id, "paths": [remote_path], "repo_type": "model"}
                if revision is not None:
                    if _accepts_kw(api.get_paths_info, "revision"):
                        kw_p["revision"] = revision
                    elif require_revision:
                        raise RuntimeError(f"api.get_paths_info does not support pinned revision={revision!r}")
                infos = api.get_paths_info(**kw_p)
                return bool(infos)
            if hasattr(api, "file_exists"):
                kw_f: Dict[str, Any] = {"repo_id": self.repo_id, "filename": remote_path, "repo_type": "model"}
                if revision is not None:
                    if _accepts_kw(api.file_exists, "revision"):
                        kw_f["revision"] = revision
                    elif require_revision:
                        raise RuntimeError(f"api.file_exists does not support pinned revision={revision!r}")
                return bool(api.file_exists(**kw_f))
            kw_r: Dict[str, Any] = {"repo_id": self.repo_id, "repo_type": "model", "files_metadata": True}
            if revision is not None:
                if _accepts_kw(api.repo_info, "revision"):
                    kw_r["revision"] = revision
                elif require_revision:
                    raise RuntimeError(f"api.repo_info does not support pinned revision={revision!r}")
            info = api.repo_info(**kw_r)
            siblings = getattr(info, "siblings", []) or []
            return any(getattr(s, "rfilename", None) == remote_path for s in siblings)
        except PermissionError:
            raise
        except Exception as exc:
            cls_name = type(exc).__name__
            exc_lower = str(exc).lower()
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if (
                cls_name == "RevisionNotFoundError"
                or ("revision" in exc_lower and "not found" in exc_lower)
                or (
                    (cls_name == "RepositoryNotFoundError" or ("repository" in exc_lower and "not found" in exc_lower))
                    and (revision is not None or status_code != 404)
                )
            ):
                http_tag = f", HTTP {status_code}" if status_code is not None else ""
                raise RuntimeError(
                    f"[hf-sync] file_exists check failed — repository/revision error ({cls_name}{http_tag}, revision={revision!r}) for {remote_path}: {exc}"
                ) from exc
            if isinstance(exc, FileNotFoundError) and status_code in (None, 404):
                return False
            if cls_name == "EntryNotFoundError" and status_code in (None, 404):
                return False
            if revision is None and status_code == 404:
                return False
            if status_code is not None:
                raise RuntimeError(
                    f"[hf-sync] file_exists HTTP {status_code} failure ({cls_name}, revision={revision!r}) for {remote_path}: {exc}"
                ) from exc
            raise RuntimeError(f"[hf-sync] file_exists check failed for {remote_path}: {exc}") from exc

    def get_repo_revision(self) -> Optional[str]:
        try:
            api = self.ensure_private()
            if api is None or not hasattr(api, "repo_info"):
                return None
            info = api.repo_info(repo_id=self.repo_id, repo_type="model")
            rev = getattr(info, "sha", None)
            return str(rev) if rev else None
        except PermissionError:
            raise
        except Exception:
            return None

    def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        commit_message: str,
        *,
        parent_commit: Optional[str] = None,
        require_cas: bool = False,
    ) -> bool:
        p = Path(local_path)
        if not p.exists():
            return False
        if require_cas and (not parent_commit or not str(parent_commit).strip()):
            warnings.warn(f"[hf-sync] Refusing CAS upload for {remote_path}: missing parent_commit revision")
            return False
        try:
            api = self.ensure_private()
            if api is None:
                return False
            kwargs: Dict[str, Any] = {
                "path_or_fileobj": str(p),
                "path_in_repo": remote_path,
                "repo_id": self.repo_id,
                "repo_type": "model",
                "commit_message": commit_message,
            }
            if parent_commit is not None:
                import inspect as _insp

                supports_cas = False
                try:
                    sig = _insp.signature(api.upload_file)
                    if "parent_commit" in sig.parameters or any(
                        param.kind == _insp.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                    ):
                        kwargs["parent_commit"] = parent_commit
                        supports_cas = True
                except Exception:
                    supports_cas = False
                if require_cas and not supports_cas:
                    warnings.warn(
                        f"[hf-sync] Refusing CAS upload for {remote_path}: api.upload_file does not support parent_commit"
                    )
                    return False
            for _rl_try in range(8):
                try:
                    api.upload_file(**kwargs)
                    return True
                except Exception as _up_exc:
                    _st_c = getattr(getattr(_up_exc, "response", None), "status_code", None)
                    _err_l = str(_up_exc).lower()
                    _is_429 = (_st_c == 429) or ("429 client error" in _err_l) or ("rate limit" in _err_l)
                    _is_409 = (_st_c == 409) or ("409 client error" in _err_l) or ("another commit operation" in _err_l)
                    _is_noncas_412 = (parent_commit is None) and ((_st_c == 412) or ("412 client error" in _err_l))
                    if self._hf_api_factory is None and ("PYTEST_CURRENT_TEST" not in os.environ) and _rl_try < 7:
                        if _is_429:
                            time.sleep(min(120.0, 10.0 * (2**_rl_try)))
                            continue
                        if _is_409 or _is_noncas_412:
                            time.sleep(0.8 + random.uniform(0.3, 1.6) * (_rl_try + 1))
                            continue
                    raise
            return False
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal upload_file failure for {remote_path}: {exc}")
            return False

    def download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        *,
        revision: Optional[str] = None,
        require_revision: bool = False,
    ) -> bool:
        try:
            api = self.ensure_private()
            if api is None or not self.file_exists(remote_path, revision=revision, require_revision=require_revision):
                return False
            dst = Path(local_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            import inspect as _insp

            if hasattr(api, "hf_hub_download"):
                kw_dl: Dict[str, Any] = {"repo_id": self.repo_id, "filename": remote_path, "repo_type": "model"}
                if revision is not None:
                    try:
                        sig_dl = _insp.signature(api.hf_hub_download)
                        sup_rev = "revision" in sig_dl.parameters or any(
                            p.kind == _insp.Parameter.VAR_KEYWORD for p in sig_dl.parameters.values()
                        )
                    except Exception:
                        sup_rev = False
                    if sup_rev:
                        kw_dl["revision"] = revision
                    elif require_revision:
                        warnings.warn(f"[hf-sync] Refusing unpinned download_file for {remote_path}: api.hf_hub_download lacks revision")
                        return False
                downloaded = api.hf_hub_download(**kw_dl)
                if Path(downloaded).resolve() != dst.resolve():
                    shutil.copy2(downloaded, dst)
                return True
            from huggingface_hub import hf_hub_download  # type: ignore

            kw_hdl: Dict[str, Any] = {
                "repo_id": self.repo_id,
                "filename": remote_path,
                "repo_type": "model",
                "token": getattr(api, "token", None),
            }
            if revision is not None:
                kw_hdl["revision"] = revision
            downloaded = hf_hub_download(**kw_hdl)
            shutil.copy2(downloaded, dst)
            return True
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal download_file failure for {remote_path}: {exc}")
            return False

    def delete_file(
        self,
        remote_path: str,
        commit_message: str = "neo_modern: prune rolling ckpt",
        *,
        parent_commit: Optional[str] = None,
        require_cas: bool = False,
    ) -> bool:
        if require_cas and (not parent_commit or not str(parent_commit).strip()):
            warnings.warn(f"[hf-sync] Refusing CAS delete for {remote_path}: missing parent_commit revision")
            return False
        try:
            api = self.ensure_private()
            if api is None or not self.file_exists(
                remote_path,
                revision=parent_commit if parent_commit else None,
                require_revision=require_cas,
            ):
                return False
            kwargs: Dict[str, Any] = {
                "path_in_repo": remote_path,
                "repo_id": self.repo_id,
                "repo_type": "model",
                "commit_message": commit_message,
            }
            if parent_commit is not None:
                import inspect as _insp

                supports_cas = False
                try:
                    sig = _insp.signature(api.delete_file)
                    if "parent_commit" in sig.parameters or any(
                        param.kind == _insp.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                    ):
                        kwargs["parent_commit"] = parent_commit
                        supports_cas = True
                except Exception:
                    supports_cas = False
                if require_cas and not supports_cas:
                    warnings.warn(
                        f"[hf-sync] Refusing CAS delete for {remote_path}: api.delete_file does not support parent_commit"
                    )
                    return False
            for _rl_try in range(8):
                try:
                    api.delete_file(**kwargs)
                    return True
                except Exception as _del_exc:
                    _st_c = getattr(getattr(_del_exc, "response", None), "status_code", None)
                    _err_l = str(_del_exc).lower()
                    _is_429 = (_st_c == 429) or ("429 client error" in _err_l) or ("rate limit" in _err_l)
                    _is_409 = (_st_c == 409) or ("409 client error" in _err_l) or ("another commit operation" in _err_l)
                    _is_noncas_412 = (parent_commit is None) and ((_st_c == 412) or ("412 client error" in _err_l))
                    if self._hf_api_factory is None and ("PYTEST_CURRENT_TEST" not in os.environ) and _rl_try < 7:
                        if _is_429:
                            time.sleep(min(120.0, 10.0 * (2**_rl_try)))
                            continue
                        if _is_409 or _is_noncas_412:
                            time.sleep(0.8 + random.uniform(0.3, 1.6) * (_rl_try + 1))
                            continue
                    raise
            return False
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal delete_file failure for {remote_path}: {exc}")
            return False

    def commit_batch(
        self,
        uploads: Sequence[Tuple[str | Path, str]] = (),
        deletes: Sequence[str] = (),
        commit_message: str = "neo_modern: batch sync",
    ) -> bool:
        valid_uploads = [(Path(lp), str(rp)) for lp, rp in uploads if Path(lp).exists()]
        valid_deletes = [str(dp) for dp in deletes if str(dp).strip()]
        if not valid_uploads and not valid_deletes:
            return True
        try:
            api = self.ensure_private()
            if api is None:
                return False
            if self._hf_api_factory is not None or not hasattr(api, "create_commit"):
                all_ok = True
                for lp, rp in valid_uploads:
                    if not self.upload_file(lp, rp, commit_message=commit_message):
                        all_ok = False
                for dp in valid_deletes:
                    self.delete_file(dp, commit_message=commit_message)
                return all_ok
            from huggingface_hub import CommitOperationAdd, CommitOperationDelete  # type: ignore

            ops: List[Any] = [
                CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp))
                for lp, rp in valid_uploads
            ]
            for dp in valid_deletes:
                if self.file_exists(dp):
                    ops.append(CommitOperationDelete(path_in_repo=dp))
            if not ops:
                return True
            for _rl_try in range(10):
                try:
                    api.create_commit(
                        repo_id=self.repo_id,
                        repo_type="model",
                        operations=ops,
                        commit_message=commit_message,
                    )
                    return True
                except Exception as _b_exc:
                    _st_c = getattr(getattr(_b_exc, "response", None), "status_code", None)
                    _err_l = str(_b_exc).lower()
                    _is_429 = (_st_c == 429) or ("429 client error" in _err_l) or ("rate limit" in _err_l)
                    _is_409 = (_st_c == 409) or ("409 client error" in _err_l) or ("another commit operation" in _err_l)
                    _is_412 = (_st_c == 412) or ("412 client error" in _err_l)
                    if ("PYTEST_CURRENT_TEST" not in os.environ) and _rl_try < 9:
                        if _is_429:
                            time.sleep(min(90.0, 8.0 * (1.8**_rl_try)) + random.uniform(0.5, 2.5))
                            continue
                        if _is_409 or _is_412:
                            time.sleep(0.8 + random.uniform(0.3, 1.6) * (_rl_try + 1))
                            continue
                    raise
            return False
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal commit_batch failure ({commit_message}): {exc}")
            return False


def sync_run_to_private_hf(
    run_id: str,
    files: Sequence[str | Path],
    *,
    repo_id: str = DEFAULT_HF_PRIVATE_REPO,
    subdir: str = DEFAULT_HF_SUBDIR,
    hf_api_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """
    Upload lightweight run artifacts to `yang31210999/gemini-icml2027-ops/llm_neo_2027/<run_id>/`
    ONLY after verifying `repo_info.private == True`. Falls back cleanly if `HF_TOKEN` is absent.
    """
    client = PrivateHFSyncClient(repo_id=repo_id, subdir=subdir, hf_api_factory=hf_api_factory)
    if not client.available:
        return {"synced": False, "reason": "pending_no_hf_token", "run_id": run_id}
    client.ensure_private()

    uploaded: List[str] = []
    for fpath in files:
        p = Path(fpath)
        if not p.exists():
            continue
        remote_path = f"{subdir}/{run_id}/{p.name}"
        if client.upload_file(p, remote_path, commit_message=f"neo_modern: archive {run_id}/{p.name}"):
            uploaded.append(remote_path)

    return {"synced": True, "repo_id": repo_id, "uploaded": uploaded}


def _is_hf_hub_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")


class _NoopHFSyncClient:
    """Inert HF sync stub used when `--no_hf_sync` or empty `hf_repo_id` is configured."""

    def __init__(self, subdir: str = DEFAULT_HF_SUBDIR) -> None:
        self.repo_id = ""
        self.subdir = subdir

    @property
    def available(self) -> bool:
        return False

    def ensure_private(self) -> Any:
        return None

    def list_remote_files(self, prefix: Optional[str] = None) -> Set[str]:
        return set()

    def file_exists(
        self,
        remote_path: str,
        *,
        revision: Optional[str] = None,
        require_revision: bool = False,
    ) -> bool:
        return False

    def get_repo_revision(self) -> Optional[str]:
        return None

    def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        commit_message: str,
        *,
        parent_commit: Optional[str] = None,
        require_cas: bool = False,
    ) -> bool:
        return False

    def download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        *,
        revision: Optional[str] = None,
        require_revision: bool = False,
    ) -> bool:
        return False

    def delete_file(
        self,
        remote_path: str,
        commit_message: str = "",
        *,
        parent_commit: Optional[str] = None,
        require_cas: bool = False,
    ) -> bool:
        return False

    def commit_batch(
        self,
        uploads: Sequence[Tuple[str | Path, str]] = (),
        deletes: Sequence[str] = (),
        commit_message: str = "",
    ) -> bool:
        return False


def resolve_hf_sync_client(
    *,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    subdir: str = DEFAULT_HF_SUBDIR,
    hf_api_factory: Optional[Callable[[], Any]] = None,
) -> Any:
    """
    Instantiate `PrivateHFSyncClient` or return inert `_NoopHFSyncClient` when disabled (`hf_sync=False`
    or empty `hf_repo_id`). Raises `ValueError` immediately when remote sync is enabled while
    `HF_HUB_OFFLINE` is set to `1`/`true`/`yes`.
    """
    repo_clean = "" if hf_repo_id is None else str(hf_repo_id).strip()
    if (not hf_sync) or (not repo_clean):
        return _NoopHFSyncClient(subdir=subdir)
    if _is_hf_hub_offline():
        raise ValueError(
            "Cannot enable HF remote sync while HF_HUB_OFFLINE=1; pass --no_hf_sync for offline mode or unset HF_HUB_OFFLINE"
        )
    return PrivateHFSyncClient(repo_id=repo_clean, subdir=subdir, hf_api_factory=hf_api_factory)


def _export_targets_for_spec(base_export_dir: Path, wise_ft_lambdas: str) -> List[Tuple[float, Path]]:
    lambdas = [float(x.strip()) for x in wise_ft_lambdas.split(",") if x.strip()]
    if len(lambdas) == 1:
        return [(lambdas[0], base_export_dir)]
    return [(lam, Path(f"{base_export_dir}_lam{lam:g}")) for lam in lambdas]


WAVE3_POSITIVE_DATACENTER_GPU_ALLOWLIST: Tuple[str, ...] = (
    "a100",
    "a100x",
    "h100",
    "h200",
    "b200",
    "b300",
    "gh200",
    "rtx pro 6000",
    "pro 6000",
    "rtx 6000 ada",
    "l40s",
    "a40",
)
WAVE3_CONSUMER_GPU_DENYLIST: Tuple[str, ...] = (
    "5090",
    "4090",
    "3090",
    "4080",
    "3080",
    "geforce",
    "titan",
)


def validate_wave3_datacenter_hardware(profile: HardwareProfile, *, context_label: str = "Wave-3") -> None:
    """Enforce strictly 1 positive-allowlisted >=75 GiB datacenter GPU (zero consumer GeForce/5090/unlisted GPUs)."""
    min_vram = min((float(getattr(d, "vram_gb", 0.0)) for d in (profile.devices or [])), default=0.0)
    if len(profile.devices) != 1 or min_vram < 75.0:
        raise RuntimeError(
            f"{context_label} requires strictly 1 datacenter GPU with >=75 GiB VRAM "
            f"(A100-80G / PRO 6000 96G / H100 / H200 / B200), got {len(profile.devices)} devices with min VRAM {min_vram:.1f} GiB."
        )
    bad_consumer = [
        d.name for d in profile.devices if any(tok in d.name.lower() for tok in WAVE3_CONSUMER_GPU_DENYLIST)
    ]
    if bad_consumer:
        raise RuntimeError(f"{context_label} strictly rejects consumer GeForce/5090 hardware: {bad_consumer}")
    unlisted = [
        d.name
        for d in profile.devices
        if not any(
            re.search(rf"(?<![a-z0-9]){re.escape(allow_tok)}(?![a-z0-9])", d.name.lower()) is not None
            for allow_tok in WAVE3_POSITIVE_DATACENTER_GPU_ALLOWLIST
        )
    ]
    if unlisted:
        raise RuntimeError(
            f"{context_label} requires positive datacenter GPU allowlist {WAVE3_POSITIVE_DATACENTER_GPU_ALLOWLIST}, got unlisted GPU: {unlisted}"
        )
    env_ws_w3 = int(os.environ.get("WORLD_SIZE", "1") or "1")
    raw_vis_w3 = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_vis_w3 is not None and len([t.strip() for t in raw_vis_w3.split(",") if t.strip()]) != 1:
        raise RuntimeError(f"{context_label} requires CUDA_VISIBLE_DEVICES to bind 1 GPU, got {raw_vis_w3!r}")
    if profile.batch_schedule.world_size != 1 or env_ws_w3 != 1:
        raise RuntimeError(
            f"{context_label} requires world_size=1 & WORLD_SIZE=1, got ({profile.batch_schedule.world_size}, {env_ws_w3})"
        )


def resolve_physical_cuda_devices(gpu_count: int) -> List[str]:
    """
    Resolve actual physical CUDA device IDs/UUIDs from `CUDA_VISIBLE_DEVICES` when set
    (e.g. `'5,7'` -> `['5', '7']`), preventing multi-GPU worker remapping back to `'0,1'`.
    """
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_vis:
        toks = [t.strip() for t in raw_vis.split(",") if t.strip()]
        if toks:
            return toks
    return [str(i) for i in range(max(1, gpu_count))]


def _run_eval_subprocess(
    model_path: Path,
    run_id: str,
    results_dir: Path,
    eval_limit: Optional[int],
    gpu_mem_util: float,
    cuda_visible_device: Optional[int | str] = None,
    parent_run_id: Optional[str] = None,
    partial_name: str = "partial_metrics.json",
    code_eval_protocol: CodeEvalProtocol = "P0_default",
    include_zebralogic: bool = False,
    zebralogic_cache_jsonl: Optional[str] = None,
    target_benchmarks: Optional[Sequence[str]] = None,
    owned_ephemeral_export: bool = False,
    cleanup_model_dir: bool = False,
    provenance_dir: Optional[Path] = None,
    output_root: Optional[Path] = None,
    require_blind_freeze_json: Optional[str] = None,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    no_remote_partial_recovery: bool = False,
    expected_weights_sha256: Optional[str] = None,
    expected_source_weights_sha256: Optional[str] = None,
    expected_training_hash: Optional[str] = None,
    expected_spec_hash: Optional[str] = None,
    expected_eval_hash: Optional[str] = None,
    expected_core6_eval_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Run benchmark evaluation in a clean subprocess (isolating VRAM and CUDA_VISIBLE_DEVICES)."""
    cmd = [
        sys.executable,
        "-m",
        "neo_modern.orchestrator",
        "--eval_only_dir",
        str(model_path),
        "--eval_only_run_id",
        run_id,
        "--results_dir",
        str(results_dir),
        "--eval_vllm_mem_util",
        str(gpu_mem_util),
        "--eval_partial_name",
        partial_name,
        "--code_eval_protocol",
        code_eval_protocol,
    ]
    if no_remote_partial_recovery:
        cmd.append("--no_remote_partial_recovery")
    if not hf_sync:
        cmd.append("--no_hf_sync")
    if hf_repo_id is not None and hf_repo_id != DEFAULT_HF_PRIVATE_REPO:
        cmd.extend(["--hf_repo_id", str(hf_repo_id)])
    if include_zebralogic:
        cmd.append("--include_zebralogic")
    if zebralogic_cache_jsonl:
        cmd.extend(["--zebralogic_cache_jsonl", str(zebralogic_cache_jsonl)])
    if target_benchmarks:
        cmd.extend(["--target_benchmarks", ",".join(target_benchmarks)])
    if owned_ephemeral_export:
        cmd.append("--owned_ephemeral_export")
    if cleanup_model_dir:
        cmd.append("--cleanup_model_dir")
    if provenance_dir is not None:
        cmd.extend(["--provenance_dir", str(provenance_dir)])
    if output_root is not None:
        cmd.extend(["--output_root", str(output_root)])
    if require_blind_freeze_json:
        cmd.extend(["--require_blind_freeze_json", str(require_blind_freeze_json)])
    if parent_run_id:
        cmd.extend(["--eval_parent_run_id", parent_run_id])
    if eval_limit is not None:
        cmd.extend(["--eval_limit", str(eval_limit)])
    for flag_n, flag_v in (
        ("--expected_weights_sha256", expected_weights_sha256),
        ("--expected_source_weights_sha256", expected_source_weights_sha256),
        ("--expected_training_hash", expected_training_hash),
        ("--expected_spec_hash", expected_spec_hash),
        ("--expected_eval_hash", expected_eval_hash),
        ("--expected_core6_eval_hash", expected_core6_eval_hash),
    ):
        if flag_v:
            cmd.extend([flag_n, str(flag_v)])
    env = dict(os.environ)
    if cuda_visible_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_device)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
        if is_oom_exception(err_msg):
            raise torch.OutOfMemoryError(err_msg)
        raise RuntimeError(f"Eval subprocess failed for {run_id}: {err_msg[-600:]}")
    metrics_path = results_dir / f"metrics_{run_id}.json"
    return json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {"status": "completed"}


def _manifest_name_for_spec(spec: ExperimentSpec) -> str:
    if spec.stage == "stage2_eval_only":
        return "stage2_eval_only"
    if spec.stage.startswith("stage2"):
        return "stage2"
    return "stage1"


def _run_train_subprocess(
    spec: ExperimentSpec,
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    cuda_visible_device: int | str,
    enable_companion_stream: bool,
    save_every_steps: Optional[int] = None,
    zebralogic_cache_jsonl: Optional[str] = None,
    require_probe: bool = False,
    train_only_no_eval: bool = False,
    eval_pending_only: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
) -> Dict[str, Any]:
    """Launch a single experiment in an isolated subprocess bound to physical `CUDA_VISIBLE_DEVICES=cuda_visible_device`."""
    spec_json = json.dumps(asdict(spec), allow_nan=False)
    cmd = [
        sys.executable,
        "-m",
        "neo_modern.orchestrator",
        "--manifest",
        _manifest_name_for_spec(spec),
        "--single_run_id",
        spec.run_id,
        "--tier",
        spec.tier,
        "--spec_json",
        spec_json,
        "--dataset_jsonl",
        dataset_jsonl,
        "--output_root",
        str(output_root),
        "--results_dir",
        str(results_dir),
    ]
    if probe_jsonl:
        cmd.extend(["--probe_jsonl", probe_jsonl])
    if save_every_steps is not None:
        cmd.extend(["--save_every_steps", str(save_every_steps)])
    eff_zl = zebralogic_cache_jsonl or spec.zebralogic_cache_jsonl
    if eff_zl:
        cmd.extend(["--zebralogic_cache_jsonl", str(eff_zl)])
    if require_probe:
        cmd.append("--require_probe")
    if train_only_no_eval:
        cmd.append("--train_only_no_eval")
    if eval_pending_only:
        cmd.append("--eval_pending_only")
    if require_blind_freeze_json:
        cmd.extend(["--require_blind_freeze_json", str(require_blind_freeze_json)])
    if skip_blind_freeze_barrier:
        cmd.append("--skip_blind_freeze_barrier")
    if not hf_sync:
        cmd.append("--no_hf_sync")
    if hf_repo_id is not None and hf_repo_id != DEFAULT_HF_PRIVATE_REPO:
        cmd.extend(["--hf_repo_id", str(hf_repo_id)])
    if enable_companion_stream and not (spec.on_policy_prob > 0.0 or spec.disallow_oom_mb_backoff):
        cmd.append("--enable_companion_stream")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_device)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
        raise RuntimeError(f"Worker GPU {cuda_visible_device} failed on {spec.run_id}: {err_msg[-800:]}")
    out_txt = (proc.stdout or "").strip()
    if out_txt:
        try:
            last_brace = out_txt.rfind("{")
            if last_brace != -1:
                parsed = json.loads(out_txt[last_brace:])
                if isinstance(parsed, dict) and parsed.get("run_id") == spec.run_id:
                    return parsed
        except Exception:
            pass
    return {"run_id": spec.run_id, "status": "completed", "gpu_index": cuda_visible_device}


def validate_spec_hardware_and_schedule(
    spec: ExperimentSpec,
    profile: HardwareProfile,
    *,
    enable_companion_stream: bool = False,
) -> Tuple[BatchSchedule, bool]:
    """
    Validate hardware VRAM constraints (>=130 GiB for 4B Full-KD; >=80 GiB & locked `(8,2)` for
    Batch 2C GKD+controls; `mb=1` for 4B LoRA on 80G), and disable companion / OOM backoff for 2C.
    """
    min_vram = min((d.vram_gb for d in profile.devices), default=0.0)
    in_pytest = "PYTEST_CURRENT_TEST" in os.environ
    allow_80g_all = (os.environ.get("NEO_ALLOW_80G_ALL_STAGE2") == "1") and (not in_pytest)
    allow_94g_130 = allow_80g_all or ((os.environ.get("NEO_ALLOW_94G_FOR_130G_SPECS") == "1") and (not in_pytest))
    eff_req_vram = (
        75.0
        if (allow_80g_all and spec.require_min_vram_gib == 130)
        else (90.0 if (allow_94g_130 and spec.require_min_vram_gib == 130) else float(spec.require_min_vram_gib))
    )
    if spec.require_min_vram_gib > 0 and ((not profile.devices) or min_vram < eff_req_vram):
        raise RuntimeError(
            f"Hardware pre-flight rejected {spec.run_id}: requires >= {spec.require_min_vram_gib} GiB VRAM, "
            f"detected min device VRAM {min_vram:.1f} GiB (devices={len(profile.devices)})."
        )
    sched = profile.batch_schedule
    is_wave3 = spec.stage.startswith("stage2_wave3") or spec.batch_group.startswith("W3_")
    if is_wave3:
        validate_wave3_datacenter_hardware(profile, context_label=f"Wave-3 spec {spec.run_id}")
    is_batch_2c = (spec.batch_group == "2C") or (spec.stage == "stage2_batch2c")
    if is_batch_2c:
        # Batch 2C is locked to strictly 1 physical GPU with exact (mb=8, ga=2) (~34.4 GiB empirical single-stream VRAM)
        eff_2c_min = 75.0 if allow_80g_all else (90.0 if allow_94g_130 else 130.0)
        if len(profile.devices) != 1 or min_vram < eff_2c_min:
            raise RuntimeError(
                f"Batch 2C GKD {spec.run_id} requires strictly 1 physical >=130 GiB GPU (H200/B200) for locked (mb=8, ga=2), "
                f"detected {len(profile.devices)} devices with min VRAM {min_vram:.1f} GiB."
            )
        env_ws = int(os.environ.get("WORLD_SIZE", "1") or "1")
        raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if raw_vis is not None:
            vis_list = [t.strip() for t in raw_vis.split(",") if t.strip()]
            if len(vis_list) != 1:
                raise RuntimeError(
                    f"Batch 2C GKD {spec.run_id} requires CUDA_VISIBLE_DEVICES to bind exactly 1 GPU, "
                    f"got {raw_vis!r} (count={len(vis_list)})."
                )
        if sched.world_size != 1 or env_ws != 1:
            raise RuntimeError(
                f"Batch 2C GKD {spec.run_id} requires world_size=1 & WORLD_SIZE=1 so exact micro-batch grouping (8,2) "
                f"never changes; detected sched.world_size={sched.world_size}, env WORLD_SIZE={env_ws}."
            )
        sched = BatchSchedule(
            per_device_batch_size=8,
            grad_accum_steps=2,
            world_size=1,
            target_micro_sequences_per_step=16,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=0.0,
        )
        return sched, False

    if profile.devices and "4B" in spec.student_model and spec.parameterization == "full" and min_vram < 170.0:
        per_rank = max(1, sched.target_micro_sequences_per_step // max(1, sched.world_size))
        cap_full = 1 if (allow_80g_all and min_vram < 88.0) else (2 if (allow_94g_130 and min_vram < 120.0) else 4)
        mb_full = min(sched.per_device_batch_size, cap_full)
        while mb_full > 1 and per_rank % mb_full != 0:
            mb_full //= 2
        sched = BatchSchedule(
            per_device_batch_size=mb_full,
            grad_accum_steps=per_rank // mb_full,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=(0.0 if (allow_94g_130 and min_vram < 120.0) else sched.companion_vllm_gpu_mem_util),
        )

    if profile.devices and 48.0 <= min_vram < 90.0 and "4B" in spec.student_model and spec.parameterization != "full":
        per_rank = max(1, sched.target_micro_sequences_per_step // max(1, sched.world_size))
        sched = BatchSchedule(
            per_device_batch_size=1,
            grad_accum_steps=per_rank,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=0.0 if (spec.on_policy_prob > 0.0 or spec.disallow_oom_mb_backoff) else sched.companion_vllm_gpu_mem_util,
        )
    eff_companion = bool(enable_companion_stream)
    if os.environ.get("NEO_SECONDARY_STREAM") == "1" and not is_batch_2c:
        per_rank = max(1, sched.target_micro_sequences_per_step // max(1, sched.world_size))
        max_mb = int(os.environ.get("NEO_SECONDARY_MAX_MB", "4") or "4")
        sec_mb = min(sched.per_device_batch_size, max_mb)
        while sec_mb > 1 and per_rank % sec_mb != 0:
            sec_mb //= 2
        sched = BatchSchedule(
            per_device_batch_size=sec_mb,
            grad_accum_steps=per_rank // sec_mb,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=0.0,
        )
        eff_companion = False
    if os.environ.get("NEO_FORCE_MB") and "PYTEST_CURRENT_TEST" not in os.environ:
        per_rank = max(1, sched.target_micro_sequences_per_step // max(1, sched.world_size))
        req_mb = int(os.environ["NEO_FORCE_MB"])
        if req_mb <= 0 or per_rank % req_mb != 0:
            raise ValueError(
                f"NEO_FORCE_MB={req_mb} does not evenly divide target_micro_sequences_per_step={per_rank} for {spec.run_id}!"
            )
        sched = BatchSchedule(
            per_device_batch_size=req_mb,
            grad_accum_steps=per_rank // req_mb,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=True,
            companion_vllm_gpu_mem_util=0.0,
        )
        eff_companion = False
    if spec.on_policy_prob > 0.0 or spec.disallow_oom_mb_backoff:
        eff_companion = False
        sched = BatchSchedule(
            per_device_batch_size=sched.per_device_batch_size,
            grad_accum_steps=sched.grad_accum_steps,
            world_size=sched.world_size,
            target_micro_sequences_per_step=sched.target_micro_sequences_per_step,
            gradient_checkpointing=sched.gradient_checkpointing,
            companion_vllm_gpu_mem_util=0.0,
        )
    return sched, eff_companion


def _collect_software_stack_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {
        "torch": getattr(torch, "__version__", None),
        "cuda": getattr(torch.version, "cuda", None),
        "transformers": None,
        "peft": None,
        "vllm": None,
    }
    for pkg in ("transformers", "peft", "vllm"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", None)
        except Exception:
            versions[pkg] = None
    return versions


def _expected_benchmarks_for_spec(
    spec: ExperimentSpec,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]],
) -> Optional[List[str]]:
    if spec.target_benchmarks:
        return list(spec.target_benchmarks)
    if benchmark_suites is not None:
        return list(benchmark_suites.keys())
    base = ["mmlu", "arc_challenge", "gsm8k", "math500", "humaneval_plus", "mbpp_plus"]
    if spec.include_zebralogic:
        base.append("zebralogic")
    return base


def _expected_benchmark_counts_for_spec(
    spec: ExperimentSpec,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]],
) -> Dict[str, int]:
    exp_b = _expected_benchmarks_for_spec(spec, benchmark_suites) or []
    counts: Dict[str, int] = {}
    for b in exp_b:
        raw_n: Optional[int] = None
        if benchmark_suites is not None and b in benchmark_suites:
            raw_n = len(benchmark_suites[b])
        elif b in CANONICAL_BENCHMARK_ITEM_COUNTS:
            raw_n = CANONICAL_BENCHMARK_ITEM_COUNTS[b]
        if raw_n is not None and raw_n > 0:
            counts[b] = min(raw_n, int(spec.eval_limit)) if spec.eval_limit is not None else raw_n
    return counts


def _expected_core6_eval_hash_for_spec(spec: ExperimentSpec) -> str:
    return compute_core6_eval_protocol_hash(spec.code_eval_protocol)


def _expected_zebralogic_eval_hash_for_spec(spec: ExperimentSpec) -> Optional[str]:
    return compute_zebralogic_eval_hash(
        include_zebralogic=spec.include_zebralogic,
        zebralogic_sha256=(ZEBRALOGIC_CSP_500_SHA256 if spec.include_zebralogic else None),
    )


def _expected_eval_hash_for_spec(spec: ExperimentSpec) -> str:
    return compute_eval_protocol_hash(
        spec.code_eval_protocol,
        include_zebralogic=spec.include_zebralogic,
        zebralogic_sha256=(ZEBRALOGIC_CSP_500_SHA256 if spec.include_zebralogic else None),
    )


BLIND_FREEZE_SELECTORS: Tuple[str, ...] = (
    "min_u1",
    "min_effective_lr",
    "min_func_drift_kl",
    "min_val_fkl",
    "max_cka_d25",
    "min_cka_d100",
)

BLIND_FREEZE_SELECTOR_DIRECTIONS: Tuple[Tuple[str, bool], ...] = (
    ("min_u1", True),
    ("min_effective_lr", True),
    ("min_func_drift_kl", True),
    ("min_val_fkl", True),
    ("max_cka_d25", False),
    ("min_cka_d100", True),
)


def compute_canonical_spec_amplitude_metrics(spec: ExperimentSpec) -> Dict[str, float]:
    """Compute canonical update-amplitude invariants directly from `ExperimentSpec` (never trusting mutable manifest fields)."""
    from .scaling import compute_update_amplitude_metrics, resolve_scaling_spec

    sc_spec = resolve_scaling_spec(
        spec.parameterization,
        spec.scaling_rule,
        lora_rank=spec.lora_rank,
        ref_rank=spec.ref_rank,
        ref_scaling=spec.ref_scaling,
        init_lora_weights=spec.init_lora_weights,
        target_modules=spec.target_modules,
    )
    eff_lr = float(spec.learning_rate)
    if spec.amplitude_match_power is not None and sc_spec is not None:
        anchor_lr = float(spec.ref_lr if spec.ref_lr is not None else spec.learning_rate)
        eff_lr = compute_amplitude_matched_lr(
            spec.lora_rank,
            sc_spec.expected_scaling,
            amplitude_match_power=float(spec.amplitude_match_power),
            ref_rank=spec.ref_rank,
            ref_lr=anchor_lr,
            ref_scaling=spec.ref_scaling,
        )
    if sc_spec is not None:
        amp = compute_update_amplitude_metrics(spec.lora_rank, sc_spec.expected_scaling, eff_lr)
        amp["scaling_s"] = float(sc_spec.expected_scaling)
        amp["rank"] = float(spec.lora_rank)
        return amp
    return {
        "rank": 0.0,
        "effective_lr": eff_lr,
        "u0_s_eta": eff_lr,
        "u05_sqrtr_s_eta": eff_lr,
        "u1_r_s_eta": eff_lr,
        "scaling_s": 1.0,
    }


CANONICAL_STAGE2_DATASET_POPULATION_BY_TAG: Dict[str, int] = {
    "qwen3_8b_10k": 10000,
    "self_kd_orig_1p7b_10k": 10000,
    "olmo2_7b_10k": 10000,
    "qwen35_9b_10k": 10000,
}


def compute_canonical_registered_blind_target_and_hash(
    spec: ExperimentSpec,
    dataset_sha256: str,
    *,
    global_batch_size: int = 16,
) -> Tuple[int, str]:
    """Independently derive canonical `(expected_total_steps, expected_training_hash)` from registered `ExperimentSpec` & trusted dataset population."""
    from .train_kd import _compute_training_hash

    n_pop = CANONICAL_STAGE2_DATASET_POPULATION_BY_TAG.get(str(spec.dataset_tag))
    if n_pop is None or n_pop <= 0:
        raise ValueError(f"Registered blind spec {spec.run_id!r} references unknown canonical dataset_tag={spec.dataset_tag!r}!")
    steps_per_ep = max(1, int(math.ceil(float(n_pop) / float(max(1, int(global_batch_size))))))
    exp_steps = (
        int(spec.max_steps)
        if spec.max_steps is not None
        else max(1, int(math.ceil(float(steps_per_ep) * float(spec.num_epochs))))
    )
    cfg = TrainKDConfig(
        student_model=spec.student_model,
        teacher_model=spec.teacher_model,
        dataset_jsonl="canonical_registered_dataset.jsonl",
        output_dir="canonical_registered_out",
        run_id=spec.run_id,
        parameterization=spec.parameterization,
        scaling_rule=spec.scaling_rule,
        lora_rank=spec.lora_rank,
        ref_rank=spec.ref_rank,
        ref_scaling=spec.ref_scaling,
        amplitude_match_power=spec.amplitude_match_power,
        ref_lr=spec.ref_lr,
        loraplus_lr_ratio=spec.loraplus_lr_ratio,
        init_lora_weights=spec.init_lora_weights,
        target_modules=spec.target_modules,
        objective=spec.objective,
        on_policy_objective=spec.on_policy_objective,
        on_policy_loss_type=spec.on_policy_loss_type,
        on_policy_ce_ratio=spec.on_policy_ce_ratio,
        offline_mixed_loss_control=spec.offline_mixed_loss_control,
        kd_ratio=spec.kd_ratio,
        skew_beta=spec.skew_beta,
        eos_kd_mode=spec.eos_kd_mode,
        teacher_chat_prefix_align=spec.teacher_chat_prefix_align,
        teacher_tokenizer_name_or_path=spec.teacher_tokenizer_name_or_path,
        on_policy_prob=spec.on_policy_prob,
        use_intruder_damping=spec.use_intruder_damping,
        damping_mode=spec.damping_mode,
        use_seven_zone_weights=spec.use_seven_zone_weights,
        seven_zone_format_weight=spec.seven_zone_format_weight,
        token_weight_mode=spec.token_weight_mode,
        weight_scope=spec.weight_scope,
        cutoff_len=spec.cutoff_len,
        learning_rate=spec.learning_rate,
        num_epochs=spec.num_epochs,
        max_steps=spec.max_steps,
        seed=spec.seed,
        dataset_tag=spec.dataset_tag,
        probe_tag=spec.probe_tag,
        remap_teacher_eos=spec.remap_teacher_eos,
        spec_hash=spec.spec_hash,
    )
    return exp_steps, _compute_training_hash(cfg, str(dataset_sha256).strip(), exp_steps)


def _atomic_write_tombstone(marker_path: Path, text: str = "pending\n") -> None:
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = marker_path.parent / f".{marker_path.name}.{os.getpid()}.tmp"
    with open(tmp_p, "w", encoding="utf-8") as _tf:
        _tf.write(text)
        _tf.flush()
        os.fsync(_tf.fileno())
    os.replace(str(tmp_p), str(marker_path))
    try:
        _dir_fd = os.open(str(marker_path.parent), os.O_RDONLY)
        try:
            os.fsync(_dir_fd)
        finally:
            os.close(_dir_fd)
    except OSError:
        pass


def _delete_remote_file_strict(hf_client: PrivateHFSyncClient, remote_path: str, commit_message: str) -> None:
    if not hf_client.available:
        return
    if hf_client.file_exists(remote_path):
        ok = hf_client.delete_file(remote_path, commit_message=commit_message)
        if not ok and hf_client.file_exists(remote_path):
            raise RuntimeError(f"Failed durable remote cache invalidation delete for {remote_path}!")


def resolve_registered_blind_cohort_specs(
    *,
    run_id: Optional[str] = None,
    parent_run_id: Optional[str] = None,
    spec: Optional[ExperimentSpec] = None,
    eval_only_dir: Optional[str | Path] = None,
    provenance_dir: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    expected_spec_hash: Optional[str] = None,
    expected_source_weights_sha256: Optional[str] = None,
    expected_training_hash: Optional[str] = None,
) -> Tuple[List[ExperimentSpec], Optional[Path]]:
    """
    Resolve all registered Stage-2 blind cohort (`2D.1` / `2D.2`) member `ExperimentSpec`s referenced by any
    evaluation entry point (by `run_id`, `parent_run_id`, `eval_only_model_source`, `student_model`, symlink/canonical paths,
    `.neo_export_provenance.json`, metadata files, explicit expected hashes, or on-disk weight digests),
    along with the inferred cohort `output_root` directory.
    """
    from .stage2_specs import build_stage2_manifest as _build_reg_blind

    reg_all = _build_reg_blind(batch_groups=["2D.1", "2D.2"])
    reg_by_id: Dict[str, ExperimentSpec] = {s.run_id: s for s in reg_all}
    reg_by_spec_hash: Dict[str, ExperimentSpec] = {s.spec_hash: s for s in reg_all if s.spec_hash}
    reg_by_canon_th: Dict[str, ExperimentSpec] = {}
    _CANON_BLIND_DS_SHAS: Dict[str, Tuple[str, ...]] = {
        "qwen3_8b_10k": (
            "61bf48ffb9dc3cca725b786a5b3631ac681f6da0f61c2866504dcf8ea1ef1bd5",
            "05686d4fe01144c6d79c81cb978c1f11f9c210fb2b2f4111feeb13187f532458",
        ),
        "olmo2_7b_10k": (
            "38ab8381377fef66a5d5891e859353d8c6111b8977766023b7e04406d27874dc",
            "e682502083739c7761e5e355f06109e7a54558cd9d06b5b3bbca1a6b063ec8c5",
        ),
    }
    for _rs in reg_all:
        for _ds_sha_tag in _CANON_BLIND_DS_SHAS.get(_rs.dataset_tag or "qwen3_8b_10k", ()):
            try:
                _, _cth = compute_canonical_registered_blind_target_and_hash(_rs, _ds_sha_tag)
                reg_by_canon_th[_cth] = _rs
            except Exception:
                pass
    matched_by_id: Dict[str, ExperimentSpec] = {}
    inferred_root: Optional[Path] = Path(output_root) if output_root is not None else None

    def _strip_variant_suffix(raw_s: str) -> List[str]:
        s = raw_s.strip()
        if not s:
            return []
        cands = [s]
        for tok in ("_merged", "_lam", "_wiseft"):
            if tok in s:
                cands.append(s.split(tok, 1)[0])
        return cands

    def _try_match_token(raw_tok: Optional[str]) -> None:
        if not raw_tok:
            return
        raw_str = str(raw_tok).strip()
        if not raw_str:
            return
        pieces = [raw_str, Path(raw_str.rstrip("/")).name]
        p_obj = Path(raw_str)
        for p_part in p_obj.parts:
            if p_part and p_part not in ("/", "."):
                pieces.append(p_part)
        if p_obj.exists():
            try:
                rp_obj = p_obj.resolve()
                pieces.append(rp_obj.name)
                for rp_part in rp_obj.parts:
                    if rp_part and rp_part not in ("/", "."):
                        pieces.append(rp_part)
            except Exception:
                pass
        for piece in pieces:
            for cand_id in _strip_variant_suffix(piece):
                if cand_id in reg_by_id:
                    matched_by_id[cand_id] = reg_by_id[cand_id]

    def _try_match_spec_or_train_hash(sh_val: Optional[str], th_val: Optional[str]) -> None:
        if sh_val:
            sh_clean = str(sh_val).strip()
            if sh_clean in reg_by_spec_hash:
                sp_m = reg_by_spec_hash[sh_clean]
                matched_by_id[sp_m.run_id] = sp_m
        if th_val:
            th_clean = str(th_val).strip()
            if th_clean in reg_by_canon_th:
                sp_t = reg_by_canon_th[th_clean]
                matched_by_id[sp_t.run_id] = sp_t

    _try_match_token(run_id)
    _try_match_token(parent_run_id)
    _try_match_spec_or_train_hash(expected_spec_hash, expected_training_hash)
    if spec is not None:
        _try_match_token(spec.run_id)
        _try_match_token(spec.eval_only_model_source)
        _try_match_token(spec.student_model)
        _try_match_spec_or_train_hash(spec.spec_hash, None)

    candidate_dirs: List[Path] = []
    seen_cdirs: set[str] = set()

    def _add_cand_dir(raw_d: Optional[str | Path]) -> None:
        if raw_d is None:
            return
        dp = Path(raw_d)
        _try_match_token(str(dp))
        for cand_dp in (dp, (dp.resolve() if dp.exists() else dp)):
            _try_match_token(cand_dp.name)
            if cand_dp.exists():
                k_dp = str(cand_dp)
                if k_dp not in seen_cdirs:
                    seen_cdirs.add(k_dp)
                    candidate_dirs.append(cand_dp)

    eff_spec_src = (spec.eval_only_model_source or spec.student_model) if spec is not None else None
    for raw_d in (
        provenance_dir,
        eval_only_dir,
        (Path(eff_spec_src) if eff_spec_src else None),
        (Path(output_root) / str(eff_spec_src) if (output_root is not None and eff_spec_src) else None),
        (Path(output_root) / str(run_id) if (output_root is not None and run_id) else None),
        (Path(output_root) / str(parent_run_id) if (output_root is not None and parent_run_id) else None),
    ):
        _add_cand_dir(raw_d)

    observed_w_shas: set[str] = set()
    if expected_source_weights_sha256 and len(str(expected_source_weights_sha256).strip()) == 64:
        observed_w_shas.add(str(expected_source_weights_sha256).strip())
    for dp in candidate_dirs:
        if dp.is_dir():
            for meta_fn in (".neo_export_provenance.json", "train_manifest.json", "adapter_meta.json", "TRAIN_DONE.json"):
                mp = dp / meta_fn
                if mp.is_file():
                    try:
                        mobj = json.loads(mp.read_text(encoding="utf-8"))
                    except Exception as exc:
                        if meta_fn == ".neo_export_provenance.json":
                            raise ValueError(f"Corrupt or malformed export provenance sidecar {mp}: {exc}") from exc
                        continue
                    if not isinstance(mobj, dict):
                        if meta_fn == ".neo_export_provenance.json":
                            raise ValueError(f"Export provenance sidecar {mp} must be a JSON object!")
                        continue
                    _pre_ids = set(matched_by_id.keys())
                    _try_match_token(str(mobj.get("run_id") or ""))
                    _try_match_token(str(mobj.get("bundle_dir_name") or ""))
                    m_prov_d = mobj.get("provenance") if isinstance(mobj.get("provenance"), dict) else {}
                    m_sh = str(mobj.get("spec_hash") or m_prov_d.get("spec_hash") or "").strip()
                    m_th = str(mobj.get("training_hash") or m_prov_d.get("training_hash") or "").strip()
                    _try_match_spec_or_train_hash(m_sh, m_th)
                    if meta_fn == ".neo_export_provenance.json" and len(matched_by_id) > 1 and len(matched_by_id) > len(_pre_ids):
                        raise ValueError(
                            f"Conflicting blind cohort identities in export provenance sidecar {mp}: {sorted(matched_by_id)}"
                        )
                    for w_key in ("weights_sha256", "source_weights_sha256"):
                        mw = str(mobj.get(w_key) or m_prov_d.get(w_key) or "").strip()
                        if len(mw) == 64:
                            observed_w_shas.add(mw)
                    if dp.name in reg_by_id and (inferred_root is None or not (inferred_root / dp.name).is_dir()):
                        inferred_root = dp.parent
            for wf in ("adapter_weights.safetensors", "tuned_weights.safetensors"):
                if (dp / wf).is_file():
                    try:
                        observed_w_shas.add(compute_model_dir_weights_sha256(dp / wf))
                    except Exception:
                        pass

    search_roots_for_cohort: List[Path] = []
    if inferred_root is not None and inferred_root.is_dir():
        search_roots_for_cohort.append(inferred_root)
    for dp in candidate_dirs:
        if dp.parent.is_dir() and dp.parent not in search_roots_for_cohort:
            search_roots_for_cohort.append(dp.parent)
    if observed_w_shas and not matched_by_id:
        for sr in search_roots_for_cohort:
            for reg_id, reg_sp in reg_by_id.items():
                cand_b = sr / reg_id
                if not cand_b.is_dir():
                    continue
                for meta_fn in ("adapter_meta.json", "TRAIN_DONE.json", "train_manifest.json"):
                    mp = cand_b / meta_fn
                    if mp.is_file():
                        try:
                            mo = json.loads(mp.read_text(encoding="utf-8"))
                            if isinstance(mo, dict) and str(mo.get("weights_sha256") or "") in observed_w_shas:
                                matched_by_id[reg_id] = reg_sp
                                inferred_root = sr
                        except Exception:
                            pass

    if matched_by_id:
        for sr in search_roots_for_cohort:
            if any((sr / mid).is_dir() for mid in matched_by_id):
                inferred_root = sr
                break
    return [matched_by_id[k] for k in sorted(matched_by_id)], inferred_root


def validate_blind_freeze_json(
    freeze_path: str | Path,
    specs: Sequence[ExperimentSpec],
    *,
    output_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Verify pre-registered blind early-selection freeze JSON (from `compile_master_results --freeze_blind_rankings`):
      - SHA-256 integrity matches canonical body
      - `rankings` keys are STRICTLY equal (`==`) to the 6 pre-registered selectors (rejects missing or extra selectors!)
      - Every candidate has finite values for all 6 selectors; rankings are duplicate-free permutations
      - Candidate ID set is STRICTLY equal (`==`) to the full official `2D.1` (22) / `2D.2` (15) registry group(s) touched
      - Mandatory `candidate_spec_hashes` covers all candidates & matches exact `spec_hash` (and `weights_sha256` / `training_hash` vs `output_root` if present).
    """
    fp = Path(freeze_path)
    if not fp.is_file() or fp.stat().st_size == 0:
        raise FileNotFoundError(f"Missing blind freeze JSON at {fp}; refusing unblinded 2D.1/2D.2 evaluation.")
    frozen = json.loads(fp.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict):
        raise ValueError(f"Invalid blind freeze JSON payload at {fp}: expected object.")

    saved_hash = str(frozen.get("sha256") or "")
    if not saved_hash:
        raise ValueError(f"Blind freeze JSON {fp} missing mandatory `sha256` integrity field.")
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    recomp_hash = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if saved_hash != recomp_hash:
        raise ValueError(f"Blind freeze JSON {fp} SHA-256 mismatch: saved={saved_hash!r} != recomputed={recomp_hash!r}")

    cand_list = frozen.get("candidate_run_ids")
    if not isinstance(cand_list, list) or not cand_list or len(set(cand_list)) != len(cand_list):
        raise ValueError(f"Blind freeze JSON {fp} missing or duplicate `candidate_run_ids`.")
    cand_ids: Set[str] = {str(x) for x in cand_list}

    cands_dict = frozen.get("candidates")
    if not isinstance(cands_dict, dict) or set(cands_dict.keys()) != cand_ids:
        raise ValueError(f"Blind freeze JSON {fp} `candidates` keys do not strictly match `candidate_run_ids`.")
    for rid, feats in cands_dict.items():
        if not isinstance(feats, dict):
            raise ValueError(f"Blind freeze JSON {fp} candidate {rid!r} malformed.")
        for sel_k in BLIND_FREEZE_SELECTORS:
            if sel_k not in feats:
                raise ValueError(f"Blind freeze JSON {fp} candidate {rid!r} missing required selector feature {sel_k!r}.")
            fv = feats[sel_k]
            if isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                raise ValueError(f"Blind freeze JSON {fp} contains non-finite feature {sel_k}={fv} for {rid!r}")

    rankings = frozen.get("rankings")
    if not isinstance(rankings, dict) or set(rankings.keys()) != set(BLIND_FREEZE_SELECTORS):
        got_keys = sorted(rankings.keys()) if isinstance(rankings, dict) else []
        raise ValueError(
            f"Blind freeze JSON {fp} selectors {got_keys} != exact required 6 selectors {list(BLIND_FREEZE_SELECTORS)}."
        )
    for sel_key, lower_better in BLIND_FREEZE_SELECTOR_DIRECTIONS:
        ranked_ids = rankings.get(sel_key)
        if (
            not isinstance(ranked_ids, list)
            or len(ranked_ids) != len(cand_ids)
            or len(set(ranked_ids)) != len(cand_ids)
            or set(ranked_ids) != cand_ids
        ):
            raise ValueError(
                f"Blind freeze JSON {fp} ranking {sel_key!r} must be a duplicate-free permutation of all {len(cand_ids)} candidates."
            )
        exp_ranked = [
            r_id
            for r_id, _ in sorted(
                ((r_id, float(cands_dict[r_id][sel_key])) for r_id in sorted(cand_ids)),
                key=lambda kv: (kv[1], kv[0]) if lower_better else (-kv[1], kv[0]),
            )
        ]
        if ranked_ids != exp_ranked:
            raise ValueError(
                f"Blind freeze JSON {fp} ranking {sel_key!r} does not match canonical ordering of candidate features!"
            )

    blind_specs_map: Dict[str, ExperimentSpec] = {}
    for s in specs:
        if s.batch_group in ("2D.1", "2D.2") and s.stage != "stage2_eval_only":
            blind_specs_map[s.run_id] = s
        else:
            res_bs, _ = resolve_registered_blind_cohort_specs(run_id=s.run_id, spec=s, output_root=output_root)
            for rbs in res_bs:
                blind_specs_map[rbs.run_id] = rbs
    blind_specs = [blind_specs_map[k] for k in sorted(blind_specs_map)]
    needed = {s.run_id for s in blind_specs}
    missing = sorted(needed - cand_ids)
    if missing:
        raise ValueError(f"Blind freeze JSON {fp} does not cover pending 2D.1/2D.2 runs: {missing}")

    from .stage2_specs import build_stage2_manifest

    touched_groups = sorted({s.batch_group for s in blind_specs})
    if touched_groups and frozen.get("freeze_at_step") is not None:
        raise ValueError(
            f"Blind freeze JSON {fp} has freeze_at_step={frozen.get('freeze_at_step')!r}; registered cohorts {touched_groups} "
            "require full-training freeze (`freeze_at_step=None`, full 3-file + TRAIN_DONE verification)."
        )
    raw_probe_step = frozen.get("probe_step", 100)
    if type(raw_probe_step) is not int or raw_probe_step <= 0:
        raise ValueError(f"Blind freeze JSON {fp} requires positive integer `probe_step`, got {raw_probe_step!r}.")
    probe_step_val = int(raw_probe_step)
    if touched_groups and probe_step_val != 100:
        raise ValueError(
            f"Blind freeze JSON {fp} has probe_step={probe_step_val}; registered Stage-2 cohorts {touched_groups} "
            "strictly mandate preregistered `probe_step=100`!"
        )
    expected_specs_all = build_stage2_manifest(batch_groups=touched_groups) if touched_groups else []
    expected_ids_all = {gs.run_id for gs in expected_specs_all}
    if touched_groups and cand_ids != expected_ids_all:
        missing_grp = sorted(expected_ids_all - cand_ids)
        extra_grp = sorted(cand_ids - expected_ids_all)
        raise ValueError(
            f"Blind freeze JSON {fp} candidate set must strictly equal registry groups {touched_groups}: "
            f"missing={missing_grp[:5]} ({len(missing_grp)}), extra={extra_grp[:5]} ({len(extra_grp)})."
        )

    cand_spec_hashes = frozen.get("candidate_spec_hashes")
    if not isinstance(cand_spec_hashes, dict) or set(cand_spec_hashes.keys()) != cand_ids:
        raise ValueError(
            f"Blind freeze JSON {fp} missing mandatory `candidate_spec_hashes` covering all {len(cand_ids)} candidates."
        )
    canon_amp_by_rid: Dict[str, Dict[str, float]] = {}
    for gs in expected_specs_all:
        if not cand_spec_hashes.get(gs.run_id) or cand_spec_hashes.get(gs.run_id) != gs.spec_hash:
            raise ValueError(
                f"Blind freeze JSON {fp} spec_hash mismatch for {gs.run_id!r}: "
                f"{cand_spec_hashes.get(gs.run_id)!r} != {gs.spec_hash!r}"
            )
        canon_amp = compute_canonical_spec_amplitude_metrics(gs)
        got_u1 = float(cands_dict[gs.run_id]["min_u1"])
        got_elr = float(cands_dict[gs.run_id]["min_effective_lr"])
        exp_u1 = float(canon_amp["u1_r_s_eta"])
        exp_elr = float(canon_amp["effective_lr"])
        canon_amp_by_rid[gs.run_id] = {"min_u1": exp_u1, "min_effective_lr": exp_elr}
        if abs(got_u1 - exp_u1) > max(1e-12, 1e-8 * abs(exp_u1)) or abs(got_elr - exp_elr) > max(1e-12, 1e-8 * abs(exp_elr)):
            raise ValueError(
                f"Blind freeze JSON {fp} unauthenticated amplitude mismatch for {gs.run_id!r}: "
                f"got (u1={got_u1}, lr={got_elr}) != canonical ({exp_u1}, {exp_elr})"
            )
    if expected_specs_all and set(canon_amp_by_rid.keys()) == cand_ids:
        for amp_sel_k in ("min_u1", "min_effective_lr"):
            exp_amp_order = [
                r_id
                for r_id, _ in sorted(
                    ((r_id, canon_amp_by_rid[r_id][amp_sel_k]) for r_id in sorted(cand_ids)),
                    key=lambda kv: (kv[1], kv[0]),
                )
            ]
            if rankings.get(amp_sel_k) != exp_amp_order:
                raise ValueError(
                    f"Blind freeze JSON {fp} ranking {amp_sel_k!r} disagrees with exact canonical registry amplitude tie-break order!"
                )
    for bs in blind_specs:
        if cand_spec_hashes.get(bs.run_id) != bs.spec_hash:
            raise ValueError(
                f"Blind freeze JSON {fp} spec_hash mismatch for {bs.run_id!r}: "
                f"{cand_spec_hashes.get(bs.run_id)!r} != {bs.spec_hash!r}"
            )
        canon_bs_amp = compute_canonical_spec_amplitude_metrics(bs)
        got_bs_u1 = float(cands_dict[bs.run_id]["min_u1"])
        got_bs_elr = float(cands_dict[bs.run_id]["min_effective_lr"])
        exp_bs_u1 = float(canon_bs_amp["u1_r_s_eta"])
        exp_bs_elr = float(canon_bs_amp["effective_lr"])
        if abs(got_bs_u1 - exp_bs_u1) > max(1e-12, 1e-8 * abs(exp_bs_u1)) or abs(got_bs_elr - exp_bs_elr) > max(1e-12, 1e-8 * abs(exp_bs_elr)):
            raise ValueError(
                f"Blind freeze JSON {fp} unauthenticated amplitude mismatch for {bs.run_id!r}: "
                f"got (u1={got_bs_u1}, lr={got_bs_elr}) != canonical ({exp_bs_u1}, {exp_bs_elr})"
            )

    cand_w_hashes = frozen.get("candidate_weights_sha256")
    if not isinstance(cand_w_hashes, dict) or set(cand_w_hashes.keys()) != cand_ids:
        raise ValueError(
            f"Blind freeze JSON {fp} missing mandatory `candidate_weights_sha256` covering all {len(cand_ids)} candidates."
        )
    for rid in cand_ids:
        wv = cand_w_hashes.get(rid)
        if not isinstance(wv, str) or len(wv) != 64 or any(c not in "0123456789abcdefABCDEF" for c in wv):
            raise ValueError(
                f"Blind freeze JSON {fp} `candidate_weights_sha256[{rid!r}]` must be a non-empty 64-char hex SHA-256."
            )

    cand_t_hashes = frozen.get("candidate_training_hashes")
    if not isinstance(cand_t_hashes, dict) or set(cand_t_hashes.keys()) != cand_ids:
        raise ValueError(
            f"Blind freeze JSON {fp} missing mandatory `candidate_training_hashes` covering all {len(cand_ids)} candidates."
        )
    for rid in cand_ids:
        tv = cand_t_hashes.get(rid)
        if not isinstance(tv, str) or len(tv) < 16 or any(c not in "0123456789abcdefABCDEF" for c in tv):
            raise ValueError(
                f"Blind freeze JSON {fp} `candidate_training_hashes[{rid!r}]` must be a non-empty hex hash."
            )

    cand_ds_hashes = frozen.get("candidate_dataset_sha256")
    if cand_ds_hashes is not None:
        if not isinstance(cand_ds_hashes, dict) or set(cand_ds_hashes.keys()) != cand_ids:
            raise ValueError(
                f"Blind freeze JSON {fp} malformed `candidate_dataset_sha256` covering {len(cand_ids)} candidates."
            )
        for rid in cand_ids:
            dsv = cand_ds_hashes.get(rid)
            if not isinstance(dsv, str) or len(dsv) != 64 or any(c not in "0123456789abcdefABCDEF" for c in dsv):
                raise ValueError(
                    f"Blind freeze JSON {fp} `candidate_dataset_sha256[{rid!r}]` must be a 64-char hex SHA-256."
                )
        for grp_name in touched_groups:
            grp_rids_ds = [gs.run_id for gs in expected_specs_all if gs.batch_group == grp_name]
            grp_dshas = {cand_ds_hashes[r] for r in grp_rids_ds if r in cand_ds_hashes}
            if len(grp_dshas) != 1:
                raise ValueError(
                    f"Blind freeze JSON {fp} inconsistent `candidate_dataset_sha256` across registered cohort {grp_name!r}: {sorted(grp_dshas)}"
                )
        for gs in expected_specs_all:
            _, exp_th_off = compute_canonical_registered_blind_target_and_hash(gs, cand_ds_hashes[gs.run_id])
            if cand_t_hashes.get(gs.run_id) != exp_th_off:
                raise ValueError(
                    f"Blind freeze JSON {fp} training_hash mismatch vs canonical approved target for {gs.run_id!r}: "
                    f"frozen={cand_t_hashes.get(gs.run_id)!r} != canonical={exp_th_off!r}"
                )

    cand_p_hashes = frozen.get("candidate_probe_trace_sha256")
    cand_pr_hashes = frozen.get("candidate_probe_sha256")
    require_probe_hash = (
        any(bs.batch_group in ("2D.1", "2D.2") for bs in blind_specs)
        or (cand_p_hashes is not None)
        or (cand_pr_hashes is not None)
    )
    if require_probe_hash:
        if not isinstance(cand_p_hashes, dict) or set(cand_p_hashes.keys()) != cand_ids:
            raise ValueError(
                f"Blind freeze JSON {fp} missing mandatory `candidate_probe_trace_sha256` covering all {len(cand_ids)} candidates."
            )
        for rid in cand_ids:
            pv = cand_p_hashes.get(rid)
            if not isinstance(pv, str) or len(pv) != 64 or any(c not in "0123456789abcdefABCDEF" for c in pv):
                raise ValueError(
                    f"Blind freeze JSON {fp} `candidate_probe_trace_sha256[{rid!r}]` must be a non-empty 64-char hex SHA-256."
                )
        if not isinstance(cand_pr_hashes, dict) or set(cand_pr_hashes.keys()) != cand_ids:
            raise ValueError(
                f"Blind freeze JSON {fp} missing mandatory `candidate_probe_sha256` covering all {len(cand_ids)} candidates."
            )
        for rid in cand_ids:
            prv = cand_pr_hashes.get(rid)
            if not isinstance(prv, str) or len(prv) != 64 or any(c not in "0123456789abcdefABCDEF" for c in prv):
                raise ValueError(
                    f"Blind freeze JSON {fp} `candidate_probe_sha256[{rid!r}]` must be a non-empty 64-char hex SHA-256."
                )
        for grp_name in touched_groups:
            grp_rids = [gs.run_id for gs in expected_specs_all if gs.batch_group == grp_name]
            grp_pshas = {cand_pr_hashes[r] for r in grp_rids if r in cand_pr_hashes}
            if len(grp_pshas) != 1:
                raise ValueError(
                    f"Blind freeze JSON {fp} inconsistent `candidate_probe_sha256` across registered cohort {grp_name!r}: {sorted(grp_pshas)}"
                )

    if output_root is not None:
        out_r = Path(output_root)
        cohort_specs_to_verify = list(expected_specs_all) if expected_specs_all else list(blind_specs)

        def _extract_cka_pair(srec: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
            if "probe/cka_d25" in srec and "probe/cka_d100" in srec:
                sv, fv = float(srec["probe/cka_d25"]), float(srec["probe/cka_d100"])
                if math.isfinite(sv) and math.isfinite(fv):
                    return sv, fv
            for sk, fk in (
                ("probe/cka_s7_t9", "probe/cka_s28_t36"),
                ("probe/cka_s9_t9", "probe/cka_s36_t36"),
                ("probe/cka_s4_t8", "probe/cka_s16_t32"),
                ("probe/cka_s6_t8", "probe/cka_s24_t32"),
            ):
                if sk in srec and fk in srec:
                    sv, fv = float(srec[sk]), float(srec[fk])
                    if math.isfinite(sv) and math.isfinite(fv):
                        return sv, fv
            return None, None

        regen_all_feats: Dict[str, Dict[str, float]] = {}
        live_ds_by_group: Dict[str, set[str]] = {}
        reg_ids_verify = {gs.run_id for gs in expected_specs_all}
        for bs in cohort_specs_to_verify:
            td_p = out_r / bs.run_id / "TRAIN_DONE.json"
            if not td_p.is_file():
                raise ValueError(
                    f"Blind freeze JSON {fp} requires TRAIN_DONE.json for cohort candidate {bs.run_id!r} under {out_r}."
                )
            td_j = json.loads(td_p.read_text(encoding="utf-8"))
            td_prov = td_j.get("provenance") or {}
            live_w = str(td_j.get("weights_sha256") or td_prov.get("weights_sha256") or "")
            live_t = str(td_j.get("training_hash") or td_prov.get("training_hash") or "")
            live_ds = str(td_j.get("dataset_sha256") or td_prov.get("dataset_sha256") or "").strip()
            if not live_w or not live_t:
                raise ValueError(
                    f"Blind freeze JSON {fp} live TRAIN_DONE.json missing weights_sha256 or training_hash for {bs.run_id!r}."
                )
            exp_tot_st_live: Optional[int] = None
            exp_th_canon_live: Optional[str] = None
            if bs.run_id in reg_ids_verify:
                if len(live_ds) != 64 or any(c not in "0123456789abcdefABCDEF" for c in live_ds):
                    raise ValueError(
                        f"Blind freeze JSON {fp} live TRAIN_DONE.json missing 64-hex dataset_sha256 for registered candidate {bs.run_id!r}."
                    )
                if isinstance(cand_ds_hashes, dict) and cand_ds_hashes.get(bs.run_id) != live_ds:
                    raise ValueError(
                        f"Blind freeze JSON {fp} dataset_sha256 stale for {bs.run_id!r}: frozen={cand_ds_hashes.get(bs.run_id)!r} != live={live_ds!r}"
                    )
                live_ds_by_group.setdefault(bs.batch_group, set()).add(live_ds)
                exp_tot_st_live, exp_th_canon_live = compute_canonical_registered_blind_target_and_hash(bs, live_ds)
                raw_live_ts = td_j.get("target_steps") if "target_steps" in td_j else td_prov.get("target_steps")
                raw_live_cs = td_j.get("completed_steps") if "completed_steps" in td_j else td_j.get("steps")
                if raw_live_ts != exp_tot_st_live or raw_live_cs != exp_tot_st_live:
                    raise ValueError(
                        f"Blind freeze JSON {fp} premature/non-canonical training steps for registered candidate {bs.run_id!r}: "
                        f"got (target={raw_live_ts!r}, completed={raw_live_cs!r}) != approved final target {exp_tot_st_live}!"
                    )
                if live_t != exp_th_canon_live:
                    raise ValueError(
                        f"Blind freeze JSON {fp} non-canonical training_hash for registered candidate {bs.run_id!r}: "
                        f"live={live_t!r} != canonical={exp_th_canon_live!r} (steps={exp_tot_st_live})!"
                    )
            if cand_w_hashes.get(bs.run_id) != live_w:
                raise ValueError(
                    f"Blind freeze JSON {fp} weights_sha256 stale for {bs.run_id!r}: "
                    f"frozen={cand_w_hashes.get(bs.run_id)!r} != live={live_w!r}"
                )
            if cand_t_hashes.get(bs.run_id) != live_t:
                raise ValueError(
                    f"Blind freeze JSON {fp} training_hash stale for {bs.run_id!r}: "
                    f"frozen={cand_t_hashes.get(bs.run_id)!r} != live={live_t!r}"
                )
            bs_canon_amp = compute_canonical_spec_amplitude_metrics(bs)
            bs_regen_map: Dict[str, float] = {
                "min_u1": float(bs_canon_amp["u1_r_s_eta"]),
                "min_effective_lr": float(bs_canon_amp["effective_lr"]),
            }
            pt_p = out_r / bs.run_id / "probe_trace.jsonl"
            if isinstance(cand_p_hashes, dict) or require_probe_hash:
                if not pt_p.is_file():
                    raise ValueError(
                        f"Blind freeze JSON {fp} requires probe_trace.jsonl for {bs.run_id!r} under {out_r}."
                    )
                pt_raw = pt_p.read_bytes()
                live_p = hashlib.sha256(pt_raw).hexdigest()
                if isinstance(cand_p_hashes, dict) and cand_p_hashes.get(bs.run_id) != live_p:
                    raise ValueError(
                        f"Blind freeze JSON {fp} probe_trace_sha256 stale for {bs.run_id!r}: "
                        f"frozen={cand_p_hashes.get(bs.run_id)!r} != live={live_p!r}"
                    )
                step_rec_live: Optional[Dict[str, Any]] = None
                for ln in pt_raw.decode("utf-8", errors="strict").splitlines():
                    if not ln.strip():
                        continue
                    r_pt = json.loads(ln)
                    if not isinstance(r_pt, dict) or r_pt.get("run_id") != bs.run_id:
                        raise ValueError(f"Blind freeze JSON {fp} invalid run_id in {pt_p} for {bs.run_id!r}.")
                    if r_pt.get("step") == probe_step_val:
                        step_rec_live = r_pt
                if step_rec_live is None:
                    raise ValueError(
                        f"Blind freeze JSON {fp} missing step={probe_step_val} record in {pt_p} for {bs.run_id!r}."
                    )
                cka_s_live, cka_f_live = _extract_cka_pair(step_rec_live)
                kl_orig_live = step_rec_live.get("probe/func_drift_kl_orig_top64_tail")
                if kl_orig_live is None:
                    kl_orig_live = step_rec_live.get("probe/func_drift_kl_orig")
                val_fkl_live = step_rec_live.get("probe/val_fkl")
                if val_fkl_live is None:
                    val_fkl_live = step_rec_live.get("probe/kd")
                if cka_s_live is None or cka_f_live is None or kl_orig_live is None or val_fkl_live is None:
                    raise ValueError(
                        f"Blind freeze JSON {fp} incomplete step={probe_step_val} probe features in {pt_p} for {bs.run_id!r}."
                    )
                live_probe_feats = {
                    "min_func_drift_kl": float(kl_orig_live),
                    "min_val_fkl": float(val_fkl_live),
                    "max_cka_d25": float(cka_s_live),
                    "min_cka_d100": float(cka_f_live),
                }
                bs_regen_map.update(live_probe_feats)
                frozen_c_feats = cands_dict[bs.run_id]
                for fk, fval_live in live_probe_feats.items():
                    fval_froz = float(frozen_c_feats[fk])
                    if abs(fval_froz - fval_live) > max(1e-9, 1e-7 * abs(fval_live)):
                        raise ValueError(
                            f"Blind freeze JSON {fp} tampered selector feature {fk!r} for {bs.run_id!r}: "
                            f"frozen={fval_froz} != authenticated probe_trace={fval_live}"
                        )
            regen_all_feats[bs.run_id] = bs_regen_map
            cand_pr_hashes = frozen.get("candidate_probe_sha256")
            exp_bs_psha = cand_pr_hashes.get(bs.run_id) if isinstance(cand_pr_hashes, dict) else None
            if not is_train_completed(
                bs.run_id,
                out_r,
                expected_spec_hash=bs.spec_hash,
                require_steps_and_weights=True,
                expected_probe_sha256=exp_bs_psha,
                require_probe_trace=bool(require_probe_hash),
                expected_target_steps=exp_tot_st_live,
                expected_training_hash=exp_th_canon_live,
            ):
                raise ValueError(
                    f"Blind freeze JSON {fp} live training bundle invalid or weights mutated on disk for {bs.run_id!r}."
                )
        for grp_ds_k, grp_ds_vals in live_ds_by_group.items():
            if len(grp_ds_vals) != 1:
                raise ValueError(
                    f"Blind freeze JSON {fp} inconsistent live dataset_sha256 across registered cohort {grp_ds_k!r}: {sorted(grp_ds_vals)}"
                )
        if set(regen_all_feats.keys()) == cand_ids and all(len(v) == 6 for v in regen_all_feats.values()):
            for sel_key_rg, lower_better_rg in BLIND_FREEZE_SELECTOR_DIRECTIONS:
                exp_regen_order = [
                    r_id
                    for r_id, _ in sorted(
                        ((r_id, float(regen_all_feats[r_id][sel_key_rg])) for r_id in sorted(cand_ids)),
                        key=lambda kv: (kv[1], kv[0]) if lower_better_rg else (-kv[1], kv[0]),
                    )
                ]
                if rankings.get(sel_key_rg) != exp_regen_order:
                    raise ValueError(
                        f"Blind freeze JSON {fp} ranking {sel_key_rg!r} disagrees with exact regenerated canonical feature order!"
                    )
    return frozen


def _install_cpython310_ast_memory_guard() -> None:
    """Map CPython 3.10 parser-stack-overflow MemoryError/RecursionError on degenerate raw completions to SyntaxError without touching frozen data_pipeline.py."""
    import ast as _ast

    if getattr(_ast, "_neo_mem_guard_installed", False):
        return
    _orig_parse = _ast.parse

    def _safe_parse(*args: Any, **kwargs: Any) -> Any:
        try:
            return _orig_parse(*args, **kwargs)
        except (MemoryError, RecursionError, ValueError) as exc:
            raise SyntaxError(f"degenerate_ast_overflow: {type(exc).__name__}") from exc

    _ast.parse = _safe_parse  # type: ignore[assignment]
    setattr(_ast, "_neo_mem_guard_installed", True)


def _resolve_oom_safe_mcq_evaluator(mcq_evaluator: Any) -> Any:
    """On <45 GiB GPUs, use batch_size=4 with OOM halving via mcq_evaluator hook so frozen data_pipeline.py stays byte-identical."""
    _install_cpython310_ast_memory_guard()
    if mcq_evaluator is not None or ("PYTEST_CURRENT_TEST" in os.environ) or (not torch.cuda.is_available()):
        return mcq_evaluator
    try:
        tot_b = float(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        return None
    if tot_b >= (45.0 * (1024.0**3)):
        return None
    from .data_pipeline import _evaluate_mcq_suite

    def _small_card_mcq(mp: str, ms: Any) -> Any:
        cur_bs = 4
        while True:
            try:
                return _evaluate_mcq_suite(mp, ms, batch_size=cur_bs)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                raise

    return _small_card_mcq


def _resolve_adaptive_vllm_util(default_cap: float = 0.85) -> float:
    """Resolve live free-VRAM-aware vLLM utilization so dual/multi-stream workers coexist safely."""
    dual_flag = Path("/tmp/neo_dual_stream_active.flag").exists()
    env_cap = os.environ.get("NEO_EVAL_MAX_UTIL")
    cap = float(env_cap) if env_cap else (0.42 if dual_flag else default_cap)
    if not torch.cuda.is_available():
        return cap
    try:
        for _ in range(9):
            free_b, total_b = torch.cuda.mem_get_info()
            free_gib = free_b / (1024.0**3)
            if free_gib >= 16.0 or not dual_flag:
                break
            time.sleep(10.0)
        free_ratio = float(free_b) / max(float(total_b), 1.0)
        return round(max(0.18, min(cap, free_ratio - 0.06)), 3)
    except Exception:
        return cap


def _is_vllm_mem_startup_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return is_oom_exception(exc) or any(
        k in msg
        for k in (
            "free memory on device",
            "gpu_memory_utilization",
            "kv cache",
            "less than desired",
            "engine core initialization failed",
        )
    )


def _run_eval_only_spec(
    spec: ExperimentSpec,
    *,
    output_root: str | Path,
    results_dir: str | Path,
    profile: HardwareProfile,
    gpu_index: Optional[int | str],
    hf_client: PrivateHFSyncClient,
    expected_eval_hash: Optional[str],
    zebralogic_cache_jsonl: Optional[str],
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]],
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]],
    had_prior_eval_evidence: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
) -> Dict[str, Any]:
    out_dir = Path(output_root) / spec.run_id
    res_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    source = spec.eval_only_model_source or spec.student_model
    adapter_dir = Path(output_root) / source
    is_retained_adapter = (adapter_dir / "adapter_meta.json").is_file()
    if not is_retained_adapter and "/" not in source:
        remote_src_bundle = f"{hf_client.subdir}/runs/{source}/train_done_adapter.tar.zst"
        if hf_client.file_exists(remote_src_bundle):
            tmp_arch = adapter_dir / "train_done_adapter.tar.zst"
            if hf_client.download_file(remote_src_bundle, tmp_arch):
                _unpack_bundle_tar_zst(tmp_arch, adapter_dir)
                tmp_arch.unlink(missing_ok=True)
                is_retained_adapter = (adapter_dir / "adapter_meta.json").is_file()
    if not is_retained_adapter and "/" not in source:
        raise FileNotFoundError(
            f"{spec.run_id}: retained adapter {adapter_dir} not found locally or on private HF; "
            f"schedule batch_group={spec.batch_group!r} on the node that trained {source!r}."
        )
    # Authoritative source-cohort blind-freeze barrier BEFORE any merge, cache deletion, or benchmark callback!
    eo_blind_specs, eo_blind_root = resolve_registered_blind_cohort_specs(
        run_id=spec.run_id,
        spec=spec,
        eval_only_dir=(adapter_dir if is_retained_adapter else source),
        provenance_dir=(adapter_dir if is_retained_adapter else None),
        output_root=output_root,
    )
    if eo_blind_specs:
        if skip_blind_freeze_barrier:
            raise RuntimeError(
                f"{spec.run_id}: --skip_blind_freeze_barrier is strictly forbidden when evaluating registered blind cohort member {[s.run_id for s in eo_blind_specs]}!"
            )
        if not require_blind_freeze_json:
            raise RuntimeError(
                f"{spec.run_id}: evaluating registered Stage-2 blind cohort source {[s.run_id for s in eo_blind_specs]} requires --require_blind_freeze_json!"
            )
        validate_blind_freeze_json(
            require_blind_freeze_json,
            eo_blind_specs,
            output_root=(eo_blind_root if eo_blind_root is not None else output_root),
        )
    owned_ephemeral = False
    eval_model_path: str | Path = source
    src_w_sha: Optional[str] = None
    src_th: Optional[str] = None
    if is_retained_adapter:
        if not is_train_completed(source, output_root, require_steps_and_weights=True):
            raise RuntimeError(f"{spec.run_id}: retained adapter {source!r} failed is_train_completed integrity check.")
        src_td = json.loads((adapter_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
        src_prov = src_td.get("provenance") or {}
        src_w_sha = str(src_td.get("weights_sha256") or src_prov.get("weights_sha256") or "")
        src_th = str(src_td.get("training_hash") or src_prov.get("training_hash") or "")
        merged_target = Path(profile.merged_temp_root) / f"{spec.run_id}_merged"
        merge_saved_bundle_to_export_dir(
            adapter_dir,
            merged_target,
            wise_ft_lambdas="1.0",
            bf16=torch.cuda.is_available(),
        )
        eval_model_path = merged_target
        owned_ephemeral = True
    else:
        src_w_sha = compute_model_dir_weights_sha256(eval_model_path)
        src_th = "eval_only_hf_repo"

    exp_benches = _expected_benchmarks_for_spec(spec, benchmark_suites)
    exp_bench_counts = _expected_benchmark_counts_for_spec(spec, benchmark_suites)
    exp_bench_item_ids = _expected_benchmark_item_ids_for_suites(benchmark_suites, spec.eval_limit)
    eff_zl_cache = zebralogic_cache_jsonl or spec.zebralogic_cache_jsonl
    expected_core6_hash = _expected_core6_eval_hash_for_spec(spec)
    eval_weights_sha = compute_model_dir_weights_sha256(eval_model_path)
    run_prefix = f"{hf_client.subdir}/runs/{spec.run_id}"
    local_partial = res_dir / f"{spec.run_id}_partial_metrics.json"
    local_partial_auth = Path(f"{local_partial}.auth.json")
    alt_partial = res_dir / f"partial_metrics_{spec.run_id}.json"
    alt_partial_auth = Path(f"{alt_partial}.auth.json")
    remote_partial_eo = f"{run_prefix}/partial_metrics.json"
    remote_partial_eo_auth = f"{remote_partial_eo}.auth.json"
    remote_has_prior_eo = bool(
        hf_client.available
        and any(
            hf_client.file_exists(_rp_eo)
            for _rp_eo in (
                f"{run_prefix}/VERIFIED.json",
                f"{run_prefix}/EVAL_DONE.json",
                f"{run_prefix}/metrics_{spec.run_id}.json",
                f"{run_prefix}/paired_{spec.run_id}.jsonl.zst",
                f"{run_prefix}/paired_{spec.run_id}.jsonl.gz",
            )
        )
    )
    eo_inval_tombstone = out_dir / ".eval_cache_invalidation_pending.marker"
    eo_cache_invalidated = bool(
        had_prior_eval_evidence
        or eo_inval_tombstone.is_file()
        or remote_has_prior_eo
        or (res_dir / f"metrics_{spec.run_id}.json").exists()
        or any((res_dir / f"paired_{spec.run_id}{_ext}").exists() for _ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"))
    )
    if eo_cache_invalidated and not eo_inval_tombstone.is_file():
        _atomic_write_tombstone(eo_inval_tombstone)
    # Default frozen-pipeline filename `partial_metrics_<rid>.json` is never used by authenticated eval-only runs; purge it unconditionally.
    alt_partial.unlink(missing_ok=True)
    alt_partial_auth.unlink(missing_ok=True)
    if eo_cache_invalidated:
        if not eo_inval_tombstone.is_file():
            _atomic_write_tombstone(eo_inval_tombstone)
        local_partial.unlink(missing_ok=True)
        local_partial_auth.unlink(missing_ok=True)
        for _rem_bad_eo in (remote_partial_eo, remote_partial_eo_auth):
            _delete_remote_file_strict(
                hf_client,
                _rem_bad_eo,
                commit_message=f"neo_modern: purge invalidated eval_only partial {spec.run_id}",
            )
        for _bad_eo in (
            out_dir / "EVAL_DONE.json",
            out_dir / "VERIFIED.json",
            res_dir / f"paired_{spec.run_id}.jsonl.zst",
            res_dir / f"paired_{spec.run_id}.jsonl.gz",
            res_dir / f"paired_{spec.run_id}.jsonl",
            res_dir / f"metrics_{spec.run_id}.json",
        ):
            _bad_eo.unlink(missing_ok=True)
        eo_inval_tombstone.unlink(missing_ok=True)
    else:
        if local_partial.exists() and not validate_authenticated_partial_metrics_files(
            local_partial,
            local_partial_auth,
            expected_run_id=spec.run_id,
            expected_eval_limit=spec.eval_limit,
            expected_benchmarks=exp_benches,
            expected_benchmark_counts=exp_bench_counts,
            expected_benchmark_item_ids=exp_bench_item_ids,
            expected_weights_sha256=eval_weights_sha,
            expected_source_weights_sha256=src_w_sha,
            expected_training_hash=src_th,
            expected_spec_hash=spec.spec_hash,
            expected_eval_hash=expected_eval_hash,
            expected_core6_eval_hash=expected_core6_hash,
            require_all_identity_fields=True,
        ):
            local_partial.unlink(missing_ok=True)
            local_partial_auth.unlink(missing_ok=True)
        if (
            not local_partial.exists()
            and hf_client.available
            and hf_client.file_exists(remote_partial_eo)
            and hf_client.file_exists(remote_partial_eo_auth)
        ):
            if hf_client.download_file(remote_partial_eo, local_partial) and hf_client.download_file(
                remote_partial_eo_auth, local_partial_auth
            ):
                if not validate_authenticated_partial_metrics_files(
                    local_partial,
                    local_partial_auth,
                    expected_run_id=spec.run_id,
                    expected_eval_limit=spec.eval_limit,
                    expected_benchmarks=exp_benches,
                    expected_benchmark_counts=exp_bench_counts,
                    expected_benchmark_item_ids=exp_bench_item_ids,
                    expected_weights_sha256=eval_weights_sha,
                    expected_source_weights_sha256=src_w_sha,
                    expected_training_hash=src_th,
                    expected_spec_hash=spec.spec_hash,
                    expected_eval_hash=expected_eval_hash,
                    expected_core6_eval_hash=expected_core6_hash,
                    require_all_identity_fields=True,
                ):
                    local_partial.unlink(missing_ok=True)
                    local_partial_auth.unlink(missing_ok=True)
            else:
                local_partial.unlink(missing_ok=True)
                local_partial_auth.unlink(missing_ok=True)

    eval_prov: Dict[str, Any] = {
        "spec_hash": spec.spec_hash,
        "core6_eval_hash": expected_core6_hash,
        "zebralogic_eval_hash": _expected_zebralogic_eval_hash_for_spec(spec),
        "eval_hash": expected_eval_hash,
        "eval_only_model_source": source,
        "code_eval_protocol": spec.code_eval_protocol,
        "weights_sha256": eval_weights_sha,
        "source_weights_sha256": src_w_sha,
        "training_hash": src_th,
    }

    def _on_eval_only_bench(_bname: str, _payload: Dict[str, Any], pf: Path) -> None:
        auth_doc = {
            "run_id": spec.run_id,
            "eval_limit": spec.eval_limit,
            "partial_sha256": compute_bytes_sha256(pf),
            "paired_by_benchmark_sha256": _canonical_partial_paired_sha256(_payload.get("paired_by_benchmark")),
            "weights_sha256": eval_weights_sha,
            "source_weights_sha256": src_w_sha,
            "training_hash": src_th,
            "spec_hash": spec.spec_hash,
            "eval_hash": expected_eval_hash,
            "core6_eval_hash": expected_core6_hash,
        }
        tmp_ap = Path(f"{local_partial_auth}.tmp")
        tmp_ap.write_text(json.dumps(auth_doc, indent=2), encoding="utf-8")
        os.replace(str(tmp_ap), str(local_partial_auth))
        hf_client.upload_file(pf, remote_partial_eo, commit_message=f"neo_modern: eval_only partial {_bname} {spec.run_id}")
        hf_client.upload_file(local_partial_auth, remote_partial_eo_auth, commit_message=f"neo_modern: eval_only partial auth {_bname} {spec.run_id}")

    metrics: Optional[Dict[str, Any]] = None
    last_ev_exc: Optional[BaseException] = None
    for try_util in (_resolve_adaptive_vllm_util(0.85), 0.34, 0.24):
        try:
            ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=try_util)
            metrics = run_full_benchmark_suite(
                eval_model_path,
                spec.run_id,
                res_dir,
                eval_cfg=ev_cfg,
                benchmark_suites=benchmark_suites,
                limit_per_benchmark=spec.eval_limit,
                cleanup_model_dir=False,
                owned_ephemeral_export=owned_ephemeral,
                target_benchmarks=spec.target_benchmarks,
                partial_metrics_path=local_partial,
                on_benchmark_complete=_on_eval_only_bench,
                mcq_evaluator=_resolve_oom_safe_mcq_evaluator(mcq_evaluator),
                vllm_evaluator=vllm_evaluator,
                code_eval_protocol=spec.code_eval_protocol,
                include_zebralogic=spec.include_zebralogic,
                zebralogic_cache_jsonl=eff_zl_cache,
                provenance_dir=adapter_dir if is_retained_adapter else None,
                provenance=eval_prov,
            )
            break
        except Exception as exc:
            last_ev_exc = exc
            if _is_vllm_mem_startup_error(exc):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                time.sleep(8.0)
                continue
            raise
    if owned_ephemeral and Path(eval_model_path).is_dir():
        shutil.rmtree(eval_model_path, ignore_errors=True)
    if metrics is None:
        assert last_ev_exc is not None
        raise last_ev_exc
    m_path = res_dir / f"metrics_{spec.run_id}.json"
    p_path = Path(metrics["paired_file"]) if metrics.get("paired_file") else None
    eval_done_f, verified_f = write_eval_and_verified_markers(
        out_dir,
        run_id=spec.run_id,
        metrics_path=m_path,
        paired_path=p_path,
        variant_metrics_paths=[m_path],
        expected_benchmarks=exp_benches,
        provenance=eval_prov,
    )
    _stamp_metrics_sha256_into_verified_marker(
        verified_f,
        [m_path],
        expected_benchmarks=exp_benches if benchmark_suites is None else None,
        expected_benchmark_counts=exp_bench_counts,
    )
    hf_client.delete_file(remote_partial_eo, commit_message=f"neo_modern: cleanup eval_only partial {spec.run_id}")
    hf_client.delete_file(remote_partial_eo_auth, commit_message=f"neo_modern: cleanup eval_only partial auth {spec.run_id}")
    local_partial_auth.unlink(missing_ok=True)
    for fp in (eval_done_f, verified_f, m_path, p_path):
        if fp is not None and Path(fp).exists():
            hf_client.upload_file(fp, f"{run_prefix}/{Path(fp).name}", commit_message=f"neo_modern: eval_only {spec.run_id}/{Path(fp).name}")
    return {"run_id": spec.run_id, "status": "completed", "metrics": metrics}


def run_single_experiment(
    spec: ExperimentSpec,
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    profile: HardwareProfile,
    gpu_index: Optional[int | str] = None,
    enable_companion_stream: bool = False,
    companion_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    deferred_eval_queue: Optional[List[Tuple[ExperimentSpec, List[Tuple[float, Path]]]]] = None,
    companion_error_sink: Optional[List[Dict[str, str]]] = None,
    companion_error_lock: Optional[threading.Lock] = None,
    companion_futures_sink: Optional[List[Tuple[str, concurrent.futures.Future]]] = None,
    save_every_steps: Optional[int] = None,
    require_probe: bool = False,
    zebralogic_cache_jsonl: Optional[str] = None,
    train_only_no_eval: bool = False,
    eval_pending_only: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    hf_api_factory: Optional[Callable[[], Any]] = None,
    public_scratch_transport: Optional[Any] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]] = None,
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Run one `ExperimentSpec` with anti-preemption fault tolerance, strict stale-marker isolation,
    sequential WiSE-FT per-lambda export->eval->verify->delete, and blind-freeze two-phase support.
    """
    if train_only_no_eval and eval_pending_only:
        raise ValueError("--train_only_no_eval and --eval_pending_only are mutually exclusive.")

    lock_dir = Path(output_root) / ".run_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = (lock_dir / f"{spec.run_id}.lock").open("w")
    try:
        if os.environ.get("NEO_NONBLOCK_SKIP_LOCKED") == "1":
            try:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_fp.close()
                return {"run_id": spec.run_id, "status": "skipped_locked"}
        else:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        return _run_single_experiment_locked(
            spec,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=probe_jsonl,
            output_root=output_root,
            results_dir=results_dir,
            profile=profile,
            gpu_index=gpu_index,
            enable_companion_stream=enable_companion_stream,
            companion_executor=companion_executor,
            deferred_eval_queue=deferred_eval_queue,
            companion_error_sink=companion_error_sink,
            companion_error_lock=companion_error_lock,
            companion_futures_sink=companion_futures_sink,
            save_every_steps=save_every_steps,
            require_probe=require_probe,
            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
            train_only_no_eval=train_only_no_eval,
            eval_pending_only=eval_pending_only,
            require_blind_freeze_json=require_blind_freeze_json,
            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
            hf_sync=hf_sync,
            hf_repo_id=hf_repo_id,
            hf_api_factory=hf_api_factory,
            public_scratch_transport=public_scratch_transport,
            benchmark_suites=benchmark_suites,
            mcq_evaluator=mcq_evaluator,
            vllm_evaluator=vllm_evaluator,
        )
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            lock_fp.close()
        except Exception:
            pass


def _assert_no_pre_freeze_blind_eval_artifacts(
    spec: ExperimentSpec,
    *,
    output_root: str | Path,
    results_dir: str | Path,
    hf_client: Optional[Any] = None,
    prefetched_remote_files: Optional[Set[str]] = None,
) -> None:
    """
    Fail closed BEFORE any stale marker deletion or retraining if ANY local or remote evaluation artifact
    (`EVAL_DONE.json`, `VERIFIED.json`, `metrics_*`, `paired_*`, or `*partial*.json` / `_summary_partial_*`)
    already exists for an unfreezed `Batch 2D.1` / `Batch 2D.2` candidate. Never deletes contamination evidence.
    """
    if spec.batch_group not in ("2D.1", "2D.2") or spec.stage == "stage2_eval_only":
        return
    out_d = Path(output_root) / spec.run_id
    res_d = Path(results_dir)
    found: List[str] = []
    if out_d.is_dir():
        for mk_name in ("EVAL_DONE.json", "VERIFIED.json"):
            if (out_d / mk_name).exists():
                found.append(str(out_d / mk_name))
        for pat in ("metrics_*.json", "paired_*.jsonl*", "*partial*.json"):
            for fp in sorted(out_d.glob(pat)):
                found.append(str(fp))
    if res_d.is_dir():
        for pat in (
            f"metrics_{spec.run_id}.json",
            f"metrics_{spec.run_id}_lam*.json",
            f"paired_{spec.run_id}.jsonl*",
            f"paired_{spec.run_id}_lam*.jsonl*",
            f"*{spec.run_id}*partial*.json",
            f"partial_metrics_{spec.run_id}*.json",
            f"*partial*{spec.run_id}*.json",
            f"_summary_*{spec.run_id}*.json",
        ):
            for fp in sorted(res_d.glob(pat)):
                found.append(str(fp))
    if hf_client is not None and getattr(hf_client, "available", False):
        r_pref = f"{hf_client.subdir}/runs/{spec.run_id}"
        rem_candidates = set(prefetched_remote_files or ())
        if not rem_candidates:
            rem_candidates = hf_client.list_remote_files(prefix=f"{r_pref}/")
        for rp in sorted(rem_candidates):
            if not rp.startswith(f"{r_pref}/"):
                continue
            bn = rp.rsplit("/", 1)[-1]
            if (
                bn in ("EVAL_DONE.json", "VERIFIED.json")
                or bn.startswith(("metrics_", "paired_", "_summary_"))
                or ("partial" in bn and bn.endswith(".json"))
            ):
                found.append(f"hf://{rp}")
        for direct_rp in (
            f"{r_pref}/EVAL_DONE.json",
            f"{r_pref}/VERIFIED.json",
            f"{r_pref}/metrics_{spec.run_id}.json",
            f"{r_pref}/paired_{spec.run_id}.jsonl.zst",
            f"{r_pref}/paired_{spec.run_id}.jsonl.gz",
            f"{r_pref}/partial_metrics.json",
            f"{r_pref}/partial_metrics.json.auth.json",
            f"{r_pref}/partial_metrics_{spec.run_id}.json",
            f"{r_pref}/partial_metrics_{spec.run_id}.json.auth.json",
        ):
            if f"hf://{direct_rp}" not in found and hf_client.file_exists(direct_rp):
                found.append(f"hf://{direct_rp}")
    if found:
        raise RuntimeError(
            f"Blind evaluation contamination detected before freeze for {spec.run_id} ({spec.batch_group}): "
            f"pre-existing evaluation output(s) {found[:8]} found; refusing blind training without deleting evidence!"
        )


def _run_single_experiment_locked(
    spec: ExperimentSpec,
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    profile: HardwareProfile,
    gpu_index: Optional[int | str] = None,
    enable_companion_stream: bool = False,
    companion_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    deferred_eval_queue: Optional[List[Tuple[ExperimentSpec, List[Tuple[float, Path]]]]] = None,
    companion_error_sink: Optional[List[Dict[str, str]]] = None,
    companion_error_lock: Optional[threading.Lock] = None,
    companion_futures_sink: Optional[List[Tuple[str, concurrent.futures.Future]]] = None,
    save_every_steps: Optional[int] = None,
    require_probe: bool = False,
    zebralogic_cache_jsonl: Optional[str] = None,
    train_only_no_eval: bool = False,
    eval_pending_only: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    hf_api_factory: Optional[Callable[[], Any]] = None,
    public_scratch_transport: Optional[Any] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]],
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]],
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]],
) -> Dict[str, Any]:
    hf_client = resolve_hf_sync_client(hf_sync=hf_sync, hf_repo_id=hf_repo_id, hf_api_factory=hf_api_factory)
    out_dir = Path(output_root) / spec.run_id
    res_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    run_prefix = f"{hf_client.subdir}/runs/{spec.run_id}"
    require_eval = (spec.eval_limit != 0) and (not train_only_no_eval)
    is_stage2 = spec.stage.startswith("stage2")
    eff_zl_cache = zebralogic_cache_jsonl or spec.zebralogic_cache_jsonl
    expected_core6_hash = _expected_core6_eval_hash_for_spec(spec) if (is_stage2 or require_eval) else None
    expected_zl_hash = _expected_zebralogic_eval_hash_for_spec(spec) if (is_stage2 or require_eval) else None
    expected_eval_hash = _expected_eval_hash_for_spec(spec) if (is_stage2 or require_eval) else None
    expected_spec_hash = spec.spec_hash if is_stage2 else None
    exp_benches = _expected_benchmarks_for_spec(spec, benchmark_suites)
    exp_bench_counts = _expected_benchmark_counts_for_spec(spec, benchmark_suites)
    remote_done_path = f"{run_prefix}/EVAL_DONE.json" if require_eval else f"{run_prefix}/TRAIN_DONE.json"
    is_lora = spec.parameterization in ("lora", "rslora", "fixed_alpha", "dora")
    remote_train_bundle = (
        f"{run_prefix}/train_done_adapter.tar.zst"
        if is_lora
        else f"{hf_client.subdir}/rolling_full_ckpt/{spec.run_id}.tar.zst"
    )
    remote_mid_ckpt = f"{hf_client.subdir}/rolling_mid_ckpt/{spec.run_id}_latest.pt"

    resolved_blind_specs, resolved_blind_root = resolve_registered_blind_cohort_specs(
        run_id=spec.run_id,
        spec=spec,
        output_root=output_root,
    )
    if resolved_blind_specs or spec.batch_group in ("2D.1", "2D.2"):
        if spec.stage == "stage2_eval_only" and train_only_no_eval:
            raise RuntimeError(f"{spec.run_id}: --train_only_no_eval cannot be used on stage2_eval_only specs!")
        if skip_blind_freeze_barrier and resolved_blind_specs:
            raise RuntimeError(
                f"{spec.run_id}: --skip_blind_freeze_barrier is strictly forbidden for registered Stage-2 blind cohorts (2D.1 / 2D.2)!"
            )
        eff_check_specs = resolved_blind_specs if resolved_blind_specs else [spec]
        eff_check_root = resolved_blind_root if resolved_blind_root is not None else Path(output_root)
        if train_only_no_eval or (not skip_blind_freeze_barrier and not require_blind_freeze_json):
            for _chk_bs in eff_check_specs:
                _assert_no_pre_freeze_blind_eval_artifacts(
                    _chk_bs,
                    output_root=eff_check_root,
                    results_dir=res_dir,
                    hf_client=hf_client,
                )
        if (not train_only_no_eval) and (not skip_blind_freeze_barrier):
            if not require_blind_freeze_json:
                raise RuntimeError(
                    f"{spec.run_id}: 2D.1/2D.2 must run with --train_only_no_eval first, then freeze blind rankings "
                    "before evaluation (--require_blind_freeze_json <path>)."
                )
            # Validate blind freeze JSON BEFORE any completion check or stale-marker unlinking so invalid/missing
            # freeze paths NEVER destroy pre-existing EVAL_DONE / VERIFIED contamination evidence!
            validate_blind_freeze_json(require_blind_freeze_json, eff_check_specs, output_root=eff_check_root)

    skip_file = Path(output_root).resolve().parent / "SKIP_OFFLOADED_RUN_IDS.txt"
    if skip_file.is_file():
        offloaded_ids = {ln.strip() for ln in skip_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
        if spec.run_id in offloaded_ids:
            return {"run_id": spec.run_id, "status": "skipped_offloaded_to_peer"}

    is_wave3_spec = spec.stage.startswith("stage2_wave3") or spec.batch_group.startswith("W3_")
    must_enforce_export_ce_gate = bool(
        (is_wave3_spec or (is_stage2 and spec.stage != "stage2_eval_only" and require_probe))
        and mcq_evaluator is None
        and vllm_evaluator is None
    )
    supplied_probe_sha_for_gate: Optional[str] = None
    if (must_enforce_export_ce_gate or (require_probe and spec.stage != "stage2_eval_only")) and probe_jsonl:
        pr_p_cand = Path(probe_jsonl)
        supplied_probe_sha_for_gate = compute_bytes_sha256(pr_p_cand) if pr_p_cand.is_file() else "__MISSING_SUPPLIED_PROBE__"
    if is_run_completed(
        spec.run_id,
        res_dir,
        output_root,
        require_eval=require_eval,
        expected_spec_hash=expected_spec_hash,
        expected_eval_hash=expected_eval_hash,
        expected_core6_eval_hash=expected_core6_hash,
        wise_ft_lambdas=spec.wise_ft_lambdas,
        expected_benchmarks=exp_benches if benchmark_suites is None else None,
        expected_benchmark_counts=exp_bench_counts,
        eval_only_source=(spec.eval_only_model_source if spec.stage == "stage2_eval_only" else None),
        require_export_probe_gate=must_enforce_export_ce_gate,
        expected_probe_sha256=supplied_probe_sha_for_gate,
    ):
        return {"run_id": spec.run_id, "status": "skipped_completed"}
    if not is_stage2 and hf_client.file_exists(remote_done_path):
        return {"run_id": spec.run_id, "status": "skipped_completed"}

    # Capture any previously authenticated per-variant (weights_sha256, paired_sha256, metrics_sha256, source_weights_sha256, training_hash)
    # from VERIFIED.json BEFORE unlinking stale markers so _eval_all can NEVER recertify tampered cached metrics or swapped paired items!
    prior_verified_variants: Dict[str, Dict[str, str]] = {}
    inval_tombstone_p = out_dir / ".eval_cache_invalidation_pending.marker"
    prior_vf_path = out_dir / "VERIFIED.json"
    _variant_ids_pre = [
        (spec.run_id if len(_export_targets_for_spec(Path("m"), spec.wise_ft_lambdas)) == 1 else f"{spec.run_id}_lam{lam_v:g}")
        for lam_v, _ in _export_targets_for_spec(Path("m"), spec.wise_ft_lambdas)
    ]
    _has_any_local_orphan_eval = any(
        (res_dir / f"metrics_{_vid_p}.json").exists()
        or any((res_dir / f"paired_{_vid_p}{_ext_p}").exists() for _ext_p in (".jsonl.zst", ".jsonl.gz", ".jsonl"))
        for _vid_p in _variant_ids_pre
    )
    had_prior_eval_evidence = (
        prior_vf_path.is_file()
        or (out_dir / "EVAL_DONE.json").is_file()
        or inval_tombstone_p.is_file()
        or _has_any_local_orphan_eval
    )
    if had_prior_eval_evidence and not inval_tombstone_p.is_file():
        # Persist crash-safe invalidation tombstone BEFORE unlinking any EVAL_DONE / VERIFIED / metrics / paired files!
        _atomic_write_tombstone(inval_tombstone_p)
    if prior_vf_path.is_file():
        try:
            _pvf = json.loads(prior_vf_path.read_text(encoding="utf-8"))
            if isinstance(_pvf, dict) and _pvf.get("run_id") == spec.run_id and _pvf.get("status") == "verified":
                _pvf_c6 = str(_pvf.get("core6_eval_hash") or (_pvf.get("provenance") or {}).get("core6_eval_hash") or "")
                _pvf_eh = str(_pvf.get("eval_hash") or (_pvf.get("provenance") or {}).get("eval_hash") or "")
                _pvf_sh = str(_pvf.get("spec_hash") or (_pvf.get("provenance") or {}).get("spec_hash") or "")
                if (
                    (not expected_core6_hash or _pvf_c6 == expected_core6_hash)
                    and (not expected_eval_hash or _pvf_eh == expected_eval_hash)
                    and (not expected_spec_hash or _pvf_sh == expected_spec_hash)
                    and isinstance(_pvf.get("variants"), list)
                ):
                    for _ve in _pvf["variants"]:
                        if isinstance(_ve, dict):
                            _vrid = str(_ve.get("run_id") or "").strip()
                            _vw = str(_ve.get("weights_sha256") or "").strip()
                            _vp = str(_ve.get("paired_sha256") or "").strip()
                            _vm = str(_ve.get("metrics_sha256") or "").strip()
                            _vsw = str(_ve.get("source_weights_sha256") or _pvf.get("source_weights_sha256") or "").strip()
                            _vth = str(_ve.get("training_hash") or _pvf.get("training_hash") or "").strip()
                            if _vrid and len(_vw) == 64 and len(_vp) == 64 and len(_vm) == 64 and len(_vsw) == 64 and _vth:
                                prior_verified_variants[_vrid] = {
                                    "weights_sha256": _vw,
                                    "paired_sha256": _vp,
                                    "metrics_sha256": _vm,
                                    "source_weights_sha256": _vsw,
                                    "training_hash": _vth,
                                }
        except Exception:
            prior_verified_variants = {}

    # Isolate any stale completion markers & orphaned temp merged dirs BEFORE executing a rerun
    for stale_marker in ("EVAL_DONE.json", "VERIFIED.json"):
        (out_dir / stale_marker).unlink(missing_ok=True)
    merged_root_p = Path(profile.merged_temp_root)
    if merged_root_p.exists():
        for orphan in merged_root_p.glob(f"{spec.run_id}_merged*"):
            if orphan.is_dir():
                shutil.rmtree(orphan, ignore_errors=True)

    if spec.stage == "stage2_eval_only":
        return _run_eval_only_spec(
            spec,
            output_root=output_root,
            results_dir=res_dir,
            profile=profile,
            gpu_index=gpu_index,
            hf_client=hf_client,
            expected_eval_hash=expected_eval_hash,
            zebralogic_cache_jsonl=eff_zl_cache,
            benchmark_suites=benchmark_suites,
            mcq_evaluator=mcq_evaluator,
            vllm_evaluator=vllm_evaluator,
            had_prior_eval_evidence=had_prior_eval_evidence,
            require_blind_freeze_json=require_blind_freeze_json,
            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
        )

    cur_sched, eff_companion = validate_spec_hardware_and_schedule(
        spec, profile, enable_companion_stream=enable_companion_stream
    )

    # On <125 GiB GPUs (e.g. 96GB PRO 6000), if a >=65 GiB exclusive job (Batch 2C or 4B Full-KD) is spawned onto a GPU
    # that still has a secondary dual-stream worker finishing up, wait in 0-VRAM CPU space until that peer exits.
    min_dev_vram = min((float(getattr(d, "vram_gb", 80.0)) for d in (profile.devices or [])), default=80.0)
    heavy_excl_tags = ["4b_fullkd_", "4b_densekd_", "4b_skl_full"]
    if min_dev_vram < 88.0:
        heavy_excl_tags.extend(["1p7b_fullkd_", "1p7b_densekd_"])
    is_heavy_excl = (spec.batch_group == "2C") or (spec.stage == "stage2_batch2c") or any(
        t in spec.run_id for t in heavy_excl_tags
    )
    if is_heavy_excl and min_dev_vram < 125.0 and ("PYTEST_CURRENT_TEST" not in os.environ):
        vis_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        target_gpu = vis_raw.split(",")[0].strip() if vis_raw else str(gpu_index)
        proc_root = Path("/proc")
        if proc_root.is_dir() and target_gpu:
            my_pid = str(os.getpid())
            target_kv = f"CUDA_VISIBLE_DEVICES={target_gpu}".encode("utf-8")
            while True:
                peer_busy = False
                for entry in proc_root.iterdir():
                    if not entry.name.isdigit() or entry.name == my_pid:
                        continue
                    try:
                        cmd_b = (entry / "cmdline").read_bytes()
                        if b"neo_modern.orchestrator" not in cmd_b and b"vllm" not in cmd_b:
                            continue
                        if target_kv in (entry / "environ").read_bytes().split(b"\x00"):
                            peer_busy = True
                            break
                    except Exception:
                        continue
                if not peer_busy:
                    break
                time.sleep(4.0)

    merged_base = Path(profile.merged_temp_root) / f"{spec.run_id}_merged"
    use_bf16 = torch.cuda.is_available()
    targets = _export_targets_for_spec(merged_base, spec.wise_ft_lambdas)
    use_sequential_wise_export = (len(targets) > 1) or (
        os.environ.get("NEO_FORCE_SAVED_BUNDLE_MERGE") == "1" and "PYTEST_CURRENT_TEST" not in os.environ
    )

    if spec.retain_adapter or spec.retain_lora_adapter:
        (out_dir / "retain_adapter.flag").write_text("retain\n", encoding="utf-8")

    # Tier-1 check: Did training already finish cleanly with matching spec_hash and actual weights file?
    weights_file = "adapter_weights.safetensors" if is_lora else "tuned_weights.safetensors"

    def _validate_local_bundle_candidate() -> bool:
        if not ((out_dir / "adapter_meta.json").is_file() and (out_dir / weights_file).is_file()):
            return False
        try:
            meta = json.loads((out_dir / "adapter_meta.json").read_text(encoding="utf-8"))
            meta_sh = str(meta.get("spec_hash") or "")
            if (
                meta.get("student_model") != spec.student_model
                or meta.get("parameterization") != spec.parameterization
                or int(meta.get("lora_rank", spec.lora_rank)) != int(spec.lora_rank)
                or (is_stage2 and meta_sh != spec.spec_hash)
            ):
                return False
            if (
                eval_pending_only
                or (out_dir / "TRAIN_DONE.json").is_file()
                or (is_stage2 and spec.batch_group in ("2D.1", "2D.2"))
                or require_probe
                or (supplied_probe_sha_for_gate is not None)
            ):
                if not is_train_completed(
                    spec.run_id,
                    output_root,
                    expected_spec_hash=(spec.spec_hash if is_stage2 else None),
                    require_steps_and_weights=True,
                    expected_probe_sha256=supplied_probe_sha_for_gate,
                    require_probe_trace=bool(require_probe or supplied_probe_sha_for_gate is not None),
                ):
                    return False
            return True
        except Exception:
            return False

    ignore_remote_final_for_g2 = os.environ.get("NEO_IGNORE_REMOTE_FINAL_BUNDLE_FOR_G2") == "1"
    local_bundle_ready = _validate_local_bundle_candidate()
    if (not local_bundle_ready) and (not ignore_remote_final_for_g2) and hf_client.file_exists(remote_train_bundle):
        # Unpack into an isolated clean staging directory first and wipe ALL pre-existing local traces/metadata in out_dir
        # so a restored bundle missing probe_trace.jsonl can NEVER inherit stale node-local probe_trace.jsonl!
        unpack_stage = out_dir.parent / f".unpack_stage_{spec.run_id}_{os.getpid()}"
        shutil.rmtree(unpack_stage, ignore_errors=True)
        unpack_stage.mkdir(parents=True, exist_ok=True)
        local_archive = unpack_stage / Path(remote_train_bundle).name
        try:
            if not hf_client.download_file(remote_train_bundle, local_archive):
                raise RuntimeError(
                    f"Remote completed training bundle {remote_train_bundle} exists on Private HF, "
                    f"but download failed; refusing to wipe remote markers or retrain {spec.run_id}!"
                )
            _unpack_bundle_tar_zst(local_archive, unpack_stage)
            local_archive.unlink(missing_ok=True)
            if not ((unpack_stage / "adapter_meta.json").is_file() and (unpack_stage / weights_file).is_file()):
                raise RuntimeError(f"Downloaded {remote_train_bundle} for {spec.run_id}, but unpacked bundle is incomplete!")
            for prior_local_f in (
                "adapter_meta.json",
                "train_manifest.json",
                "TRAIN_DONE.json",
                "EVAL_DONE.json",
                "VERIFIED.json",
                "WEIGHTS_REAPED.json",
                "probe_trace.jsonl",
                "train_metrics.jsonl",
                "rollout_trace.jsonl",
                "dataset_integrity.json",
                weights_file,
            ):
                (out_dir / prior_local_f).unlink(missing_ok=True)
            for extracted_p in unpack_stage.iterdir():
                if extracted_p.is_file():
                    os.replace(str(extracted_p), str(out_dir / extracted_p.name))
        finally:
            shutil.rmtree(unpack_stage, ignore_errors=True)
        local_bundle_ready = _validate_local_bundle_candidate()

    if eval_pending_only and not local_bundle_ready:
        raise RuntimeError(
            f"{spec.run_id}: --eval_pending_only requires valid TRAIN_DONE.json + train_manifest.json "
            f"(completed_steps == target_steps > 0, matching spec_hash) and trained weights at {out_dir}."
        )
    if (
        spec.batch_group in ("2D.1", "2D.2")
        and require_blind_freeze_json
        and (not train_only_no_eval)
        and (not skip_blind_freeze_barrier)
    ):
        if not local_bundle_ready:
            raise RuntimeError(
                f"{spec.run_id}: refusing to retrain after blind freeze validation; pass --eval_pending_only or restore original trained bundle."
            )
        # CRITICAL P0-7 POST-RESTORATION RE-VALIDATION:
        # Re-validate the FINAL resolved local/restored bundle against all frozen hashes (`weights_sha256`,
        # `training_hash`, `probe_trace_sha256`) immediately before cache reuse or evaluation!
        validate_blind_freeze_json(require_blind_freeze_json, [spec], output_root=output_root)

    train_res: Optional[Dict[str, Any]] = None
    reused_train_bundle = False
    if local_bundle_ready:
        reused_train_bundle = True
    else:
        for stale_f in (
            out_dir / "TRAIN_DONE.json",
            out_dir / "train_manifest.json",
            out_dir / "EVAL_DONE.json",
            out_dir / "VERIFIED.json",
            out_dir / "WEIGHTS_REAPED.json",
            out_dir / "adapter_meta.json",
            out_dir / weights_file,
        ):
            stale_f.unlink(missing_ok=True)
        for lam, _ in targets:
            sub_id = spec.run_id if len(targets) == 1 else f"{spec.run_id}_lam{lam:g}"
            partial_name = "partial_metrics.json" if len(targets) == 1 else f"partial_metrics_{sub_id}.json"
            for stale_p in (
                res_dir / f"{sub_id}_{partial_name}",
                res_dir / f"{sub_id}_{partial_name}.auth.json",
                res_dir / f"partial_metrics_{sub_id}.json",
                res_dir / f"partial_metrics_{sub_id}.json.auth.json",
                res_dir / f"_summary_partial_{sub_id}.json",
                res_dir / f"_summary_{sub_id}_{partial_name}",
                res_dir / f"metrics_{sub_id}.json",
                res_dir / f"paired_{sub_id}.jsonl.zst",
                res_dir / f"paired_{sub_id}.jsonl.gz",
            ):
                stale_p.unlink(missing_ok=True)
            if hf_client.available:
                # Always clear stale remote partial caches (including during G2 replacement!) while preserving remote final bundles/metrics.
                for remote_partial_stale in (f"{run_prefix}/{partial_name}", f"{run_prefix}/{partial_name}.auth.json"):
                    if hf_client.file_exists(remote_partial_stale) and not hf_client.delete_file(
                        remote_partial_stale,
                        commit_message=f"neo_modern: reset stale remote partial before retrain {sub_id}",
                    ):
                        raise RuntimeError(f"Failed to delete stale remote partial {remote_partial_stale} before retraining {spec.run_id}")
        # Never pre-delete remote final training bundles, metrics, paired archives, EVAL_DONE.json, or VERIFIED.json
        # before replacement training & evaluation durably succeed!
        for stale_out_p in out_dir.glob("*partial_metrics*.json"):
            stale_out_p.unlink(missing_ok=True)
        for stale_res_p in list(res_dir.glob(f"*{spec.run_id}*partial_metrics*.json")) + list(res_dir.glob(f"_summary_*{spec.run_id}*")):
            stale_res_p.unlink(missing_ok=True)
        public_scratch_repo = (
            os.environ.get("NEO_PUBLIC_SCRATCH_REPO")
            or os.environ.get("NEO_PUBLIC_CKPT_REPO")
            or "yang31210999/tmp-ckpt-scratch-a"
        )
        private_ckpt_idx_path = f"{hf_client.subdir}/manifests/public_ckpt_index/{spec.run_id}.json"
        enable_encrypted_scratch = (public_scratch_transport is not None) or (
            os.environ.get("NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT") == "1" and hf_client.available
        )

        def _validate_encrypted_ckpt_index_schema(idx_candidate: Any, path_label: str) -> int:
            if not (isinstance(idx_candidate, dict) and idx_candidate.get("scheme") == "AES-256-CTR+HMAC-SHA256"):
                raise RuntimeError(f"Malformed or unsupported encrypted checkpoint index at {path_label}")
            b_rel = str(idx_candidate.get("blob_path") or "").strip()
            if not b_rel:
                raise RuntimeError(f"Encrypted checkpoint index at {path_label} missing non-empty blob_path")
            raw_step = idx_candidate.get("step")
            if type(raw_step) is not int or raw_step <= 0:
                raise RuntimeError(f"Encrypted checkpoint index at {path_label} requires positive integer step, got {raw_step!r}")
            for hex_k in ("enc_key_hex", "mac_key_hex", "ciphertext_sha256", "plaintext_sha256"):
                hv = str(idx_candidate.get(hex_k) or "").strip()
                if len(hv) != 64 or any(c not in "0123456789abcdefABCDEF" for c in hv):
                    raise RuntimeError(f"Encrypted checkpoint index at {path_label} invalid 64-char hex field {hex_k}")
            iv_v = str(idx_candidate.get("iv_hex") or "").strip()
            if len(iv_v) != 32 or any(c not in "0123456789abcdefABCDEF" for c in iv_v):
                raise RuntimeError(f"Encrypted checkpoint index at {path_label} invalid 32-char hex field iv_hex")
            ct_bytes = idx_candidate.get("ciphertext_bytes")
            if ct_bytes is not None and (type(ct_bytes) is not int or ct_bytes <= 56):
                raise RuntimeError(f"Encrypted checkpoint index at {path_label} invalid ciphertext_bytes={ct_bytes!r}")
            return raw_step

        def _transport_private_index_exists() -> bool:
            if public_scratch_transport is None:
                return False
            if hasattr(public_scratch_transport, "private_index_exists"):
                return bool(public_scratch_transport.private_index_exists(private_ckpt_idx_path))
            priv_root = getattr(public_scratch_transport, "private_root", None)
            if priv_root is not None:
                return (Path(priv_root) / private_ckpt_idx_path).exists()
            return public_scratch_transport.read_private_index(private_ckpt_idx_path) is not None

        local_resume = out_dir / "resume_state.pt"
        prev_local_resume_bak = out_dir / "_prev_valid_local_resume_state.pt.bak"
        active_public_blob_rel: Optional[str] = None
        known_remote_ckpt_step: int = 0
        local_resume_step: int = 0
        had_valid_local_resume = False

        # Shared canonical trainer-resume validator used across local_resume, encrypted public scratch, AND legacy remote_mid_ckpt!
        from .train_kd import (
            compute_expected_total_steps_and_training_hash,
            validate_resume_checkpoint_payload,
        )

        probe_cfg = TrainKDConfig(
            student_model=spec.student_model,
            teacher_model=spec.teacher_model,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=probe_jsonl,
            output_dir=str(out_dir),
            wise_ft_lambdas=spec.wise_ft_lambdas,
            run_id=spec.run_id,
            parameterization=spec.parameterization,
            scaling_rule=spec.scaling_rule,
            lora_rank=spec.lora_rank,
            ref_rank=spec.ref_rank,
            ref_scaling=spec.ref_scaling,
            amplitude_match_power=spec.amplitude_match_power,
            ref_lr=spec.ref_lr,
            loraplus_lr_ratio=spec.loraplus_lr_ratio,
            init_lora_weights=spec.init_lora_weights,
            target_modules=spec.target_modules,
            objective=spec.objective,
            on_policy_objective=spec.on_policy_objective,
            on_policy_loss_type=spec.on_policy_loss_type,
            on_policy_ce_ratio=spec.on_policy_ce_ratio,
            offline_mixed_loss_control=spec.offline_mixed_loss_control,
            kd_ratio=spec.kd_ratio,
            skew_beta=spec.skew_beta,
            eos_kd_mode=spec.eos_kd_mode,
            teacher_chat_prefix_align=spec.teacher_chat_prefix_align,
            teacher_tokenizer_name_or_path=spec.teacher_tokenizer_name_or_path,
            on_policy_prob=spec.on_policy_prob,
            use_intruder_damping=spec.use_intruder_damping,
            damping_mode=spec.damping_mode,
            use_seven_zone_weights=spec.use_seven_zone_weights,
            seven_zone_format_weight=spec.seven_zone_format_weight,
            token_weight_mode=spec.token_weight_mode,
            weight_scope=spec.weight_scope,
            cutoff_len=spec.cutoff_len,
            per_device_batch_size=cur_sched.per_device_batch_size,
            grad_accum_steps=cur_sched.grad_accum_steps,
            learning_rate=spec.learning_rate,
            num_epochs=spec.num_epochs,
            max_steps=spec.max_steps,
            seed=spec.seed,
            require_probe=require_probe,
            dataset_tag=spec.dataset_tag,
            probe_tag=spec.probe_tag,
            disallow_oom_mb_backoff=(spec.disallow_oom_mb_backoff or spec.on_policy_prob > 0.0),
            remap_teacher_eos=spec.remap_teacher_eos,
            spec_hash=spec.spec_hash,
        )
        exp_ds_sha_resume: Optional[str] = None
        exp_tot_steps_resume: Optional[int] = None
        exp_th_resume: Optional[str] = None
        exp_num_items_resume: Optional[int] = None
        if Path(dataset_jsonl).is_file():
            (
                exp_ds_sha_resume,
                exp_tot_steps_resume,
                exp_th_resume,
                exp_num_items_resume,
            ) = compute_expected_total_steps_and_training_hash(
                probe_cfg,
                world_size=cur_sched.world_size,
                return_num_train_items=True,
            )
        exp_pr_sha_resume = (
            compute_bytes_sha256(probe_jsonl)
            if (probe_jsonl and Path(probe_jsonl).is_file())
            else ("__MISSING_PROBE__" if (probe_jsonl and require_probe) else None)
        )
        req_probe_hist = bool(
            require_probe
            or (exp_pr_sha_resume is not None)
            or spec.batch_group in ("2D.1", "2D.2")
            or spec.stage.startswith("stage2_wave3")
            or spec.batch_group.startswith("W3_")
        )

        def _validate_ckpt_obj_strict(ckpt_obj: Any, source_label: str) -> int:
            if not isinstance(ckpt_obj, dict):
                raise RuntimeError(f"{source_label} checkpoint payload is not a dict")
            if expected_spec_hash and ckpt_obj.get("spec_hash") != expected_spec_hash:
                raise RuntimeError(
                    f"{source_label} checkpoint spec_hash={ckpt_obj.get('spec_hash')!r} != expected {expected_spec_hash!r}"
                )
            return validate_resume_checkpoint_payload(
                ckpt_obj,
                probe_cfg,
                expected_dataset_sha256=exp_ds_sha_resume,
                expected_total_steps=exp_tot_steps_resume,
                expected_training_hash=exp_th_resume,
                expected_probe_sha256=exp_pr_sha_resume,
                expected_num_train_items=exp_num_items_resume,
                world_size=cur_sched.world_size,
                require_probe_history=bool(req_probe_hist or (ckpt_obj.get("probe_sha256") is not None)),
            )

        if prev_local_resume_bak.exists():
            # Preserve fallback backup across interrupted restarts: validate backup first and recover if local_resume is missing or corrupted!
            try:
                _bak_obj = torch.load(str(prev_local_resume_bak), map_location="cpu", weights_only=False)
                _bak_step = _validate_ckpt_obj_strict(_bak_obj, f"Backup local ({prev_local_resume_bak})")
            except Exception as bak_exc:
                raise RuntimeError(
                    f"[encrypted-ckpt] Preserved backup checkpoint {prev_local_resume_bak} failed strict validation; "
                    f"preserving files and failing closed: {bak_exc}"
                ) from bak_exc
            if not local_resume.exists():
                shutil.copy2(str(prev_local_resume_bak), str(local_resume))
            else:
                try:
                    _cur_lr_obj = torch.load(str(local_resume), map_location="cpu", weights_only=False)
                    _cur_lr_step = _validate_ckpt_obj_strict(_cur_lr_obj, f"Existing local ({local_resume})")
                    if _cur_lr_step < _bak_step:
                        shutil.copy2(str(prev_local_resume_bak), str(local_resume))
                except Exception:
                    # CRITICAL P0-3 SAFETY: On transient IO/OSError or unreadable local_resume, NEVER overwrite local_resume
                    # (which may be a newer step-600 checkpoint) with an older backup! Preserve BOTH generations and let line 4332 fail closed!
                    pass

        if local_resume.exists():
            # CRITICAL P0-3 SAFETY: NEVER delete an existing local checkpoint on read/validation failure; preserve and fail closed!
            try:
                _lr_obj = torch.load(str(local_resume), map_location="cpu", weights_only=False)
                local_resume_step = _validate_ckpt_obj_strict(_lr_obj, f"Existing local ({local_resume})")
            except Exception as lr_exc:
                raise RuntimeError(
                    f"[encrypted-ckpt] Existing local checkpoint {local_resume} failed strict validation; preserving file and failing closed "
                    f"rather than risking step regression: {lr_exc}"
                ) from lr_exc
            had_valid_local_resume = True

        if is_lora and enable_encrypted_scratch:
            idx_tmp = out_dir / "_pub_ckpt_idx.json"
            ct_dl_tmp = out_dir / "_pub_ckpt_cipher.bin.tmp"
            restored_resume_tmp = out_dir / "_restored_resume_state.pt.tmp"
            remote_idx_exists = False
            try:
                idx_obj: Optional[Dict[str, Any]] = None
                if public_scratch_transport is not None:
                    remote_idx_exists = _transport_private_index_exists()
                    if remote_idx_exists:
                        idx_obj = public_scratch_transport.read_private_index(private_ckpt_idx_path)
                else:
                    init_idx_rev = hf_client.get_repo_revision()
                    if not init_idx_rev or not str(init_idx_rev).strip():
                        raise RuntimeError(
                            f"Private HF revision SHA unavailable during startup checkpoint check for {spec.run_id}"
                        )
                    init_idx_rev = str(init_idx_rev).strip()
                    if hf_client.file_exists(private_ckpt_idx_path, revision=init_idx_rev, require_revision=True):
                        remote_idx_exists = True
                        if not hf_client.download_file(
                            private_ckpt_idx_path,
                            idx_tmp,
                            revision=init_idx_rev,
                            require_revision=True,
                        ):
                            raise RuntimeError(
                                f"Failed downloading existing private checkpoint index {private_ckpt_idx_path} at pinned revision {init_idx_rev!r}"
                            )
                        idx_obj = json.loads(idx_tmp.read_text(encoding="utf-8"))
                if remote_idx_exists:
                    known_remote_ckpt_step = _validate_encrypted_ckpt_index_schema(idx_obj, private_ckpt_idx_path)
                    assert isinstance(idx_obj, dict)
                    blob_rel = str(idx_obj["blob_path"]).strip()
                    active_public_blob_rel = blob_rel
                    # Reconcile local vs remote step: restore into a temp file, validate full trainer resume payload,
                    # back up any existing valid local checkpoint, and atomically replace ONLY when restored_step == known_remote_ckpt_step > local_resume_step!
                    if (not had_valid_local_resume) or (local_resume_step < known_remote_ckpt_step):
                        dl_ok = False
                        if public_scratch_transport is not None:
                            dl_ok = public_scratch_transport.download_public_blob(blob_rel, ct_dl_tmp)
                        else:
                            from huggingface_hub import hf_hub_download  # type: ignore

                            dl_cached = hf_hub_download(
                                repo_id=str(idx_obj.get("public_repo") or public_scratch_repo),
                                filename=blob_rel,
                                repo_type="model",
                            )
                            shutil.copy2(dl_cached, str(ct_dl_tmp))
                            dl_ok = True
                        if not dl_ok:
                            raise RuntimeError(f"Failed downloading encrypted public checkpoint blob {blob_rel} for {spec.run_id}")
                        # Authenticates ciphertext SHA-256 + constant-time HMAC-SHA256 BEFORE decrypting; torch.load NEVER called on untrusted data!
                        decrypt_and_verify_file_aes256_etm(
                            ct_dl_tmp,
                            restored_resume_tmp,
                            enc_key_hex=str(idx_obj["enc_key_hex"]),
                            mac_key_hex=str(idx_obj["mac_key_hex"]),
                            expected_ciphertext_sha256=str(idx_obj["ciphertext_sha256"]),
                            expected_plaintext_sha256=str(idx_obj["plaintext_sha256"]),
                        )
                        restored_payload = torch.load(str(restored_resume_tmp), map_location="cpu", weights_only=False)
                        restored_step = _validate_ckpt_obj_strict(restored_payload, "Decrypted public scratch")
                        if restored_step != known_remote_ckpt_step:
                            raise RuntimeError(
                                f"Decrypted checkpoint payload global_step={restored_step!r} != private index step={known_remote_ckpt_step}"
                            )
                        if had_valid_local_resume and restored_step <= local_resume_step:
                            raise RuntimeError(
                                f"Refusing checkpoint step regression: restored_step={restored_step} <= local_resume_step={local_resume_step}"
                            )
                        if had_valid_local_resume and local_resume.is_file():
                            shutil.copy2(str(local_resume), str(prev_local_resume_bak))
                        os.replace(str(restored_resume_tmp), str(local_resume))
                        had_valid_local_resume = True
                        local_resume_step = restored_step
            except Exception as exc:
                restored_resume_tmp.unlink(missing_ok=True)
                # CRITICAL P0-3 SAFETY: NEVER unlink local_resume or prev_local_resume_bak here; preserve any existing local checkpoint and fail closed!
                raise RuntimeError(
                    f"[encrypted-ckpt] Refused or failed restoring/reconciling existing checkpoint for {spec.run_id} "
                    f"(preserving local_step={local_resume_step}, remote_step={known_remote_ckpt_step}): {exc}"
                ) from exc
            finally:
                idx_tmp.unlink(missing_ok=True)
                ct_dl_tmp.unlink(missing_ok=True)
                restored_resume_tmp.unlink(missing_ok=True)
        known_remote_ckpt_step = max(known_remote_ckpt_step, local_resume_step)

        if not local_resume.exists() and is_lora and hf_client.file_exists(remote_mid_ckpt):
            leg_mid_tmp = out_dir / "_legacy_remote_mid_ckpt.pt.tmp"
            try:
                if not hf_client.download_file(remote_mid_ckpt, leg_mid_tmp):
                    raise RuntimeError(f"Failed downloading existing remote checkpoint {remote_mid_ckpt} for {spec.run_id}")
                _leg_obj = torch.load(str(leg_mid_tmp), map_location="cpu", weights_only=False)
                _leg_step = _validate_ckpt_obj_strict(_leg_obj, f"Legacy private remote ({remote_mid_ckpt})")
                os.replace(str(leg_mid_tmp), str(local_resume))
                had_valid_local_resume = True
                local_resume_step = _leg_step
                known_remote_ckpt_step = max(known_remote_ckpt_step, _leg_step)
            finally:
                leg_mid_tmp.unlink(missing_ok=True)

        def _on_mid_ckpt(ckpt_file: Path, _step: int) -> None:
            # Cryptographically zero-leak 100-step checkpointing:
            # Entire `resume_state.pt` is encrypted via AES-256-CTR + HMAC-SHA256 under random 256-bit keys
            # to a random unlinkable `blobs/<rand128>.bin`; keys live ONLY in Private HF (`private=True`).
            if not (is_lora and enable_encrypted_scratch and ckpt_file.exists()):
                return None
            if _step < 100 or (_step % 100 != 0):
                return None
            if _is_hf_commit_conservation_enabled():
                if _step != 300:
                    return None
                if ckpt_file.stat().st_size > 3100 * 1024 * 1024:
                    return None
            nonlocal active_public_blob_rel, known_remote_ckpt_step
            if _step <= known_remote_ckpt_step:
                warnings.warn(
                    f"[encrypted-ckpt] Preventing checkpoint step regression for {spec.run_id}: "
                    f"cur_step={_step} <= known_remote_step={known_remote_ckpt_step}"
                )
                return None
            prev_blob = active_public_blob_rel
            new_blob_id = os.urandom(16).hex()
            new_blob_rel = f"blobs/{new_blob_id}.bin"
            ct_tmp = out_dir / f"_{new_blob_id}.bin.tmp"
            idx_in_file = out_dir / f"_pub_ckpt_idx_in_{new_blob_id[:8]}.json.tmp"
            idx_out_file = out_dir / f"_pub_ckpt_idx_out_{new_blob_id[:8]}.json.tmp"
            pub_lock_file = out_dir / ".encrypted_ckpt_publish.lock"

            def _read_and_verify_remote_index_step() -> Tuple[int, Optional[str], Optional[str]]:
                rev_sha: Optional[str] = None
                existing_idx: Optional[Dict[str, Any]] = None
                if public_scratch_transport is not None:
                    if not _transport_private_index_exists():
                        return 0, None, None
                    existing_idx = public_scratch_transport.read_private_index(private_ckpt_idx_path)
                else:
                    rev_sha = hf_client.get_repo_revision()
                    if not rev_sha or not str(rev_sha).strip():
                        raise RuntimeError(
                            f"[encrypted-ckpt] Refusing to publish step {_step} for {spec.run_id}: Private HF revision SHA unavailable for CAS!"
                        )
                    rev_sha = str(rev_sha).strip()
                    if not hf_client.file_exists(private_ckpt_idx_path, revision=rev_sha, require_revision=True):
                        return 0, None, rev_sha
                    idx_in_file.unlink(missing_ok=True)
                    if not hf_client.download_file(
                        private_ckpt_idx_path,
                        idx_in_file,
                        revision=rev_sha,
                        require_revision=True,
                    ):
                        raise RuntimeError(
                            f"[encrypted-ckpt] Refusing to publish step {_step} for {spec.run_id}: existing remote index "
                            f"{private_ckpt_idx_path} could not be downloaded at pinned revision {rev_sha!r} for monotonic verification!"
                        )
                    existing_idx = json.loads(idx_in_file.read_text(encoding="utf-8"))
                rem_s = _validate_encrypted_ckpt_index_schema(existing_idx, private_ckpt_idx_path)
                assert isinstance(existing_idx, dict)
                return rem_s, str(existing_idx["blob_path"]).strip(), rev_sha

            def _cleanup_orphan_public_blob(blob_p: str) -> None:
                if public_scratch_transport is not None:
                    public_scratch_transport.delete_public_blob(blob_p)
                else:
                    try:
                        from huggingface_hub import HfApi  # type: ignore

                        HfApi(token=os.environ.get("HF_TOKEN") or None).delete_file(
                            path_in_repo=blob_p,
                            repo_id=public_scratch_repo,
                            repo_type="model",
                            commit_message=f"prune {blob_p[-12:]}",
                        )
                    except Exception:
                        pass

            with open(pub_lock_file, "a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    # Phase A: Unconditional fail-closed remote index verification (ANY decode/schema/null/IO error propagates!)
                    rem_s, rem_b, _ = _read_and_verify_remote_index_step()
                    if rem_s >= _step:
                        known_remote_ckpt_step = max(known_remote_ckpt_step, rem_s)
                        active_public_blob_rel = rem_b or active_public_blob_rel
                        return None
                    if not prev_blob and rem_b:
                        prev_blob = rem_b

                    # Phase B: Encrypt, upload blob, and commit private index with CAS / revision check (fail-closed on failure!)
                    enc_meta = encrypt_file_aes256_etm(ckpt_file, ct_tmp)
                    sz = int(enc_meta["ciphertext_bytes"])
                    if not (0 < sz <= 3200 * 1024 * 1024):
                        raise RuntimeError(f"[encrypted-ckpt] Ciphertext size {sz} out of bounds for {spec.run_id} step {_step}")
                    if public_scratch_transport is not None:
                        pub_ok = public_scratch_transport.upload_public_blob(ct_tmp, new_blob_rel)
                    else:
                        from huggingface_hub import HfApi  # type: ignore

                        pub_api = HfApi(token=os.environ.get("HF_TOKEN") or None)
                        pub_api.upload_file(
                            path_or_fileobj=str(ct_tmp),
                            path_in_repo=new_blob_rel,
                            repo_id=public_scratch_repo,
                            repo_type="model",
                            commit_message=f"blob {new_blob_id[:8]}",
                        )
                        pub_ok = True
                    if not pub_ok:
                        raise RuntimeError(f"[encrypted-ckpt] Public encrypted blob upload failed for {spec.run_id} step {_step}")

                    idx_payload = {
                        "scheme": "AES-256-CTR+HMAC-SHA256",
                        "public_repo": public_scratch_repo,
                        "blob_path": new_blob_rel,
                        "step": _step,
                        **enc_meta,
                    }
                    priv_ok = False
                    attempted_index_write = False
                    if public_scratch_transport is not None:
                        rem_s2, rem_b2, _ = _read_and_verify_remote_index_step()
                        if rem_s2 >= _step:
                            known_remote_ckpt_step = max(known_remote_ckpt_step, rem_s2)
                            active_public_blob_rel = rem_b2 or active_public_blob_rel
                            if rem_b2 and rem_b2 != new_blob_rel:
                                _cleanup_orphan_public_blob(new_blob_rel)
                            return None
                        if rem_b2:
                            prev_blob = rem_b2
                        attempted_index_write = True
                        priv_ok = public_scratch_transport.write_private_index(private_ckpt_idx_path, idx_payload)
                        if not priv_ok:
                            rem_s3, rem_b3, _ = _read_and_verify_remote_index_step()
                            if rem_s3 == _step and rem_b3 == new_blob_rel:
                                priv_ok = True
                            elif rem_s3 > _step and rem_b3 and rem_b3 != new_blob_rel:
                                known_remote_ckpt_step = max(known_remote_ckpt_step, rem_s3)
                                active_public_blob_rel = rem_b3
                                if not attempted_index_write:
                                    _cleanup_orphan_public_blob(new_blob_rel)
                                return None
                            else:
                                # Uncertain commit status or same-step race: NEVER delete new_blob_rel or prev_blob!
                                raise RuntimeError(f"[encrypted-ckpt] Private index commit failed for {spec.run_id} step {_step}")
                    else:
                        idx_out_file.write_text(json.dumps(idx_payload, indent=2), encoding="utf-8")
                        for _cas_attempt in range(18):
                            rem_s2, rem_b2, parent_rev = _read_and_verify_remote_index_step()
                            if rem_s2 == _step and rem_b2 == new_blob_rel:
                                # Lost upload acknowledgement on prior attempt, but our index commit actually landed!
                                priv_ok = True
                                break
                            if rem_s2 >= _step:
                                known_remote_ckpt_step = max(known_remote_ckpt_step, rem_s2)
                                active_public_blob_rel = rem_b2 or active_public_blob_rel
                                # Once an index write was attempted, NEVER delete new_blob_rel on retry/readback (preserves potentially active blob!)
                                if rem_b2 and rem_b2 != new_blob_rel and not attempted_index_write:
                                    _cleanup_orphan_public_blob(new_blob_rel)
                                return None
                            if rem_b2:
                                prev_blob = rem_b2
                            attempted_index_write = True
                            priv_ok = hf_client.upload_file(
                                idx_out_file,
                                private_ckpt_idx_path,
                                commit_message=f"neo_modern: encrypted ckpt index {spec.run_id} step {_step}",
                                parent_commit=parent_rev,
                                require_cas=True,
                            )
                            if priv_ok:
                                break
                            time.sleep(min(6.0, 0.35 * (1.35 ** _cas_attempt)) + random.uniform(0.05, 0.45))
                        if not priv_ok:
                            rem_s3, rem_b3, _ = _read_and_verify_remote_index_step()
                            if rem_s3 == _step and rem_b3 == new_blob_rel:
                                priv_ok = True
                            elif rem_s3 > _step and rem_b3 and rem_b3 != new_blob_rel:
                                known_remote_ckpt_step = max(known_remote_ckpt_step, rem_s3)
                                active_public_blob_rel = rem_b3
                                if not attempted_index_write:
                                    _cleanup_orphan_public_blob(new_blob_rel)
                                return None
                            else:
                                # Uncertain commit status after upload attempt (or same-step race): NEVER delete new_blob_rel or prev_blob!
                                if not attempted_index_write:
                                    _cleanup_orphan_public_blob(new_blob_rel)
                                if _is_hf_commit_conservation_enabled() and local_resume.is_file():
                                    warnings.warn(
                                        f"[encrypted-ckpt] HF commit rate-limit/contention at step {_step} for {spec.run_id}; "
                                        f"preserving verified local resume_state.pt and continuing GPU training."
                                    )
                                    return None
                                raise RuntimeError(
                                    f"[encrypted-ckpt] Durable private checkpoint index upload failed after 18 CAS attempts for {spec.run_id} step {_step}"
                                )

                    committed_s, committed_b, _ = _read_and_verify_remote_index_step()
                    if committed_s > _step and committed_b and committed_b != new_blob_rel:
                        known_remote_ckpt_step = max(known_remote_ckpt_step, committed_s)
                        active_public_blob_rel = committed_b
                        if not attempted_index_write:
                            _cleanup_orphan_public_blob(new_blob_rel)
                        return None
                    if committed_s != _step or committed_b != new_blob_rel:
                        # Uncertain or stale post-commit read: NEVER delete new_blob_rel or prev_blob!
                        raise RuntimeError(
                            f"[encrypted-ckpt] Post-commit verification mismatch for {spec.run_id} step {_step}: "
                            f"got (step={committed_s}, blob={committed_b!r}) != ({_step}, {new_blob_rel!r})"
                        )
                    active_public_blob_rel = new_blob_rel
                    known_remote_ckpt_step = _step
                    if prev_blob and prev_blob != new_blob_rel:
                        _cleanup_orphan_public_blob(prev_blob)
                finally:
                    ct_tmp.unlink(missing_ok=True)
                    idx_in_file.unlink(missing_ok=True)
                    idx_out_file.unlink(missing_ok=True)
                    try:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass
            return None

        for _ in range(4):
            cfg = TrainKDConfig(
                student_model=spec.student_model,
                teacher_model=spec.teacher_model,
                dataset_jsonl=dataset_jsonl,
                probe_jsonl=probe_jsonl,
                output_dir=str(out_dir),
                export_dir=str(merged_base) if (require_eval and not use_sequential_wise_export) else None,
                wise_ft_lambdas=spec.wise_ft_lambdas,
                run_id=spec.run_id,
                parameterization=spec.parameterization,
                scaling_rule=spec.scaling_rule,
                lora_rank=spec.lora_rank,
                ref_rank=spec.ref_rank,
                ref_scaling=spec.ref_scaling,
                amplitude_match_power=spec.amplitude_match_power,
                ref_lr=spec.ref_lr,
                loraplus_lr_ratio=spec.loraplus_lr_ratio,
                init_lora_weights=spec.init_lora_weights,
                target_modules=spec.target_modules,
                objective=spec.objective,
                on_policy_objective=spec.on_policy_objective,
                on_policy_loss_type=spec.on_policy_loss_type,
                on_policy_ce_ratio=spec.on_policy_ce_ratio,
                offline_mixed_loss_control=spec.offline_mixed_loss_control,
                kd_ratio=spec.kd_ratio,
                skew_beta=spec.skew_beta,
                eos_kd_mode=spec.eos_kd_mode,
                teacher_chat_prefix_align=spec.teacher_chat_prefix_align,
                teacher_tokenizer_name_or_path=spec.teacher_tokenizer_name_or_path,
                on_policy_prob=spec.on_policy_prob,
                use_intruder_damping=spec.use_intruder_damping,
                damping_mode=spec.damping_mode,
                use_seven_zone_weights=spec.use_seven_zone_weights,
                seven_zone_format_weight=spec.seven_zone_format_weight,
                token_weight_mode=spec.token_weight_mode,
                weight_scope=spec.weight_scope,
                cutoff_len=spec.cutoff_len,
                per_device_batch_size=cur_sched.per_device_batch_size,
                grad_accum_steps=cur_sched.grad_accum_steps,
                learning_rate=spec.learning_rate,
                num_epochs=spec.num_epochs,
                max_steps=spec.max_steps,
                seed=spec.seed,
                save_every_steps=save_every_steps,
                resume_from_checkpoint="auto",
                gradient_checkpointing=cur_sched.gradient_checkpointing,
                require_probe=require_probe,
                dataset_tag=spec.dataset_tag,
                probe_tag=spec.probe_tag,
                disallow_oom_mb_backoff=(spec.disallow_oom_mb_backoff or spec.on_policy_prob > 0.0),
                remap_teacher_eos=spec.remap_teacher_eos,
                spec_hash=spec.spec_hash,
            )
            should_retry_oom = False
            try:
                train_res = run_training(cfg, on_checkpoint_saved=_on_mid_ckpt)
                prev_local_resume_bak.unlink(missing_ok=True)
                break
            except Exception as exc:
                # Preserve the best validated checkpoint across all exceptions (NEVER unlink prev_local_resume_bak in except,
                # and NEVER overwrite a valid newer local_resume with an older backup!).
                if prev_local_resume_bak.is_file():
                    try:
                        _bak_ck = torch.load(str(prev_local_resume_bak), map_location="cpu", weights_only=False)
                        _bak_valid_st = _validate_ckpt_obj_strict(_bak_ck, f"Backup local ({prev_local_resume_bak})")
                    except Exception:
                        _bak_valid_st = None
                    if _bak_valid_st is not None:
                        should_rollback_bak = not local_resume.is_file()
                        if local_resume.is_file():
                            try:
                                _cur_ck = torch.load(str(local_resume), map_location="cpu", weights_only=False)
                                _cur_valid_st = _validate_ckpt_obj_strict(_cur_ck, f"Current local ({local_resume})")
                                if _cur_valid_st < _bak_valid_st:
                                    should_rollback_bak = True
                            except Exception:
                                # Preserve BOTH checkpoint generations on read/IO failure rather than overwriting a potentially newer local_resume!
                                should_rollback_bak = False
                        if should_rollback_bak:
                            shutil.copy2(str(prev_local_resume_bak), str(local_resume))
                allow_backoff = not (spec.disallow_oom_mb_backoff or spec.on_policy_prob > 0.0)
                if allow_backoff and is_oom_exception(exc) and cur_sched.per_device_batch_size > 1:
                    should_retry_oom = True
                else:
                    raise
            if should_retry_oom:
                cur_sched = backoff_batch_schedule(cur_sched)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        bundle_files = [
            out_dir / weights_file,
            out_dir / "adapter_meta.json",
            out_dir / "train_manifest.json",
            out_dir / "TRAIN_DONE.json",
            out_dir / "train_metrics.jsonl",
            out_dir / "probe_trace.jsonl",
            out_dir / "rollout_trace.jsonl",
            out_dir / "dataset_integrity.json",
        ]
        archive_local = out_dir / Path(remote_train_bundle).name
        max_hf_bytes = MAX_RETAINED_HF_ADAPTER_BUNDLE_BYTES if spec.retain_adapter else MAX_HF_ADAPTER_BUNDLE_BYTES
        local_durable_bundle_ok = (out_dir / weights_file).is_file() and (out_dir / "adapter_meta.json").is_file() and (out_dir / "TRAIN_DONE.json").is_file()
        remote_bundle_uploaded_ok = False
        if is_lora and (out_dir / "adapter_meta.json").exists():
            _pack_bundle_tar_zst(bundle_files, archive_local)
            bundle_size = archive_local.stat().st_size if archive_local.exists() else 0
            if 0 < bundle_size <= max_hf_bytes:
                if hf_client.available:
                    remote_bundle_uploaded_ok = bool(
                        hf_client.upload_file(
                            archive_local,
                            remote_train_bundle,
                            commit_message=f"neo_modern: archive post-train bundle {spec.run_id}",
                        )
                    )
            else:
                warnings.warn(
                    f"[hf-sync] Skipping upload of {archive_local.name} "
                    f"({bundle_size / (1024 * 1024):.1f} MiB > {max_hf_bytes // (1024 * 1024)} MiB limit); keeping locally."
                )
            archive_local.unlink(missing_ok=True)
        # Never delete remote recovery checkpoints unless the final bundle was durably uploaded to remote HF
        # AND we are NOT in a G2 dual-export run (`NEO_KEEP_MERGED_EXPORT=1`) whose dual-export verification still needs step-600 fallback!
        defer_recovery_prune_for_dual_export = os.environ.get("NEO_KEEP_MERGED_EXPORT") == "1"
        can_prune_recovery = (
            (not defer_recovery_prune_for_dual_export)
            and local_durable_bundle_ok
            and (remote_bundle_uploaded_ok or (public_scratch_transport is not None and not hf_client.available))
        )
        if can_prune_recovery:
            if local_resume.exists():
                local_resume.unlink(missing_ok=True)
            if is_lora and hf_client.available and remote_bundle_uploaded_ok:
                hf_client.delete_file(remote_mid_ckpt, commit_message=f"neo_modern: cleanup mid ckpt {spec.run_id}")
            if is_lora and enable_encrypted_scratch:
                if public_scratch_transport is not None:
                    if active_public_blob_rel:
                        public_scratch_transport.delete_public_blob(active_public_blob_rel)
                    public_scratch_transport.delete_private_index(private_ckpt_idx_path)
                elif remote_bundle_uploaded_ok:
                    if active_public_blob_rel:
                        try:
                            from huggingface_hub import HfApi  # type: ignore

                            HfApi(token=os.environ.get("HF_TOKEN") or None).delete_file(
                                path_in_repo=active_public_blob_rel,
                                repo_id=public_scratch_repo,
                                repo_type="model",
                                commit_message=f"cleanup {active_public_blob_rel[-12:]}",
                            )
                        except Exception:
                            pass
                    hf_client.delete_file(private_ckpt_idx_path, commit_message=f"neo_modern: cleanup ckpt index {spec.run_id}")

        # Invalidate superseded remote evaluation artifacts ONLY AFTER replacement training & bundle upload have durably succeeded
        # (and never during G2 dual-export replacement, where prior remote finals stay intact until fresh eval overwrites them).
        if hf_client.available and local_durable_bundle_ok and (remote_bundle_uploaded_ok or not is_lora) and (not ignore_remote_final_for_g2):
            for lam, _ in targets:
                sub_id = spec.run_id if len(targets) == 1 else f"{spec.run_id}_lam{lam:g}"
                partial_name = "partial_metrics.json" if len(targets) == 1 else f"partial_metrics_{sub_id}.json"
                for remote_stale in (
                    f"{run_prefix}/{partial_name}",
                    f"{run_prefix}/metrics_{sub_id}.json",
                    f"{run_prefix}/paired_{sub_id}.jsonl.zst",
                    f"{run_prefix}/paired_{sub_id}.jsonl.gz",
                ):
                    if hf_client.file_exists(remote_stale) and not hf_client.delete_file(
                        remote_stale,
                        commit_message=f"neo_modern: invalidate superseded eval artifact after durable retrain {sub_id}",
                    ):
                        raise RuntimeError(f"Failed to delete stale remote eval artifact {remote_stale} after retraining {spec.run_id}")
            for remote_marker in (f"{run_prefix}/EVAL_DONE.json", f"{run_prefix}/VERIFIED.json"):
                if hf_client.file_exists(remote_marker) and not hf_client.delete_file(
                    remote_marker,
                    commit_message=f"neo_modern: invalidate superseded eval marker after durable retrain {spec.run_id}",
                ):
                    raise RuntimeError(f"Failed to delete stale remote marker {remote_marker} after retraining {spec.run_id}")

    if not require_eval:
        if spec.cleanup_model_cache:
            _cleanup_hf_model_cache(spec.student_model)
        _train_only_uploads = [
            (fp, f"{run_prefix}/{fp.name}")
            for fp in (
                out_dir / "TRAIN_DONE.json",
                out_dir / "TRAIN_DONE.provenance",
                out_dir / "train_manifest.json",
                out_dir / "train_metrics.jsonl",
                out_dir / "probe_trace.jsonl",
                out_dir / "rollout_trace.jsonl",
                out_dir / "dataset_integrity.json",
            )
            if fp.exists()
        ]
        _train_only_deletes = [] if is_lora else [remote_train_bundle]
        hf_client.commit_batch(
            uploads=_train_only_uploads,
            deletes=_train_only_deletes,
            commit_message=f"neo_modern: train_done metadata {spec.run_id}",
        )
        return {"run_id": spec.run_id, "status": "completed_train_only", "train": train_res, "reused_train_bundle": reused_train_bundle}

    def _eval_all(util: float, use_subprocess: bool = False) -> Dict[str, Any]:
        ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=util)
        last_metrics: Dict[str, Any] = {}
        variant_ids: List[str] = []
        variant_metrics_paths: List[Path] = []
        last_metrics_path: Optional[Path] = None
        last_paired_path: Optional[Path] = None
        cur_src_w_sha: Optional[str] = None
        cur_train_hash: Optional[str] = None
        if (out_dir / "adapter_meta.json").is_file():
            try:
                am_j = json.loads((out_dir / "adapter_meta.json").read_text(encoding="utf-8"))
                cur_src_w_sha = am_j.get("weights_sha256")
                cur_train_hash = am_j.get("training_hash") or cur_train_hash
            except Exception:
                pass
        if not cur_src_w_sha and (out_dir / weights_file).is_file():
            cur_src_w_sha = compute_model_dir_weights_sha256(out_dir / weights_file)
        if not cur_train_hash and (out_dir / "TRAIN_DONE.json").is_file():
            try:
                td_j = json.loads((out_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
                cur_train_hash = td_j.get("training_hash") or (td_j.get("provenance") or {}).get("training_hash")
                cur_src_w_sha = cur_src_w_sha or td_j.get("weights_sha256") or (td_j.get("provenance") or {}).get("weights_sha256")
            except Exception:
                pass
        if not cur_train_hash and isinstance(train_res, dict):
            cur_train_hash = (train_res.get("provenance") or {}).get("training_hash")

        for lam, tpath in targets:
            sub_id = spec.run_id if len(targets) == 1 else f"{spec.run_id}_lam{lam:g}"
            variant_ids.append(sub_id)
            local_metrics_p = res_dir / f"metrics_{sub_id}.json"
            remote_sub_metrics = f"{run_prefix}/metrics_{sub_id}.json"
            last_metrics_path = local_metrics_p

            # Only skip an already-evaluated WiSE-FT variant if outputs verify and match current eval/core6/spec/weights/train hashes
            keep_merged_export = os.environ.get("NEO_KEEP_MERGED_EXPORT") == "1"
            variant_requires_ce_gate = bool(must_enforce_export_ce_gate and abs(float(lam) - 1.0) < 1e-9)
            cur_man_p = out_dir / "train_manifest.json"
            cur_pt_p = out_dir / "probe_trace.jsonl"
            cur_exp_probe_sha: Optional[str] = None
            cur_exp_comp_steps: Optional[int] = None
            cur_man_probe_sha: Optional[str] = None
            cur_man_probe_trace_sha: Optional[str] = None
            if cur_man_p.is_file():
                try:
                    _cm_j = json.loads(cur_man_p.read_text(encoding="utf-8"))
                    cur_man_probe_sha = str(_cm_j.get("probe_sha256") or "").strip() or None
                    cur_man_probe_trace_sha = str(_cm_j.get("probe_trace_sha256") or "").strip() or None
                    cur_exp_comp_steps = int(_cm_j.get("completed_steps") or _cm_j.get("target_steps") or 0) or None
                except Exception:
                    pass
            if probe_jsonl:
                pr_disk = Path(probe_jsonl)
                if pr_disk.is_file():
                    supplied_psha = compute_bytes_sha256(pr_disk)
                    if cur_man_probe_sha and cur_man_probe_sha != supplied_psha:
                        cur_exp_probe_sha = "__SUPPLIED_PROBE_MISMATCH_VS_MANIFEST__"
                    else:
                        cur_exp_probe_sha = supplied_psha
                else:
                    cur_exp_probe_sha = "__MISSING_SUPPLIED_PROBE__" if variant_requires_ce_gate else cur_man_probe_sha
            else:
                cur_exp_probe_sha = cur_man_probe_sha
            def _validate_authenticated_cached_variant(
                cand_m: Any,
                auth_rec: Optional[Dict[str, str]],
            ) -> bool:
                if not isinstance(cand_m, dict) or not isinstance(auth_rec, dict):
                    return False
                if cand_m.get("run_id") != sub_id:
                    return False
                m_prov = cand_m.get("provenance") or {}
                if not isinstance(m_prov, dict):
                    return False

                def _nc(k: str) -> str:
                    tv = str(cand_m.get(k) or "").strip()
                    pv = str(m_prov.get(k) or "").strip()
                    if tv and pv and tv != pv:
                        return ""
                    return tv or pv

                got_eh = _nc("eval_hash")
                got_c6 = _nc("core6_eval_hash")
                got_sh = _nc("spec_hash")
                got_th = _nc("training_hash")
                got_sw = _nc("source_weights_sha256")
                got_w = _nc("weights_sha256")
                if not (got_w and got_sw and got_th):
                    return False
                if got_w != auth_rec.get("weights_sha256") or got_sw != auth_rec.get("source_weights_sha256") or got_th != auth_rec.get("training_hash"):
                    return False
                if cur_train_hash and got_th != cur_train_hash:
                    return False
                if cur_src_w_sha and got_sw != cur_src_w_sha:
                    return False
                if is_stage2 and (got_eh != expected_eval_hash or got_c6 != expected_core6_hash or got_sh != expected_spec_hash):
                    return False
                epg_cached = m_prov.get("export_probe_consistency_gate") or cand_m.get("export_probe_consistency_gate")
                if variant_requires_ce_gate and not validate_export_probe_gate_evidence(
                    epg_cached,
                    expected_probe_sha256=cur_exp_probe_sha,
                    expected_completed_steps=cur_exp_comp_steps,
                    train_manifest_path=cur_man_p,
                    probe_trace_path=cur_pt_p,
                    expected_run_id=spec.run_id,
                    expected_exported_weights_sha256=got_w,
                    expected_source_weights_sha256=got_sw,
                    expected_training_hash=got_th,
                ):
                    return False
                v_res = _strict_verify_metrics_and_paired(
                    local_metrics_p,
                    expected_benchmarks=exp_benches,
                    expected_run_id=sub_id,
                    expected_benchmark_counts=exp_bench_counts,
                )
                if v_res.get("paired_sha256") != auth_rec.get("paired_sha256"):
                    return False
                rec_auth_msha = str(auth_rec.get("metrics_sha256") or "").strip()
                if len(rec_auth_msha) != 64 or v_res.get("metrics_sha256") != rec_auth_msha:
                    return False
                return True

            partial_name = "partial_metrics.json" if len(targets) == 1 else f"partial_metrics_{sub_id}.json"
            local_partial_p = res_dir / f"{sub_id}_{partial_name}"
            local_partial_auth_p = res_dir / f"{sub_id}_{partial_name}.auth.json"
            remote_partial_p = f"{run_prefix}/{partial_name}"
            remote_partial_auth_p = f"{run_prefix}/{partial_name}.auth.json"
            remote_vf_path = f"{run_prefix}/VERIFIED.json"
            remote_ed_path = f"{run_prefix}/EVAL_DONE.json"
            remote_has_prior_variant_eval = bool(
                hf_client.available
                and any(
                    hf_client.file_exists(_rp_ev)
                    for _rp_ev in (
                        remote_vf_path,
                        remote_ed_path,
                        remote_sub_metrics,
                        f"{run_prefix}/paired_{sub_id}.jsonl.zst",
                        f"{run_prefix}/paired_{sub_id}.jsonl.gz",
                    )
                )
            )
            local_has_orphan_paired = (not local_metrics_p.exists()) and any(
                (res_dir / f"paired_{sub_id}{_ext_p}").exists() for _ext_p in (".jsonl.zst", ".jsonl.gz", ".jsonl")
            )
            variant_cache_invalidated = bool(
                ignore_remote_final_for_g2
                or had_prior_eval_evidence
                or remote_has_prior_variant_eval
                or (sub_id in prior_verified_variants)
                or local_metrics_p.exists()
                or local_has_orphan_paired
            )

            def _purge_invalidated_local_variant_cache() -> None:
                nonlocal variant_cache_invalidated
                variant_cache_invalidated = True
                if not inval_tombstone_p.is_file():
                    _atomic_write_tombstone(inval_tombstone_p)
                # Delete local & remote partials and auth sidecars FIRST before deleting local final metrics/paired archives!
                for _bad_part_p in (
                    local_partial_p,
                    local_partial_auth_p,
                    res_dir / f"partial_metrics_{sub_id}.json",
                    res_dir / f"partial_metrics_{sub_id}.json.auth.json",
                    res_dir / f"{sub_id}_partial_metrics.json",
                    res_dir / f"{sub_id}_partial_metrics.json.auth.json",
                    res_dir / f"{sub_id}_partial_metrics_{sub_id}.json",
                    res_dir / f"{sub_id}_partial_metrics_{sub_id}.json.auth.json",
                ):
                    _bad_part_p.unlink(missing_ok=True)
                for _rem_bad_part in (remote_partial_p, remote_partial_auth_p):
                    _delete_remote_file_strict(
                        hf_client,
                        _rem_bad_part,
                        commit_message=f"neo_modern: purge invalidated partial {sub_id}",
                    )
                for _bad_final_p in (
                    local_metrics_p,
                    res_dir / f"paired_{sub_id}.jsonl.zst",
                    res_dir / f"paired_{sub_id}.jsonl.gz",
                    res_dir / f"paired_{sub_id}.jsonl",
                ):
                    _bad_final_p.unlink(missing_ok=True)

            skip_variant = False
            if local_metrics_p.exists() and not (keep_merged_export and not tpath.exists()):
                try:
                    cand_m = json.loads(local_metrics_p.read_text(encoding="utf-8"))
                    if _validate_authenticated_cached_variant(cand_m, prior_verified_variants.get(sub_id)):
                        last_metrics = cand_m
                        pf_str = last_metrics.get("paired_file")
                        last_paired_path = Path(pf_str) if pf_str else None
                        variant_metrics_paths.append(local_metrics_p)
                        skip_variant = True
                    else:
                        _purge_invalidated_local_variant_cache()
                except Exception:
                    _purge_invalidated_local_variant_cache()
                    skip_variant = False
            if skip_variant:
                if (not keep_merged_export) and tpath.exists() and str(tpath).startswith(str(merged_base)):
                    shutil.rmtree(tpath, ignore_errors=True)
                continue

            if (
                not ignore_remote_final_for_g2
                and not (keep_merged_export and not tpath.exists())
                and hf_client.file_exists(remote_vf_path)
                and hf_client.file_exists(remote_sub_metrics)
            ):
                _rem_vf_tmp = out_dir / f".remote_verified_{sub_id}_{os.getpid()}.json.tmp"
                try:
                    remote_auth_rec: Optional[Dict[str, str]] = None
                    if hf_client.download_file(remote_vf_path, _rem_vf_tmp):
                        _rvf = json.loads(_rem_vf_tmp.read_text(encoding="utf-8"))
                        if isinstance(_rvf, dict) and _rvf.get("run_id") == spec.run_id and _rvf.get("status") == "verified":
                            for _ve in (_rvf.get("variants") or []):
                                if isinstance(_ve, dict) and _ve.get("run_id") == sub_id:
                                    _vw = str(_ve.get("weights_sha256") or "").strip()
                                    _vp = str(_ve.get("paired_sha256") or "").strip()
                                    _vm = str(_ve.get("metrics_sha256") or "").strip()
                                    _vsw = str(_ve.get("source_weights_sha256") or _rvf.get("source_weights_sha256") or "").strip()
                                    _vth = str(_ve.get("training_hash") or _rvf.get("training_hash") or "").strip()
                                    if len(_vw) == 64 and len(_vp) == 64 and len(_vm) == 64 and len(_vsw) == 64 and _vth:
                                        remote_auth_rec = {
                                            "weights_sha256": _vw,
                                            "paired_sha256": _vp,
                                            "metrics_sha256": _vm,
                                            "source_weights_sha256": _vsw,
                                            "training_hash": _vth,
                                        }
                                    else:
                                        variant_cache_invalidated = True
                                    break
                    if remote_auth_rec is not None and hf_client.download_file(remote_sub_metrics, local_metrics_p):
                        if not any((res_dir / f"paired_{sub_id}{ext}").is_file() for ext in (".jsonl.zst", ".jsonl.gz")):
                            for _p_ext in (".jsonl.zst", ".jsonl.gz"):
                                _rp_sub = f"{run_prefix}/paired_{sub_id}{_p_ext}"
                                if hf_client.file_exists(_rp_sub) and hf_client.download_file(_rp_sub, res_dir / f"paired_{sub_id}{_p_ext}"):
                                    if compute_bytes_sha256(res_dir / f"paired_{sub_id}{_p_ext}") == remote_auth_rec["paired_sha256"]:
                                        break
                                    (res_dir / f"paired_{sub_id}{_p_ext}").unlink(missing_ok=True)
                        cand_m = json.loads(local_metrics_p.read_text(encoding="utf-8"))
                        if _validate_authenticated_cached_variant(cand_m, remote_auth_rec):
                            last_metrics = cand_m
                            pf_str = last_metrics.get("paired_file")
                            last_paired_path = Path(pf_str) if pf_str else None
                            variant_metrics_paths.append(local_metrics_p)
                            if (not keep_merged_export) and tpath.exists() and str(tpath).startswith(str(merged_base)):
                                shutil.rmtree(tpath, ignore_errors=True)
                            continue
                        _purge_invalidated_local_variant_cache()
                except Exception:
                    _purge_invalidated_local_variant_cache()
                finally:
                    _rem_vf_tmp.unlink(missing_ok=True)

            # Sequential WiSE-FT export: merge ONLY this lambda immediately before its eval
            actual_export_mode = "in_process_export"
            if not tpath.exists():
                if not (out_dir / "adapter_meta.json").exists():
                    raise FileNotFoundError(f"Missing {out_dir / 'adapter_meta.json'} needed to export lam={lam} for {spec.run_id}")
                merge_saved_bundle_to_export_dir(
                    out_dir,
                    tpath,
                    wise_ft_lambdas=str(lam),
                    bf16=use_bf16,
                )
                actual_export_mode = "saved_bundle_remerge"

            export_probe_gate_meta: Optional[Dict[str, Any]] = None
            has_opt_probe_inputs = bool(
                abs(float(lam) - 1.0) < 1e-9
                and probe_jsonl
                and Path(probe_jsonl).is_file()
                and (out_dir / "probe_trace.jsonl").is_file()
                and mcq_evaluator is None
                and vllm_evaluator is None
            )
            cur_export_w_sha = compute_model_dir_weights_sha256(tpath)
            if variant_requires_ce_gate or has_opt_probe_inputs:
                if not probe_jsonl or not Path(probe_jsonl).is_file():
                    raise RuntimeError(
                        f"Fail-closed export CE gate for {sub_id} requires existing probe_jsonl (got {probe_jsonl!r})"
                    )
                if not (out_dir / "probe_trace.jsonl").is_file() or not (out_dir / "train_manifest.json").is_file():
                    raise RuntimeError(
                        f"Fail-closed export CE gate for {sub_id} requires probe_trace.jsonl and train_manifest.json in {out_dir}"
                    )
                from .tools.diag_math_forensics import verify_exported_model_probe_ce

                p_lines = [
                    json.loads(ln)
                    for ln in (out_dir / "probe_trace.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                t_man = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))
                if not p_lines or "probe/ce" not in p_lines[-1]:
                    raise RuntimeError(
                        f"Fail-closed export CE gate for {sub_id}: probe_trace.jsonl is empty or final record lacks 'probe/ce'!"
                    )
                export_probe_gate_meta = verify_exported_model_probe_ce(
                    tpath,
                    probe_jsonl,
                    train_manifest=t_man,
                    expected_final_probe_rec=p_lines[-1],
                    max_allowed_ce_diff=0.01,
                    enforce_gate=True,
                )
                if not validate_export_probe_gate_evidence(
                    export_probe_gate_meta,
                    expected_probe_sha256=cur_exp_probe_sha,
                    expected_completed_steps=cur_exp_comp_steps,
                    train_manifest_path=cur_man_p,
                    probe_trace_path=cur_pt_p,
                    expected_run_id=spec.run_id,
                    expected_exported_weights_sha256=cur_export_w_sha,
                    expected_source_weights_sha256=cur_src_w_sha,
                    expected_training_hash=cur_train_hash,
                ):
                    raise RuntimeError(
                        f"Fresh export_probe_consistency_gate for {sub_id} failed strict canonical validation: {export_probe_gate_meta}"
                    )
            exp_bench_item_ids = _expected_benchmark_item_ids_for_suites(benchmark_suites, spec.eval_limit)
            (res_dir / f"partial_metrics_{sub_id}.json").unlink(missing_ok=True)
            (res_dir / f"partial_metrics_{sub_id}.json.auth.json").unlink(missing_ok=True)

            def _validate_authenticated_partial_files(part_p: Path, auth_p: Path) -> bool:
                return validate_authenticated_partial_metrics_files(
                    part_p,
                    auth_p,
                    expected_run_id=sub_id,
                    expected_eval_limit=spec.eval_limit,
                    expected_benchmarks=exp_benches,
                    expected_benchmark_counts=exp_bench_counts,
                    expected_benchmark_item_ids=exp_bench_item_ids,
                    expected_weights_sha256=cur_export_w_sha,
                    expected_source_weights_sha256=cur_src_w_sha,
                    expected_training_hash=cur_train_hash,
                    expected_spec_hash=(expected_spec_hash if is_stage2 else None),
                    expected_eval_hash=(expected_eval_hash if is_stage2 else None),
                    expected_core6_eval_hash=(expected_core6_hash if is_stage2 else None),
                    require_all_identity_fields=bool(is_stage2),
                )

            if variant_cache_invalidated:
                if not inval_tombstone_p.is_file():
                    _atomic_write_tombstone(inval_tombstone_p)
                local_partial_p.unlink(missing_ok=True)
                local_partial_auth_p.unlink(missing_ok=True)
                for _rem_bad_part in (remote_partial_p, remote_partial_auth_p):
                    _delete_remote_file_strict(
                        hf_client,
                        _rem_bad_part,
                        commit_message=f"neo_modern: purge invalidated partial {sub_id}",
                    )
                for _bad_vp in (
                    res_dir / f"paired_{sub_id}.jsonl.zst",
                    res_dir / f"paired_{sub_id}.jsonl.gz",
                    res_dir / f"paired_{sub_id}.jsonl",
                ):
                    _bad_vp.unlink(missing_ok=True)
                inval_tombstone_p.unlink(missing_ok=True)
            else:
                if local_partial_p.exists() and not _validate_authenticated_partial_files(local_partial_p, local_partial_auth_p):
                    local_partial_p.unlink(missing_ok=True)
                    local_partial_auth_p.unlink(missing_ok=True)
                if (
                    not local_partial_p.exists()
                    and hf_client.file_exists(remote_partial_p)
                    and hf_client.file_exists(remote_partial_auth_p)
                ):
                    if hf_client.download_file(remote_partial_p, local_partial_p) and hf_client.download_file(
                        remote_partial_auth_p, local_partial_auth_p
                    ):
                        if not _validate_authenticated_partial_files(local_partial_p, local_partial_auth_p):
                            local_partial_p.unlink(missing_ok=True)
                            local_partial_auth_p.unlink(missing_ok=True)
                    else:
                        local_partial_p.unlink(missing_ok=True)
                        local_partial_auth_p.unlink(missing_ok=True)

            def _on_bench(_bname: str, _payload: Dict[str, Any], pf: Path) -> None:
                for _b_rows in (_payload.get("paired_by_benchmark") or {}).values():
                    if isinstance(_b_rows, list):
                        for _pr in _b_rows:
                            if isinstance(_pr, dict) and str(_pr.get("exec_status") or "").startswith("sandbox_error:"):
                                raise RuntimeError(
                                    f"Frozen P0 code evaluation sandbox infrastructure error ({_pr.get('exec_status')!r}) "
                                    f"detected on {_bname}:{_pr.get('id')!r} for {sub_id}!"
                                )
                auth_doc = {
                    "run_id": sub_id,
                    "eval_limit": spec.eval_limit,
                    "partial_sha256": compute_bytes_sha256(pf),
                    "paired_by_benchmark_sha256": _canonical_partial_paired_sha256(_payload.get("paired_by_benchmark")),
                    "weights_sha256": _payload.get("weights_sha256") or cur_export_w_sha,
                    "source_weights_sha256": _payload.get("source_weights_sha256") or cur_src_w_sha,
                    "training_hash": _payload.get("training_hash") or cur_train_hash,
                    "spec_hash": _payload.get("spec_hash") or expected_spec_hash,
                    "eval_hash": _payload.get("eval_hash") or expected_eval_hash,
                    "core6_eval_hash": _payload.get("core6_eval_hash") or expected_core6_hash,
                }
                tmp_ap = Path(f"{local_partial_auth_p}.tmp")
                tmp_ap.write_text(json.dumps(auth_doc, indent=2), encoding="utf-8")
                os.replace(str(tmp_ap), str(local_partial_auth_p))
                if not _is_hf_commit_conservation_enabled():
                    hf_client.upload_file(pf, remote_partial_p, commit_message=f"neo_modern: partial {_bname} {sub_id}")
                    hf_client.upload_file(
                        local_partial_auth_p,
                        remote_partial_auth_p,
                        commit_message=f"neo_modern: partial auth {_bname} {sub_id}",
                    )

            if use_subprocess and benchmark_suites is None and mcq_evaluator is None and vllm_evaluator is None:
                last_metrics = _run_eval_subprocess(
                    tpath,
                    sub_id,
                    res_dir,
                    eval_limit=spec.eval_limit,
                    gpu_mem_util=util,
                    cuda_visible_device=gpu_index,
                    parent_run_id=spec.run_id,
                    partial_name=partial_name,
                    code_eval_protocol=spec.code_eval_protocol,
                    include_zebralogic=spec.include_zebralogic,
                    zebralogic_cache_jsonl=eff_zl_cache,
                    target_benchmarks=spec.target_benchmarks,
                    owned_ephemeral_export=(not keep_merged_export),
                    cleanup_model_dir=(not keep_merged_export),
                    provenance_dir=out_dir,
                    output_root=Path(output_root),
                    require_blind_freeze_json=require_blind_freeze_json,
                    hf_sync=hf_sync,
                    hf_repo_id=hf_repo_id,
                    no_remote_partial_recovery=variant_cache_invalidated,
                    expected_weights_sha256=cur_export_w_sha,
                    expected_source_weights_sha256=cur_src_w_sha,
                    expected_training_hash=cur_train_hash,
                    expected_spec_hash=expected_spec_hash,
                    expected_eval_hash=expected_eval_hash,
                    expected_core6_eval_hash=expected_core6_hash,
                )
                # Ensure subprocess metrics JSON carries actual_export_mode and export_probe_consistency_gate!
                if local_metrics_p.is_file():
                    sub_m_obj = json.loads(local_metrics_p.read_text(encoding="utf-8"))
                    sub_prov = sub_m_obj.setdefault("provenance", {})
                    sub_prov["export_path_mode"] = actual_export_mode
                    sub_prov["export_probe_consistency_gate"] = export_probe_gate_meta
                    if cur_man_probe_sha:
                        sub_prov["probe_sha256"] = cur_man_probe_sha
                    if cur_man_probe_trace_sha:
                        sub_prov["probe_trace_sha256"] = cur_man_probe_trace_sha
                    sub_prov["eval_gpu_device_names"] = [d.name for d in profile.devices]
                    sub_prov["software_stack"] = _collect_software_stack_versions()
                    sub_m_obj["export_path_mode"] = actual_export_mode
                    tmp_mp = Path(f"{local_metrics_p}.tmp")
                    tmp_mp.write_text(json.dumps(sub_m_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                    os.replace(str(tmp_mp), str(local_metrics_p))
                    last_metrics = sub_m_obj
            else:
                last_metrics = run_full_benchmark_suite(
                    tpath,
                    sub_id,
                    res_dir,
                    eval_cfg=ev_cfg,
                    benchmark_suites=benchmark_suites,
                    limit_per_benchmark=spec.eval_limit,
                    cleanup_model_dir=(not keep_merged_export),
                    owned_ephemeral_export=(not keep_merged_export),
                    target_benchmarks=spec.target_benchmarks,
                    partial_metrics_path=local_partial_p,
                    on_benchmark_complete=_on_bench,
                    mcq_evaluator=_resolve_oom_safe_mcq_evaluator(mcq_evaluator),
                    vllm_evaluator=vllm_evaluator,
                    code_eval_protocol=spec.code_eval_protocol,
                    include_zebralogic=spec.include_zebralogic,
                    zebralogic_cache_jsonl=eff_zl_cache,
                    provenance_dir=out_dir,
                    provenance={
                        "spec_hash": spec.spec_hash,
                        "training_hash": cur_train_hash,
                        "source_weights_sha256": cur_src_w_sha,
                        "core6_eval_hash": expected_core6_hash,
                        "zebralogic_eval_hash": expected_zl_hash,
                        "eval_hash": expected_eval_hash,
                        "export_path_mode": actual_export_mode,
                        "export_probe_consistency_gate": export_probe_gate_meta,
                        **(
                            {"probe_sha256": cur_man_probe_sha}
                            if cur_man_probe_sha
                            else {}
                        ),
                        **(
                            {"probe_trace_sha256": cur_man_probe_trace_sha}
                            if cur_man_probe_trace_sha
                            else {}
                        ),
                        "eval_gpu_device_names": [d.name for d in profile.devices],
                        "software_stack": _collect_software_stack_versions(),
                        **(
                            {"blind_freeze_barrier_skipped": True}
                            if (spec.batch_group in ("2D.1", "2D.2") and skip_blind_freeze_barrier)
                            else {}
                        ),
                    },
                )
            pf_str = last_metrics.get("paired_file")
            last_paired_path = Path(pf_str) if pf_str else None
            variant_metrics_paths.append(local_metrics_p)

            _sub_uploads = [
                (fp, f"{run_prefix}/{fp.name}")
                for fp in (
                    res_dir / f"metrics_{sub_id}.json",
                    res_dir / f"paired_{sub_id}.jsonl.zst",
                    res_dir / f"paired_{sub_id}.jsonl.gz",
                )
                if fp.exists()
            ]
            _sub_deletes = (
                []
                if _is_hf_commit_conservation_enabled()
                else [remote_partial_p, remote_partial_auth_p]
            )
            hf_client.commit_batch(
                uploads=_sub_uploads,
                deletes=_sub_deletes,
                commit_message=f"neo_modern: archive eval {sub_id}",
            )
            local_partial_auth_p.unlink(missing_ok=True)

        # All WiSE-FT variants completed -> verify all & emit authoritative parent EVAL_DONE.json & VERIFIED.json
        if last_metrics_path is not None and variant_metrics_paths:
            eval_done_f, verified_f = write_eval_and_verified_markers(
                out_dir,
                run_id=spec.run_id,
                metrics_path=last_metrics_path,
                paired_path=last_paired_path,
                variant_metrics_paths=variant_metrics_paths,
                expected_benchmarks=exp_benches,
                provenance={
                    "reused_train_bundle": reused_train_bundle,
                    "variants": variant_ids,
                    "code_eval_protocol": spec.code_eval_protocol,
                    "spec_hash": spec.spec_hash,
                    "training_hash": cur_train_hash,
                    "source_weights_sha256": cur_src_w_sha,
                    "core6_eval_hash": expected_core6_hash,
                    "zebralogic_eval_hash": expected_zl_hash,
                    "eval_hash": expected_eval_hash,
                    **(
                        {"blind_freeze_barrier_skipped": True}
                        if (spec.batch_group in ("2D.1", "2D.2") and skip_blind_freeze_barrier)
                        else {}
                    ),
                },
            )
            _stamp_metrics_sha256_into_verified_marker(
                verified_f,
                variant_metrics_paths,
                expected_benchmarks=exp_benches if benchmark_suites is None else None,
                expected_benchmark_counts=exp_bench_counts,
            )
            inval_tombstone_p.unlink(missing_ok=True)
            _final_eval_uploads = [
                (fp, f"{run_prefix}/{fp.name}")
                for fp in (
                    eval_done_f,
                    verified_f,
                    out_dir / "TRAIN_DONE.json",
                    out_dir / "TRAIN_DONE.provenance",
                    out_dir / "train_manifest.json",
                    out_dir / "train_metrics.jsonl",
                    out_dir / "probe_trace.jsonl",
                    out_dir / "rollout_trace.jsonl",
                    out_dir / "dataset_integrity.json",
                )
                if fp.exists()
            ]
            _final_eval_deletes = [] if (is_lora and spec.retain_adapter) else [remote_train_bundle]
            marker_upload_ok = hf_client.commit_batch(
                uploads=_final_eval_uploads,
                deletes=[],
                commit_message=f"neo_modern: eval_done verified {spec.run_id}",
            )
            if (not hf_client.available or marker_upload_ok) and _final_eval_deletes:
                hf_client.commit_batch(
                    uploads=[],
                    deletes=_final_eval_deletes,
                    commit_message=f"neo_modern: prune post-eval bundle {spec.run_id}",
                )
        return last_metrics

    if eff_companion and companion_executor is not None and cur_sched.companion_vllm_gpu_mem_util > 0.0:
        def _companion_job() -> None:
            comp_res = execute_companion_with_oom_backoff(
                lambda u: _eval_all(u, use_subprocess=True),
                initial_gpu_mem_util=cur_sched.companion_vllm_gpu_mem_util,
            )
            c_status = str(comp_res.get("status") or "")
            if c_status == "completed":
                return
            if c_status in ("deferred_oom", "deferred_no_headroom") and deferred_eval_queue is not None:
                deferred_eval_queue.append((spec, targets))
                return
            err_rec = {
                "run_id": spec.run_id,
                "error": f"companion_eval_non_oom ({c_status}): {comp_res.get('error') or comp_res.get('last_error') or comp_res}",
            }
            if companion_error_sink is not None:
                if companion_error_lock is not None:
                    with companion_error_lock:
                        companion_error_sink.append(err_rec)
                else:
                    companion_error_sink.append(err_rec)
            else:
                raise RuntimeError(err_rec["error"])

        fut = companion_executor.submit(_companion_job)
        if companion_futures_sink is not None:
            if companion_error_lock is not None:
                with companion_error_lock:
                    companion_futures_sink.append((spec.run_id, fut))
            else:
                companion_futures_sink.append((spec.run_id, fut))
        return {"run_id": spec.run_id, "status": "trained_companion_eval_queued", "gpu_index": gpu_index}

    eval_metrics: Optional[Dict[str, Any]] = None
    last_eval_exc: Optional[BaseException] = None
    for try_util in (_resolve_adaptive_vllm_util(0.85), 0.34, 0.24):
        try:
            eval_metrics = _eval_all(try_util, use_subprocess=False)
            break
        except Exception as exc:
            last_eval_exc = exc
            if _is_vllm_mem_startup_error(exc):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                time.sleep(8.0)
                continue
            raise
    if eval_metrics is None:
        assert last_eval_exc is not None
        raise last_eval_exc
    return {
        "run_id": spec.run_id,
        "status": "completed",
        "reused_train_bundle": reused_train_bundle,
        "metrics": eval_metrics,
    }


def _cleanup_hf_model_cache(model_id: str) -> None:
    """Remove cached HF hub snapshot for temporary calibration models (e.g., 4B)."""
    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    slug = f"models--{model_id.replace('/', '--')}"
    target = hub_dir / slug
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def _default_stage2_dataset_map(
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
) -> Dict[str, Tuple[str, Optional[str]]]:
    root = Path(dataset_jsonl).parent
    return {
        "qwen3_8b_10k": (dataset_jsonl, probe_jsonl),
        "self_kd_orig_1p7b_10k": (str(root / "self_kd_orig_1p7b_10k.jsonl"), probe_jsonl),
        "olmo2_7b_10k": (str(root / "olmo2_7b_10k.jsonl"), str(root / "olmo2_probe.jsonl")),
        "qwen35_9b_10k": (str(root / "qwen35_9b_10k.jsonl"), str(root / "qwen35_probe.jsonl")),
    }


R_GENERATOR_ID = "source_ground_truth:8_seed_datasets"


def resolve_expected_generator_model_for_spec(spec_obj: ExperimentSpec) -> str:
    """Single canonical expected `generator_model` resolver shared by `orchestrator`, `campaign`, and tests."""
    if spec_obj.dataset_tag.endswith("_source_r"):
        return R_GENERATOR_ID
    if spec_obj.dataset_tag == "self_kd_orig_1p7b_10k":
        return "Qwen/Qwen3-1.7B-Base"
    if spec_obj.dataset_tag == "qwen3_8b_10k":
        return "Qwen/Qwen3-8B"
    if spec_obj.dataset_tag.startswith("self_kd"):
        return spec_obj.student_model
    return spec_obj.teacher_model


def run_orchestrator(
    manifest: Sequence[ExperimentSpec],
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    enable_companion_stream: bool = False,
    strict_arch_check: bool = True,
    dry_run: bool = False,
    save_every_steps: Optional[int] = None,
    require_probe: bool = False,
    zebralogic_cache_jsonl: Optional[str] = None,
    dataset_map: Optional[Dict[str, Tuple[str, Optional[str]]]] = None,
    train_only_no_eval: bool = False,
    eval_pending_only: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
    inflight_run_ids: Optional[Set[str]] = None,
    inflight_lock: Optional[threading.Lock] = None,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    hf_api_factory: Optional[Callable[[], Any]] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]] = None,
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Execute a non-empty manifest across physical GPUs (`1 isolated worker process per physical GPU`)
    with strict completion/hash verification, anti-mix dataset checks, circuit breaker, and two-phase blind gating.
    """
    if not manifest:
        raise ValueError("Empty manifest passed to run_orchestrator (e.g. from empty filter/group).")
    if train_only_no_eval and eval_pending_only:
        raise ValueError("--train_only_no_eval and --eval_pending_only are mutually exclusive.")

    hf_client = resolve_hf_sync_client(hf_sync=hf_sync, hf_repo_id=hf_repo_id, hf_api_factory=hf_api_factory)
    profile = detect_hardware_profile(strict_arch_check=strict_arch_check)
    phys_gpus = resolve_physical_cuda_devices(profile.gpu_count)
    remote_files = hf_client.list_remote_files(prefix=f"{hf_client.subdir}/runs/") if hf_client.available else set()

    if not dry_run:
        for _s_pre in manifest:
            if (
                _s_pre.batch_group in ("2D.1", "2D.2")
                and _s_pre.stage != "stage2_eval_only"
                and (train_only_no_eval or (not skip_blind_freeze_barrier and not require_blind_freeze_json))
            ):
                _assert_no_pre_freeze_blind_eval_artifacts(
                    _s_pre,
                    output_root=output_root,
                    results_dir=results_dir,
                    hf_client=hf_client,
                    prefetched_remote_files=remote_files,
                )

    def _is_done_spec(s: ExperimentSpec) -> bool:
        req_eval = (s.eval_limit != 0) and (not train_only_no_eval)
        is_s2 = s.stage.startswith("stage2")
        exp_c6 = _expected_core6_eval_hash_for_spec(s) if (is_s2 and req_eval) else None
        exp_eh = _expected_eval_hash_for_spec(s) if (is_s2 and req_eval) else None
        exp_sh = s.spec_hash if is_s2 else None
        exp_b = _expected_benchmarks_for_spec(s, benchmark_suites) if req_eval else None
        exp_bc = _expected_benchmark_counts_for_spec(s, benchmark_suites) if req_eval else None
        skip_file = Path(output_root).resolve().parent / "SKIP_OFFLOADED_RUN_IDS.txt"
        if skip_file.is_file():
            offloaded_ids = {ln.strip() for ln in skip_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
            if s.run_id in offloaded_ids:
                return True

        sched_req_ce_gate = bool(
            s.stage.startswith("stage2_wave3")
            or s.batch_group.startswith("W3_")
            or (is_s2 and s.stage != "stage2_eval_only" and require_probe)
        )
        sched_exp_probe_sha: Optional[str] = None
        if sched_req_ce_gate:
            eff_map_check = dataset_map or (
                _default_stage2_dataset_map(dataset_jsonl, probe_jsonl)
                if (is_s2 and s.stage != "stage2_eval_only")
                else None
            )
            pr_cand_str = eff_map_check[s.dataset_tag][1] if (eff_map_check and s.dataset_tag in eff_map_check) else probe_jsonl
            if pr_cand_str:
                pr_cand_p = Path(pr_cand_str)
                sched_exp_probe_sha = compute_bytes_sha256(pr_cand_p) if pr_cand_p.is_file() else "__MISSING_SUPPLIED_PROBE__"
        if is_run_completed(
            s.run_id,
            results_dir,
            output_root,
            require_eval=req_eval,
            expected_spec_hash=exp_sh,
            expected_eval_hash=exp_eh,
            expected_core6_eval_hash=exp_c6,
            wise_ft_lambdas=s.wise_ft_lambdas,
            expected_benchmarks=exp_b,
            expected_benchmark_counts=exp_bc,
            eval_only_source=(s.eval_only_model_source if s.stage == "stage2_eval_only" else None),
            require_export_probe_gate=sched_req_ce_gate,
            expected_probe_sha256=sched_exp_probe_sha,
        ):
            return True
        if not is_s2:
            done_name = "EVAL_DONE.json" if req_eval else "TRAIN_DONE.json"
            return f"{hf_client.subdir}/runs/{s.run_id}/{done_name}" in remote_files
        return False

    pending = [s for s in manifest if not _is_done_spec(s)]
    if dry_run:
        return {
            "status": "dry_run",
            "profile": asdict(profile),
            "physical_cuda_devices": phys_gpus,
            "total_manifest": len(manifest),
            "pending_runs": len(pending),
            "sample_run_ids": [s.run_id for s in pending[:10]],
        }

    eff_dataset_map = dataset_map
    if eff_dataset_map is None and any(s.stage.startswith("stage2") and s.stage != "stage2_eval_only" for s in pending):
        eff_dataset_map = _default_stage2_dataset_map(dataset_jsonl, probe_jsonl)

    def _resolve_paths(s: ExperimentSpec) -> Tuple[str, Optional[str]]:
        if eff_dataset_map and s.dataset_tag in eff_dataset_map:
            return eff_dataset_map[s.dataset_tag]
        if s.stage.startswith("stage2") and s.stage != "stage2_eval_only" and s.dataset_tag != "qwen3_8b_10k":
            raise FileNotFoundError(
                f"{s.run_id}: no dataset_map route for non-default dataset_tag={s.dataset_tag!r}; "
                "refusing silent fallback to Qwen3-8B trajectories."
            )
        return dataset_jsonl, probe_jsonl

    # Pre-flight dataset & probe identity verification + default/pending 2D.1/2D.2 blind freeze barrier
    if pending and not eval_pending_only:
        checked_tags: Set[Tuple[str, str, str, Optional[str]]] = set()
        for s in pending:
            if s.stage.startswith("stage2") and s.stage != "stage2_eval_only":
                ds_p, pr_p = _resolve_paths(s)
                key = (s.dataset_tag, s.probe_tag, ds_p, pr_p)
                if key not in checked_tags:
                    checked_tags.add(key)
                    exp_gen = resolve_expected_generator_model_for_spec(s)
                    src_for_self = None
                    if s.dataset_tag == "self_kd_orig_1p7b_10k":
                        if eff_dataset_map and "qwen3_8b_10k" in eff_dataset_map:
                            src_for_self = eff_dataset_map["qwen3_8b_10k"][0]
                        elif Path(dataset_jsonl).is_file():
                            src_for_self = dataset_jsonl
                    validate_dataset_identity(
                        ds_p,
                        pr_p,
                        expected_dataset_tag=s.dataset_tag,
                        expected_probe_tag=s.probe_tag,
                        expected_generator_model=exp_gen,
                        expected_tokenizer_family=infer_tokenizer_family(s.student_model),
                        source_prompt_jsonl=src_for_self,
                        require_probe=require_probe,
                        allow_missing_meta_for_default=False,
                    )

    if pending:
        blind_pending = [
            s for s in pending if s.batch_group in ("2D.1", "2D.2") and s.stage != "stage2_eval_only"
        ]
        if blind_pending and skip_blind_freeze_barrier:
            from .stage2_specs import build_stage2_manifest as _build_reg_s2_orch

            _reg_blind_orch_ids = {s.run_id for s in _build_reg_s2_orch(batch_groups=["2D.1", "2D.2"])}
            _illegal_skip = [s.run_id for s in blind_pending if s.run_id in _reg_blind_orch_ids]
            if _illegal_skip:
                raise RuntimeError(
                    f"--skip_blind_freeze_barrier is strictly forbidden for registered Stage-2 blind cohorts: {_illegal_skip[:5]}"
                )
        if blind_pending and (not train_only_no_eval) and (not skip_blind_freeze_barrier) and not require_blind_freeze_json:
            raise RuntimeError(
                "Blind evaluation barrier: 2D.1/2D.2 must run with --train_only_no_eval first, then freeze blind "
                "rankings before evaluation (--require_blind_freeze_json <path>)."
            )

    if pending and eval_pending_only:
        for s in pending:
            if s.stage != "stage2_eval_only":
                is_s2 = s.stage.startswith("stage2")
                if not is_train_completed(
                    s.run_id,
                    output_root,
                    expected_spec_hash=(s.spec_hash if is_s2 else None),
                    require_steps_and_weights=True,
                ):
                    raise RuntimeError(
                        f"{s.run_id}: --eval_pending_only rejected because TRAIN_DONE.json / train_manifest.json is missing, "
                        f"incomplete (completed_steps != target_steps), or spec_hash mismatched."
                    )

    if pending:
        blind_pending = [
            s for s in pending if s.batch_group in ("2D.1", "2D.2") and s.stage != "stage2_eval_only"
        ]
        if blind_pending and (not train_only_no_eval) and (not skip_blind_freeze_barrier):
            validate_blind_freeze_json(require_blind_freeze_json, blind_pending, output_root=output_root)

    num_workers = max(1, profile.gpu_count)
    task_q: queue.Queue[ExperimentSpec] = queue.Queue()
    for spec in pending:
        task_q.put(spec)

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    deferred_evals: List[Tuple[ExperimentSpec, List[Tuple[float, Path]]]] = []
    companion_futures: List[Tuple[str, concurrent.futures.Future]] = []
    lock = inflight_lock or threading.Lock()
    active_ids = inflight_run_ids if inflight_run_ids is not None else set()

    def _small_card_slot_occupied(gpu_id_str: str) -> bool:
        proc_p = Path("/proc")
        if proc_p.is_dir():
            target_env = f"CUDA_VISIBLE_DEVICES={gpu_id_str}".encode("utf-8")
            my_pid = str(os.getpid())
            for entry in proc_p.iterdir():
                if not entry.name.isdigit() or entry.name == my_pid:
                    continue
                try:
                    cmd_b = (entry / "cmdline").read_bytes()
                    if b"neo_modern.orchestrator" not in cmd_b and b"vllm" not in cmd_b:
                        continue
                    if target_env in (entry / "environ").read_bytes().split(b"\x00"):
                        return True
                except Exception:
                    continue
        return False

    min_vram_gb = min((float(getattr(d, "vram_gb", 80.0)) for d in (profile.devices or [])), default=80.0)
    is_small_multi_gpu = (
        (profile.gpu_count > 1)
        and (min_vram_gb < 45.0)
        and ("PYTEST_CURRENT_TEST" not in os.environ)
    )

    def _worker(logical_idx: int) -> None:
        phys_dev = phys_gpus[logical_idx] if logical_idx < len(phys_gpus) else str(logical_idx)
        consec_failures = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as comp_exec:
            while True:
                if is_small_multi_gpu:
                    while not task_q.empty() and _small_card_slot_occupied(str(phys_dev)):
                        time.sleep(3.0)
                try:
                    spec = task_q.get_nowait()
                except queue.Empty:
                    break
                if _is_done_spec(spec):
                    continue
                with lock:
                    active_ids.add(spec.run_id)
                try:
                    eff_ds, eff_pr = _resolve_paths(spec)
                    if profile.gpu_count > 1:
                        res = _run_train_subprocess(
                            spec,
                            dataset_jsonl=eff_ds,
                            probe_jsonl=eff_pr,
                            output_root=output_root,
                            results_dir=results_dir,
                            cuda_visible_device=phys_dev,
                            enable_companion_stream=enable_companion_stream,
                            save_every_steps=save_every_steps,
                            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                            require_probe=require_probe,
                            train_only_no_eval=train_only_no_eval,
                            eval_pending_only=eval_pending_only,
                            require_blind_freeze_json=require_blind_freeze_json,
                            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
                            hf_sync=hf_sync,
                            hf_repo_id=hf_repo_id,
                        )
                    else:
                        res = run_single_experiment(
                            spec,
                            dataset_jsonl=eff_ds,
                            probe_jsonl=eff_pr,
                            output_root=output_root,
                            results_dir=results_dir,
                            profile=profile,
                            gpu_index=phys_dev,
                            enable_companion_stream=enable_companion_stream,
                            companion_executor=comp_exec,
                            deferred_eval_queue=deferred_evals,
                            companion_error_sink=errors,
                            companion_error_lock=lock,
                            companion_futures_sink=companion_futures,
                            save_every_steps=save_every_steps,
                            require_probe=require_probe,
                            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                            train_only_no_eval=train_only_no_eval,
                            eval_pending_only=eval_pending_only,
                            require_blind_freeze_json=require_blind_freeze_json,
                            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
                            hf_sync=hf_sync,
                            hf_repo_id=hf_repo_id,
                            hf_api_factory=hf_api_factory,
                            benchmark_suites=benchmark_suites,
                            mcq_evaluator=mcq_evaluator,
                            vllm_evaluator=vllm_evaluator,
                        )
                    consec_failures = 0
                    with lock:
                        results.append(res)
                except Exception as exc:
                    consec_failures += 1
                    with lock:
                        errors.append({"run_id": spec.run_id, "gpu": str(phys_dev), "error": f"{type(exc).__name__}: {exc}"})
                    if consec_failures >= 3:
                        # Circuit breaker: prevent a dead/OOM-stuck GPU worker from burning the whole queue
                        break
                finally:
                    with lock:
                        active_ids.discard(spec.run_id)
                    task_q.task_done()

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for comp_rid, comp_fut in companion_futures:
        try:
            comp_fut.result()
        except Exception as fut_exc:
            results = [r for r in results if r.get("run_id") != comp_rid]
            errors.append({"run_id": comp_rid, "error": f"companion_future: {type(fut_exc).__name__}: {fut_exc}"})

    # Drain any companion eval jobs that backed off strictly due to OOM / concurrent VRAM pressure
    # through the exact same gated evaluation path (`run_single_experiment(..., eval_pending_only=True)`).
    for spec, _targets in deferred_evals:
        try:
            eff_ds, eff_pr = _resolve_paths(spec)
            def_res = run_single_experiment(
                spec,
                dataset_jsonl=eff_ds,
                probe_jsonl=eff_pr,
                output_root=output_root,
                results_dir=results_dir,
                profile=profile,
                gpu_index=phys_gpus[0] if phys_gpus else 0,
                enable_companion_stream=False,
                save_every_steps=save_every_steps,
                require_probe=require_probe,
                zebralogic_cache_jsonl=zebralogic_cache_jsonl,
                train_only_no_eval=False,
                eval_pending_only=True,
                require_blind_freeze_json=require_blind_freeze_json,
                skip_blind_freeze_barrier=skip_blind_freeze_barrier,
                hf_sync=hf_sync,
                hf_repo_id=hf_repo_id,
                hf_api_factory=hf_api_factory,
                benchmark_suites=benchmark_suites,
                mcq_evaluator=mcq_evaluator,
                vllm_evaluator=vllm_evaluator,
            )
            results = [r for r in results if r.get("run_id") != spec.run_id]
            results.append(def_res)
        except Exception as exc:
            results = [r for r in results if r.get("run_id") != spec.run_id]
            errors.append({"run_id": spec.run_id, "error": f"deferred_eval: {type(exc).__name__}: {exc}"})

    expected_ids = {s.run_id for s in pending}
    completed_ids = {r.get("run_id") for r in results if r.get("run_id")}
    missing_ids = sorted(expected_ids - completed_ids)
    status = "completed"
    if errors or missing_ids or (expected_ids and len(results) == 0):
        status = "failed"

    return {
        "status": status,
        "executed": len(results),
        "expected_pending": len(expected_ids),
        "missing_run_ids": missing_ids,
        "errors": errors,
        "deferred_drained": len(deferred_evals),
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cross-GPU Adaptive Orchestrator for neo_modern")
    p.add_argument("--manifest", default="stage1", choices=["stage1", "stage2", "stage2_eval_only"])
    p.add_argument("--tier", default="tier0,tier1", help="Comma-separated tiers: tier0,tier1,tier2,tier3")
    p.add_argument("--batch_groups", default=None, help="Comma-separated Stage-2 subpackages (e.g. 2A,2B,2C,2D.1,2D.2,2D.3 or 2D)")
    p.add_argument("--run_id_regex", default=None, help="Optional regex filter on spec.run_id")
    p.add_argument("--node_shard", default=None, help="Optional shard i/N (e.g., 0/2)")
    p.add_argument("--single_run_id", default=None, help="Execute only this single run_id in-process")
    p.add_argument("--spec_json", default=None, help="Serialized JSON ExperimentSpec passed to worker subprocess")
    p.add_argument("--train_only_no_eval", action="store_true", help="Train up to TRAIN_DONE.json and defer eval until blind rankings freeze")
    p.add_argument("--eval_pending_only", action="store_true", help="Evaluate previously trained bundles only (refuse retraining)")
    p.add_argument("--require_blind_freeze_json", default=None, help="Frozen blind rankings JSON required before --eval_pending_only on 2D.1/2D.2")
    p.add_argument("--skip_blind_freeze_barrier", action="store_true", help="Explicit override to bypass blind freeze check for non-blind subsets")
    p.add_argument("--eval_only_dir", default=None, help="Run benchmark evaluation on an already merged directory")
    p.add_argument("--eval_only_run_id", default=None)
    p.add_argument("--eval_parent_run_id", default=None)
    p.add_argument("--eval_partial_name", default="partial_metrics.json")
    p.add_argument("--no_remote_partial_recovery", action="store_true")
    p.add_argument("--eval_limit", type=int, default=None)
    p.add_argument("--eval_vllm_mem_util", type=float, default=0.85)
    p.add_argument("--code_eval_protocol", default="P0_default", choices=["P0_default", "P1_no_fence_stop", "P2_plain_unopened", "P3_chat_template"])
    p.add_argument("--include_zebralogic", action="store_true")
    p.add_argument("--zebralogic_cache_jsonl", default=None)
    p.add_argument("--target_benchmarks", default=None, help="Comma-separated subset of benchmarks")
    p.add_argument("--owned_ephemeral_export", action="store_true")
    p.add_argument("--cleanup_model_dir", action="store_true")
    p.add_argument("--provenance_dir", default=None)
    p.add_argument("--expected_weights_sha256", default=None)
    p.add_argument("--expected_source_weights_sha256", default=None)
    p.add_argument("--expected_training_hash", default=None)
    p.add_argument("--expected_spec_hash", default=None)
    p.add_argument("--expected_eval_hash", default=None)
    p.add_argument("--expected_core6_eval_hash", default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument("--require_probe", action="store_true")
    p.add_argument("--dataset_jsonl", default="data_cache/train_10k.jsonl")
    p.add_argument("--probe_jsonl", default="data_cache/probe.jsonl")
    p.add_argument("--output_root", default="runs_output")
    p.add_argument("--results_dir", default="results_sync")
    p.add_argument("--enable_companion_stream", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--no_strict_arch_check", action="store_true")
    p.add_argument("--no_hf_sync", action="store_true", help="Disable HuggingFace remote sync/backups (required when HF_HUB_OFFLINE=1)")
    p.add_argument("--hf_repo_id", default=DEFAULT_HF_PRIVATE_REPO, help="Private HF repo ID (pass empty string '' to disable)")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.train_only_no_eval and args.eval_pending_only:
        raise SystemExit("--train_only_no_eval and --eval_pending_only are mutually exclusive.")
    eff_hf_sync = not args.no_hf_sync
    eff_hf_repo = args.hf_repo_id
    hf_client = resolve_hf_sync_client(hf_sync=eff_hf_sync, hf_repo_id=eff_hf_repo)
    if args.eval_only_dir:
        if args.train_only_no_eval:
            raise SystemExit("--train_only_no_eval cannot be combined with --eval_only_dir.")
        rid = args.eval_only_run_id or Path(args.eval_only_dir).name
        parent_rid = args.eval_parent_run_id or rid
        cli_blind_specs, cli_blind_root = resolve_registered_blind_cohort_specs(
            run_id=rid,
            parent_run_id=parent_rid,
            eval_only_dir=args.eval_only_dir,
            provenance_dir=args.provenance_dir,
            output_root=args.output_root,
            expected_spec_hash=args.expected_spec_hash,
            expected_source_weights_sha256=args.expected_source_weights_sha256,
            expected_training_hash=args.expected_training_hash,
        )
        if cli_blind_specs:
            if args.skip_blind_freeze_barrier:
                raise SystemExit(
                    f"--skip_blind_freeze_barrier is strictly forbidden for registered Stage-2 blind cohort target {[s.run_id for s in cli_blind_specs]}!"
                )
            if not args.require_blind_freeze_json:
                raise SystemExit(
                    f"--eval_only_dir on registered Stage-2 blind cohort target {[s.run_id for s in cli_blind_specs]} requires --require_blind_freeze_json!"
                )
            validate_blind_freeze_json(
                args.require_blind_freeze_json,
                cli_blind_specs,
                output_root=(cli_blind_root if cli_blind_root is not None else args.output_root),
            )
        remote_partial = f"{hf_client.subdir}/runs/{parent_rid}/{args.eval_partial_name}"
        remote_partial_auth = f"{remote_partial}.auth.json"
        local_partial = Path(args.results_dir) / f"{rid}_{args.eval_partial_name}"
        local_partial_auth = Path(f"{local_partial}.auth.json")
        _cli_exp_counts = {
            b: (min(n, int(args.eval_limit)) if args.eval_limit is not None else n)
            for b, n in CANONICAL_BENCHMARK_ITEM_COUNTS.items()
        }
        t_benches = [x.strip() for x in args.target_benchmarks.split(",") if x.strip()] if args.target_benchmarks else None
        _cli_export_w_sha = args.expected_weights_sha256 or compute_model_dir_weights_sha256(args.eval_only_dir)
        _cli_src_w_sha = args.expected_source_weights_sha256
        _cli_tr_hash = args.expected_training_hash
        _cli_spec_hash = args.expected_spec_hash
        if args.provenance_dir and Path(args.provenance_dir).is_dir():
            _pdir_cli = Path(args.provenance_dir)
            if (_pdir_cli / "adapter_meta.json").is_file():
                try:
                    _am_cli = json.loads((_pdir_cli / "adapter_meta.json").read_text(encoding="utf-8"))
                    _cli_src_w_sha = _cli_src_w_sha or _am_cli.get("weights_sha256")
                    _cli_tr_hash = _cli_tr_hash or _am_cli.get("training_hash")
                    _cli_spec_hash = _cli_spec_hash or _am_cli.get("spec_hash")
                except Exception:
                    pass
        _cli_core6_hash = args.expected_core6_eval_hash or compute_core6_eval_protocol_hash(
            code_eval_protocol=args.code_eval_protocol,
            temperature=0.0,
            top_p=1.0,
        )
        _cli_zl_sha: Optional[str] = None
        if args.include_zebralogic:
            from .zebralogic_csp import ZEBRALOGIC_CSP_500_ASSET_PATH, ZEBRALOGIC_CSP_500_SHA256, compute_file_sha256

            _zl_cli_p = Path(args.zebralogic_cache_jsonl) if args.zebralogic_cache_jsonl else ZEBRALOGIC_CSP_500_ASSET_PATH
            _cli_zl_sha = compute_file_sha256(_zl_cli_p) if _zl_cli_p.is_file() else ZEBRALOGIC_CSP_500_SHA256
        _cli_eval_hash = args.expected_eval_hash or compute_eval_protocol_hash(
            code_eval_protocol=args.code_eval_protocol,
            include_zebralogic=bool(args.include_zebralogic),
            zebralogic_sha256=_cli_zl_sha,
            temperature=0.0,
            top_p=1.0,
        )
        _cli_require_all_ids = bool(
            rid.startswith(("s2", "w3_"))
            or args.expected_spec_hash
            or args.expected_source_weights_sha256
            or args.expected_training_hash
        )
        _cli_res_p = Path(args.results_dir)
        _cli_res_p.mkdir(parents=True, exist_ok=True)
        _cli_tombstone = _cli_res_p / f".eval_cache_invalidation_pending_{rid}.marker"
        (_cli_res_p / f"partial_metrics_{rid}.json").unlink(missing_ok=True)
        (_cli_res_p / f"partial_metrics_{rid}.json.auth.json").unlink(missing_ok=True)
        _cli_inval = bool(
            args.no_remote_partial_recovery
            or _cli_tombstone.is_file()
            or (_cli_res_p / f"metrics_{rid}.json").exists()
            or any((_cli_res_p / f"paired_{rid}{_ext_c}").exists() for _ext_c in (".jsonl.zst", ".jsonl.gz", ".jsonl"))
        )

        def _validate_cli_partial(part_f: Path, auth_f: Path) -> bool:
            return validate_authenticated_partial_metrics_files(
                part_f,
                auth_f,
                expected_run_id=rid,
                expected_eval_limit=args.eval_limit,
                expected_benchmarks=t_benches,
                expected_benchmark_counts=(_cli_exp_counts if args.eval_limit is not None else None),
                expected_weights_sha256=_cli_export_w_sha,
                expected_source_weights_sha256=_cli_src_w_sha,
                expected_training_hash=_cli_tr_hash,
                expected_spec_hash=_cli_spec_hash,
                expected_eval_hash=_cli_eval_hash,
                expected_core6_eval_hash=_cli_core6_hash,
                require_all_identity_fields=_cli_require_all_ids,
            )

        if _cli_inval:
            if not _cli_tombstone.is_file():
                _atomic_write_tombstone(_cli_tombstone)
            local_partial.unlink(missing_ok=True)
            local_partial_auth.unlink(missing_ok=True)
            for _rem_bad_cli in (remote_partial, remote_partial_auth):
                _delete_remote_file_strict(
                    hf_client,
                    _rem_bad_cli,
                    commit_message=f"neo_modern: purge invalidated cli partial {rid}",
                )
            for _bad_cli_f in (
                _cli_res_p / f"metrics_{rid}.json",
                _cli_res_p / f"paired_{rid}.jsonl.zst",
                _cli_res_p / f"paired_{rid}.jsonl.gz",
                _cli_res_p / f"paired_{rid}.jsonl",
            ):
                _bad_cli_f.unlink(missing_ok=True)
            _cli_tombstone.unlink(missing_ok=True)
        else:
            if local_partial.exists() and not _validate_cli_partial(local_partial, local_partial_auth):
                local_partial.unlink(missing_ok=True)
                local_partial_auth.unlink(missing_ok=True)
            if (
                not local_partial.exists()
                and hf_client.file_exists(remote_partial)
                and hf_client.file_exists(remote_partial_auth)
            ):
                if hf_client.download_file(remote_partial, local_partial) and hf_client.download_file(
                    remote_partial_auth, local_partial_auth
                ):
                    if not _validate_cli_partial(local_partial, local_partial_auth):
                        local_partial.unlink(missing_ok=True)
                        local_partial_auth.unlink(missing_ok=True)
                else:
                    local_partial.unlink(missing_ok=True)
                    local_partial_auth.unlink(missing_ok=True)
        ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=args.eval_vllm_mem_util)

        def _on_subproc_bench(b: str, _pl: Dict[str, Any], pf: Path) -> None:
            for _b_rows in (_pl.get("paired_by_benchmark") or {}).values():
                if isinstance(_b_rows, list):
                    for _pr in _b_rows:
                        if isinstance(_pr, dict) and str(_pr.get("exec_status") or "").startswith("sandbox_error:"):
                            raise RuntimeError(
                                f"Frozen P0 code evaluation sandbox infrastructure error ({_pr.get('exec_status')!r}) "
                                f"detected on {b}:{_pr.get('id')!r} for {rid}!"
                            )
            _auth_doc = {
                "run_id": rid,
                "eval_limit": args.eval_limit,
                "partial_sha256": compute_bytes_sha256(pf),
                "paired_by_benchmark_sha256": _canonical_partial_paired_sha256(_pl.get("paired_by_benchmark")),
                "weights_sha256": _pl.get("weights_sha256") or _cli_export_w_sha,
                "source_weights_sha256": _pl.get("source_weights_sha256") or _cli_src_w_sha,
                "training_hash": _pl.get("training_hash") or _cli_tr_hash,
                "spec_hash": _pl.get("spec_hash") or _cli_spec_hash,
                "eval_hash": _pl.get("eval_hash") or _cli_eval_hash,
                "core6_eval_hash": _pl.get("core6_eval_hash") or _cli_core6_hash,
            }
            tmp_cli_ap = Path(f"{local_partial_auth}.tmp")
            tmp_cli_ap.write_text(json.dumps(_auth_doc, indent=2), encoding="utf-8")
            os.replace(str(tmp_cli_ap), str(local_partial_auth))
            if not _is_hf_commit_conservation_enabled():
                hf_client.upload_file(pf, remote_partial, commit_message=f"neo_modern: partial {b} {rid}")
                hf_client.upload_file(local_partial_auth, remote_partial_auth, commit_message=f"neo_modern: partial auth {b} {rid}")

        out = run_full_benchmark_suite(
            args.eval_only_dir,
            rid,
            args.results_dir,
            eval_cfg=ev_cfg,
            limit_per_benchmark=args.eval_limit,
            cleanup_model_dir=bool(args.cleanup_model_dir and args.owned_ephemeral_export),
            owned_ephemeral_export=args.owned_ephemeral_export,
            target_benchmarks=t_benches,
            partial_metrics_path=local_partial,
            mcq_evaluator=_resolve_oom_safe_mcq_evaluator(None),
            code_eval_protocol=args.code_eval_protocol,
            include_zebralogic=args.include_zebralogic,
            zebralogic_cache_jsonl=args.zebralogic_cache_jsonl,
            provenance_dir=args.provenance_dir,
            on_benchmark_complete=_on_subproc_bench,
        )
        print(json.dumps(out, indent=2, default=str))
        sys.exit(0)

    if args.spec_json:
        raw_spec_d = json.loads(args.spec_json)
        passed_sh = str(raw_spec_d.get("spec_hash") or "")
        spec_obj = ExperimentSpec(**raw_spec_d)
        recomputed_sh = compute_spec_hash(spec_obj)
        if passed_sh and passed_sh != recomputed_sh:
            raise SystemExit(f"--spec_json spec_hash mismatch: passed={passed_sh!r} != recomputed={recomputed_sh!r}")
        spec_obj.spec_hash = recomputed_sh
        if args.single_run_id and spec_obj.run_id != args.single_run_id:
            raise SystemExit(f"--spec_json run_id={spec_obj.run_id!r} != --single_run_id={args.single_run_id!r}")
        if spec_obj.stage.startswith("stage2") and spec_obj.stage != "stage2_eval_only" and not args.eval_pending_only:
            exp_gen = resolve_expected_generator_model_for_spec(spec_obj)
            src_for_self = None
            if spec_obj.dataset_tag == "self_kd_orig_1p7b_10k":
                cand_src = Path(args.dataset_jsonl).parent / "qwen3_8b_10k.jsonl"
                if not cand_src.is_file():
                    raise FileNotFoundError(
                        f"Dataset {spec_obj.dataset_tag!r} requires canonical prompt-source file {cand_src} for prompt-parity verification!"
                    )
                src_for_self = str(cand_src)
            exp_cnt = (
                10000
                if (spec_obj.dataset_tag.endswith("_10k") or spec_obj.dataset_tag.startswith(("qwen3_step2_", "olmo2_step2_")))
                else None
            )
            validate_dataset_identity(
                args.dataset_jsonl,
                args.probe_jsonl if (args.probe_jsonl and Path(args.probe_jsonl).exists()) else None,
                expected_dataset_tag=spec_obj.dataset_tag,
                expected_probe_tag=spec_obj.probe_tag,
                expected_generator_model=exp_gen,
                expected_tokenizer_family=infer_tokenizer_family(spec_obj.student_model),
                expected_count=exp_cnt,
                source_prompt_jsonl=src_for_self,
                require_probe=args.require_probe,
                allow_missing_meta_for_default=False,
            )
        prof = detect_hardware_profile(strict_arch_check=not args.no_strict_arch_check)
        res = run_single_experiment(
            spec_obj,
            dataset_jsonl=args.dataset_jsonl,
            probe_jsonl=args.probe_jsonl if (args.probe_jsonl and Path(args.probe_jsonl).exists()) else None,
            output_root=args.output_root,
            results_dir=args.results_dir,
            profile=prof,
            save_every_steps=args.save_every_steps,
            require_probe=args.require_probe,
            zebralogic_cache_jsonl=args.zebralogic_cache_jsonl,
            train_only_no_eval=args.train_only_no_eval,
            eval_pending_only=args.eval_pending_only,
            require_blind_freeze_json=args.require_blind_freeze_json,
            skip_blind_freeze_barrier=args.skip_blind_freeze_barrier,
            enable_companion_stream=False,
            hf_sync=eff_hf_sync,
            hf_repo_id=eff_hf_repo,
        )
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0)

    tiers = [t.strip() for t in args.tier.split(",") if t.strip()]
    bg_arg = [x.strip() for x in args.batch_groups.split(",") if x.strip()] if args.batch_groups else None
    if args.manifest == "stage2":
        from .stage2_specs import build_stage2_manifest

        manifest = build_stage2_manifest(batch_groups=bg_arg, run_id_regex=args.run_id_regex, node_shard=args.node_shard)
    elif args.manifest == "stage2_eval_only":
        from .stage2_specs import build_stage2_eval_only_manifest

        manifest = build_stage2_eval_only_manifest(batch_groups=bg_arg, run_id_regex=args.run_id_regex, node_shard=args.node_shard)
    else:
        manifest = build_experiment_manifest(tiers=tiers, node_shard=args.node_shard)  # type: ignore[arg-type]

    if args.single_run_id:
        matches = [s for s in manifest if s.run_id == args.single_run_id]
        if not matches:
            raise SystemExit(f"run_id {args.single_run_id!r} not found in manifest={args.manifest!r}, tiers={tiers}")
        s_one = matches[0]
        if s_one.stage.startswith("stage2") and s_one.stage != "stage2_eval_only" and not args.eval_pending_only:
            exp_gen = resolve_expected_generator_model_for_spec(s_one)
            src_for_self = None
            if s_one.dataset_tag == "self_kd_orig_1p7b_10k":
                cand_src = Path(args.dataset_jsonl).parent / "qwen3_8b_10k.jsonl"
                if cand_src.is_file():
                    src_for_self = str(cand_src)
            validate_dataset_identity(
                args.dataset_jsonl,
                args.probe_jsonl if (args.probe_jsonl and Path(args.probe_jsonl).exists()) else None,
                expected_dataset_tag=s_one.dataset_tag,
                expected_probe_tag=s_one.probe_tag,
                expected_generator_model=exp_gen,
                expected_tokenizer_family=infer_tokenizer_family(s_one.student_model),
                source_prompt_jsonl=src_for_self,
                require_probe=args.require_probe,
                allow_missing_meta_for_default=False,
            )
        prof = detect_hardware_profile(strict_arch_check=not args.no_strict_arch_check)
        res = run_single_experiment(
            s_one,
            dataset_jsonl=args.dataset_jsonl,
            probe_jsonl=args.probe_jsonl if (args.probe_jsonl and Path(args.probe_jsonl).exists()) else None,
            output_root=args.output_root,
            results_dir=args.results_dir,
            profile=prof,
            save_every_steps=args.save_every_steps,
            require_probe=args.require_probe,
            zebralogic_cache_jsonl=args.zebralogic_cache_jsonl,
            train_only_no_eval=args.train_only_no_eval,
            eval_pending_only=args.eval_pending_only,
            require_blind_freeze_json=args.require_blind_freeze_json,
            skip_blind_freeze_barrier=args.skip_blind_freeze_barrier,
            enable_companion_stream=False,
            hf_sync=eff_hf_sync,
            hf_repo_id=eff_hf_repo,
        )
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0)

    summary = run_orchestrator(
        manifest,
        dataset_jsonl=args.dataset_jsonl,
        probe_jsonl=args.probe_jsonl if (args.probe_jsonl and Path(args.probe_jsonl).exists()) else None,
        output_root=args.output_root,
        results_dir=args.results_dir,
        enable_companion_stream=args.enable_companion_stream,
        strict_arch_check=not args.no_strict_arch_check,
        dry_run=args.dry_run,
        save_every_steps=args.save_every_steps,
        require_probe=args.require_probe,
        zebralogic_cache_jsonl=args.zebralogic_cache_jsonl,
        train_only_no_eval=args.train_only_no_eval,
        eval_pending_only=args.eval_pending_only,
        require_blind_freeze_json=args.require_blind_freeze_json,
        skip_blind_freeze_barrier=args.skip_blind_freeze_barrier,
        hf_sync=eff_hf_sync,
        hf_repo_id=eff_hf_repo,
    )
    print(json.dumps(summary, indent=2, default=str))
    if summary.get("status") == "failed":
        sys.exit(1)
