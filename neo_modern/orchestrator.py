"""Cross-GPU adaptive orchestrator, idempotent resume, OOM-safe companion eval, and private HF sync."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import queue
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

from .data_pipeline import CodeEvalProtocol, run_full_benchmark_suite, write_eval_and_verified_markers
from .eval_harness import EvalConfig
from .losses import DistillationObjective, EosKdMode, WeightScope
from .scaling import ParameterizationMode, ScalingRule
from .train_kd import TrainKDConfig, merge_saved_bundle_to_export_dir, run_training

TierName = Literal["tier0", "tier1", "tier2", "tier3"]
DEFAULT_HF_PRIVATE_REPO = "yang31210999/gemini-icml2027-ops"
DEFAULT_HF_SUBDIR = "llm_neo_2027"
DEFAULT_LRS: Tuple[float, ...] = (2e-5, 7e-5, 2e-4, 6e-4)
MAX_HF_ADAPTER_BUNDLE_BYTES = 150 * 1024 * 1024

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

    if shm_free >= min_shm_gb:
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
                torch.cuda.empty_cache()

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
    notes: str = ""


def _lr_tag(lr: float) -> str:
    return f"{lr:.0e}".replace("+", "").replace("-0", "-")


def _effective_rule(param: ParameterizationMode, rule: Optional[ScalingRule]) -> Optional[str]:
    if param in ("full", "same_module_dense"):
        return None
    if param == "rslora":
        return "rslora"
    if param == "fixed_alpha":
        return "fixed_alpha"
    return rule or "alpha_2r"


def _canonical_dedup_key(spec: ExperimentSpec) -> Tuple[Any, ...]:
    """
    Canonical equivalence key ensuring `r=64` (where `alpha_2r == rslora == fixed_alpha` at s=2.0)
    and identical Tier-1/Tier-2/Tier-3 anchor runs are NEVER scheduled twice.
    """
    eff_rule = _effective_rule(spec.parameterization, spec.scaling_rule)
    if eff_rule in ("alpha_2r", "rslora", "fixed_alpha") and spec.lora_rank == 64:
        # All three rules evaluate to exact s(64)=2.0 with lora_alpha=128
        eff_rule = "anchor_r64_s2"
    eff_param = "lora_anchor_compatible" if (
        spec.parameterization in ("lora", "rslora", "fixed_alpha") and spec.init_lora_weights is None
    ) else spec.parameterization
    return (
        spec.teacher_model,
        spec.student_model,
        eff_param,
        eff_rule,
        spec.lora_rank if eff_param != "full" else 0,
        spec.ref_rank,
        round(spec.ref_scaling, 6),
        spec.amplitude_match_power,
        round(spec.ref_lr, 12) if spec.ref_lr is not None else None,
        round(spec.learning_rate, 12),
        spec.objective,
        round(spec.kd_ratio, 6),
        spec.eos_kd_mode,
        spec.teacher_chat_prefix_align,
        spec.offline_mixed_loss_control,
        spec.cutoff_len,
        spec.seed,
        spec.max_steps,
        spec.loraplus_lr_ratio,
        spec.init_lora_weights,
        round(spec.on_policy_prob, 6),
        (spec.on_policy_loss_type or spec.on_policy_objective) if spec.on_policy_prob > 0 else None,
        round(spec.on_policy_ce_ratio, 6) if (spec.on_policy_prob > 0 or spec.offline_mixed_loss_control) else 0.0,
        spec.use_intruder_damping,
        spec.damping_mode if spec.use_intruder_damping else None,
        spec.use_seven_zone_weights,
        spec.token_weight_mode if spec.use_seven_zone_weights else None,
        spec.weight_scope if spec.use_seven_zone_weights else None,
        tuple(spec.target_modules) if spec.target_modules else None,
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


def is_train_completed(run_id: str, output_root: str | Path) -> bool:
    """Return True only when `TRAIN_DONE.json` exists with completed train status."""
    cand = Path(output_root) / run_id / "TRAIN_DONE.json"
    if cand.exists():
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("status") in ("train_completed", "completed"):
                return True
        except Exception:
            pass
    return False


def is_eval_completed(run_id: str, results_dir: str | Path, output_root: str | Path) -> bool:
    """Return True only when evaluation outputs (`metrics_<run_id>.json` or `EVAL_DONE.json`) completed."""
    for cand in (
        Path(results_dir) / f"metrics_{run_id}.json",
        Path(output_root) / run_id / "EVAL_DONE.json",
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
) -> bool:
    """
    Idempotent lifecycle completion check strictly separating `TRAIN_DONE.json` vs `EVAL_DONE.json`.
    NEVER mistakes a `TRAIN_DONE.json`-only directory as evaluation-completed when `require_eval=True`.
    """
    if require_eval:
        return is_eval_completed(run_id, results_dir, output_root)
    return is_train_completed(run_id, output_root)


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
        api = self.ensure_private()
        if api is None:
            return set()
        info = api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True)
        siblings = getattr(info, "siblings", []) or []
        names = {str(getattr(s, "rfilename", "")) for s in siblings if getattr(s, "rfilename", None)}
        if prefix:
            return {n for n in names if n.startswith(prefix)}
        return names

    def file_exists(self, remote_path: str) -> bool:
        try:
            api = self.ensure_private()
            if api is None:
                return False
            if hasattr(api, "file_exists"):
                return bool(api.file_exists(repo_id=self.repo_id, filename=remote_path, repo_type="model"))
            info = api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True)
            siblings = getattr(info, "siblings", []) or []
            return any(getattr(s, "rfilename", None) == remote_path for s in siblings)
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal file_exists failure for {remote_path}: {exc}")
            return False

    def upload_file(self, local_path: str | Path, remote_path: str, commit_message: str) -> bool:
        p = Path(local_path)
        if not p.exists():
            return False
        try:
            api = self.ensure_private()
            if api is None:
                return False
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=remote_path,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
            return True
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal upload_file failure for {remote_path}: {exc}")
            return False

    def download_file(self, remote_path: str, local_path: str | Path) -> bool:
        try:
            api = self.ensure_private()
            if api is None or not self.file_exists(remote_path):
                return False
            dst = Path(local_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if hasattr(api, "hf_hub_download"):
                downloaded = api.hf_hub_download(repo_id=self.repo_id, filename=remote_path, repo_type="model")
                if Path(downloaded).resolve() != dst.resolve():
                    shutil.copy2(downloaded, dst)
                return True
            from huggingface_hub import hf_hub_download  # type: ignore

            downloaded = hf_hub_download(
                repo_id=self.repo_id,
                filename=remote_path,
                repo_type="model",
                token=getattr(api, "token", None),
            )
            shutil.copy2(downloaded, dst)
            return True
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal download_file failure for {remote_path}: {exc}")
            return False

    def delete_file(self, remote_path: str, commit_message: str = "neo_modern: prune rolling ckpt") -> bool:
        try:
            api = self.ensure_private()
            if api is None or not self.file_exists(remote_path):
                return False
            api.delete_file(
                path_in_repo=remote_path,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
            return True
        except PermissionError:
            raise
        except Exception as exc:
            warnings.warn(f"[hf-sync] Non-fatal delete_file failure for {remote_path}: {exc}")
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


def _export_targets_for_spec(base_export_dir: Path, wise_ft_lambdas: str) -> List[Tuple[float, Path]]:
    lambdas = [float(x.strip()) for x in wise_ft_lambdas.split(",") if x.strip()]
    if len(lambdas) == 1:
        return [(lambdas[0], base_export_dir)]
    return [(lam, Path(f"{base_export_dir}_lam{lam:g}")) for lam in lambdas]


def _run_eval_subprocess(
    model_path: Path,
    run_id: str,
    results_dir: Path,
    eval_limit: Optional[int],
    gpu_mem_util: float,
    cuda_visible_device: Optional[int] = None,
    parent_run_id: Optional[str] = None,
    partial_name: str = "partial_metrics.json",
    code_eval_protocol: CodeEvalProtocol = "P0_default",
    include_zebralogic: bool = False,
    provenance_dir: Optional[Path] = None,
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
    if include_zebralogic:
        cmd.append("--include_zebralogic")
    if provenance_dir is not None:
        cmd.extend(["--provenance_dir", str(provenance_dir)])
    if parent_run_id:
        cmd.extend(["--eval_parent_run_id", parent_run_id])
    if eval_limit is not None:
        cmd.extend(["--eval_limit", str(eval_limit)])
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


def _run_train_subprocess(
    spec: ExperimentSpec,
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    cuda_visible_device: int,
    enable_companion_stream: bool,
) -> Dict[str, Any]:
    """Launch a single experiment in an isolated subprocess bound to `CUDA_VISIBLE_DEVICES=cuda_visible_device`."""
    cmd = [
        sys.executable,
        "-m",
        "neo_modern.orchestrator",
        "--single_run_id",
        spec.run_id,
        "--tier",
        spec.tier,
        "--dataset_jsonl",
        dataset_jsonl,
        "--output_root",
        str(output_root),
        "--results_dir",
        str(results_dir),
    ]
    if probe_jsonl:
        cmd.extend(["--probe_jsonl", probe_jsonl])
    if enable_companion_stream:
        cmd.append("--enable_companion_stream")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_device)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
        raise RuntimeError(f"Worker GPU {cuda_visible_device} failed on {spec.run_id}: {err_msg[-800:]}")
    return {"run_id": spec.run_id, "status": "completed", "gpu_index": cuda_visible_device}


def run_single_experiment(
    spec: ExperimentSpec,
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    profile: HardwareProfile,
    gpu_index: Optional[int] = None,
    enable_companion_stream: bool = False,
    companion_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    deferred_eval_queue: Optional[List[Tuple[ExperimentSpec, List[Tuple[float, Path]]]]] = None,
    save_every_steps: Optional[int] = None,
    hf_api_factory: Optional[Callable[[], Any]] = None,
    benchmark_suites: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    mcq_evaluator: Optional[Callable[[str, Dict[str, Sequence[Dict[str, Any]]]], Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]]] = None,
    vllm_evaluator: Optional[Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Run one `ExperimentSpec` with lightweight <2MB/run anti-preemption fault tolerance:
      1. Train-eval split resume for compact LoRA bundles (<=150 MiB, auto-deleted once DONE.json is written).
      2. Mid-train rolling checkpoints (`resume_state.pt`) and multi-GB Dense/Full checkpoints stay strictly local on disk.
      3. Per-benchmark incremental flush (`partial_metrics.json`, lightweight metrics/paired/traces only; all HF sync non-fatal).
    """
    out_dir = Path(output_root) / spec.run_id
    res_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    hf_client = PrivateHFSyncClient(hf_api_factory=hf_api_factory)
    run_prefix = f"{hf_client.subdir}/runs/{spec.run_id}"
    require_eval = spec.eval_limit != 0
    remote_done_path = f"{run_prefix}/EVAL_DONE.json" if require_eval else f"{run_prefix}/TRAIN_DONE.json"
    is_lora = spec.parameterization in ("lora", "rslora", "fixed_alpha", "dora")
    remote_train_bundle = (
        f"{run_prefix}/train_done_adapter.tar.zst"
        if is_lora
        else f"{hf_client.subdir}/rolling_full_ckpt/{spec.run_id}.tar.zst"
    )
    remote_mid_ckpt = f"{hf_client.subdir}/rolling_mid_ckpt/{spec.run_id}_latest.pt"

    # Tier-0 skip check: strictly separates TRAIN_DONE.json vs EVAL_DONE.json
    if is_run_completed(spec.run_id, res_dir, output_root, require_eval=require_eval) or hf_client.file_exists(remote_done_path):
        return {"run_id": spec.run_id, "status": "skipped_completed"}

    sched = profile.batch_schedule
    cur_sched = sched
    merged_base = Path(profile.merged_temp_root) / f"{spec.run_id}_merged"
    use_bf16 = torch.cuda.is_available()

    if spec.retain_lora_adapter:
        (out_dir / "retain_adapter.flag").write_text("retain\n", encoding="utf-8")

    # Tier-1 check: Did training already finish before a previous preemption?
    local_bundle_ready = (out_dir / "adapter_meta.json").exists()
    if not local_bundle_ready and hf_client.file_exists(remote_train_bundle):
        local_archive = out_dir / Path(remote_train_bundle).name
        if hf_client.download_file(remote_train_bundle, local_archive):
            _unpack_bundle_tar_zst(local_archive, out_dir)
            local_archive.unlink(missing_ok=True)
            local_bundle_ready = (out_dir / "adapter_meta.json").exists()

    train_res: Optional[Dict[str, Any]] = None
    reused_train_bundle = False
    if local_bundle_ready:
        reused_train_bundle = True
        if spec.eval_limit != 0:
            merge_saved_bundle_to_export_dir(
                out_dir,
                merged_base,
                wise_ft_lambdas=spec.wise_ft_lambdas,
                bf16=use_bf16,
            )
    else:
        # Tier-2 check: Pull mid-train rolling checkpoint from HF if absent locally
        local_resume = out_dir / "resume_state.pt"
        if not local_resume.exists() and is_lora and hf_client.file_exists(remote_mid_ckpt):
            hf_client.download_file(remote_mid_ckpt, local_resume)

        def _on_mid_ckpt(ckpt_file: Path, _step: int) -> None:
            # Keep multi-GB mid-train optimizer states strictly on local node disk to preserve HF quota.
            return None

        for _ in range(4):
            cfg = TrainKDConfig(
                student_model=spec.student_model,
                teacher_model=spec.teacher_model,
                dataset_jsonl=dataset_jsonl,
                probe_jsonl=probe_jsonl,
                output_dir=str(out_dir),
                export_dir=str(merged_base) if spec.eval_limit != 0 else None,
                wise_ft_lambdas=spec.wise_ft_lambdas,
                run_id=spec.run_id,
                parameterization=spec.parameterization,
                scaling_rule=spec.scaling_rule,
                lora_rank=spec.lora_rank if spec.lora_rank > 0 else 64,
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
            )
            try:
                train_res = run_training(cfg, on_checkpoint_saved=_on_mid_ckpt)
                break
            except Exception as exc:
                if is_oom_exception(exc) and cur_sched.per_device_batch_size > 1:
                    cur_sched = backoff_batch_schedule(cur_sched)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise

        # Pack & upload compact (<=150 MiB) LoRA adapter bundle BEFORE eval; skip multi-GB full/high-rank bundles on HF.
        weights_file = "adapter_weights.safetensors" if is_lora else "tuned_weights.safetensors"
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
        if is_lora and (out_dir / "adapter_meta.json").exists():
            _pack_bundle_tar_zst(bundle_files, archive_local)
            bundle_size = archive_local.stat().st_size if archive_local.exists() else 0
            if 0 < bundle_size <= MAX_HF_ADAPTER_BUNDLE_BYTES:
                hf_client.upload_file(
                    archive_local,
                    remote_train_bundle,
                    commit_message=f"neo_modern: archive post-train bundle {spec.run_id}",
                )
            else:
                warnings.warn(
                    f"[hf-sync] Skipping upload of {archive_local.name} "
                    f"({bundle_size / (1024 * 1024):.1f} MiB > 150 MiB limit); keeping locally."
                )
            archive_local.unlink(missing_ok=True)
        if local_resume.exists():
            local_resume.unlink(missing_ok=True)

    if spec.eval_limit == 0:
        if spec.cleanup_model_cache:
            _cleanup_hf_model_cache(spec.student_model)
        for fp in (
            out_dir / "TRAIN_DONE.json",
            out_dir / "train_manifest.json",
            out_dir / "train_metrics.jsonl",
            out_dir / "probe_trace.jsonl",
            out_dir / "rollout_trace.jsonl",
            out_dir / "dataset_integrity.json",
        ):
            if fp.exists():
                hf_client.upload_file(fp, f"{run_prefix}/{fp.name}", commit_message=f"neo_modern: {spec.run_id}/{fp.name}")
        if not is_lora:
            hf_client.delete_file(remote_train_bundle, commit_message=f"neo_modern: cleanup rolling full ckpt {spec.run_id}")
        return {"run_id": spec.run_id, "status": "completed_train_only", "train": train_res, "reused_train_bundle": reused_train_bundle}

    targets = _export_targets_for_spec(merged_base, spec.wise_ft_lambdas)

    def _eval_all(util: float, use_subprocess: bool = False) -> Dict[str, Any]:
        ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=util)
        last_metrics: Dict[str, Any] = {}
        variant_ids: List[str] = []
        last_metrics_path: Optional[Path] = None
        last_paired_path: Optional[Path] = None
        for lam, tpath in targets:
            sub_id = spec.run_id if len(targets) == 1 else f"{spec.run_id}_lam{lam:g}"
            variant_ids.append(sub_id)
            local_metrics_p = res_dir / f"metrics_{sub_id}.json"
            remote_sub_metrics = f"{run_prefix}/metrics_{sub_id}.json"
            last_metrics_path = local_metrics_p

            # Skip already evaluated WiSE-FT variant if present locally or remotely
            if local_metrics_p.exists():
                last_metrics = json.loads(local_metrics_p.read_text(encoding="utf-8"))
                pf_str = last_metrics.get("paired_file")
                last_paired_path = Path(pf_str) if pf_str else None
                shutil.rmtree(tpath, ignore_errors=True)
                continue
            if hf_client.file_exists(remote_sub_metrics) and hf_client.download_file(remote_sub_metrics, local_metrics_p):
                last_metrics = json.loads(local_metrics_p.read_text(encoding="utf-8"))
                pf_str = last_metrics.get("paired_file")
                last_paired_path = Path(pf_str) if pf_str else None
                shutil.rmtree(tpath, ignore_errors=True)
                continue

            partial_name = "partial_metrics.json" if len(targets) == 1 else f"partial_metrics_{sub_id}.json"
            local_partial_p = res_dir / f"{sub_id}_{partial_name}"
            remote_partial_p = f"{run_prefix}/{partial_name}"
            if not local_partial_p.exists() and hf_client.file_exists(remote_partial_p):
                hf_client.download_file(remote_partial_p, local_partial_p)

            def _on_bench(_bname: str, _payload: Dict[str, Any], pf: Path) -> None:
                hf_client.upload_file(pf, remote_partial_p, commit_message=f"neo_modern: partial {_bname} {sub_id}")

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
                    provenance_dir=out_dir,
                )
            else:
                last_metrics = run_full_benchmark_suite(
                    tpath,
                    sub_id,
                    res_dir,
                    eval_cfg=ev_cfg,
                    benchmark_suites=benchmark_suites,
                    limit_per_benchmark=spec.eval_limit,
                    cleanup_model_dir=True,
                    partial_metrics_path=local_partial_p,
                    on_benchmark_complete=_on_bench,
                    mcq_evaluator=mcq_evaluator,
                    vllm_evaluator=vllm_evaluator,
                    code_eval_protocol=spec.code_eval_protocol,
                    include_zebralogic=spec.include_zebralogic,
                    zebralogic_cache_jsonl=spec.zebralogic_cache_jsonl,
                    provenance_dir=out_dir,
                )
            pf_str = last_metrics.get("paired_file")
            last_paired_path = Path(pf_str) if pf_str else None

            for fp in (
                res_dir / f"metrics_{sub_id}.json",
                res_dir / f"paired_{sub_id}.jsonl.zst",
                res_dir / f"paired_{sub_id}.jsonl.gz",
            ):
                if fp.exists():
                    hf_client.upload_file(fp, f"{run_prefix}/{fp.name}", commit_message=f"neo_modern: archive {sub_id}/{fp.name}")
            hf_client.delete_file(remote_partial_p, commit_message=f"neo_modern: cleanup partial {sub_id}")

        # All WiSE-FT variants completed -> emit authoritative EVAL_DONE.json & VERIFIED.json
        if last_metrics_path is not None:
            eval_done_f, verified_f = write_eval_and_verified_markers(
                out_dir,
                run_id=spec.run_id,
                metrics_path=last_metrics_path,
                paired_path=last_paired_path,
                provenance={
                    "reused_train_bundle": reused_train_bundle,
                    "variants": variant_ids,
                    "code_eval_protocol": spec.code_eval_protocol,
                },
            )
            for fp in (
                eval_done_f,
                verified_f,
                out_dir / "TRAIN_DONE.json",
                out_dir / "train_manifest.json",
                out_dir / "train_metrics.jsonl",
                out_dir / "probe_trace.jsonl",
                out_dir / "rollout_trace.jsonl",
                out_dir / "dataset_integrity.json",
            ):
                if fp.exists():
                    hf_client.upload_file(fp, f"{run_prefix}/{fp.name}", commit_message=f"neo_modern: eval_done {spec.run_id}/{fp.name}")
        hf_client.delete_file(remote_train_bundle, commit_message=f"neo_modern: prune post-eval bundle {spec.run_id}")
        return last_metrics

    if enable_companion_stream and companion_executor is not None and cur_sched.companion_vllm_gpu_mem_util > 0.0:
        def _companion_job() -> None:
            comp_res = execute_companion_with_oom_backoff(
                lambda u: _eval_all(u, use_subprocess=True),
                initial_gpu_mem_util=cur_sched.companion_vllm_gpu_mem_util,
            )
            if comp_res["status"] != "completed" and deferred_eval_queue is not None:
                deferred_eval_queue.append((spec, targets))

        companion_executor.submit(_companion_job)
        return {"run_id": spec.run_id, "status": "trained_companion_eval_queued", "gpu_index": gpu_index}

    eval_metrics = _eval_all(0.85, use_subprocess=False)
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
    hf_api_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """
    Execute a manifest across all visible GPUs (`1 isolated worker process per GPU`, zero NCCL
    overhead) with idempotent local+HF resume and OOM-safe companion stream saturation.
    """
    profile = detect_hardware_profile(strict_arch_check=strict_arch_check)
    hf_client = PrivateHFSyncClient(hf_api_factory=hf_api_factory)
    remote_files = hf_client.list_remote_files(prefix=f"{hf_client.subdir}/runs/") if hf_client.available else set()
    pending = [
        s
        for s in manifest
        if not is_run_completed(s.run_id, results_dir, output_root, require_eval=(s.eval_limit != 0))
        and (
            (f"{hf_client.subdir}/runs/{s.run_id}/EVAL_DONE.json" not in remote_files)
            if s.eval_limit != 0
            else (f"{hf_client.subdir}/runs/{s.run_id}/TRAIN_DONE.json" not in remote_files)
        )
    ]
    if dry_run:
        return {
            "status": "dry_run",
            "profile": asdict(profile),
            "total_manifest": len(manifest),
            "pending_runs": len(pending),
            "sample_run_ids": [s.run_id for s in pending[:10]],
        }

    num_workers = max(1, profile.gpu_count)
    task_q: queue.Queue[ExperimentSpec] = queue.Queue()
    for spec in pending:
        task_q.put(spec)

    results: List[Dict[str, Any]] = []
    deferred_evals: List[Tuple[ExperimentSpec, List[Tuple[float, Path]]]] = []
    lock = threading.Lock()

    def _worker(gpu_idx: int) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as comp_exec:
            while True:
                try:
                    spec = task_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    if profile.gpu_count > 1:
                        res = _run_train_subprocess(
                            spec,
                            dataset_jsonl=dataset_jsonl,
                            probe_jsonl=probe_jsonl,
                            output_root=output_root,
                            results_dir=results_dir,
                            cuda_visible_device=gpu_idx,
                            enable_companion_stream=enable_companion_stream,
                        )
                    else:
                        res = run_single_experiment(
                            spec,
                            dataset_jsonl=dataset_jsonl,
                            probe_jsonl=probe_jsonl,
                            output_root=output_root,
                            results_dir=results_dir,
                            profile=profile,
                            gpu_index=gpu_idx,
                            enable_companion_stream=enable_companion_stream,
                            companion_executor=comp_exec,
                            deferred_eval_queue=deferred_evals,
                            save_every_steps=save_every_steps,
                            hf_api_factory=hf_api_factory,
                        )
                    with lock:
                        results.append(res)
                finally:
                    task_q.task_done()

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Drain any companion eval jobs that backed off due to concurrent VRAM pressure
    for spec, targets in deferred_evals:
        ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=0.85)
        for lam, tpath in targets:
            if not tpath.exists():
                continue
            sub_id = spec.run_id if len(targets) == 1 else f"{spec.run_id}_lam{lam:g}"
            run_full_benchmark_suite(
                tpath,
                sub_id,
                results_dir,
                eval_cfg=ev_cfg,
                limit_per_benchmark=spec.eval_limit,
                cleanup_model_dir=True,
                code_eval_protocol=spec.code_eval_protocol,
                include_zebralogic=spec.include_zebralogic,
                zebralogic_cache_jsonl=spec.zebralogic_cache_jsonl,
                provenance_dir=Path(output_root) / spec.run_id,
            )

    return {"status": "completed", "executed": len(results), "deferred_drained": len(deferred_evals), "results": results}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cross-GPU Adaptive Orchestrator for neo_modern")
    p.add_argument("--tier", default="tier0,tier1", help="Comma-separated tiers: tier0,tier1,tier2,tier3")
    p.add_argument("--node_shard", default=None, help="Optional shard i/N (e.g., 0/2)")
    p.add_argument("--single_run_id", default=None, help="Execute only this single run_id in-process")
    p.add_argument("--eval_only_dir", default=None, help="Run benchmark evaluation on an already merged directory")
    p.add_argument("--eval_only_run_id", default=None)
    p.add_argument("--eval_parent_run_id", default=None)
    p.add_argument("--eval_partial_name", default="partial_metrics.json")
    p.add_argument("--eval_limit", type=int, default=None)
    p.add_argument("--eval_vllm_mem_util", type=float, default=0.85)
    p.add_argument("--code_eval_protocol", default="P0_default", choices=["P0_default", "P1_no_fence_stop", "P2_plain_unopened", "P3_chat_template"])
    p.add_argument("--include_zebralogic", action="store_true")
    p.add_argument("--provenance_dir", default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument("--dataset_jsonl", default="data_cache/train_10k.jsonl")
    p.add_argument("--probe_jsonl", default="data_cache/probe.jsonl")
    p.add_argument("--output_root", default="runs_output")
    p.add_argument("--results_dir", default="results_sync")
    p.add_argument("--enable_companion_stream", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--no_strict_arch_check", action="store_true")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.eval_only_dir:
        rid = args.eval_only_run_id or Path(args.eval_only_dir).name
        parent_rid = args.eval_parent_run_id or rid
        hf_client = PrivateHFSyncClient()
        remote_partial = f"{hf_client.subdir}/runs/{parent_rid}/{args.eval_partial_name}"
        local_partial = Path(args.results_dir) / f"{rid}_{args.eval_partial_name}"
        if not local_partial.exists() and hf_client.file_exists(remote_partial):
            hf_client.download_file(remote_partial, local_partial)
        ev_cfg = EvalConfig(protocol="plain_fewshot", max_tokens=2048, gpu_memory_utilization=args.eval_vllm_mem_util)
        out = run_full_benchmark_suite(
            args.eval_only_dir,
            rid,
            args.results_dir,
            eval_cfg=ev_cfg,
            limit_per_benchmark=args.eval_limit,
            cleanup_model_dir=True,
            partial_metrics_path=local_partial,
            code_eval_protocol=args.code_eval_protocol,
            include_zebralogic=args.include_zebralogic,
            provenance_dir=args.provenance_dir,
            on_benchmark_complete=lambda b, _pl, pf: hf_client.upload_file(
                pf, remote_partial, commit_message=f"neo_modern: partial {b} {rid}"
            ),
        )
        print(json.dumps(out, indent=2, default=str))
        sys.exit(0)

    tiers = [t.strip() for t in args.tier.split(",") if t.strip()]
    manifest = build_experiment_manifest(tiers=tiers, node_shard=args.node_shard)  # type: ignore[arg-type]
    if args.single_run_id:
        matches = [s for s in manifest if s.run_id == args.single_run_id]
        if not matches:
            raise SystemExit(f"run_id {args.single_run_id!r} not found in tiers={tiers}")
        prof = detect_hardware_profile(strict_arch_check=not args.no_strict_arch_check)
        res = run_single_experiment(
            matches[0],
            dataset_jsonl=args.dataset_jsonl,
            probe_jsonl=args.probe_jsonl if Path(args.probe_jsonl).exists() else None,
            output_root=args.output_root,
            results_dir=args.results_dir,
            profile=prof,
            save_every_steps=args.save_every_steps,
            enable_companion_stream=False,
        )
        print(json.dumps(res, indent=2, default=str))
        sys.exit(0)

    summary = run_orchestrator(
        manifest,
        dataset_jsonl=args.dataset_jsonl,
        probe_jsonl=args.probe_jsonl if Path(args.probe_jsonl).exists() else None,
        output_root=args.output_root,
        results_dir=args.results_dir,
        enable_companion_stream=args.enable_companion_stream,
        strict_arch_check=not args.no_strict_arch_check,
        dry_run=args.dry_run,
        save_every_steps=args.save_every_steps,
    )
    print(json.dumps(summary, indent=2, default=str))
