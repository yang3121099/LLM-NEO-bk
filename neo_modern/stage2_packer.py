"""Hardened Stage-2 dual-stream dynamic work-stealing packer with 45s weight cleaner and GPU profiles."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from .orchestrator import (
    BatchSchedule,
    HardwareProfile,
    PrivateHFSyncClient,
    detect_hardware_profile,
    is_eval_completed,
    is_run_verified,
    resolve_batch_schedule,
    run_orchestrator,
)
from .stage2_specs import build_stage2_manifest

MAX_RETAINED_ADAPTER_BYTES = 150 * 1024 * 1024  # 150 MiB hard cap for retained LoRA adapters
DEFAULT_CLEAN_INTERVAL_SEC = 45.0


@dataclass(frozen=True)
class Stage2GPUProfileSpec:
    """Adaptive per-GPU micro-batch, grad-ckpt, and companion vLLM memory utilization spec."""

    tier_name: str
    vram_gb_nominal: float
    micro_batch_1p7b: int
    micro_batch_4b: int
    grad_ckpt_1p7b: bool
    grad_ckpt_4b: bool
    companion_util_1p7b: float
    companion_util_4b: float


STAGE2_GPU_PROFILES: Dict[str, Stage2GPUProfileSpec] = {
    "A100-40G": Stage2GPUProfileSpec("A100-40G", 40.0, 1, 1, True, True, 0.0, 0.0),
    "A100-80G": Stage2GPUProfileSpec("A100-80G", 80.0, 4, 2, True, True, 0.22, 0.0),
    "PRO-6000-96G": Stage2GPUProfileSpec("PRO-6000-96G", 96.0, 4, 2, False, True, 0.28, 0.18),
    "H200-140G": Stage2GPUProfileSpec("H200-140G", 140.0, 8, 4, False, False, 0.38, 0.26),
    "B200-180G+": Stage2GPUProfileSpec("B200-180G+", 180.0, 8, 4, False, False, 0.44, 0.32),
}


def classify_gpu_tier(gpu_name: str, vram_gb: float) -> str:
    """Classify GPU hardware into `A100-40G`, `A100-80G`, `PRO-6000-96G`, `H200-140G`, or `B200-180G+`."""
    low = gpu_name.lower()
    if "pro 6000" in low or "pro_6000" in low or (90.0 <= vram_gb < 120.0):
        return "PRO-6000-96G"
    if vram_gb < 48.0:
        return "A100-40G"
    if vram_gb < 90.0:
        return "A100-80G"
    if vram_gb < 165.0:
        return "H200-140G"
    return "B200-180G+"


def resolve_stage2_schedule(
    gpu_name: str,
    vram_gb: float,
    *,
    student_model: str = "Qwen/Qwen3-1.7B-Base",
    target_micro_sequences_per_step: int = 16,
    world_size: int = 1,
) -> BatchSchedule:
    """
    Resolve adaptive `(mb, ga, grad_ckpt, companion_util)` for `A100-40G / A100-80G / PRO-6000-96G / H200-140G`
    while strictly guaranteeing `mb * ga * world_size == target_micro_sequences_per_step`.
    """
    if target_micro_sequences_per_step <= 0 or world_size <= 0:
        raise ValueError("target_micro_sequences_per_step and world_size must be positive.")
    if target_micro_sequences_per_step % world_size != 0:
        raise ValueError("target_micro_sequences_per_step must be divisible by world_size.")

    tier_name = classify_gpu_tier(gpu_name, vram_gb)
    prof = STAGE2_GPU_PROFILES[tier_name]
    low_stu = student_model.lower()
    is_4b_plus = bool(re.search(r"(?:^|[-_/])(?:4|7|8|9|14|32|72)b(?:$|[-_/])", low_stu))

    desired_mb = prof.micro_batch_4b if is_4b_plus else prof.micro_batch_1p7b
    grad_ckpt = prof.grad_ckpt_4b if is_4b_plus else prof.grad_ckpt_1p7b
    companion_util = prof.companion_util_4b if is_4b_plus else prof.companion_util_1p7b

    per_rank_seq = target_micro_sequences_per_step // world_size
    mb = min(desired_mb, per_rank_seq)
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


def configure_shm_tmpdir(
    *,
    preferred_shm_dir: str | Path = "/dev/shm/neo_tmp",
    fallback_dir: str | Path = "/var/tmp/neo_tmp",
    min_shm_gb: float = 8.0,
    mock_shm_free_gb: Optional[float] = None,
) -> Path:
    """Point `TMPDIR` / `TEMP` / `TMP` to `/dev/shm/neo_tmp` when headroom suffices."""
    shm_root = Path("/dev/shm")
    if mock_shm_free_gb is not None:
        shm_free = float(mock_shm_free_gb)
    elif shm_root.exists():
        usage = shutil.disk_usage(str(shm_root))
        shm_free = usage.free / (1024.0**3)
    else:
        shm_free = 0.0

    chosen = Path(preferred_shm_dir) if shm_free >= min_shm_gb else Path(fallback_dir)
    chosen.mkdir(parents=True, exist_ok=True)
    for var in ("TMPDIR", "TEMP", "TMP"):
        os.environ[var] = str(chosen)
    return chosen


class Stage2ArtifactCleaner:
    """
    Periodic 45s artifact sweeper removing heavy merged weights & optimizer states ONLY after
    `EVAL_DONE.json` + `VERIFIED.json` confirmation, while strictly protecting whitelisted
    lightweight LoRA adapters (`<150 MiB`) for downstream `P0..P3` / `ZebraLogic` re-eval.
    """

    def __init__(
        self,
        output_root: str | Path,
        results_dir: str | Path,
        *,
        merged_temp_root: Optional[str | Path] = None,
        retained_run_ids: Optional[Iterable[str]] = None,
        active_run_ids_fn: Optional[Callable[[], Set[str]]] = None,
        interval_sec: float = DEFAULT_CLEAN_INTERVAL_SEC,
        max_retained_adapter_bytes: int = MAX_RETAINED_ADAPTER_BYTES,
    ) -> None:
        self.output_root = Path(output_root)
        self.results_dir = Path(results_dir)
        self.merged_temp_root = Path(merged_temp_root) if merged_temp_root else None
        self.retained_run_ids: Set[str] = set(retained_run_ids or ())
        self.active_run_ids_fn = active_run_ids_fn
        self.interval_sec = max(float(interval_sec), 0.1)
        self.max_retained_adapter_bytes = int(max_retained_adapter_bytes)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _is_retained(self, run_id: str, run_dir: Path) -> bool:
        return (run_id in self.retained_run_ids) or (run_dir / "retain_adapter.flag").exists()

    def sweep_once(self) -> Dict[str, Any]:
        """Execute one deterministic cleanup pass and return deleted/protected telemetry."""
        active_ids: Set[str] = self.active_run_ids_fn() if self.active_run_ids_fn is not None else set()
        deleted_paths: List[str] = []
        protected_adapters: List[str] = []
        skipped_unverified: List[str] = []
        reclaimed_bytes = 0

        if self.output_root.exists():
            for run_dir in sorted(p for p in self.output_root.iterdir() if p.is_dir()):
                rid = run_dir.name
                if rid in active_ids:
                    continue
                if not (is_eval_completed(rid, self.results_dir, self.output_root) and is_run_verified(rid, self.output_root)):
                    skipped_unverified.append(rid)
                    continue

                # Safe to prune rolling optimizer checkpoints & dense/full model weights
                for heavy_name in ("resume_state.pt", "tuned_weights.safetensors"):
                    hp = run_dir / heavy_name
                    if hp.exists():
                        sz = hp.stat().st_size
                        hp.unlink(missing_ok=True)
                        reclaimed_bytes += sz
                        deleted_paths.append(str(hp))

                for sub in list(run_dir.iterdir()):
                    if sub.is_dir() and "merged" in sub.name:
                        sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
                        shutil.rmtree(sub, ignore_errors=True)
                        reclaimed_bytes += sz
                        deleted_paths.append(str(sub))

                adapter_p = run_dir / "adapter_weights.safetensors"
                if adapter_p.exists():
                    sz = adapter_p.stat().st_size
                    if self._is_retained(rid, run_dir) and sz <= self.max_retained_adapter_bytes:
                        protected_adapters.append(rid)
                    else:
                        adapter_p.unlink(missing_ok=True)
                        reclaimed_bytes += sz
                        deleted_paths.append(str(adapter_p))

        if self.merged_temp_root is not None and self.merged_temp_root.exists():
            for mdir in sorted(p for p in self.merged_temp_root.iterdir() if p.is_dir()):
                # Matches `<run_id>_merged` or `<run_id>_merged_lamX`
                stem = mdir.name.split("_merged", 1)[0]
                if stem in active_ids:
                    continue
                if is_eval_completed(stem, self.results_dir, self.output_root) and is_run_verified(stem, self.output_root):
                    sz = sum(f.stat().st_size for f in mdir.rglob("*") if f.is_file())
                    shutil.rmtree(mdir, ignore_errors=True)
                    reclaimed_bytes += sz
                    deleted_paths.append(str(mdir))

        return {
            "deleted_count": len(deleted_paths),
            "deleted_paths": deleted_paths,
            "protected_adapters": protected_adapters,
            "skipped_unverified": skipped_unverified,
            "reclaimed_bytes": reclaimed_bytes,
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            while not self._stop_evt.wait(timeout=self.interval_sec):
                try:
                    self.sweep_once()
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="stage2-artifact-cleaner", daemon=True)
        self._thread.start()

    def stop(self, final_sweep: bool = True) -> Optional[Dict[str, Any]]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if final_sweep:
            return self.sweep_once()
        return None


def run_stage2_packer(
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    groups: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (42, 43, 44),
    node_shard: Optional[str] = None,
    enable_companion_stream: bool = True,
    strict_arch_check: bool = True,
    dry_run: bool = False,
    clean_interval_sec: float = DEFAULT_CLEAN_INTERVAL_SEC,
    save_every_steps: Optional[int] = None,
    zebralogic_cache_jsonl: Optional[str] = None,
    hf_api_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """
    Launch hardened Stage-2 dual-stream work-stealing packer:
      - Configures `TMPDIR=/dev/shm/neo_tmp`
      - Detects `A100-40G / A100-80G / PRO-6000-96G / H200-140G` adaptive schedules
      - Starts 45s periodic `Stage2ArtifactCleaner` protecting `<150 MiB` retained LoRA adapters
      - Executes `run_orchestrator` with OOM-backoff companion eval stream.
    """
    tmpdir = configure_shm_tmpdir()
    manifest = build_stage2_manifest(
        groups=groups,
        seeds=seeds,
        node_shard=node_shard,
        zebralogic_cache_jsonl=zebralogic_cache_jsonl,
    )
    retained_ids = {s.run_id for s in manifest if s.retain_lora_adapter}
    prof = detect_hardware_profile(strict_arch_check=strict_arch_check)

    cleaner = Stage2ArtifactCleaner(
        output_root=output_root,
        results_dir=results_dir,
        merged_temp_root=prof.merged_temp_root,
        retained_run_ids=retained_ids,
        interval_sec=clean_interval_sec,
    )
    if dry_run:
        orch_res = run_orchestrator(
            manifest,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=probe_jsonl,
            output_root=output_root,
            results_dir=results_dir,
            enable_companion_stream=enable_companion_stream,
            strict_arch_check=strict_arch_check,
            dry_run=True,
            save_every_steps=save_every_steps,
            hf_api_factory=hf_api_factory,
        )
        return {
            "status": "dry_run",
            "tmpdir": str(tmpdir),
            "retained_adapter_count": len(retained_ids),
            "orchestrator": orch_res,
        }

    cleaner.start()
    try:
        orch_res = run_orchestrator(
            manifest,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=probe_jsonl,
            output_root=output_root,
            results_dir=results_dir,
            enable_companion_stream=enable_companion_stream,
            strict_arch_check=strict_arch_check,
            dry_run=False,
            save_every_steps=save_every_steps,
            hf_api_factory=hf_api_factory,
        )
    finally:
        clean_summary = cleaner.stop(final_sweep=True)

    return {
        "status": "completed",
        "tmpdir": str(tmpdir),
        "retained_adapter_count": len(retained_ids),
        "orchestrator": orch_res,
        "cleanup_summary": clean_summary,
    }
