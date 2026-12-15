"""Hardened Stage-2 dual-stream dynamic work-stealing packer with 45s cleaner, strict routing, and CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .data_pipeline import (
    generate_trajectories_subprocess,
    infer_tokenizer_family,
    validate_dataset_identity,
)
from .eval_harness import compute_model_dir_weights_sha256
from .orchestrator import (
    DEFAULT_HF_PRIVATE_REPO,
    BatchSchedule,
    ExperimentSpec,
    _expected_benchmarks_for_spec,
    _expected_core6_eval_hash_for_spec,
    _expected_eval_hash_for_spec,
    detect_hardware_profile,
    is_eval_completed,
    is_run_verified,
    resolve_hf_sync_client,
    run_orchestrator,
)
from .stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

MAX_RETAINED_ADAPTER_BYTES = 150 * 1024 * 1024  # Soft advisory threshold; retain policy always takes precedence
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
    "A100-80G": Stage2GPUProfileSpec("A100-80G", 80.0, 4, 1, True, True, 0.22, 0.0),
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
    on_policy: bool = False,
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
    companion_util = 0.0 if on_policy else (prof.companion_util_4b if is_4b_plus else prof.companion_util_1p7b)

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
    Periodic 45s artifact sweeper sharing strict `eval_hash` + `spec_hash` verification with the
    orchestrator, skipping all active in-flight runs, and unconditionally protecting retained LoRA adapters.
    """

    def __init__(
        self,
        output_root: str | Path,
        results_dir: str | Path,
        *,
        merged_temp_root: Optional[str | Path] = None,
        retained_run_ids: Optional[Iterable[str]] = None,
        active_run_ids_fn: Optional[Callable[[], Set[str]]] = None,
        spec_by_id: Optional[Dict[str, ExperimentSpec]] = None,
        expected_benchmark_counts: Optional[Dict[str, int]] = None,
        interval_sec: float = DEFAULT_CLEAN_INTERVAL_SEC,
        max_retained_adapter_bytes: int = MAX_RETAINED_ADAPTER_BYTES,
    ) -> None:
        self.output_root = Path(output_root)
        self.results_dir = Path(results_dir)
        self.merged_temp_root = Path(merged_temp_root) if merged_temp_root else None
        self.retained_run_ids: Set[str] = set(retained_run_ids or ())
        self.active_run_ids_fn = active_run_ids_fn
        self.spec_by_id: Dict[str, ExperimentSpec] = dict(spec_by_id or {})
        self.expected_benchmark_counts: Optional[Dict[str, int]] = (
            dict(expected_benchmark_counts) if expected_benchmark_counts is not None else None
        )
        self.interval_sec = max(float(interval_sec), 0.1)
        self.max_retained_adapter_bytes = int(max_retained_adapter_bytes)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _is_retained(self, run_id: str, run_dir: Path) -> bool:
        return (run_id in self.retained_run_ids) or (run_dir / "retain_adapter.flag").exists()

    def _is_strictly_verified_done(self, run_id: str) -> bool:
        spec = self.spec_by_id.get(run_id)
        if spec is not None and spec.stage.startswith("stage2"):
            return (
                is_eval_completed(
                    run_id,
                    self.results_dir,
                    self.output_root,
                    expected_spec_hash=spec.spec_hash,
                    expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(spec),
                    expected_eval_hash=_expected_eval_hash_for_spec(spec),
                    wise_ft_lambdas=spec.wise_ft_lambdas,
                    expected_benchmarks=_expected_benchmarks_for_spec(spec, None),
                    expected_benchmark_counts=self.expected_benchmark_counts,
                    eval_only_source=(spec.eval_only_model_source if spec.stage == "stage2_eval_only" else None),
                )
                and is_run_verified(run_id, self.output_root)
            )
        return (
            is_eval_completed(
                run_id,
                self.results_dir,
                self.output_root,
                expected_benchmarks=(list(self.expected_benchmark_counts.keys()) if self.expected_benchmark_counts else None),
                expected_benchmark_counts=self.expected_benchmark_counts,
            )
            and is_run_verified(run_id, self.output_root)
        )

    def _write_weights_reaped_receipt(self, run_dir: Path, rid: str, weight_path: Path) -> None:
        td_j: Dict[str, Any] = {}
        am_j: Dict[str, Any] = {}
        if (run_dir / "TRAIN_DONE.json").is_file():
            try:
                td_j = json.loads((run_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
            except Exception:
                td_j = {}
        if (run_dir / "adapter_meta.json").is_file():
            try:
                am_j = json.loads((run_dir / "adapter_meta.json").read_text(encoding="utf-8"))
            except Exception:
                am_j = {}
        td_prov = td_j.get("provenance") or {}
        receipt = {
            "run_id": rid,
            "status": "weights_reaped",
            "reaped_file": weight_path.name,
            "reaped_weights_sha256": compute_model_dir_weights_sha256(weight_path),
            "training_hash": str(td_j.get("training_hash") or td_prov.get("training_hash") or am_j.get("training_hash") or ""),
            "spec_hash": str(td_prov.get("spec_hash") or am_j.get("spec_hash") or ""),
            "dataset_sha256": str(td_j.get("dataset_sha256") or td_prov.get("dataset_sha256") or am_j.get("dataset_sha256") or ""),
            "reaped_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        reap_p = run_dir / "WEIGHTS_REAPED.json"
        tmp_p = run_dir / "WEIGHTS_REAPED.json.tmp"
        tmp_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_p), str(reap_p))

    def sweep_once(self) -> Dict[str, Any]:
        """Execute one deterministic cleanup pass and return deleted/protected telemetry."""
        active_ids: Set[str] = self.active_run_ids_fn() if self.active_run_ids_fn is not None else set()
        deleted_paths: List[str] = []
        protected_adapters: List[str] = []
        oversized_retained: List[str] = []
        skipped_unverified: List[str] = []
        reclaimed_bytes = 0

        if self.output_root.exists():
            for run_dir in sorted(p for p in self.output_root.iterdir() if p.is_dir()):
                rid = run_dir.name
                if rid in active_ids:
                    continue
                if not self._is_strictly_verified_done(rid):
                    skipped_unverified.append(rid)
                    continue

                rs_p = run_dir / "resume_state.pt"
                if rs_p.exists():
                    sz = rs_p.stat().st_size
                    rs_p.unlink(missing_ok=True)
                    reclaimed_bytes += sz
                    deleted_paths.append(str(rs_p))

                tw_p = run_dir / "tuned_weights.safetensors"
                if tw_p.exists():
                    sz = tw_p.stat().st_size
                    self._write_weights_reaped_receipt(run_dir, rid, tw_p)
                    tw_p.unlink(missing_ok=True)
                    reclaimed_bytes += sz
                    deleted_paths.append(str(tw_p))

                for sub in list(run_dir.iterdir()):
                    if sub.is_dir() and "merged" in sub.name:
                        sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
                        shutil.rmtree(sub, ignore_errors=True)
                        reclaimed_bytes += sz
                        deleted_paths.append(str(sub))

                adapter_p = run_dir / "adapter_weights.safetensors"
                if adapter_p.exists():
                    sz = adapter_p.stat().st_size
                    if self._is_retained(rid, run_dir):
                        protected_adapters.append(rid)
                        if sz > self.max_retained_adapter_bytes:
                            oversized_retained.append(rid)
                    else:
                        self._write_weights_reaped_receipt(run_dir, rid, adapter_p)
                        adapter_p.unlink(missing_ok=True)
                        reclaimed_bytes += sz
                        deleted_paths.append(str(adapter_p))

        if self.merged_temp_root is not None and self.merged_temp_root.exists():
            for mdir in sorted(p for p in self.merged_temp_root.iterdir() if p.is_dir()):
                stem = mdir.name.split("_merged", 1)[0]
                if stem in active_ids:
                    continue
                if self._is_strictly_verified_done(stem):
                    sz = sum(f.stat().st_size for f in mdir.rglob("*") if f.is_file())
                    shutil.rmtree(mdir, ignore_errors=True)
                    reclaimed_bytes += sz
                    deleted_paths.append(str(mdir))

        return {
            "deleted_count": len(deleted_paths),
            "deleted_paths": deleted_paths,
            "protected_adapters": protected_adapters,
            "oversized_retained": oversized_retained,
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


def build_default_dataset_map(
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    cache_root: str | Path = "data_cache",
) -> Dict[str, Tuple[str, Optional[str]]]:
    """
    Build strict per-`dataset_tag` `(train_jsonl, probe_jsonl)` routing table.
    NEVER falls back OLMo-2 or Qwen3.5 probes onto `Qwen3` probes!
    """
    root = Path(cache_root)
    return {
        "qwen3_8b_10k": (dataset_jsonl, probe_jsonl),
        "self_kd_orig_1p7b_10k": (str(root / "self_kd_orig_1p7b_10k.jsonl"), probe_jsonl),
        "olmo2_7b_10k": (str(root / "olmo2_7b_10k.jsonl"), str(root / "olmo2_probe.jsonl")),
        "qwen35_9b_10k": (str(root / "qwen35_9b_10k.jsonl"), str(root / "qwen35_probe.jsonl")),
    }


def _active_ids_from_state(
    output_root: Path,
    inflight_ids: Set[str],
    inflight_lock: threading.Lock,
) -> Set[str]:
    """Return active run IDs combining orchestrator lock-protected in-flight IDs + incomplete directories."""
    with inflight_lock:
        active = set(inflight_ids)
    if not output_root.exists():
        return active
    for d in output_root.iterdir():
        if d.is_dir() and (d / "train_manifest.json").exists() and not (d / "VERIFIED.json").exists():
            active.add(d.name)
    return active


def run_stage2_packer(
    *,
    dataset_jsonl: str,
    probe_jsonl: Optional[str],
    output_root: str | Path,
    results_dir: str | Path,
    manifest_kind: str = "stage2",
    groups: Optional[Sequence[str]] = None,
    batch_groups: Optional[Sequence[str]] = None,
    run_id_regex: Optional[str] = None,
    seeds: Sequence[int] = (42, 43, 44),
    node_shard: Optional[str] = None,
    enable_companion_stream: bool = True,
    strict_arch_check: bool = True,
    dry_run: bool = False,
    require_probe: bool = True,
    train_only_no_eval: bool = False,
    eval_pending_only: bool = False,
    require_blind_freeze_json: Optional[str] = None,
    skip_blind_freeze_barrier: bool = False,
    clean_interval_sec: float = DEFAULT_CLEAN_INTERVAL_SEC,
    save_every_steps: Optional[int] = None,
    zebralogic_cache_jsonl: Optional[str] = None,
    dataset_map: Optional[Dict[str, Tuple[str, Optional[str]]]] = None,
    auto_generate_self_kd: bool = True,
    prepare_family_assets_if_missing: bool = False,
    expected_dataset_count: Optional[int] = None,
    hf_sync: bool = True,
    hf_repo_id: Optional[str] = DEFAULT_HF_PRIVATE_REPO,
    hf_api_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """
    Launch hardened Stage-2 dual-stream work-stealing packer:
      - Configures `TMPDIR=/dev/shm/neo_tmp`
      - Supports exact subpackage filtering (`2A,2B,2C,2D.1,2D.2,2D.3`), `--run_id_regex`,
        `--train_only_no_eval`, and `--eval_pending_only` with `--require_blind_freeze_json`
      - Routes per-`dataset_tag` + `probe_tag` trajectories & optionally prepares missing family
        or `self_kd_orig_1p7b_10k` assets in isolated child Python processes (100% OS VRAM reclamation!)
      - Starts 45s periodic `Stage2ArtifactCleaner` synchronized with `inflight_run_ids`
      - Executes `run_orchestrator` across physical GPUs.
    """
    if train_only_no_eval and eval_pending_only:
        raise ValueError("--train_only_no_eval and --eval_pending_only are mutually exclusive.")
    resolve_hf_sync_client(hf_sync=hf_sync, hf_repo_id=hf_repo_id, hf_api_factory=hf_api_factory)
    tmpdir = configure_shm_tmpdir()
    if manifest_kind == "stage2_eval_only":
        manifest: List[ExperimentSpec] = build_stage2_eval_only_manifest(
            groups=groups,
            batch_groups=batch_groups,
            run_id_regex=run_id_regex,
            node_shard=node_shard,
            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
        )
        eff_require_probe = False
    else:
        manifest = build_stage2_manifest(
            groups=groups,
            batch_groups=batch_groups,
            run_id_regex=run_id_regex,
            seeds=seeds,
            node_shard=node_shard,
            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
        )
        eff_require_probe = require_probe

    eff_probe_jsonl = probe_jsonl
    if not eff_probe_jsonl and eff_require_probe and prepare_family_assets_if_missing:
        eff_probe_jsonl = str(Path(dataset_jsonl).parent / "qwen3_probe.jsonl")

    eff_map = dict(build_default_dataset_map(dataset_jsonl, eff_probe_jsonl, Path(dataset_jsonl).parent))
    if dataset_map:
        eff_map.update(dataset_map)

    if not dry_run and manifest_kind != "stage2_eval_only" and not eval_pending_only:
        if prepare_family_assets_if_missing:
            teacher_by_tag: Dict[str, Tuple[str, str]] = {}
            for s in manifest:
                if s.dataset_tag != "self_kd_orig_1p7b_10k" and s.teacher_model and s.dataset_tag not in teacher_by_tag:
                    teacher_by_tag[s.dataset_tag] = (s.teacher_model, s.probe_tag)
            for ds_tag, (t_model, p_tag) in teacher_by_tag.items():
                ds_p_str, pr_p_str = eff_map[ds_tag]
                ds_path = Path(ds_p_str)
                pr_path = Path(pr_p_str) if pr_p_str else None
                need_fam = not ds_path.is_file() or (eff_require_probe and (pr_path is None or not pr_path.is_file()))
                if not need_fam:
                    try:
                        validate_dataset_identity(
                            ds_path,
                            pr_path,
                            expected_dataset_tag=ds_tag,
                            expected_probe_tag=p_tag,
                            expected_generator_model=t_model,
                            expected_tokenizer_family=infer_tokenizer_family(t_model),
                            expected_count=expected_dataset_count,
                            require_probe=eff_require_probe,
                            allow_missing_meta_for_default=False,
                        )
                    except Exception:
                        need_fam = True
                if need_fam:
                    generate_trajectories_subprocess(
                        "teacher",
                        model=t_model,
                        output_path=ds_path.parent,
                        dataset_tag=ds_tag,
                        probe_tag=p_tag,
                        train_output_jsonl=ds_path,
                        probe_output_jsonl=pr_path,
                        expected_count=expected_dataset_count,
                        seed=42,
                        total_samples=expected_dataset_count or 10000,
                    )

        needs_self_kd = any(s.dataset_tag == "self_kd_orig_1p7b_10k" for s in manifest)
        if needs_self_kd:
            self_ds_path = Path(eff_map["self_kd_orig_1p7b_10k"][0])
            src_q3_path = Path(eff_map.get("qwen3_8b_10k", (dataset_jsonl, probe_jsonl))[0])
            need_gen = not self_ds_path.is_file()
            if not need_gen:
                try:
                    validate_dataset_identity(
                        self_ds_path,
                        eff_map["self_kd_orig_1p7b_10k"][1],
                        expected_dataset_tag="self_kd_orig_1p7b_10k",
                        expected_probe_tag="qwen3_probe",
                        expected_generator_model="Qwen/Qwen3-1.7B-Base",
                        expected_tokenizer_family="qwen3",
                        source_prompt_jsonl=src_q3_path if src_q3_path.is_file() else None,
                        expected_count=expected_dataset_count,
                        require_probe=False,
                        allow_missing_meta_for_default=False,
                    )
                except Exception:
                    if auto_generate_self_kd:
                        need_gen = True
                    else:
                        raise
            if need_gen:
                if not auto_generate_self_kd:
                    raise FileNotFoundError(f"Missing or invalid Self-KD trajectory cache: {self_ds_path}")
                if not src_q3_path.is_file():
                    raise FileNotFoundError(f"Cannot generate Self-KD without source dataset: {src_q3_path}")
                generate_trajectories_subprocess(
                    "self_kd",
                    model="Qwen/Qwen3-1.7B-Base",
                    output_path=self_ds_path,
                    source_train_jsonl=src_q3_path,
                    dataset_tag="self_kd_orig_1p7b_10k",
                    expected_count=expected_dataset_count,
                    seed=42,
                )

        # Upfront verification of ALL required family trajectories & probes before starting workers
        checked_tags: Set[Tuple[str, str]] = set()
        src_q3_path = Path(eff_map.get("qwen3_8b_10k", (dataset_jsonl, probe_jsonl))[0])
        for s in manifest:
            ck = (s.dataset_tag, s.probe_tag)
            if ck not in checked_tags:
                checked_tags.add(ck)
                ds_p, pr_p = eff_map[s.dataset_tag]
                exp_gen = s.student_model if s.dataset_tag == "self_kd_orig_1p7b_10k" else s.teacher_model
                validate_dataset_identity(
                    ds_p,
                    pr_p,
                    expected_dataset_tag=s.dataset_tag,
                    expected_probe_tag=s.probe_tag,
                    expected_generator_model=exp_gen,
                    expected_tokenizer_family=infer_tokenizer_family(s.student_model),
                    source_prompt_jsonl=(src_q3_path if s.dataset_tag == "self_kd_orig_1p7b_10k" else None),
                    expected_count=expected_dataset_count,
                    require_probe=eff_require_probe,
                    allow_missing_meta_for_default=False,
                )

    retained_ids = {s.run_id for s in manifest if (s.retain_adapter or s.retain_lora_adapter)}
    prof = detect_hardware_profile(strict_arch_check=strict_arch_check)
    out_root_p = Path(output_root)
    inflight_ids: Set[str] = set()
    inflight_lock = threading.Lock()
    spec_by_id = {s.run_id: s for s in manifest}

    cleaner = Stage2ArtifactCleaner(
        output_root=out_root_p,
        results_dir=results_dir,
        merged_temp_root=prof.merged_temp_root,
        retained_run_ids=retained_ids,
        active_run_ids_fn=lambda: _active_ids_from_state(out_root_p, inflight_ids, inflight_lock),
        spec_by_id=spec_by_id,
        interval_sec=clean_interval_sec,
    )
    if dry_run:
        orch_res = run_orchestrator(
            manifest,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=eff_probe_jsonl,
            output_root=out_root_p,
            results_dir=results_dir,
            enable_companion_stream=enable_companion_stream,
            strict_arch_check=strict_arch_check,
            dry_run=True,
            save_every_steps=save_every_steps,
            require_probe=eff_require_probe,
            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
            dataset_map=eff_map,
            train_only_no_eval=train_only_no_eval,
            eval_pending_only=eval_pending_only,
            require_blind_freeze_json=require_blind_freeze_json,
            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
            hf_sync=hf_sync,
            hf_repo_id=hf_repo_id,
            hf_api_factory=hf_api_factory,
        )
        return {
            "status": "dry_run",
            "manifest_kind": manifest_kind,
            "tmpdir": str(tmpdir),
            "retained_adapter_count": len(retained_ids),
            "dataset_map": eff_map,
            "orchestrator": orch_res,
        }

    cleaner.start()
    try:
        orch_res = run_orchestrator(
            manifest,
            dataset_jsonl=dataset_jsonl,
            probe_jsonl=eff_probe_jsonl,
            output_root=out_root_p,
            results_dir=results_dir,
            enable_companion_stream=enable_companion_stream,
            strict_arch_check=strict_arch_check,
            dry_run=False,
            save_every_steps=save_every_steps,
            require_probe=eff_require_probe,
            zebralogic_cache_jsonl=zebralogic_cache_jsonl,
            dataset_map=eff_map,
            train_only_no_eval=train_only_no_eval,
            eval_pending_only=eval_pending_only,
            require_blind_freeze_json=require_blind_freeze_json,
            skip_blind_freeze_barrier=skip_blind_freeze_barrier,
            inflight_run_ids=inflight_ids,
            inflight_lock=inflight_lock,
            hf_sync=hf_sync,
            hf_repo_id=hf_repo_id,
            hf_api_factory=hf_api_factory,
        )
    finally:
        clean_summary = cleaner.stop(final_sweep=True)

    return {
        "status": orch_res.get("status", "completed"),
        "manifest_kind": manifest_kind,
        "tmpdir": str(tmpdir),
        "retained_adapter_count": len(retained_ids),
        "orchestrator": orch_res,
        "cleanup_summary": clean_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hardened Stage-2 Dynamic Work-Stealing Packer")
    p.add_argument("--manifest", default="stage2", choices=["stage2", "stage2_eval_only"])
    p.add_argument("--groups", default=None, help="Legacy alias for --batch_groups")
    p.add_argument("--batch_groups", default=None, help="Comma-separated subpackages: 2A,2B,2C,2D,2D.1,2D.2,2D.3")
    p.add_argument("--run_id_regex", default=None, help="Optional regex filter on run_id")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--node_shard", default=None, help="Optional shard i/N (e.g. 0/4)")
    p.add_argument("--dataset_jsonl", default="data_cache/qwen3_8b_10k.jsonl")
    p.add_argument("--probe_jsonl", default="data_cache/qwen3_probe.jsonl")
    p.add_argument("--dataset_map_json", default=None, help="JSON mapping dataset_tag -> [train_jsonl, probe_jsonl]")
    p.add_argument("--output_root", default="runs_stage2")
    p.add_argument("--results_dir", default="results_stage2")
    p.add_argument("--zebralogic_cache_jsonl", default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument("--clean_interval_sec", type=float, default=DEFAULT_CLEAN_INTERVAL_SEC)
    p.add_argument("--train_only_no_eval", action="store_true")
    p.add_argument("--eval_pending_only", action="store_true")
    p.add_argument("--require_blind_freeze_json", default=None)
    p.add_argument("--skip_blind_freeze_barrier", action="store_true")
    p.add_argument("--prepare_family_assets_if_missing", action="store_true")
    p.add_argument("--expected_dataset_count", type=int, default=None)
    p.add_argument("--strict_10k_count", action="store_true")
    p.add_argument("--disable_companion_stream", action="store_true")
    p.add_argument("--no_require_probe", action="store_true")
    p.add_argument("--no_strict_arch_check", action="store_true")
    p.add_argument("--no_hf_sync", action="store_true", help="Disable HuggingFace remote sync/backups (required when HF_HUB_OFFLINE=1)")
    p.add_argument("--hf_repo_id", default=DEFAULT_HF_PRIVATE_REPO, help="Private HF repo ID (pass empty string '' to disable)")
    p.add_argument("--dry_run", action="store_true")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.train_only_no_eval and args.eval_pending_only:
        raise SystemExit("--train_only_no_eval and --eval_pending_only are mutually exclusive.")
    groups_arg = [x.strip() for x in args.groups.split(",") if x.strip()] if args.groups else None
    bg_arg = [x.strip() for x in args.batch_groups.split(",") if x.strip()] if args.batch_groups else None
    seeds_arg = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    exp_count = 10000 if args.strict_10k_count else args.expected_dataset_count
    ds_map = None
    if args.dataset_map_json:
        raw_map = json.loads(Path(args.dataset_map_json).read_text(encoding="utf-8"))
        ds_map = {str(k): (str(v[0]), str(v[1]) if len(v) > 1 and v[1] else None) for k, v in raw_map.items()}
    eff_cli_probe = (
        args.probe_jsonl
        if (
            args.probe_jsonl
            and (Path(args.probe_jsonl).exists() or args.prepare_family_assets_if_missing or not args.no_require_probe)
        )
        else None
    )
    res = run_stage2_packer(
        dataset_jsonl=args.dataset_jsonl,
        probe_jsonl=eff_cli_probe,
        output_root=args.output_root,
        results_dir=args.results_dir,
        manifest_kind=args.manifest,
        groups=groups_arg,
        batch_groups=bg_arg,
        run_id_regex=args.run_id_regex,
        seeds=seeds_arg,
        node_shard=args.node_shard,
        enable_companion_stream=not args.disable_companion_stream,
        strict_arch_check=not args.no_strict_arch_check,
        dry_run=args.dry_run,
        require_probe=not args.no_require_probe,
        train_only_no_eval=args.train_only_no_eval,
        eval_pending_only=args.eval_pending_only,
        require_blind_freeze_json=args.require_blind_freeze_json,
        skip_blind_freeze_barrier=args.skip_blind_freeze_barrier,
        clean_interval_sec=args.clean_interval_sec,
        save_every_steps=args.save_every_steps,
        zebralogic_cache_jsonl=args.zebralogic_cache_jsonl,
        dataset_map=ds_map,
        prepare_family_assets_if_missing=args.prepare_family_assets_if_missing,
        expected_dataset_count=exp_count,
        hf_sync=not args.no_hf_sync,
        hf_repo_id=args.hf_repo_id,
    )
    print(json.dumps(res, indent=2, default=str))
    if res.get("status") == "failed":
        sys.exit(1)
