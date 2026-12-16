"""Wave-3 Post-Audit Decisive Verification & Deconfounding Suite (`G1 -> G2 -> G3 -> G4 -> H3`).

Hardened after `gpt-6.3-astra @ ultra` Round-1 & Round-2 Pre-Flight Audits (`17_...`, `18_...`):
  1. Uses canonical `ExperimentSpec.__post_init__` `spec_hash` (`10/10` round-trip verified).
  2. Pins full 64-char `expected_source_weights_sha256`, 16-char `expected_training_hash`, and
     64-char `expected_probe_sha256` across all historical `G1/G4` bundles, failing closed if any
     mandatory target is missing (and including retained `G2` `mb=1`/`mb=4` bundles in `G4`!).
  3. Enforces restart-proof `G2` dual-export (`4` trainings -> `8` observations): guarantees
     Observation #1 is a live `in_process_export` (resetting incomplete post-train state on restart
     rather than silently falling back to two `saved_bundle_remerge` runs), archives full raw
     generation text for BOTH `in_process_export` and `saved_bundle_remerge`, binds both to the
     identical `(source_weights_sha256, training_hash)`, rejects duplicate export modes, and runs
     direct tensor-by-tensor comparison (`compare_exported_model_dirs`).
  4. Enforces shared positive datacenter GPU allowlist (`>=75 GiB`, zero consumer `RTX 5090` or
     unlisted GPUs) across BOTH training and standalone forensic evaluation, `--save_every_steps 100`,
     fail-closed `probe/ce <= 0.01` export gate, and dataset identity validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256
from neo_modern.eval_harness import compute_model_dir_weights_sha256
from neo_modern.orchestrator import (
    ExperimentSpec,
    _unpack_bundle_tar_zst,
    detect_hardware_profile,
    resolve_hf_sync_client,
    validate_wave3_datacenter_hardware,
)
from neo_modern.tools.diag_math_forensics import compare_exported_model_dirs, score_forensic_math_item
from neo_modern.train_kd import TrainKDConfig, _compute_training_hash

CANONICAL_QWEN3_DATASET_SHA256 = "61bf48ffb9dc3cca725b786a5b3631ac681f6da0f61c2866504dcf8ea1ef1bd5"
CANONICAL_QWEN3_PROBE_SHA256 = "e1d7ccb2723d2ef8c5ebfe7e885ce370af5c1c193db86345772fce219ad891a5"
CANONICAL_FORENSIC_MATH_GSM_GOLD_SHA256 = "30a3a759afff8f362e00e3c97394dade8d736b8eca2c7b811b46a019b523f23b"
G2_REQUIRED_INTERFACES: Tuple[str, ...] = ("4shot_plain", "0shot_template_only", "chat_template")
G4_REQUIRED_INTERFACES: Tuple[str, ...] = (
    "4shot_plain",
    "4shot_counterbalanced",
    "0shot_cot_instruct",
    "0shot_template_only",
    "chat_template",
)


def expected_training_hash_for_wave3_spec(sp: ExperimentSpec, *, dataset_sha256: str = CANONICAL_QWEN3_DATASET_SHA256, total_steps: int = 625) -> str:
    """Recompute the canonical 16-char `training_hash` directly from `sp` via `train_kd._compute_training_hash`."""
    f_mb = forced_mb_for_wave3_spec(sp.run_id)
    cfg = TrainKDConfig(
        student_model=sp.student_model,
        teacher_model=sp.teacher_model,
        dataset_jsonl="canonical.jsonl",
        probe_jsonl="probe.jsonl",
        output_dir="out",
        run_id=sp.run_id,
        parameterization=sp.parameterization,
        scaling_rule=sp.scaling_rule,
        lora_rank=sp.lora_rank,
        ref_rank=sp.ref_rank,
        ref_scaling=sp.ref_scaling,
        amplitude_match_power=sp.amplitude_match_power,
        ref_lr=sp.ref_lr,
        loraplus_lr_ratio=sp.loraplus_lr_ratio,
        init_lora_weights=sp.init_lora_weights,
        target_modules=sp.target_modules,
        objective=sp.objective,
        on_policy_objective=sp.on_policy_objective,
        on_policy_loss_type=sp.on_policy_loss_type,
        on_policy_ce_ratio=sp.on_policy_ce_ratio,
        offline_mixed_loss_control=sp.offline_mixed_loss_control,
        kd_ratio=sp.kd_ratio,
        skew_beta=sp.skew_beta,
        eos_kd_mode=sp.eos_kd_mode,
        teacher_chat_prefix_align=sp.teacher_chat_prefix_align,
        teacher_tokenizer_name_or_path=sp.teacher_tokenizer_name_or_path,
        on_policy_prob=sp.on_policy_prob,
        use_intruder_damping=sp.use_intruder_damping,
        damping_mode=sp.damping_mode,
        use_seven_zone_weights=sp.use_seven_zone_weights,
        seven_zone_format_weight=sp.seven_zone_format_weight,
        token_weight_mode=sp.token_weight_mode,
        weight_scope=sp.weight_scope,
        cutoff_len=sp.cutoff_len,
        per_device_batch_size=f_mb,
        grad_accum_steps=16 // f_mb,
        learning_rate=sp.learning_rate,
        num_epochs=sp.num_epochs,
        max_steps=sp.max_steps,
        seed=sp.seed,
        dataset_tag=sp.dataset_tag,
        probe_tag=sp.probe_tag,
        remap_teacher_eos=sp.remap_teacher_eos,
        spec_hash=sp.spec_hash,
    )
    return _compute_training_hash(cfg, dataset_sha256, total_steps)

# Frozen G4 Overwrite Decision Thresholds (pre-registered before Wave-3 execution)
G4_FROZEN_DECISION_RULES = {
    "overwrite_supported_min_pp": 10.0,
    "overwrite_falsified_max_pp": 3.0,
    "metric": "strict_first_minus_last_pp",
    "interface_recovery_supported_min_pp": 15.0,
    "interface_recovery_falsified_max_pp": 5.0,
}

# Historical G1 / G4 Cohort Registry — all 7 adapters pinned with full 64-char SHA-256 & 16-char training_hash!
# Mandatory targets MUST resolve and pass full identity + probe CE gate, or the phase fails closed (`RuntimeError`).
# Pre-`db153d4` Stage-2 runs whose local weights were reaped (`WEIGHTS_REAPED.json`) prior to 2GB HF adapter vaulting
# are explicitly marked `reaped_pre_vault=True` (`mandatory=False`), while still strictly enforcing full 64-char SHA
# if restored or present on disk.
HISTORICAL_G1_G4_COHORT: Tuple[Dict[str, Any], ...] = (
    {
        "label": "hist_orig_qwen3_1p7b_base",
        "source": "Qwen/Qwen3-1.7B-Base",
        "is_bundle": False,
        "expected_source_weights_sha256": None,
        "expected_training_hash": None,
        "expected_probe_sha256": None,
        "mandatory": True,
        "reaped_pre_vault": False,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
        "run_id": "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "e1e83d458a0dd31c294171be9c6f661f6b24b0987eee2d2ffea9401b8c82e4ee",
        "expected_training_hash": "40159b38b8848d5a",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": True,
        "reaped_pre_vault": False,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_skl_r8_lr2e-05_s42",
        "run_id": "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "65d967e0659f5c3c25f2214e07cdf3da03e720e5df205efe886a0edfcdd2b6ef",
        "expected_training_hash": "3f60b441f92d0d18",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r8_lr2e-05_s43",
        "run_id": "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s43",
        "is_bundle": True,
        "expected_source_weights_sha256": "cc6f0458f9c0d1e09ee28285a0c01f15dff2c56f936a0e63f61d970d1ffd7abb",
        "expected_training_hash": "597cfed760f18596",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "2e7acc2f587f5a88568763742bc0fc4f9dc6796f4a67920aa74ccd62aa3048d5",
        "expected_training_hash": "92f7719426846ab2",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": True,
        "in_g4": False,
    },
    {
        "label": "hist_s2a_pakd_align0_ce_only_r8_lr2e-05_s42",
        "run_id": "s2a_qwen3_1p7b_pakd_align0_ce_only_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "d8d4f51c894b9ee59dff8248b5d0ed3722637da6b32ef097e63e66d79fd2fe06",
        "expected_training_hash": "3be4d7d0b653fe69",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": True,
        "in_g4": False,
    },
    {
        "label": "hist_s2a_pakd_align1_ce_only_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "dc413a01ec7e47ee0c43d13eafddba84eadd64f55f06661f0b460039026ed5fb",
        "expected_training_hash": "bd2f2a77da56fd46",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_skl_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "dcbd136be93704298e573791d7f434480a8ccdc31aee16a46cd4c8efc88ee2d8",
        "expected_training_hash": "522c3704e2d6d374",
        "expected_probe_sha256": CANONICAL_QWEN3_PROBE_SHA256,
        "mandatory": False,
        "reaped_pre_vault": True,
        "in_g1": False,
        "in_g4": True,
    },
)


def build_wave3_specs() -> List[ExperimentSpec]:
    """Return all Wave-3 training specs (`G2` 4 arms, `G3` 3 arms, `H3` 3 arms) with canonical `spec_hash`."""
    specs: List[ExperimentSpec] = []

    # G2: Clean-Hardware (A100/PRO6000/H200) LR x Micro-Batch 2x2 Deconfounding Matrix
    # Evaluates live in-process export FIRST, then re-evaluates saved-bundle re-merge + direct tensor comparison!
    for lr, lr_tag in ((1e-5, "1e-05"), (2e-5, "2e-05")):
        for mb in (1, 4):
            specs.append(
                ExperimentSpec(
                    run_id=f"w3_g2_qwen3_1p7b_skl_r8_lr{lr_tag}_mb{mb}_s42",
                    tier="tier2",
                    stage="stage2_wave3_g2",
                    teacher_model="Qwen/Qwen3-8B",
                    student_model="Qwen/Qwen3-1.7B-Base",
                    parameterization="lora",
                    scaling_rule="alpha_2r",
                    lora_rank=8,
                    learning_rate=lr,
                    objective="skl",
                    kd_ratio=0.5,
                    skew_beta=0.1,
                    cutoff_len=4096,
                    seed=42,
                    num_epochs=1.0,
                    dataset_tag="qwen3_8b_10k",
                    probe_tag="qwen3_probe",
                    batch_group="W3_G2",
                    remap_teacher_eos=True,
                    retain_adapter=True,
                    retain_lora_adapter=True,
                    disallow_oom_mb_backoff=True,
                    require_min_vram_gib=75,
                    notes=f"Wave-3 G2 2x2 clean datacenter check: SKL r=8 lr={lr_tag} forced_mb={mb}",
                )
            )

    # G3: Fixed-Budget Prescriptions vs muA (arXiv:2602.06204) at r=64, mb=4
    specs.append(
        ExperimentSpec(
            run_id="w3_g3_qwen3_1p7b_skl_r64_fixedalpha16_lr2e-05_mb4_s42",
            tier="tier2",
            stage="stage2_wave3_g3",
            teacher_model="Qwen/Qwen3-8B",
            student_model="Qwen/Qwen3-1.7B-Base",
            parameterization="fixed_alpha",
            scaling_rule="fixed_alpha",
            lora_rank=64,
            ref_rank=8,
            ref_scaling=2.0,
            learning_rate=2e-5,
            objective="skl",
            kd_ratio=0.5,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=42,
            num_epochs=1.0,
            dataset_tag="qwen3_8b_10k",
            probe_tag="qwen3_probe",
            batch_group="W3_G3",
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            require_min_vram_gib=75,
            notes="Wave-3 G3 muA multiplier-matched u1 (r=64, alpha=16, s=0.25, lr=2e-5, mb=4)",
        )
    )
    for tag, lr in (("gamma1_lr2p5e-06", 2.5e-6), ("gamma05_lr7p07e-06", 7.0710678e-6)):
        specs.append(
            ExperimentSpec(
                run_id=f"w3_g3_qwen3_1p7b_skl_r64_{tag}_mb4_s42",
                tier="tier2",
                stage="stage2_wave3_g3",
                teacher_model="Qwen/Qwen3-8B",
                student_model="Qwen/Qwen3-1.7B-Base",
                parameterization="lora",
                scaling_rule="alpha_2r",
                lora_rank=64,
                learning_rate=lr,
                objective="skl",
                kd_ratio=0.5,
                skew_beta=0.1,
                cutoff_len=4096,
                seed=42,
                num_epochs=1.0,
                dataset_tag="qwen3_8b_10k",
                probe_tag="qwen3_probe",
                batch_group="W3_G3",
                remap_teacher_eos=True,
                retain_adapter=True,
                retain_lora_adapter=True,
                disallow_oom_mb_backoff=True,
                require_min_vram_gib=75,
                notes=f"Wave-3 G3 clean datacenter mb=4 re-test of r=64 {tag}",
            )
        )

    # H3: Trajectory x Token-Logit Complete Matched 2x2 Factorial
    specs.append(
        ExperimentSpec(
            run_id="w3_h3_armX_traj8b_prob1p7b_skl_r8_lr2e-05_mb4_s42",
            tier="tier2",
            stage="stage2_wave3_h3",
            teacher_model="Qwen/Qwen3-1.7B-Base",
            student_model="Qwen/Qwen3-1.7B-Base",
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=8,
            learning_rate=2e-5,
            objective="skl",
            kd_ratio=0.5,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=42,
            num_epochs=1.0,
            dataset_tag="qwen3_8b_10k",
            probe_tag="qwen3_probe",
            batch_group="W3_H3",
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            require_min_vram_gib=75,
            notes="Wave-3 H3 Arm X: 8B trajectories supervised with 1.7B-Base token probabilities (mb=4, standard EOS)",
        )
    )
    specs.append(
        ExperimentSpec(
            run_id="w3_h3_armY_traj1p7b_prob8b_skl_r8_lr2e-05_mb4_s42",
            tier="tier2",
            stage="stage2_wave3_h3",
            teacher_model="Qwen/Qwen3-8B",
            student_model="Qwen/Qwen3-1.7B-Base",
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=8,
            learning_rate=2e-5,
            objective="skl",
            kd_ratio=0.5,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=42,
            num_epochs=1.0,
            dataset_tag="self_kd_orig_1p7b_10k",
            probe_tag="qwen3_probe",
            batch_group="W3_H3",
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            require_min_vram_gib=75,
            notes="Wave-3 H3 Arm Y: 1.7B-Base self trajectories supervised with 8B teacher token probabilities (mb=4, standard EOS)",
        )
    )
    specs.append(
        ExperimentSpec(
            run_id="w3_h3_armZ_traj1p7b_prob1p7b_skl_r8_lr2e-05_mb4_s42",
            tier="tier2",
            stage="stage2_wave3_h3",
            teacher_model="Qwen/Qwen3-1.7B-Base",
            student_model="Qwen/Qwen3-1.7B-Base",
            parameterization="lora",
            scaling_rule="alpha_2r",
            lora_rank=8,
            learning_rate=2e-5,
            objective="skl",
            kd_ratio=0.5,
            skew_beta=0.1,
            cutoff_len=4096,
            seed=42,
            num_epochs=1.0,
            dataset_tag="self_kd_orig_1p7b_10k",
            probe_tag="qwen3_probe",
            batch_group="W3_H3",
            remap_teacher_eos=True,
            retain_adapter=True,
            retain_lora_adapter=True,
            disallow_oom_mb_backoff=True,
            require_min_vram_gib=75,
            notes="Wave-3 H3 Arm Z: Matched self/self diagonal cell (mb=4, standard EOS, 0.5 SKL + 0.5 CE)",
        )
    )
    return specs


def forced_mb_for_wave3_spec(run_id: str) -> int:
    return 1 if "_mb1_" in run_id else 4


def _resolve_historical_bundle(
    entry: Dict[str, Any],
    search_roots: Sequence[Path],
    hf_sync: bool = True,
) -> Optional[Tuple[str, bool, Optional[str], Optional[str], Optional[str]]]:
    """Locate a historical model (HF repo or retained/vaulted bundle) and verify full 64-char SHA & training_hash."""
    if not entry.get("is_bundle"):
        return str(entry["source"]), False, None, None, None
    rid = str(entry["run_id"])
    exp_sha = entry.get("expected_source_weights_sha256")
    exp_th = entry.get("expected_training_hash")
    exp_psha = entry.get("expected_probe_sha256")
    if not isinstance(exp_sha, str) or len(exp_sha) != 64:
        raise ValueError(f"Historical registry entry {rid} MUST pin a full 64-char expected_source_weights_sha256!")
    if not isinstance(exp_th, str) or len(exp_th) < 16:
        raise ValueError(f"Historical registry entry {rid} MUST pin a >=16-char expected_training_hash!")

    bdir: Optional[Path] = None
    for root in search_roots:
        cand = root / rid
        if (cand / "adapter_meta.json").is_file() and (cand / "adapter_weights.safetensors").is_file():
            bdir = cand
            break

    if bdir is None and hf_sync:
        target_dir = search_roots[0] / rid
        hf = resolve_hf_sync_client(hf_sync=True)
        rem = f"{hf.subdir}/runs/{rid}/train_done_adapter.tar.zst"
        if hf.file_exists(rem):
            target_dir.mkdir(parents=True, exist_ok=True)
            arc = target_dir / "_hist_restore.tar.zst"
            if not hf.download_file(rem, arc):
                raise RuntimeError(f"Remote historical bundle {rem} exists on Private HF, but download failed!")
            _unpack_bundle_tar_zst(arc, target_dir)
            arc.unlink(missing_ok=True)
            for extra in ("train_manifest.json", "TRAIN_DONE.json", "probe_trace.jsonl"):
                rem_ex = f"{hf.subdir}/runs/{rid}/{extra}"
                if not (target_dir / extra).is_file() and hf.file_exists(rem_ex):
                    hf.download_file(rem_ex, target_dir / extra)
            if (target_dir / "adapter_meta.json").is_file() and (target_dir / "adapter_weights.safetensors").is_file():
                bdir = target_dir

    if bdir is None:
        return None

    meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    w_sha = str(meta.get("weights_sha256") or "")
    t_hash = str(meta.get("training_hash") or "")
    if w_sha != exp_sha:
        raise RuntimeError(f"Historical bundle {rid} weights_sha256={w_sha} != pinned 64-char {exp_sha}!")
    if t_hash != exp_th:
        raise RuntimeError(f"Historical bundle {rid} training_hash={t_hash} != pinned {exp_th}!")
    return str(bdir), True, exp_sha, exp_th, (str(exp_psha) if exp_psha else None)


def run_historical_forensic_phase(
    phase: str,
    work_root: Path,
    *,
    dry_run: bool = False,
    hf_sync: bool = True,
    include_g2_retained_in_g4: bool = True,
) -> Dict[str, Any]:
    """Execute `G1` (4shot_plain saved-bundle re-merge check) or `G4` (5-interface diagnostic check), failing closed on missing mandatory targets."""
    assert phase in ("G1", "G4")
    if not dry_run:
        validate_wave3_datacenter_hardware(detect_hardware_profile(strict_arch_check=False), context_label=f"Wave-3 {phase}")

    stage2_runs = work_root / "runs_stage2"
    wave3_runs = work_root / "runs_wave3"
    search_roots = [stage2_runs, wave3_runs]
    diag_dir = work_root / f"forensics_wave3_{phase.lower()}"
    pr_file = work_root / "data_cache" / "qwen3_probe.jsonl"
    ifaces = (
        "4shot_plain"
        if phase == "G1"
        else ",".join(G4_REQUIRED_INTERFACES)
    )
    key_flag = "in_g1" if phase == "G1" else "in_g4"

    scheduled: List[Dict[str, Any]] = []
    skipped_reaped: List[str] = []
    missing_mandatory: List[str] = []
    evaluated_bundle_count = 0

    for entry in HISTORICAL_G1_G4_COHORT:
        if not entry.get(key_flag):
            continue
        is_mand = bool(entry.get("mandatory", False))
        if dry_run:
            scheduled.append(
                {
                    "label": entry["label"],
                    "mandatory": is_mand,
                    "expected_source_weights_sha256": entry.get("expected_source_weights_sha256"),
                    "expected_training_hash": entry.get("expected_training_hash"),
                    "interfaces": ifaces,
                }
            )
            continue
        resolved = _resolve_historical_bundle(entry, search_roots, hf_sync=hf_sync)
        if resolved is None:
            if is_mand:
                missing_mandatory.append(str(entry["label"]))
            else:
                skipped_reaped.append(str(entry["label"]))
            continue
        src_path, is_b, full_exp_sha, full_exp_th, full_exp_psha = resolved
        if is_b:
            evaluated_bundle_count += 1
        cmd = [
            sys.executable,
            "-m",
            "neo_modern.tools.diag_math_forensics",
            "--label",
            f"{phase.lower()}_{entry['label']}",
            "--model_or_bundle",
            src_path,
            *(["--is_bundle"] if is_b else []),
            *(["--expected_source_weights_sha256", full_exp_sha] if full_exp_sha else []),
            *(["--expected_training_hash", full_exp_th] if full_exp_th else []),
            *(["--expected_probe_sha256", full_exp_psha] if full_exp_psha else []),
            "--out_dir",
            str(diag_dir),
            "--probe_jsonl",
            str(pr_file) if is_b else "",
            "--interfaces",
            ifaces,
            "--benchmarks",
            "math500,gsm8k",
            "--gpu_memory_utilization",
            os.environ.get("NEO_FORENSIC_VLLM_UTIL", "0.34"),
        ]
        subprocess.run(cmd, check=True)
        scheduled.append({"label": entry["label"], "source": src_path, "is_bundle": is_b, "status": "ok"})

    # For G4, also run the 5-interface check on retained Wave-3 G2 mb=1 and mb=4 bundles if present (or mandatory when include_g2_retained_in_g4)
    if phase == "G4" and include_g2_retained_in_g4:
        g2_specs = [s for s in build_wave3_specs() if s.batch_group == "W3_G2"]
        g2_diag_dir = work_root / "forensics_wave3"
        g2_res_dir = work_root / "results_wave3"
        hf_c_g4 = resolve_hf_sync_client(hf_sync=hf_sync)
        for gs in g2_specs:
            if dry_run:
                scheduled.append({"label": f"g2_retained_{gs.run_id}", "mandatory": True, "interfaces": ifaces})
                continue
            gb_dir = wave3_runs / gs.run_id
            if not (
                (gb_dir / "adapter_meta.json").is_file()
                and (gb_dir / "adapter_weights.safetensors").is_file()
                and (gb_dir / "train_manifest.json").is_file()
                and (gb_dir / "TRAIN_DONE.json").is_file()
            ):
                missing_mandatory.append(gs.run_id)
                continue
            g_meta = json.loads((gb_dir / "adapter_meta.json").read_text(encoding="utf-8"))
            g_man = json.loads((gb_dir / "train_manifest.json").read_text(encoding="utf-8"))
            g_td = json.loads((gb_dir / "TRAIN_DONE.json").read_text(encoding="utf-8"))
            # Reject self-attested swapped bundles: enforce canonical run_id, spec_hash, and verified G2 dual-export comparison binding!
            if (
                str(g_man.get("run_id") or "") != gs.run_id
                or str(g_td.get("run_id") or "") != gs.run_id
                or str(g_meta.get("spec_hash") or "") != gs.spec_hash
                or str(g_man.get("spec_hash") or "") != gs.spec_hash
            ):
                raise RuntimeError(
                    f"G4 retained bundle identity/spec_hash mismatch for {gs.run_id}: "
                    f"manifest=({g_man.get('run_id')}, {g_man.get('spec_hash')}) vs expected=({gs.run_id}, {gs.spec_hash})"
                )
            cmp_p_g4 = g2_diag_dir / f"g2_dual_export_comparison_{gs.run_id}.json"
            m_p_g4 = g2_res_dir / f"metrics_{gs.run_id}.json"
            if hf_c_g4.available:
                g2_diag_dir.mkdir(parents=True, exist_ok=True)
                r_cmp = f"{hf_c_g4.subdir}/forensics_wave3/g2_dual_export_comparison_{gs.run_id}.json"
                if not hf_c_g4.file_exists(r_cmp) or not hf_c_g4.download_file(r_cmp, cmp_p_g4):
                    raise RuntimeError(f"G4 missing or failed downloading authoritative remote G2 comparison {r_cmp}!")
            if not cmp_p_g4.is_file():
                raise RuntimeError(f"G4 retained bundle {gs.run_id} lacks verified G2 comparison ({cmp_p_g4}); refusing evaluation!")
            cmp_doc_g4 = json.loads(cmp_p_g4.read_text(encoding="utf-8"))
            if hf_c_g4.available and isinstance(cmp_doc_g4, dict):
                _reconcile_remote_g2_artifacts(
                    hf_c_g4,
                    gs,
                    cmp_doc_g4,
                    diag_dir=g2_diag_dir,
                    runs_dir=wave3_runs,
                    res_dir=g2_res_dir,
                )
            if not m_p_g4.is_file():
                raise RuntimeError(
                    f"G4 retained bundle {gs.run_id} lacks independent metrics ({m_p_g4}); refusing evaluation!"
                )
            m_doc_g4 = json.loads(m_p_g4.read_text(encoding="utf-8"))
            g_meta = json.loads((gb_dir / "adapter_meta.json").read_text(encoding="utf-8"))
            g_man = json.loads((gb_dir / "train_manifest.json").read_text(encoding="utf-8"))
            if not _is_valid_g2_dual_export_record(
                cmp_doc_g4,
                m_doc_g4,
                gs,
                g2_diag_dir,
                runs_dir=wave3_runs,
                res_dir=g2_res_dir,
                require_local_summaries=True,
                require_hf_archived=bool(hf_c_g4.available),
            ):
                raise RuntimeError(f"G4 retained bundle {gs.run_id} has incomplete or invalid G2 dual-export record!")
            exp_g2_w = str(cmp_doc_g4["source_weights_sha256"])
            exp_g2_th = expected_training_hash_for_wave3_spec(gs)
            actual_disk_w = compute_model_dir_weights_sha256(gb_dir / "adapter_weights.safetensors")
            if (
                actual_disk_w != exp_g2_w
                or str(g_meta.get("weights_sha256") or "") != exp_g2_w
                or str(g_man.get("weights_sha256") or "") != exp_g2_w
                or str(g_meta.get("training_hash") or "") != exp_g2_th
                or str(g_man.get("training_hash") or "") != exp_g2_th
            ):
                raise RuntimeError(
                    f"G4 retained bundle {gs.run_id} hash mismatch vs canonical/verified G2 comparison record: "
                    f"disk={actual_disk_w}, bundle=({g_meta.get('weights_sha256')}, {g_meta.get('training_hash')}) vs expected=({exp_g2_w}, {exp_g2_th})"
                )
            cmd = [
                sys.executable,
                "-m",
                "neo_modern.tools.diag_math_forensics",
                "--label",
                f"g4_{gs.run_id}",
                "--model_or_bundle",
                str(gb_dir),
                "--is_bundle",
                "--expected_source_weights_sha256",
                exp_g2_w,
                "--expected_training_hash",
                exp_g2_th,
                "--expected_probe_sha256",
                CANONICAL_QWEN3_PROBE_SHA256,
                "--out_dir",
                str(diag_dir),
                "--probe_jsonl",
                str(pr_file),
                "--interfaces",
                ifaces,
                "--benchmarks",
                "math500,gsm8k",
                "--gpu_memory_utilization",
                os.environ.get("NEO_FORENSIC_VLLM_UTIL", "0.34"),
            ]
            subprocess.run(cmd, check=True)
            evaluated_bundle_count += 1
            scheduled.append({"label": gs.run_id, "source": str(gb_dir), "is_bundle": True, "status": "ok"})

    if not dry_run:
        if missing_mandatory:
            raise RuntimeError(
                f"Wave-3 {phase} failed mandatory historical/retained cohort completeness check! Missing mandatory targets: {missing_mandatory}"
            )
        if evaluated_bundle_count < 1:
            raise RuntimeError(
                f"Wave-3 {phase} evaluated 0 trained adapter bundles (only base Orig resolved); failing closed!"
            )
        # Verify full cohort accounting (every registered entry is either evaluated or explicitly confirmed reaped_pre_vault=True)
        reg_hist_entries = {str(e["label"]): e for e in HISTORICAL_G1_G4_COHORT if e.get(key_flag)}
        comp_labels = {str(s["label"]) for s in scheduled}
        for sk_lbl in skipped_reaped:
            if not reg_hist_entries.get(sk_lbl, {}).get("reaped_pre_vault"):
                raise RuntimeError(f"Wave-3 {phase} unexpectedly skipped non-reaped historical target {sk_lbl!r}!")
        if (comp_labels & set(reg_hist_entries.keys())) | set(skipped_reaped) != set(reg_hist_entries.keys()):
            raise RuntimeError(f"Wave-3 {phase} historical cohort accounting mismatch!")

        diag_dir.mkdir(parents=True, exist_ok=True)
        phase_artifacts_sha: Dict[str, str] = {}
        for jf_p in sorted(diag_dir.glob("forensic_*")):
            if jf_p.is_file() and not jf_p.name.endswith(".tmp"):
                phase_artifacts_sha[jf_p.name] = compute_bytes_sha256(jf_p)
        summary_fn = (
            "w3_g1_historical_forensics_summary.json"
            if phase == "G1"
            else "w3_g4_variance_decomposition.json"
        )
        phase_summary_doc = {
            "phase": phase,
            "frozen_decision_rules": G4_FROZEN_DECISION_RULES,
            "evaluated_bundle_count": evaluated_bundle_count,
            "completed": scheduled,
            "skipped_reaped_bundles": skipped_reaped,
            "artifacts_sha256": phase_artifacts_sha,
        }
        sum_out_p = diag_dir / summary_fn
        sum_tmp_p = diag_dir / f".{summary_fn}.tmp"
        sum_tmp_p.write_text(json.dumps(phase_summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(sum_tmp_p), str(sum_out_p))
        hf_c_hist = resolve_hf_sync_client(hf_sync=hf_sync)
        if hf_c_hist.available:
            for up_hist_p in [sum_out_p, *[diag_dir / k for k in sorted(phase_artifacts_sha)]]:
                if not hf_c_hist.upload_file(
                    up_hist_p,
                    f"{hf_c_hist.subdir}/forensics_wave3/{up_hist_p.name}",
                    commit_message=f"neo_modern: archive Wave-3 {phase} {up_hist_p.name}",
                ):
                    raise RuntimeError(f"Failed archiving Wave-3 {phase} artifact {up_hist_p.name} to Private HF!")
        return phase_summary_doc

    return {
        "phase": phase,
        "frozen_decision_rules": G4_FROZEN_DECISION_RULES,
        "evaluated_bundle_count": evaluated_bundle_count,
        "completed": scheduled,
        "skipped_reaped_bundles": skipped_reaped,
    }


_CACHED_CANONICAL_FORENSIC_GOLD: Optional[Dict[str, Dict[str, str]]] = None


def _canonical_forensic_gold_sha256(gold_by_bench: Dict[str, Dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(gold_by_bench, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _try_get_cached_canonical_forensic_gold() -> Optional[Dict[str, Dict[str, str]]]:
    """Return SHA-256-authenticated canonical gold answers for `math500` (500) and `gsm8k` (1319) if available locally."""
    global _CACHED_CANONICAL_FORENSIC_GOLD
    if _CACHED_CANONICAL_FORENSIC_GOLD is not None:
        return _CACHED_CANONICAL_FORENSIC_GOLD
    try:
        prev_off = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from neo_modern.data_pipeline import load_benchmark_suites_from_hf

            suites = load_benchmark_suites_from_hf(names=["math500", "gsm8k"], include_zebralogic=False)
        finally:
            if prev_off is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_off
        if len(suites.get("math500", ())) == 500 and len(suites.get("gsm8k", ())) == 1319:
            cand_gold = {
                bm: {str(it["id"]).strip(): str(it["answer"]).strip() for it in suites[bm]}
                for bm in ("math500", "gsm8k")
            }
            if _canonical_forensic_gold_sha256(cand_gold) == CANONICAL_FORENSIC_MATH_GSM_GOLD_SHA256:
                _CACHED_CANONICAL_FORENSIC_GOLD = cand_gold
    except Exception:
        pass
    return _CACHED_CANONICAL_FORENSIC_GOLD


def _decompress_and_verify_forensic_raw_archive(
    path: Path,
    *,
    expected_counts: Optional[Dict[str, int]] = None,
    expected_label: Optional[str] = None,
    expected_interface: Optional[str] = None,
    expected_bench_summary: Optional[Dict[str, Any]] = None,
    require_bench_summary: bool = False,
    out_ids_by_bench: Optional[Dict[str, set[str]]] = None,
    out_gold_by_bench: Optional[Dict[str, Dict[str, str]]] = None,
    rescore_generations: Optional[bool] = None,
) -> bool:
    """Verify compressed JSONL archive is non-tmp, cleanly decompresses, binds canonical gold SHA-256, and regenerates all summary & decision metrics."""
    if not path.is_file() or path.name.endswith(".tmp") or path.stat().st_size <= 0:
        return False
    req_counts = expected_counts if expected_counts is not None else {"math500": 500, "gsm8k": 1319}
    is_full_canonical_forensic = req_counts == {"math500": 500, "gsm8k": 1319}
    canon_gold = _try_get_cached_canonical_forensic_gold() if is_full_canonical_forensic else None
    try:
        if path.name.endswith(".jsonl.gz"):
            import gzip

            with gzip.open(path, "rt", encoding="utf-8", errors="strict") as gz_f:
                raw_text = gz_f.read()
        elif path.name.endswith(".jsonl.zst"):
            try:
                import zstandard as zstd  # type: ignore

                with open(path, "rb") as zf:
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(zf) as reader:
                        raw_text = reader.read().decode("utf-8", errors="strict")
            except ImportError:
                raw_text = subprocess.check_output(["zstd", "-dc", str(path)]).decode("utf-8", errors="strict")
        else:
            return False

        seen_ids: Dict[str, set[str]] = {}
        seen_gold: Dict[str, Dict[str, str]] = {}
        rows_by_bm: Dict[str, List[Dict[str, Any]]] = {}
        rescored_by_bm: Dict[str, List[Dict[str, Any]]] = {}
        line_count = 0
        for ln in raw_text.splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if not isinstance(rec, dict):
                return False
            if expected_label is not None and rec.get("label") != expected_label:
                return False
            if expected_interface is not None and rec.get("interface") != expected_interface:
                return False
            bm = str(rec.get("benchmark") or "").strip()
            iid = str(rec.get("id") or rec.get("item_id") or "").strip()
            gen_txt = rec.get("text") if isinstance(rec.get("text"), str) else rec.get("raw_text")
            if not bm or not iid or not isinstance(gen_txt, str):
                return False
            b_set = seen_ids.setdefault(bm, set())
            if iid in b_set:
                return False
            b_set.add(iid)

            must_rescore = (
                rescore_generations
                if rescore_generations is not None
                else bool(
                    is_full_canonical_forensic
                    or expected_bench_summary is not None
                    or ("gold" in rec)
                    or ("gold_raw" in rec)
                    or ("core6_correct" in rec)
                )
            )
            if must_rescore and bm in ("math500", "gsm8k"):
                raw_gold = rec.get("gold") if rec.get("gold") is not None else rec.get("gold_raw")
                if not isinstance(raw_gold, str) or not raw_gold.strip():
                    return False
                gold_str = raw_gold.strip()
                if canon_gold is not None and bm in canon_gold:
                    if iid not in canon_gold[bm] or gold_str != canon_gold[bm][iid]:
                        return False
                seen_gold.setdefault(bm, {})[iid] = gold_str
                rescored = score_forensic_math_item(
                    bname=bm,
                    gold_raw=gold_str,
                    text=gen_txt,
                    num_tokens=int(rec.get("num_tokens") or 0),
                    finish_reason=rec.get("finish_reason"),
                    stop_reason=rec.get("stop_reason"),
                    item_id=iid,
                )
                for raw_k in ("core6_correct", "strict_first_box_correct", "strict_last_box_correct"):
                    if raw_k not in rec or isinstance(rec[raw_k], bool) or not isinstance(rec[raw_k], (int, float)):
                        return False
                    rv_chk = float(rec[raw_k])
                    if rv_chk not in (0.0, 1.0):
                        return False
                    if abs(rv_chk - float(rescored[raw_k])) > 1e-9:
                        return False
                rescored_by_bm.setdefault(bm, []).append(rescored)

            rows_by_bm.setdefault(bm, []).append(rec)
            line_count += 1
        if line_count <= 0:
            return False
        if set(seen_ids.keys()) != set(req_counts.keys()):
            return False
        for req_bm, exp_n in req_counts.items():
            if len(seen_ids.get(req_bm, set())) != exp_n:
                return False
        if is_full_canonical_forensic:
            if set(seen_gold.keys()) != {"math500", "gsm8k"}:
                return False
            if len(seen_gold["math500"]) != 500 or len(seen_gold["gsm8k"]) != 1319:
                return False
            if _canonical_forensic_gold_sha256(seen_gold) != CANONICAL_FORENSIC_MATH_GSM_GOLD_SHA256:
                return False
        if (is_full_canonical_forensic or require_bench_summary) and not isinstance(expected_bench_summary, dict):
            return False
        if expected_bench_summary is not None:
            if not isinstance(expected_bench_summary, dict):
                return False
            req_all_diag_fields = bool(is_full_canonical_forensic or require_bench_summary)
            for req_bm, exp_n in req_counts.items():
                bm_sum = expected_bench_summary.get(req_bm)
                if not isinstance(bm_sum, dict):
                    return False
                bm_rows = rows_by_bm.get(req_bm, [])
                if len(bm_rows) != exp_n or exp_n <= 0:
                    return False
                if req_all_diag_fields or ("n_items" in bm_sum):
                    if type(bm_sum.get("n_items")) is not int or bm_sum["n_items"] != exp_n:
                        return False
                int_counts: Dict[str, int] = {}
                for raw_k, sum_k in (
                    ("core6_correct", "core6_fallback_acc"),
                    ("strict_first_box_correct", "strict_first_box_acc"),
                    ("strict_last_box_correct", "strict_last_box_acc"),
                ):
                    if sum_k not in bm_sum or isinstance(bm_sum[sum_k], bool) or not isinstance(bm_sum[sum_k], (int, float)):
                        return False
                    exp_acc = float(bm_sum[sum_k])
                    if not math.isfinite(exp_acc) or not (0.0 <= exp_acc <= 1.0):
                        return False
                    hit_cnt = 0
                    for r_item in bm_rows:
                        if raw_k not in r_item or isinstance(r_item[raw_k], bool) or not isinstance(r_item[raw_k], (int, float)):
                            return False
                        rv = float(r_item[raw_k])
                        if rv not in (0.0, 1.0):
                            return False
                        hit_cnt += 1 if rv == 1.0 else 0
                    recomp_acc = float(hit_cnt) / float(exp_n)
                    if abs(recomp_acc - exp_acc) > 1e-12:
                        return False
                    int_counts[raw_k] = hit_cnt
                if req_all_diag_fields and "strict_first_minus_last_pp" not in bm_sum:
                    return False
                if "strict_first_minus_last_pp" in bm_sum:
                    if isinstance(bm_sum["strict_first_minus_last_pp"], bool) or not isinstance(
                        bm_sum["strict_first_minus_last_pp"], (int, float)
                    ):
                        return False
                    got_fml = float(bm_sum["strict_first_minus_last_pp"])
                    exp_fml = (
                        float(int_counts["strict_first_box_correct"] - int_counts["strict_last_box_correct"])
                        / float(exp_n)
                        * 100.0
                    )
                    if not math.isfinite(got_fml) or abs(got_fml - exp_fml) > 1e-12:
                        return False
                rs_rows = rescored_by_bm.get(req_bm, [])
                if req_all_diag_fields and len(rs_rows) != exp_n:
                    return False
                if len(rs_rows) == exp_n and exp_n > 0:
                    derived_rates = {
                        "first_right_last_wrong_rate": sum(1.0 for r in rs_rows if r["first_right_last_wrong"]) / exp_n,
                        "first_wrong_last_right_rate": sum(1.0 for r in rs_rows if r["first_wrong_last_right"]) / exp_n,
                        "zero_box_rate": sum(1.0 for r in rs_rows if r["num_balanced_boxes"] == 0) / exp_n,
                        "multi_box_rate": sum(1.0 for r in rs_rows if r["num_balanced_boxes"] >= 2) / exp_n,
                        "malformed_box_rate": sum(1.0 for r in rs_rows if r["malformed_unclosed_boxes"] > 0) / exp_n,
                        "demo_literal_wrong_rate": sum(1.0 for r in rs_rows if r["demo_literal_wrong"]) / exp_n,
                        "demo_normalized_wrong_rate": sum(1.0 for r in rs_rows if r["demo_normalized_wrong"]) / exp_n,
                        "counterbalanced_demo_wrong_rate": sum(
                            1.0 for r in rs_rows if r["counterbalanced_demo_normalized_wrong"]
                        )
                        / exp_n,
                        "legacy_e0_wrong_rate": sum(1.0 for r in rs_rows if r["legacy_e0_wrong"]) / exp_n,
                        "natural_eos_rate": sum(
                            1.0 for r in rs_rows if r["finish_reason"] == "stop" and r["stop_reason"] is None
                        )
                        / exp_n,
                        "mean_tokens": sum(float(r["num_tokens"]) for r in rs_rows) / exp_n,
                    }
                    for dk, exp_dv in derived_rates.items():
                        if req_all_diag_fields and dk not in bm_sum:
                            return False
                        if dk in bm_sum:
                            if isinstance(bm_sum[dk], bool) or not isinstance(bm_sum[dk], (int, float)):
                                return False
                            got_dv = float(bm_sum[dk])
                            tol_dv = 1e-9 if dk == "mean_tokens" else 1e-12
                            if not math.isfinite(got_dv) or abs(got_dv - exp_dv) > tol_dv:
                                return False
        if out_ids_by_bench is not None:
            out_ids_by_bench.clear()
            for k_bm, v_set in seen_ids.items():
                out_ids_by_bench[k_bm] = set(v_set)
        if out_gold_by_bench is not None:
            out_gold_by_bench.clear()
            for k_bm, g_map in seen_gold.items():
                out_gold_by_bench[k_bm] = dict(g_map)
        return True
    except Exception:
        return False


def _select_verified_paired_archive(bdir: Path, res_dir: Path, run_id: str) -> Optional[Tuple[Path, str]]:
    """Select the exact `paired_{run_id}.jsonl.zst/.gz` file whose SHA-256 matches `VERIFIED.json` (never picking stale `.zst` over verified `.gz`)."""
    vf_p = bdir / "VERIFIED.json"
    if not vf_p.is_file():
        return None
    try:
        vf_j = json.loads(vf_p.read_text(encoding="utf-8"))
        if not isinstance(vf_j, dict) or vf_j.get("run_id") != run_id or vf_j.get("status") != "verified":
            return None
        exp_paired_sha = ""
        for v_ent in (vf_j.get("variants") or []):
            if isinstance(v_ent, dict) and v_ent.get("run_id") == run_id:
                exp_paired_sha = str(v_ent.get("paired_sha256") or "").strip()
                break
        if len(exp_paired_sha) != 64:
            return None
        for ext in (".jsonl.zst", ".jsonl.gz"):
            cand = res_dir / f"paired_{run_id}{ext}"
            if cand.is_file() and compute_bytes_sha256(cand) == exp_paired_sha:
                return cand, exp_paired_sha
    except Exception:
        return None
    return None


def _resolve_valid_g2_raw_archives(
    diag_dir: Path,
    run_id: str,
    *,
    s1_summary: Optional[Dict[str, Any]] = None,
    s2_summary: Optional[Dict[str, Any]] = None,
) -> Optional[List[Path]]:
    """Return the exact 6 finalized raw generation archives bound to producer filename, label, interface, item IDs, canonical gold, and summary scores."""
    found: List[Path] = []
    canonical_ids_by_bench: Optional[Dict[str, set[str]]] = None
    canonical_gold_by_bench: Optional[Dict[str, Dict[str, str]]] = None
    obs_pairs: Tuple[Tuple[str, Optional[Dict[str, Any]]], ...] = (
        ("obs1_in_process_export", s1_summary),
        ("obs2_saved_bundle_remerge", s2_summary),
    )
    for obs_tag, s_obs in obs_pairs:
        exp_label = f"{run_id}_{obs_tag}"
        if s_obs is not None:
            if not isinstance(s_obs, dict) or s_obs.get("label") != exp_label:
                return None
            raw_map = s_obs.get("raw_text_archives_by_interface")
            ifaces_map = s_obs.get("interfaces")
            if not isinstance(raw_map, dict) or not isinstance(ifaces_map, dict):
                return None
        else:
            raw_map = None
            ifaces_map = None
        for req_iface in G2_REQUIRED_INTERFACES:
            stem = f"forensic_texts_{exp_label}_{req_iface}"
            chosen: Optional[Path] = None
            cur_ids: Dict[str, set[str]] = {}
            cur_gold: Dict[str, Dict[str, str]] = {}
            if raw_map is not None and ifaces_map is not None:
                rec_arc = str(raw_map.get(req_iface) or "").strip()
                if not rec_arc:
                    return None
                rec_arc_name = Path(rec_arc).name
                if rec_arc_name not in (f"{stem}.jsonl.zst", f"{stem}.jsonl.gz"):
                    return None
                cand = diag_dir / rec_arc_name
                if _decompress_and_verify_forensic_raw_archive(
                    cand,
                    expected_label=exp_label,
                    expected_interface=req_iface,
                    expected_bench_summary=ifaces_map.get(req_iface),
                    require_bench_summary=True,
                    out_ids_by_bench=cur_ids,
                    out_gold_by_bench=cur_gold,
                ):
                    chosen = cand
            else:
                for ext in (".jsonl.zst", ".jsonl.gz"):
                    cand = diag_dir / f"{stem}{ext}"
                    if _decompress_and_verify_forensic_raw_archive(
                        cand,
                        expected_label=exp_label,
                        expected_interface=req_iface,
                        out_ids_by_bench=cur_ids,
                        out_gold_by_bench=cur_gold,
                    ):
                        chosen = cand
                        break
            if chosen is None:
                return None
            if canonical_ids_by_bench is None:
                canonical_ids_by_bench = {k: set(v) for k, v in cur_ids.items()}
            elif cur_ids != canonical_ids_by_bench:
                return None
            if cur_gold:
                if canonical_gold_by_bench is None:
                    canonical_gold_by_bench = {k: dict(v) for k, v in cur_gold.items()}
                elif cur_gold != canonical_gold_by_bench:
                    return None
            found.append(chosen)
    return found if len(found) == 6 else None


def validate_g2_immutable_manifest(
    sp: ExperimentSpec,
    cmp_j: Any,
    *,
    expected_subdir: Optional[str] = None,
) -> Optional[Tuple[str, Dict[str, str], str, set[str]]]:
    """Shared strict validator for immutable attempt-scoped Wave-3 G2 17-artifact manifests across publication, collection, and recovery."""
    if not isinstance(cmp_j, dict) or cmp_j.get("hf_archived") is not True:
        return None
    imm_pref = str(cmp_j.get("immutable_attempt_prefix") or "").strip().strip("/")
    imm_shas = cmp_j.get("immutable_artifacts_sha256")
    if not imm_pref or not isinstance(imm_shas, dict) or len(imm_shas) != 17:
        return None
    if ".." in imm_pref.split("/"):
        return None
    if expected_subdir is not None and str(expected_subdir).strip():
        sub_clean = str(expected_subdir).strip().strip("/")
        pref_pat = rf"^{re.escape(sub_clean)}/forensics_wave3/g2_attempts/{re.escape(sp.run_id)}/[A-Za-z0-9._-]+$"
    else:
        pref_pat = rf"^([A-Za-z0-9._-]+/)?forensics_wave3/g2_attempts/{re.escape(sp.run_id)}/[A-Za-z0-9._-]+$"
    if not re.match(pref_pat, imm_pref):
        return None
    rec_raw_list = cmp_j.get("raw_text_files")
    if not isinstance(rec_raw_list, list) or len(rec_raw_list) != 6 or len(set(str(x) for x in rec_raw_list)) != 6:
        return None
    exp_raw_set: set[str] = set()
    for obs_t in ("obs1_in_process_export", "obs2_saved_bundle_remerge"):
        for req_if in G2_REQUIRED_INTERFACES:
            stem_if = f"forensic_texts_{sp.run_id}_{obs_t}_{req_if}"
            matches_if = [str(x) for x in rec_raw_list if str(x) in (f"{stem_if}.jsonl.zst", f"{stem_if}.jsonl.gz")]
            if len(matches_if) != 1:
                return None
            exp_raw_set.add(matches_if[0])
    paired_candidates = [
        k for k in imm_shas.keys() if k in (f"paired_{sp.run_id}.jsonl.zst", f"paired_{sp.run_id}.jsonl.gz")
    ]
    rec_paired_fn = str(cmp_j.get("verified_paired_file") or "").strip()
    if rec_paired_fn:
        if rec_paired_fn not in (f"paired_{sp.run_id}.jsonl.zst", f"paired_{sp.run_id}.jsonl.gz"):
            return None
        paired_fn = rec_paired_fn
    elif len(paired_candidates) == 1:
        paired_fn = paired_candidates[0]
    else:
        return None
    rec_paired_sha = str(cmp_j.get("verified_paired_sha256") or "").strip()
    if rec_paired_sha and imm_shas.get(paired_fn) != rec_paired_sha:
        return None
    obs1_sum_fn = f"forensic_summary_{sp.run_id}_obs1_in_process_export.json"
    obs2_sum_fn = f"forensic_summary_{sp.run_id}_obs2_saved_bundle_remerge.json"
    if cmp_j.get("obs1_summary_file") != obs1_sum_fn or cmp_j.get("obs2_summary_file") != obs2_sum_fn:
        return None
    expected_17_keys = {
        "train_done_adapter.tar.zst",
        f"metrics_{sp.run_id}.json",
        paired_fn,
        "TRAIN_DONE.json",
        "train_manifest.json",
        "adapter_meta.json",
        "probe_trace.jsonl",
        "EVAL_DONE.json",
        "VERIFIED.json",
        obs1_sum_fn,
        obs2_sum_fn,
        *exp_raw_set,
    }
    if len(expected_17_keys) != 17 or set(imm_shas.keys()) != expected_17_keys:
        return None
    clean_shas: Dict[str, str] = {}
    for fn, exp_sha in sorted(imm_shas.items()):
        if (
            not isinstance(fn, str)
            or not fn
            or Path(fn).name != fn
            or fn.endswith(".tmp")
            or not isinstance(exp_sha, str)
            or len(exp_sha) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in exp_sha)
        ):
            return None
        clean_shas[fn] = exp_sha
    return imm_pref, clean_shas, paired_fn, expected_17_keys


def _expected_lora_alpha_for_spec(sp: ExperimentSpec) -> float:
    r = float(sp.lora_rank)
    if sp.scaling_rule == "fixed_alpha" or sp.parameterization == "fixed_alpha":
        return float(sp.ref_scaling) * float(sp.ref_rank)
    if sp.scaling_rule == "rslora" or sp.parameterization == "rslora":
        return float(sp.ref_scaling) * math.sqrt(r)
    return float(sp.ref_scaling) * r


def _is_valid_g2_dual_export_record(
    cmp_j: Any,
    m_j: Any,
    sp: ExperimentSpec,
    diag_dir: Path,
    *,
    runs_dir: Optional[Path] = None,
    res_dir: Optional[Path] = None,
    require_local_summaries: bool = True,
    require_hf_archived: bool = False,
) -> bool:
    """Strict shared validator for G2 dual-export comparison evidence before publication, recovery, or G4 consumption."""
    from neo_modern.orchestrator import (
        _expected_benchmarks_for_spec,
        _expected_core6_eval_hash_for_spec,
        _expected_eval_hash_for_spec,
        is_eval_completed,
        is_train_completed,
        validate_export_probe_gate_evidence,
    )

    if not isinstance(cmp_j, dict) or not isinstance(m_j, dict):
        return False
    if cmp_j.get("run_id") != sp.run_id:
        return False
    if cmp_j.get("spec_hash") != sp.spec_hash:
        return False
    exp_mb = forced_mb_for_wave3_spec(sp.run_id)
    exp_ga = 16 // exp_mb
    if cmp_j.get("forced_mb") is not None and cmp_j.get("forced_mb") != exp_mb:
        return False
    if cmp_j.get("obs1_export_mode") != "in_process_export" or cmp_j.get("obs2_export_mode") != "saved_bundle_remerge":
        return False
    src_w = str(cmp_j.get("source_weights_sha256") or "")
    tr_h = str(cmp_j.get("training_hash") or "")
    if len(src_w) != 64 or any(c not in "0123456789abcdefABCDEF" for c in src_w):
        return False
    expected_th = expected_training_hash_for_wave3_spec(sp)
    if tr_h != expected_th:
        return False
    if require_hf_archived:
        if validate_g2_immutable_manifest(sp, cmp_j) is None:
            return False
    tc = cmp_j.get("tensor_comparison")
    if not isinstance(tc, dict):
        return False
    raw_nt = tc.get("n_tensors")
    raw_mtc = tc.get("mismatched_tensor_count")
    raw_ez = tc.get("exact_zero_diff")
    raw_weq = tc.get("weights_sha256_equal")
    if (
        type(raw_nt) is not int
        or raw_nt <= 0
        or type(raw_mtc) is not int
        or raw_mtc < 0
        or raw_mtc > raw_nt
        or not isinstance(raw_ez, bool)
        or not isinstance(raw_weq, bool)
        or isinstance(tc.get("max_abs_diff"), bool)
    ):
        return False
    try:
        n_t = raw_nt
        m_diff = float(tc["max_abs_diff"])
        sha_a = str(tc.get("dir_a_weights_sha256") or "")
        sha_b = str(tc.get("dir_b_weights_sha256") or "")
    except Exception:
        return False
    if (
        n_t <= 0
        or (not math.isfinite(m_diff))
        or m_diff < 0.0
        or len(sha_a) != 64
        or len(sha_b) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in sha_a + sha_b)
    ):
        return False
    if raw_weq != (sha_a == sha_b):
        return False
    if (m_diff == 0.0) != (raw_mtc == 0):
        return False
    if raw_ez != (m_diff == 0.0 and raw_mtc == 0):
        return False
    if raw_ez != raw_weq:
        return False
    if "mismatched_keys_sample" in tc:
        mks = tc.get("mismatched_keys_sample")
        if not isinstance(mks, list) or len(mks) != min(16, raw_mtc):
            return False

    tm_p_gate: Optional[Path] = None
    pt_p_gate: Optional[Path] = None
    if runs_dir is not None:
        b_dir = runs_dir / sp.run_id
        w_p = b_dir / "adapter_weights.safetensors"
        am_p = b_dir / "adapter_meta.json"
        tm_p = b_dir / "train_manifest.json"
        td_p = b_dir / "TRAIN_DONE.json"
        pt_p = b_dir / "probe_trace.jsonl"
        if not (w_p.is_file() and am_p.is_file() and tm_p.is_file() and td_p.is_file() and pt_p.is_file()):
            return False
        if not is_train_completed(
            sp.run_id,
            runs_dir,
            expected_spec_hash=sp.spec_hash,
            require_steps_and_weights=True,
            expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            require_probe_trace=True,
        ):
            return False
        if res_dir is not None:
            if not is_eval_completed(
                sp.run_id,
                res_dir,
                runs_dir,
                expected_spec_hash=sp.spec_hash,
                expected_eval_hash=_expected_eval_hash_for_spec(sp),
                expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp),
                wise_ft_lambdas=sp.wise_ft_lambdas,
                expected_benchmarks=_expected_benchmarks_for_spec(sp, None),
                require_export_probe_gate=True,
                expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            ):
                return False
        try:
            if compute_model_dir_weights_sha256(w_p) != src_w:
                return False
            am_j = json.loads(am_p.read_text(encoding="utf-8"))
            tm_j = json.loads(tm_p.read_text(encoding="utf-8"))
            td_j = json.loads(td_p.read_text(encoding="utf-8"))
            if not (isinstance(am_j, dict) and isinstance(tm_j, dict) and isinstance(td_j, dict)):
                return False
            if td_j.get("status") not in ("train_completed", "completed") or td_j.get("run_id") != sp.run_id or tm_j.get("run_id") != sp.run_id:
                return False
            if (
                am_j.get("spec_hash") != sp.spec_hash
                or tm_j.get("spec_hash") != sp.spec_hash
                or ((td_j.get("provenance") or {}).get("spec_hash") not in (None, "", sp.spec_hash) and (td_j.get("provenance") or {}).get("spec_hash") != sp.spec_hash)
            ):
                return False
            if am_j.get("weights_sha256") != src_w or tm_j.get("weights_sha256") != src_w or td_j.get("weights_sha256") != src_w:
                return False
            if am_j.get("training_hash") != tr_h or tm_j.get("training_hash") != tr_h or td_j.get("training_hash") != tr_h:
                return False
            if (
                am_j.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
                or tm_j.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
                or td_j.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
            ):
                return False
            if tm_j.get("probe_sha256") != CANONICAL_QWEN3_PROBE_SHA256:
                return False
            if tm_j.get("completed_steps") != 625 or tm_j.get("target_steps") != 625 or td_j.get("completed_steps") != 625:
                return False
            tm_cfg = tm_j.get("config") or {}
            if am_j.get("student_model") != sp.student_model or tm_cfg.get("student_model") != sp.student_model:
                return False
            if sp.teacher_model and (
                (am_j.get("teacher_model") and am_j.get("teacher_model") != sp.teacher_model)
                or tm_cfg.get("teacher_model") != sp.teacher_model
            ):
                return False
            if tm_cfg.get("per_device_batch_size") != exp_mb or tm_cfg.get("grad_accum_steps") != exp_ga:
                return False
            # Bind actual adapter reconstruction inputs consumed by merge_saved_bundle_to_export_dir (train_kd.py:885-903)
            # and derive actual vs expected scaling strictly through resolve_scaling_spec (scaling.py:85-91)!
            from neo_modern.scaling import resolve_scaling_spec

            if am_j.get("is_lora") is not True:
                return False
            if am_j.get("parameterization") != sp.parameterization or tm_cfg.get("parameterization") != sp.parameterization:
                return False
            if am_j.get("scaling_rule") != sp.scaling_rule or tm_cfg.get("scaling_rule") != sp.scaling_rule:
                return False
            if (
                type(am_j.get("lora_rank")) is not int
                or am_j["lora_rank"] != int(sp.lora_rank)
                or int(tm_cfg.get("lora_rank", -1)) != int(sp.lora_rank)
            ):
                return False
            if "ref_rank" not in am_j or int(am_j["ref_rank"]) != int(sp.ref_rank):
                return False
            if "ref_rank" in tm_cfg and int(tm_cfg["ref_rank"]) != int(sp.ref_rank):
                return False
            if "ref_scaling" not in am_j or abs(float(am_j["ref_scaling"]) - float(sp.ref_scaling)) > 1e-9:
                return False
            if "ref_scaling" in tm_cfg and abs(float(tm_cfg["ref_scaling"]) - float(sp.ref_scaling)) > 1e-9:
                return False
            if am_j.get("init_lora_weights") != sp.init_lora_weights or tm_cfg.get("init_lora_weights") != sp.init_lora_weights:
                return False
            am_tmods = list(am_j["target_modules"]) if am_j.get("target_modules") is not None else None
            sp_tmods = list(sp.target_modules) if sp.target_modules is not None else None
            if am_tmods != sp_tmods:
                return False
            actual_sc = resolve_scaling_spec(
                am_j["parameterization"],
                am_j["scaling_rule"],
                lora_rank=int(am_j["lora_rank"]),
                ref_rank=int(am_j["ref_rank"]),
                ref_scaling=float(am_j["ref_scaling"]),
                init_lora_weights=am_j.get("init_lora_weights"),
                target_modules=am_j.get("target_modules"),
            )
            exp_sc = resolve_scaling_spec(
                sp.parameterization,
                sp.scaling_rule,
                lora_rank=int(sp.lora_rank),
                ref_rank=int(sp.ref_rank),
                ref_scaling=float(sp.ref_scaling),
                init_lora_weights=sp.init_lora_weights,
                target_modules=sp.target_modules,
            )
            if actual_sc is None or exp_sc is None:
                return False
            if abs(float(actual_sc.lora_alpha) - float(exp_sc.lora_alpha)) > 1e-6:
                return False
            if abs(float(actual_sc.expected_scaling) - float(exp_sc.expected_scaling)) > 1e-6:
                return False
            if am_j.get("lora_alpha") is not None and abs(float(am_j["lora_alpha"]) - float(exp_sc.lora_alpha)) > 1e-6:
                return False
            if am_j.get("scaling_s") is not None and abs(float(am_j["scaling_s"]) - float(exp_sc.expected_scaling)) > 1e-6:
                return False
            tm_amp = tm_j.get("amplitude_metrics")
            if not isinstance(tm_amp, dict) or "scaling_s" not in tm_amp or tm_amp["scaling_s"] is None:
                return False
            if not math.isfinite(float(tm_amp["scaling_s"])) or abs(float(tm_amp["scaling_s"]) - float(exp_sc.expected_scaling)) > 1e-6:
                return False
            if abs(float(tm_cfg.get("learning_rate", -1.0)) - float(sp.learning_rate)) > 1e-12:
                return False
            if tm_cfg.get("objective") != sp.objective or int(tm_cfg.get("seed", -1)) != int(sp.seed):
                return False
        except Exception:
            return False
        tm_p_gate = tm_p
        pt_p_gate = pt_p

    g1 = cmp_j.get("obs1_probe_gate")
    g2 = cmp_j.get("obs2_probe_gate")
    if not validate_export_probe_gate_evidence(
        g1,
        expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
        expected_completed_steps=625,
        train_manifest_path=tm_p_gate,
        probe_trace_path=pt_p_gate,
        expected_run_id=sp.run_id,
        expected_exported_weights_sha256=sha_a,
        expected_source_weights_sha256=src_w,
        expected_training_hash=tr_h,
    ):
        return False
    if not validate_export_probe_gate_evidence(
        g2,
        expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
        expected_completed_steps=625,
        train_manifest_path=tm_p_gate,
        probe_trace_path=pt_p_gate,
        expected_run_id=sp.run_id,
        expected_exported_weights_sha256=sha_b,
        expected_source_weights_sha256=src_w,
        expected_training_hash=tr_h,
    ):
        return False
    m_benches = m_j.get("benchmarks")
    if m_j.get("run_id") != sp.run_id or not isinstance(m_benches, dict):
        return False
    req_benches = _expected_benchmarks_for_spec(sp, None)
    for rb in req_benches:
        b_entry = m_benches.get(rb)
        if not isinstance(b_entry, dict):
            return False
        try:
            b_acc = float(b_entry["accuracy"])
        except Exception:
            return False
        if not math.isfinite(b_acc) or not (0.0 <= b_acc <= 1.0):
            return False
    m_prov = m_j.get("provenance") or {}
    m_sh = str(m_j.get("spec_hash") or m_prov.get("spec_hash") or "")
    if m_sh != sp.spec_hash:
        return False
    if m_prov.get("source_weights_sha256") != src_w or m_prov.get("training_hash") != tr_h:
        return False
    m_exp_w = str(m_j.get("weights_sha256") or m_prov.get("weights_sha256") or "")
    if not m_exp_w or m_exp_w != sha_a:
        return False
    if (m_j.get("export_path_mode") or m_prov.get("export_path_mode")) != "in_process_export":
        return False
    if not validate_export_probe_gate_evidence(
        m_prov.get("export_probe_consistency_gate") or m_j.get("export_probe_consistency_gate"),
        expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
        expected_completed_steps=625,
        train_manifest_path=tm_p_gate,
        probe_trace_path=pt_p_gate,
        expected_run_id=sp.run_id,
        expected_exported_weights_sha256=sha_a,
        expected_source_weights_sha256=src_w,
        expected_training_hash=tr_h,
    ):
        return False
    if require_local_summaries:
        s1_f = diag_dir / str(cmp_j.get("obs1_summary_file") or "")
        s2_f = diag_dir / str(cmp_j.get("obs2_summary_file") or "")
        if not (s1_f.is_file() and s2_f.is_file()):
            return False
        try:
            s1_j = json.loads(s1_f.read_text(encoding="utf-8"))
            s2_j = json.loads(s2_f.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not (isinstance(s1_j, dict) and isinstance(s2_j, dict)):
            return False
        if (
            s1_j.get("export_path_mode") != "in_process_export"
            or s2_j.get("export_path_mode") != "saved_bundle_remerge"
            or s1_j.get("bundle_weights_sha256") != src_w
            or s2_j.get("bundle_weights_sha256") != src_w
            or s1_j.get("training_hash") != tr_h
            or s2_j.get("training_hash") != tr_h
        ):
            return False
        s1_exp_w = str(s1_j.get("evaluated_export_weights_sha256") or "")
        s2_exp_w = str(s2_j.get("evaluated_export_weights_sha256") or "")
        if s1_exp_w != sha_a or s2_exp_w != sha_b:
            return False
        for s_obs in (s1_j, s2_j):
            tp = s_obs.get("training_provenance")
            if not isinstance(tp, dict):
                return False
            if tp.get("run_id") != sp.run_id or tp.get("spec_hash") != sp.spec_hash:
                return False
            if tp.get("completed_steps") != 625 or tp.get("target_steps") != 625:
                return False
            if tp.get("per_device_batch_size") != exp_mb or tp.get("grad_accum_steps") != exp_ga:
                return False
            if (
                tp.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
                or tp.get("probe_sha256") != CANONICAL_QWEN3_PROBE_SHA256
            ):
                return False
            ifaces_obs = s_obs.get("interfaces")
            if not isinstance(ifaces_obs, dict):
                return False
            for req_if in G2_REQUIRED_INTERFACES:
                if_dict = ifaces_obs.get(req_if)
                if not isinstance(if_dict, dict):
                    return False
                for req_bm, exp_n_items in (("math500", 500), ("gsm8k", 1319)):
                    bm_dict = if_dict.get(req_bm)
                    if not isinstance(bm_dict, dict):
                        return False
                    if type(bm_dict.get("n_items")) is not int or bm_dict["n_items"] != exp_n_items:
                        return False
                    try:
                        bm_acc = float(bm_dict["core6_fallback_acc"])
                    except Exception:
                        return False
                    if not math.isfinite(bm_acc) or not (0.0 <= bm_acc <= 1.0):
                        return False
        if not validate_export_probe_gate_evidence(
            s1_j.get("probe_consistency_gate"),
            expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            expected_completed_steps=625,
            train_manifest_path=tm_p_gate,
            probe_trace_path=pt_p_gate,
            expected_run_id=sp.run_id,
            expected_exported_weights_sha256=sha_a,
            expected_source_weights_sha256=src_w,
            expected_training_hash=tr_h,
        ):
            return False
        if not validate_export_probe_gate_evidence(
            s2_j.get("probe_consistency_gate"),
            expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            expected_completed_steps=625,
            train_manifest_path=tm_p_gate,
            probe_trace_path=pt_p_gate,
            expected_run_id=sp.run_id,
            expected_exported_weights_sha256=sha_b,
            expected_source_weights_sha256=src_w,
            expected_training_hash=tr_h,
        ):
            return False
        if cmp_j.get("obs1_probe_gate") != s1_j.get("probe_consistency_gate") or cmp_j.get("obs2_probe_gate") != s2_j.get("probe_consistency_gate"):
            return False
        s1_4shot_m = float(s1_j["interfaces"]["4shot_plain"]["math500"]["core6_fallback_acc"])
        s2_4shot_m = float(s2_j["interfaces"]["4shot_plain"]["math500"]["core6_fallback_acc"])
        c_obs1_m = cmp_j.get("obs1_4shot_math500_acc")
        c_obs2_m = cmp_j.get("obs2_4shot_math500_acc")
        if (
            isinstance(c_obs1_m, bool)
            or not isinstance(c_obs1_m, (int, float))
            or isinstance(c_obs2_m, bool)
            or not isinstance(c_obs2_m, (int, float))
            or not math.isfinite(float(c_obs1_m))
            or not math.isfinite(float(c_obs2_m))
            or abs(float(c_obs1_m) - s1_4shot_m) > 1e-9
            or abs(float(c_obs2_m) - s2_4shot_m) > 1e-9
        ):
            return False
        valid_raw = _resolve_valid_g2_raw_archives(diag_dir, sp.run_id, s1_summary=s1_j, s2_summary=s2_j)
        if valid_raw is None:
            return False
        rec_raw_files = cmp_j.get("raw_text_files")
        if not isinstance(rec_raw_files, list) or len(rec_raw_files) != 6 or set(str(x) for x in rec_raw_files) != {p.name for p in valid_raw}:
            return False
    return True


def _verify_and_record_g2_dual_export(
    sp: ExperimentSpec,
    *,
    runs_dir: Path,
    res_dir: Path,
    diag_dir: Path,
    pr_file: Path,
    live_inproc_export_dir: Path,
    env: Dict[str, str],
) -> Dict[str, Any]:
    """Verify exactly 1 `in_process_export` + 1 `saved_bundle_remerge` on identical G2 trained state + tensor comparison."""
    bdir = runs_dir / sp.run_id
    m_path = res_dir / f"metrics_{sp.run_id}.json"
    if not m_path.is_file() or not (bdir / "adapter_meta.json").is_file() or not (bdir / "train_manifest.json").is_file():
        raise RuntimeError(f"G2 Observation #1 missing metrics or bundle metadata for {sp.run_id}")

    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
    m_prov = m_obj.get("provenance") or {}
    obs1_mode = str(m_obj.get("export_path_mode") or m_prov.get("export_path_mode") or "")
    if obs1_mode != "in_process_export":
        raise RuntimeError(
            f"G2 Observation #1 for {sp.run_id} MUST be 'in_process_export', got {obs1_mode!r} (duplicate saved-bundle remerge rejected!)"
        )
    obs1_gate = m_prov.get("export_probe_consistency_gate")
    if not isinstance(obs1_gate, dict) or obs1_gate.get("passed") is not True:
        raise RuntimeError(f"G2 Observation #1 for {sp.run_id} missing passed export_probe_consistency_gate!")

    am_obj = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    src_w_sha = str(am_obj["weights_sha256"])
    tr_hash = str(am_obj["training_hash"])
    if m_prov.get("source_weights_sha256") != src_w_sha or m_prov.get("training_hash") != tr_hash:
        raise RuntimeError(
            f"G2 Observation #1 identity mismatch for {sp.run_id}: metrics=({m_prov.get('source_weights_sha256')}, {m_prov.get('training_hash')}) "
            f"vs bundle=({src_w_sha}, {tr_hash})"
        )
    if not live_inproc_export_dir.is_dir():
        raise RuntimeError(
            f"G2 live in_process_export directory {live_inproc_export_dir} missing before tensor comparison & raw text archival!"
        )

    remerged_dir = live_inproc_export_dir.parent / f"{sp.run_id}_remerged_check"
    try:
        # Archive full raw generation text on Observation #1 (`in_process_export` directory)
        obs1_forensic_cmd = [
            sys.executable,
            "-m",
            "neo_modern.tools.diag_math_forensics",
            "--label",
            f"{sp.run_id}_obs1_in_process_export",
            "--model_or_bundle",
            str(live_inproc_export_dir),
            "--provenance_dir",
            str(bdir),
            "--expected_source_weights_sha256",
            src_w_sha,
            "--expected_training_hash",
            tr_hash,
            "--expected_probe_sha256",
            CANONICAL_QWEN3_PROBE_SHA256,
            "--out_dir",
            str(diag_dir),
            "--probe_jsonl",
            str(pr_file),
            "--interfaces",
            "4shot_plain,0shot_template_only,chat_template",
            "--benchmarks",
            "math500,gsm8k",
            "--gpu_memory_utilization",
            os.environ.get("NEO_FORENSIC_VLLM_UTIL", "0.34"),
        ]
        subprocess.run(obs1_forensic_cmd, env=env, check=True)

        # Observation #2: Independent `saved_bundle_remerge` from saved FP32 adapter bundle + full raw text archival!
        obs2_forensic_cmd = [
            sys.executable,
            "-m",
            "neo_modern.tools.diag_math_forensics",
            "--label",
            f"{sp.run_id}_obs2_saved_bundle_remerge",
            "--model_or_bundle",
            str(bdir),
            "--is_bundle",
            "--remerged_export_out_dir",
            str(remerged_dir),
            "--expected_source_weights_sha256",
            src_w_sha,
            "--expected_training_hash",
            tr_hash,
            "--expected_probe_sha256",
            CANONICAL_QWEN3_PROBE_SHA256,
            "--out_dir",
            str(diag_dir),
            "--probe_jsonl",
            str(pr_file),
            "--interfaces",
            "4shot_plain,0shot_template_only,chat_template",
            "--benchmarks",
            "math500,gsm8k",
            "--gpu_memory_utilization",
            os.environ.get("NEO_FORENSIC_VLLM_UTIL", "0.34"),
        ]
        subprocess.run(obs2_forensic_cmd, env=env, check=True)

        s1 = json.loads((diag_dir / f"forensic_summary_{sp.run_id}_obs1_in_process_export.json").read_text(encoding="utf-8"))
        s2 = json.loads((diag_dir / f"forensic_summary_{sp.run_id}_obs2_saved_bundle_remerge.json").read_text(encoding="utf-8"))
        modes = {s1.get("export_path_mode"), s2.get("export_path_mode")}
        if modes != {"in_process_export", "saved_bundle_remerge"}:
            raise RuntimeError(f"G2 dual-export failed mode distinctness check for {sp.run_id}: got modes={modes}")
        if s1.get("bundle_weights_sha256") != src_w_sha or s2.get("bundle_weights_sha256") != src_w_sha:
            raise RuntimeError(f"G2 dual-export source_weights_sha256 mismatch across observations for {sp.run_id}!")
        if s1.get("training_hash") != tr_hash or s2.get("training_hash") != tr_hash:
            raise RuntimeError(f"G2 dual-export training_hash mismatch across observations for {sp.run_id}!")

        tensor_cmp = compare_exported_model_dirs(live_inproc_export_dir, remerged_dir)
        valid_raw_archives = _resolve_valid_g2_raw_archives(diag_dir, sp.run_id, s1_summary=s1, s2_summary=s2)
        if valid_raw_archives is None:
            raise RuntimeError(f"G2 dual-export for {sp.run_id} did not produce all 6 finalized raw generation archives!")

        hf_c_up = resolve_hf_sync_client(hf_sync=True)
        pair_record = {
            "run_id": sp.run_id,
            "spec_hash": sp.spec_hash,
            "forced_mb": forced_mb_for_wave3_spec(sp.run_id),
            "source_weights_sha256": src_w_sha,
            "training_hash": tr_hash,
            "obs1_export_mode": "in_process_export",
            "obs2_export_mode": "saved_bundle_remerge",
            "tensor_comparison": tensor_cmp,
            "obs1_probe_gate": s1.get("probe_consistency_gate"),
            "obs2_probe_gate": s2.get("probe_consistency_gate"),
            "obs1_4shot_math500_acc": ((s1.get("interfaces") or {}).get("4shot_plain") or {}).get("math500", {}).get("core6_fallback_acc"),
            "obs2_4shot_math500_acc": ((s2.get("interfaces") or {}).get("4shot_plain") or {}).get("math500", {}).get("core6_fallback_acc"),
            "obs1_summary_file": f"forensic_summary_{sp.run_id}_obs1_in_process_export.json",
            "obs2_summary_file": f"forensic_summary_{sp.run_id}_obs2_saved_bundle_remerge.json",
            "raw_text_files": [p.name for p in valid_raw_archives],
            "hf_archived": False,
        }
        if not _is_valid_g2_dual_export_record(
            pair_record,
            m_obj,
            sp,
            diag_dir,
            runs_dir=runs_dir,
            res_dir=res_dir,
            require_local_summaries=True,
            require_hf_archived=False,
        ):
            raise RuntimeError(f"G2 dual-export candidate for {sp.run_id} failed pre-publication canonical validation!")

        obs_artifacts = [
            diag_dir / f"forensic_summary_{sp.run_id}_obs1_in_process_export.json",
            diag_dir / f"forensic_summary_{sp.run_id}_obs2_saved_bundle_remerge.json",
            *valid_raw_archives,
        ]
        if not ((bdir / "EVAL_DONE.json").is_file() and (bdir / "VERIFIED.json").is_file()):
            raise RuntimeError(f"G2 dual-export for {sp.run_id} missing mandatory EVAL_DONE.json or VERIFIED.json in {bdir}!")
        sel_paired = _select_verified_paired_archive(bdir, res_dir, sp.run_id)
        if sel_paired is None:
            raise RuntimeError(
                f"G2 dual-export for {sp.run_id} missing verified paired archive matching VERIFIED.json in {res_dir}!"
            )
        verified_paired_p, verified_paired_sha = sel_paired
        pair_record["verified_paired_file"] = verified_paired_p.name
        pair_record["verified_paired_sha256"] = verified_paired_sha

        cmp_out = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.json"
        # Immutable attempt-scoped archival + mandatory revision-conditional CAS completion pointer!
        if hf_c_up.available:
            from neo_modern.orchestrator import _pack_bundle_tar_zst

            init_rev = hf_c_up.get_repo_revision()
            if not init_rev or not str(init_rev).strip():
                raise RuntimeError(
                    f"Refusing G2 publication for {sp.run_id}: Private HF revision SHA unavailable for mandatory CAS!"
                )
            init_rev = str(init_rev).strip()
            r_cmp_target = f"{hf_c_up.subdir}/forensics_wave3/{cmp_out.name}"
            if hf_c_up.file_exists(r_cmp_target, revision=init_rev, require_revision=True):
                _existing_cmp_tmp = diag_dir / f".existing_{cmp_out.name}.{os.getpid()}.tmp"
                try:
                    if not hf_c_up.download_file(r_cmp_target, _existing_cmp_tmp, revision=init_rev, require_revision=True):
                        raise RuntimeError(f"Failed downloading existing remote G2 comparison {r_cmp_target} at {init_rev}!")
                    _ex_cmp_j = json.loads(_existing_cmp_tmp.read_text(encoding="utf-8"))
                    if isinstance(_ex_cmp_j, dict) and _ex_cmp_j.get("source_weights_sha256") != src_w_sha:
                        raise RuntimeError(
                            f"Concurrent writer conflict on {r_cmp_target}: remote comparison already published with "
                            f"source_weights_sha256={_ex_cmp_j.get('source_weights_sha256')!r} != local {src_w_sha!r}!"
                        )
                finally:
                    _existing_cmp_tmp.unlink(missing_ok=True)

            attempt_id = (
                f"{src_w_sha[:16]}_{str(tensor_cmp['dir_a_weights_sha256'])[:12]}_"
                f"{str(tensor_cmp['dir_b_weights_sha256'])[:12]}_{os.urandom(6).hex()}"
            )
            imm_prefix = f"{hf_c_up.subdir}/forensics_wave3/g2_attempts/{sp.run_id}/{attempt_id}"
            imm_digests: Dict[str, str] = {}

            bund_tmp = bdir / f"_g2_verify_train_done_adapter_{os.getpid()}.tar.zst"
            try:
                _pack_bundle_tar_zst(
                    [
                        bdir / "adapter_meta.json",
                        bdir / "adapter_weights.safetensors",
                        bdir / "train_manifest.json",
                        bdir / "TRAIN_DONE.json",
                        bdir / "probe_trace.jsonl",
                    ],
                    bund_tmp,
                )
                bund_sha = compute_bytes_sha256(bund_tmp)
                if not hf_c_up.upload_file(
                    bund_tmp,
                    f"{imm_prefix}/train_done_adapter.tar.zst",
                    commit_message=f"neo_modern: immutable G2 bundle {sp.run_id} ({attempt_id[:16]})",
                ):
                    raise RuntimeError(f"Failed uploading immutable G2 adapter bundle for {sp.run_id} to Private HF!")
                imm_digests["train_done_adapter.tar.zst"] = bund_sha

                req_run_uploads = [
                    m_path,
                    verified_paired_p,
                    bdir / "TRAIN_DONE.json",
                    bdir / "train_manifest.json",
                    bdir / "adapter_meta.json",
                    bdir / "probe_trace.jsonl",
                    bdir / "EVAL_DONE.json",
                    bdir / "VERIFIED.json",
                ]
                for run_up_p in req_run_uploads:
                    if not run_up_p.is_file():
                        raise RuntimeError(f"Missing required G2 underlying run artifact before upload: {run_up_p}")
                    f_sha = compute_bytes_sha256(run_up_p)
                    if not hf_c_up.upload_file(
                        run_up_p,
                        f"{imm_prefix}/{run_up_p.name}",
                        commit_message=f"neo_modern: immutable G2 run artifact {sp.run_id}/{run_up_p.name}",
                    ):
                        raise RuntimeError(f"Failed archiving immutable G2 run artifact {run_up_p.name} to Private HF!")
                    imm_digests[run_up_p.name] = f_sha

                for up_p in obs_artifacts:
                    if not up_p.is_file():
                        raise RuntimeError(f"Missing expected G2 forensic artifact before upload: {up_p}")
                    f_sha = compute_bytes_sha256(up_p)
                    if not hf_c_up.upload_file(
                        up_p,
                        f"{imm_prefix}/{up_p.name}",
                        commit_message=f"neo_modern: immutable G2 forensic {up_p.name}",
                    ):
                        raise RuntimeError(f"Failed to archive immutable G2 forensic artifact {up_p.name} to Private HF!")
                    imm_digests[up_p.name] = f_sha

                pair_record["immutable_attempt_prefix"] = imm_prefix
                pair_record["immutable_artifacts_sha256"] = imm_digests
                pair_record["hf_archived"] = True

                tmp_c = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.{os.getpid()}.json.tmp"
                cmp_out.unlink(missing_ok=True)
                tmp_c.write_text(json.dumps(pair_record, indent=2, ensure_ascii=False), encoding="utf-8")
                try:
                    cas_committed = False
                    for _cas_try in range(3):
                        cur_rev = hf_c_up.get_repo_revision()
                        if not cur_rev or not str(cur_rev).strip():
                            raise RuntimeError(f"Missing Private HF revision SHA during CAS commit of {r_cmp_target}!")
                        cur_rev = str(cur_rev).strip()
                        if hf_c_up.file_exists(r_cmp_target, revision=cur_rev, require_revision=True):
                            _chk_tmp = diag_dir / f".cas_chk_{cmp_out.name}.{os.getpid()}.tmp"
                            try:
                                if not hf_c_up.download_file(r_cmp_target, _chk_tmp, revision=cur_rev, require_revision=True):
                                    raise RuntimeError(f"Failed reading existing {r_cmp_target} at pinned revision {cur_rev}!")
                                _chk_j = json.loads(_chk_tmp.read_text(encoding="utf-8"))
                            finally:
                                _chk_tmp.unlink(missing_ok=True)
                            if isinstance(_chk_j, dict) and _chk_j.get("immutable_attempt_prefix") == imm_prefix:
                                cas_committed = True
                                break
                            raise RuntimeError(
                                f"Concurrent G2 writer already committed authoritative {r_cmp_target} "
                                f"(winner={_chk_j.get('immutable_attempt_prefix')!r} != ours={imm_prefix!r}); aborting cleanly!"
                            )
                        if hf_c_up.upload_file(
                            tmp_c,
                            r_cmp_target,
                            commit_message=f"neo_modern: CAS commit G2 dual-export comparison {cmp_out.name}",
                            parent_commit=cur_rev,
                            require_cas=True,
                        ):
                            cas_committed = True
                            break
                    if not cas_committed:
                        # Final pinned lost-ack check
                        fin_rev = hf_c_up.get_repo_revision()
                        if fin_rev and str(fin_rev).strip() and hf_c_up.file_exists(
                            r_cmp_target, revision=str(fin_rev).strip(), require_revision=True
                        ):
                            _chk_tmp2 = diag_dir / f".cas_chk2_{cmp_out.name}.{os.getpid()}.tmp"
                            try:
                                if hf_c_up.download_file(
                                    r_cmp_target, _chk_tmp2, revision=str(fin_rev).strip(), require_revision=True
                                ):
                                    _chk_j2 = json.loads(_chk_tmp2.read_text(encoding="utf-8"))
                                    if isinstance(_chk_j2, dict) and _chk_j2.get("immutable_attempt_prefix") == imm_prefix:
                                        cas_committed = True
                            finally:
                                _chk_tmp2.unlink(missing_ok=True)
                    if not cas_committed:
                        raise RuntimeError(f"Failed mandatory CAS commit of G2 comparison pointer {r_cmp_target}!")

                    # Post-commit pinned readback verification of authoritative remote pointer
                    post_rev = hf_c_up.get_repo_revision()
                    if not post_rev or not str(post_rev).strip():
                        raise RuntimeError(f"Missing Private HF revision SHA during post-CAS readback of {r_cmp_target}!")
                    post_rev = str(post_rev).strip()
                    _post_tmp = diag_dir / f".post_cas_{cmp_out.name}.{os.getpid()}.tmp"
                    try:
                        if not hf_c_up.download_file(r_cmp_target, _post_tmp, revision=post_rev, require_revision=True):
                            raise RuntimeError(f"Post-CAS readback failed for {r_cmp_target} at {post_rev}!")
                        _post_j = json.loads(_post_tmp.read_text(encoding="utf-8"))
                        if not isinstance(_post_j, dict) or _post_j.get("immutable_attempt_prefix") != imm_prefix:
                            raise RuntimeError(
                                f"Post-CAS pointer mismatch on {r_cmp_target}: got {_post_j.get('immutable_attempt_prefix')!r} != {imm_prefix!r}"
                            )
                    finally:
                        _post_tmp.unlink(missing_ok=True)

                    # Only the CAS winner mirrors convenience paths under runs/{run_id} and forensics_wave3/
                    r_run_pref = f"{hf_c_up.subdir}/runs/{sp.run_id}"
                    hf_c_up.upload_file(
                        bund_tmp,
                        f"{r_run_pref}/train_done_adapter.tar.zst",
                        commit_message=f"neo_modern: mirror winning G2 bundle {sp.run_id}",
                    )
                    for run_up_p in req_run_uploads:
                        hf_c_up.upload_file(
                            run_up_p,
                            f"{r_run_pref}/{run_up_p.name}",
                            commit_message=f"neo_modern: mirror winning G2 {sp.run_id}/{run_up_p.name}",
                        )
                    for up_p in obs_artifacts:
                        hf_c_up.upload_file(
                            up_p,
                            f"{hf_c_up.subdir}/forensics_wave3/{up_p.name}",
                            commit_message=f"neo_modern: mirror winning G2 forensic {up_p.name}",
                        )
                    os.replace(str(tmp_c), str(cmp_out))
                finally:
                    tmp_c.unlink(missing_ok=True)
            finally:
                bund_tmp.unlink(missing_ok=True)
        else:
            tmp_c = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.{os.getpid()}.json.tmp"
            cmp_out.unlink(missing_ok=True)
            tmp_c.write_text(json.dumps(pair_record, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                os.replace(str(tmp_c), str(cmp_out))
            finally:
                tmp_c.unlink(missing_ok=True)
        return pair_record
    finally:
        shutil.rmtree(live_inproc_export_dir, ignore_errors=True)
        shutil.rmtree(remerged_dir, ignore_errors=True)


def _reconcile_remote_g2_artifacts(
    hf_c: Any,
    sp: ExperimentSpec,
    rc_doc: Dict[str, Any],
    *,
    diag_dir: Path,
    runs_dir: Path,
    res_dir: Path,
) -> None:
    """Authenticate and reconcile exact G2 filenames & SHA-256 digests from immutable attempt-scoped storage with crash-durable promotion."""
    diag_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    b_local = runs_dir / sp.run_id
    b_bak = runs_dir / f".prev_g2_promote_backup_{sp.run_id}"

    # Crash-durable startup recovery BEFORE creating b_local or deleting any backup directory:
    # If an earlier process died (e.g., SIGKILL) between os.replace(b_local, b_bak) and os.replace(st_bdir, b_local),
    # recover b_bak -> b_local immediately so resume_state.pt is NEVER stranded or wiped on same-PID retry!
    if b_bak.is_dir():
        if not b_local.exists():
            os.replace(str(b_bak), str(b_local))
        else:
            for _rescue_fn in ("resume_state.pt", "_prev_valid_local_resume_state.pt.bak", "retain_adapter.flag"):
                if (b_bak / _rescue_fn).is_file() and not (b_local / _rescue_fn).is_file():
                    shutil.copy2(str(b_bak / _rescue_fn), str(b_local / _rescue_fn))
            shutil.rmtree(b_bak, ignore_errors=True)
    b_local.mkdir(parents=True, exist_ok=True)

    exp_sub = getattr(hf_c, "subdir", None)
    validated_imm = validate_g2_immutable_manifest(sp, rc_doc, expected_subdir=exp_sub)
    if validated_imm is None:
        raise RuntimeError(
            f"Refusing non-immutable or malformed G2 recovery for {sp.run_id}: authoritative Wave-3 G2 records MUST carry "
            f"attempt-scoped `{exp_sub or '<subdir>'}/forensics_wave3/g2_attempts/{sp.run_id}/<attempt>` and exact 17-entry "
            f"64-hex `immutable_artifacts_sha256` (got prefix={rc_doc.get('immutable_attempt_prefix')!r})!"
        )
    imm_pref, imm_shas, paired_fn, expected_17_keys = validated_imm
    exp_src_w = str(rc_doc.get("source_weights_sha256") or "").strip()

    if True:
        # Always authenticate EVERY remote immutable artifact into an isolated staging tree (including cached retries!),
        # unpack train_done_adapter.tar.zst FIRST, restore sidecars AFTERWARDS, rewrite staged paired_file path if needed,
        # validate the complete staged evidence, and atomically promote!
        stage_root = runs_dir / f".g2_reconcile_stage_{sp.run_id}_{os.getpid()}"
        shutil.rmtree(stage_root, ignore_errors=True)
        st_runs = stage_root / "runs"
        st_bdir = st_runs / sp.run_id
        st_res = stage_root / "results"
        st_diag = stage_root / "diag"
        st_dl = stage_root / "downloads"
        for _sd in (st_bdir, st_res, st_diag, st_dl):
            _sd.mkdir(parents=True, exist_ok=True)
        try:
            for fn, exp_sha in sorted(imm_shas.items()):
                rem_f = f"{imm_pref}/{fn}"
                if not hf_c.file_exists(rem_f):
                    raise RuntimeError(f"Missing remote immutable G2 artifact {rem_f}!")
                dl_p = st_dl / fn
                if not hf_c.download_file(rem_f, dl_p) or (not dl_p.is_file()) or dl_p.stat().st_size <= 0:
                    raise RuntimeError(f"Failed downloading non-empty immutable G2 artifact {rem_f}!")
                if compute_bytes_sha256(dl_p) != exp_sha:
                    raise RuntimeError(f"SHA-256 digest mismatch on remote immutable G2 artifact {rem_f}!")

            # Step 1: Unpack training bundle FIRST so later sidecar restoration (EVAL_DONE.json, VERIFIED.json) is never overwritten/deleted!
            _unpack_bundle_tar_zst(st_dl / "train_done_adapter.tar.zst", st_bdir)
            st_w = st_bdir / "adapter_weights.safetensors"
            if not st_w.is_file() or (exp_src_w and compute_model_dir_weights_sha256(st_w) != exp_src_w):
                raise RuntimeError(f"Restored immutable G2 adapter_weights.safetensors missing or SHA-256 != {exp_src_w!r}!")

            # Step 2: Place all authenticated sidecars into their staged destinations AFTER bundle extraction!
            for fn in sorted(expected_17_keys - {"train_done_adapter.tar.zst"}):
                src_dl = st_dl / fn
                if fn.startswith(("metrics_", "paired_")):
                    shutil.copy2(src_dl, st_res / fn)
                elif fn.startswith(("forensic_summary_", "forensic_texts_")):
                    shutil.copy2(src_dl, st_diag / fn)
                else:
                    shutil.copy2(src_dl, st_bdir / fn)

            # Authenticate original producer VERIFIED.json receipts (metrics_sha256 & paired_sha256) BEFORE any cross-host path rebinding!
            st_mp = st_res / f"metrics_{sp.run_id}.json"
            st_pf = st_res / paired_fn
            st_vf = st_bdir / "VERIFIED.json"
            st_m_obj = json.loads(st_mp.read_text(encoding="utf-8"))
            st_vf_obj = json.loads(st_vf.read_text(encoding="utf-8"))
            orig_m_bytes = st_mp.read_bytes()
            orig_vf_bytes = st_vf.read_bytes()
            orig_m_sha = compute_bytes_sha256(st_mp)
            orig_pf_sha = compute_bytes_sha256(st_pf)
            if orig_m_sha != imm_shas[f"metrics_{sp.run_id}.json"] or orig_pf_sha != imm_shas[paired_fn]:
                raise RuntimeError(f"Staged G2 metrics/paired SHA-256 mismatch for {sp.run_id}!")
            if not isinstance(st_vf_obj, dict) or not isinstance(st_vf_obj.get("variants"), list):
                raise RuntimeError(f"Malformed immutable G2 VERIFIED.json for {sp.run_id}!")
            matched_orig_ve = [
                _ve for _ve in st_vf_obj["variants"] if isinstance(_ve, dict) and _ve.get("run_id") == sp.run_id
            ]
            if len(matched_orig_ve) != 1:
                raise RuntimeError(f"Immutable G2 VERIFIED.json missing exact variant entry for {sp.run_id}!")
            orig_ve = matched_orig_ve[0]
            if orig_ve.get("paired_sha256") != orig_pf_sha:
                raise RuntimeError(
                    f"Immutable G2 VERIFIED.json paired_sha256={orig_ve.get('paired_sha256')!r} != {orig_pf_sha!r} before path rebinding!"
                )
            orig_ve_msha = str(orig_ve.get("metrics_sha256") or "").strip()
            if len(orig_ve_msha) != 64 or orig_ve_msha != orig_m_sha:
                raise RuntimeError(
                    f"Immutable G2 VERIFIED.json missing or mismatched producer metrics_sha256={orig_ve_msha!r} != {orig_m_sha!r} before path rebinding!"
                )

            # Temporarily point staged copies at staged paths to validate complete staged tree
            st_m_check = dict(st_m_obj)
            st_m_check["paired_file"] = str(st_pf)
            st_mp.write_text(json.dumps(st_m_check, indent=2, ensure_ascii=False), encoding="utf-8")
            st_mp_sha_chk = compute_bytes_sha256(st_mp)
            st_vf_check = json.loads(orig_vf_bytes.decode("utf-8"))
            for _ve in st_vf_check["variants"]:
                if isinstance(_ve, dict) and _ve.get("run_id") == sp.run_id:
                    _ve["metrics_file"] = str(st_mp)
                    _ve["paired_file"] = str(st_pf)
                    _ve["metrics_sha256"] = st_mp_sha_chk
            st_vf.write_text(json.dumps(st_vf_check, indent=2, ensure_ascii=False), encoding="utf-8")
            if not _is_valid_g2_dual_export_record(
                rc_doc,
                st_m_check,
                sp,
                st_diag,
                runs_dir=st_runs,
                res_dir=st_res,
                require_local_summaries=True,
                require_hf_archived=True,
            ):
                raise RuntimeError(f"Staged immutable G2 restoration for {sp.run_id} failed strict canonical validation!")

            # Restore exact authenticated bytes (or rebind paths if restoring onto a different node directory layout)
            final_mp = res_dir / f"metrics_{sp.run_id}.json"
            final_pf = res_dir / paired_fn
            same_host_paths = (
                Path(str(st_m_obj.get("paired_file") or "")) == final_pf
                and Path(str(orig_ve.get("metrics_file") or "")) == final_mp
            )
            if same_host_paths:
                st_mp.write_bytes(orig_m_bytes)
                st_vf.write_bytes(orig_vf_bytes)
            else:
                st_m_final = dict(st_m_obj)
                st_m_final["paired_file"] = str(final_pf)
                st_mp.write_text(json.dumps(st_m_final, indent=2, ensure_ascii=False), encoding="utf-8")
                final_m_sha = compute_bytes_sha256(st_mp)
                st_vf_final = json.loads(orig_vf_bytes.decode("utf-8"))
                for _ve in (st_vf_final.get("variants") or []):
                    if isinstance(_ve, dict) and _ve.get("run_id") == sp.run_id:
                        _ve["metrics_file"] = str(final_mp)
                        _ve["paired_file"] = str(final_pf)
                        _ve["metrics_sha256"] = final_m_sha
                st_vf.write_text(json.dumps(st_vf_final, indent=2, ensure_ascii=False), encoding="utf-8")

            # Preserve any existing local recovery checkpoints across generation-level directory swap!
            for keep_ckpt_fn in ("resume_state.pt", "_prev_valid_local_resume_state.pt.bak", "retain_adapter.flag"):
                if (b_local / keep_ckpt_fn).is_file() and not (st_bdir / keep_ckpt_fn).exists():
                    shutil.copy2(str(b_local / keep_ckpt_fn), str(st_bdir / keep_ckpt_fn))

            # Durable PID-independent generation-level promotion:
            # b_bak was already drained at entry; never wipe b_bak unless b_local is intact!
            if b_bak.is_dir() and b_local.is_dir():
                for _rescue_fn in ("resume_state.pt", "_prev_valid_local_resume_state.pt.bak", "retain_adapter.flag"):
                    if (b_bak / _rescue_fn).is_file() and not (st_bdir / _rescue_fn).exists():
                        shutil.copy2(str(b_bak / _rescue_fn), str(st_bdir / _rescue_fn))
                shutil.rmtree(b_bak, ignore_errors=True)
            had_b_local = b_local.exists()
            res_baks: List[Tuple[Path, Optional[bytes]]] = []
            diag_baks: List[Tuple[Path, Optional[bytes]]] = []
            b_swapped = False
            try:
                for r_f in sorted(st_res.iterdir()):
                    if r_f.is_file():
                        tgt_r = res_dir / r_f.name
                        res_baks.append((tgt_r, tgt_r.read_bytes() if tgt_r.is_file() else None))
                for d_f in sorted(st_diag.iterdir()):
                    if d_f.is_file():
                        tgt_d = diag_dir / d_f.name
                        diag_baks.append((tgt_d, tgt_d.read_bytes() if tgt_d.is_file() else None))
                if had_b_local:
                    os.replace(str(b_local), str(b_bak))
                os.replace(str(st_bdir), str(b_local))
                b_swapped = True
                for r_f in sorted(st_res.iterdir()):
                    if r_f.is_file():
                        os.replace(str(r_f), str(res_dir / r_f.name))
                for d_f in sorted(st_diag.iterdir()):
                    if d_f.is_file():
                        os.replace(str(d_f), str(diag_dir / d_f.name))
                other_ext = ".jsonl.gz" if paired_fn.endswith(".jsonl.zst") else ".jsonl.zst"
                (res_dir / f"paired_{sp.run_id}{other_ext}").unlink(missing_ok=True)
            except Exception:
                # Roll back every partial change so b_local is NEVER left empty or missing resume_state.pt!
                if b_bak.exists():
                    if b_local.exists() and b_swapped:
                        shutil.rmtree(b_local, ignore_errors=True)
                    if not b_local.exists():
                        os.replace(str(b_bak), str(b_local))
                for tgt_p, old_b in [*res_baks, *diag_baks]:
                    try:
                        if old_b is None:
                            tgt_p.unlink(missing_ok=True)
                        else:
                            tgt_p.write_bytes(old_b)
                    except Exception:
                        pass
                raise
            finally:
                if b_swapped and b_local.is_dir() and b_bak.exists():
                    shutil.rmtree(b_bak, ignore_errors=True)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
        return
def run_wave3_phase(
    phase: str,
    work_root: Path,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    specs = build_wave3_specs()
    if phase == "LIST":
        return {
            "count": len(specs),
            "frozen_g4_rules": G4_FROZEN_DECISION_RULES,
            "nominal_gpu_hours": {
                "G1_gatekeeper_remerge": 0.9,
                "G2_2x2_dual_export_4train_8obs": 5.6,
                "G3_muA_3arms_core6": 3.9,
                "G4_5interface_cohort": 1.3,
                "core_G1_to_G4_subtotal": 11.7,
                "H3_optional_2x2_3arms": 3.8,
            },
            "specs": [
                {
                    "run_id": s.run_id,
                    "group": s.batch_group,
                    "forced_mb": forced_mb_for_wave3_spec(s.run_id),
                    "spec_hash": s.spec_hash,
                }
                for s in specs
            ],
        }
    if phase in ("G1", "G4"):
        return run_historical_forensic_phase(phase, work_root, dry_run=dry_run)

    group_map = {
        "G2": [s for s in specs if s.batch_group == "W3_G2"],
        "G3": [s for s in specs if s.batch_group == "W3_G3"],
        "H3": [s for s in specs if s.batch_group == "W3_H3"],
        "CORE_G2_G3": [s for s in specs if s.batch_group in ("W3_G2", "W3_G3")],
        "ALL_TRAIN": specs,
    }
    if phase not in group_map:
        raise ValueError(f"Unknown phase={phase!r}")

    prof = detect_hardware_profile(strict_arch_check=False) if not dry_run else None
    if prof is not None:
        validate_wave3_datacenter_hardware(prof, context_label=f"Wave-3 {phase}")

    selected = group_map[phase]
    runs_dir = work_root / "runs_wave3"
    res_dir = work_root / "results_wave3"
    data_dir = work_root / "data_cache"
    diag_dir = work_root / "forensics_wave3"
    runs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    executed = []
    for sp in selected:
        f_mb = forced_mb_for_wave3_spec(sp.run_id)
        ds_file = data_dir / f"{sp.dataset_tag}.jsonl"
        pr_file = data_dir / "qwen3_probe.jsonl"
        is_g2 = sp.batch_group == "W3_G2"
        use_saved_merge_in_orch = "0" if is_g2 else "1"

        cmd = [
            sys.executable,
            "-m",
            "neo_modern.orchestrator",
            "--manifest",
            "stage2",
            "--single_run_id",
            sp.run_id,
            "--tier",
            sp.tier,
            "--spec_json",
            json.dumps(asdict(sp)),
            "--dataset_jsonl",
            str(ds_file),
            "--probe_jsonl",
            str(pr_file),
            "--require_probe",
            "--output_root",
            str(runs_dir),
            "--results_dir",
            str(res_dir),
            "--save_every_steps",
            "100",
        ]
        if dry_run:
            executed.append(
                {
                    "run_id": sp.run_id,
                    "forced_mb": f_mb,
                    "orchestrator_export": "in_process_export" if is_g2 else "saved_bundle_remerge",
                    "dual_export_forensic_remerge": is_g2,
                    "cmd": cmd,
                }
            )
            continue

        if is_g2:
            cmp_done_p = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.json"
            m_done_p = res_dir / f"metrics_{sp.run_id}.json"
            b_local = runs_dir / sp.run_id
            hf_c = resolve_hf_sync_client(hf_sync=True)
            # First recover remote completed G2 dual-export evidence on a fresh node BEFORE resetting any local state!
            # Any failure downloading an existing remote comparison, metrics, summary, raw archive, or retained bundle MUST fail closed!
            remote_cmp_existed = False
            if hf_c.available:
                r_cmp_p = f"{hf_c.subdir}/forensics_wave3/{cmp_done_p.name}"
                if hf_c.file_exists(r_cmp_p):
                    remote_cmp_existed = True
                    _dl_cmp_tmp = diag_dir / f".remote_{cmp_done_p.name}.{os.getpid()}.tmp"
                    try:
                        if not hf_c.download_file(r_cmp_p, _dl_cmp_tmp):
                            raise RuntimeError(f"Remote G2 comparison {r_cmp_p} exists but download failed; failing closed!")
                        _rc_doc = json.loads(_dl_cmp_tmp.read_text(encoding="utf-8"))
                        if not isinstance(_rc_doc, dict):
                            raise RuntimeError(f"Corrupt remote G2 comparison JSON at {r_cmp_p}")
                        os.replace(str(_dl_cmp_tmp), str(cmp_done_p))
                    finally:
                        _dl_cmp_tmp.unlink(missing_ok=True)
                    _reconcile_remote_g2_artifacts(
                        hf_c,
                        sp,
                        _rc_doc,
                        diag_dir=diag_dir,
                        runs_dir=runs_dir,
                        res_dir=res_dir,
                    )

            if cmp_done_p.is_file() and m_done_p.is_file():
                try:
                    cmp_j = json.loads(cmp_done_p.read_text(encoding="utf-8"))
                    m_j = json.loads(m_done_p.read_text(encoding="utf-8"))
                except Exception as parse_exc:
                    if remote_cmp_existed:
                        raise RuntimeError(
                            f"Remote G2 comparison or metrics for {sp.run_id} failed JSON parsing after restoration: {parse_exc}"
                        ) from parse_exc
                    cmp_j, m_j = None, None
                remote_durable_ok = (not hf_c.available) or remote_cmp_existed
                if remote_durable_ok and _is_valid_g2_dual_export_record(
                    cmp_j,
                    m_j,
                    sp,
                    diag_dir,
                    runs_dir=runs_dir,
                    res_dir=res_dir,
                    require_local_summaries=True,
                    require_hf_archived=bool(hf_c.available),
                ):
                    executed.append({"run_id": sp.run_id, "forced_mb": f_mb, "status": "already_verified_dual_export"})
                    continue
                if remote_cmp_existed:
                    raise RuntimeError(
                        f"Restored remote G2 dual-export evidence for {sp.run_id} failed canonical validation (corrupt weights, null metrics, missing remote archive, or mismatched evidence); failing closed instead of wiping and retraining!"
                    )
            # CRITICAL P0-5 NON-DESTRUCTIVE RESTART INTEGRITY:
            # Clear ONLY local incomplete final markers (preserving 100-step encrypted recovery checkpoints AND preserving
            # any remote HF finals until durable replacement!) and set NEO_IGNORE_REMOTE_FINAL_BUNDLE_FOR_G2=1 so
            # Observation #1 is guaranteed to come from a live `in_process_export`!
            if b_local.exists():
                for fn in ("TRAIN_DONE.json", "EVAL_DONE.json", "VERIFIED.json", "adapter_meta.json", "adapter_weights.safetensors"):
                    (b_local / fn).unlink(missing_ok=True)
            m_done_p.unlink(missing_ok=True)
            cmp_done_p.unlink(missing_ok=True)

        env = dict(os.environ)
        env["NEO_FORCE_MB"] = str(f_mb)
        env["NEO_FORCE_SAVED_BUNDLE_MERGE"] = use_saved_merge_in_orch
        env["NEO_KEEP_MERGED_EXPORT"] = "1" if is_g2 else "0"
        env["NEO_IGNORE_REMOTE_FINAL_BUNDLE_FOR_G2"] = "1" if is_g2 else "0"
        env["NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT"] = "1"
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"Wave-3 spec {sp.run_id} failed with rc={rc}")

        if is_g2:
            assert prof is not None
            live_inproc_dir = Path(prof.merged_temp_root) / f"{sp.run_id}_merged"
            pair_rec = _verify_and_record_g2_dual_export(
                sp,
                runs_dir=runs_dir,
                res_dir=res_dir,
                diag_dir=diag_dir,
                pr_file=pr_file,
                live_inproc_export_dir=live_inproc_dir,
                env=env,
            )
            executed.append({"run_id": sp.run_id, "forced_mb": f_mb, "status": "ok", "dual_export": pair_rec})
        else:
            executed.append({"run_id": sp.run_id, "forced_mb": f_mb, "status": "ok"})

    if not dry_run and phase in ("G3", "H3"):
        from neo_modern.orchestrator import (
            _expected_benchmarks_for_spec,
            _expected_core6_eval_hash_for_spec,
            _expected_eval_hash_for_spec,
            is_run_completed,
        )

        arm_digests: Dict[str, Dict[str, Any]] = {}
        for sp_chk in selected:
            if not is_run_completed(
                sp_chk.run_id,
                res_dir,
                runs_dir,
                require_eval=True,
                expected_spec_hash=sp_chk.spec_hash,
                expected_eval_hash=_expected_eval_hash_for_spec(sp_chk),
                expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp_chk),
                wise_ft_lambdas=sp_chk.wise_ft_lambdas,
                expected_benchmarks=_expected_benchmarks_for_spec(sp_chk, None),
                require_export_probe_gate=True,
                expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            ):
                raise RuntimeError(f"Wave-3 {phase} child {sp_chk.run_id} failed strict completion check before summary publication!")
            mp_chk = res_dir / f"metrics_{sp_chk.run_id}.json"
            sel_p = _select_verified_paired_archive(runs_dir / sp_chk.run_id, res_dir, sp_chk.run_id)
            if sel_p is None:
                raise RuntimeError(f"Wave-3 {phase} child {sp_chk.run_id} missing verified paired archive!")
            pp_chk, pp_sha = sel_p
            vf_chk = runs_dir / sp_chk.run_id / "VERIFIED.json"
            m_doc_chk = json.loads(mp_chk.read_text(encoding="utf-8"))
            arm_digests[sp_chk.run_id] = {
                "spec_hash": sp_chk.spec_hash,
                "metrics_file": mp_chk.name,
                "metrics_sha256": compute_bytes_sha256(mp_chk),
                "paired_file": pp_chk.name,
                "paired_sha256": pp_sha,
                "verified_sha256": compute_bytes_sha256(vf_chk),
                "math500_acc": ((m_doc_chk.get("benchmarks") or {}).get("math500") or {}).get("accuracy"),
            }
        sum_fn = "w3_g3_counterbalanced_summary.json" if phase == "G3" else "w3_h3_1024_ablation_summary.json"
        sum_doc = {
            "phase": phase,
            "count": len(selected),
            "run_ids": [s.run_id for s in selected],
            "arms": arm_digests,
        }
        sum_p = diag_dir / sum_fn
        sum_tmp = diag_dir / f".{sum_fn}.tmp"
        sum_tmp.write_text(json.dumps(sum_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(sum_tmp), str(sum_p))
        hf_c_gh = resolve_hf_sync_client(hf_sync=True)
        if hf_c_gh.available:
            if not hf_c_gh.upload_file(
                sum_p,
                f"{hf_c_gh.subdir}/forensics_wave3/{sum_fn}",
                commit_message=f"neo_modern: archive Wave-3 {phase} {sum_fn}",
            ):
                raise RuntimeError(f"Failed archiving Wave-3 {phase} summary {sum_fn} to Private HF!")

    return {"phase": phase, "count": len(executed), "executed": executed}


def main() -> None:
    p = argparse.ArgumentParser(description="Wave-3 Decisive Verification Suite Runner")
    p.add_argument("--phase", default="LIST", choices=["LIST", "G1", "G2", "G3", "G4", "CORE_G2_G3", "H3", "ALL_TRAIN"])
    p.add_argument("--work_root", default="/root/neo_stage2")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()
    out = run_wave3_phase(args.phase, Path(args.work_root), dry_run=args.dry_run)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
