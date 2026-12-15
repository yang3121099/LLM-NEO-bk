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
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neo_modern.orchestrator import (
    ExperimentSpec,
    _unpack_bundle_tar_zst,
    detect_hardware_profile,
    resolve_hf_sync_client,
    validate_wave3_datacenter_hardware,
)
from neo_modern.tools.diag_math_forensics import compare_exported_model_dirs

CANONICAL_QWEN3_PROBE_SHA256 = "e1d7ccb2723d2ef8c5ebfe7e885ce370af5c1c193db86345772fce219ad891a5"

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
        else "4shot_plain,0shot_template_only,4shot_counterbalanced,0shot_cot_instruct,chat_template"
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
            if not cmp_p_g4.is_file() and hf_c_g4.available:
                g2_diag_dir.mkdir(parents=True, exist_ok=True)
                r_cmp = f"{hf_c_g4.subdir}/forensics_wave3/g2_dual_export_comparison_{gs.run_id}.json"
                if hf_c_g4.file_exists(r_cmp):
                    hf_c_g4.download_file(r_cmp, cmp_p_g4)
            if not m_p_g4.is_file() and hf_c_g4.available:
                g2_res_dir.mkdir(parents=True, exist_ok=True)
                r_mp = f"{hf_c_g4.subdir}/runs/{gs.run_id}/metrics_{gs.run_id}.json"
                if hf_c_g4.file_exists(r_mp):
                    hf_c_g4.download_file(r_mp, m_p_g4)
            if not cmp_p_g4.is_file():
                raise RuntimeError(
                    f"G4 retained bundle {gs.run_id} lacks verified G2 dual-export comparison record {cmp_p_g4}; refusing self-attested evaluation!"
                )
            cmp_doc_g4 = json.loads(cmp_p_g4.read_text(encoding="utf-8"))
            m_doc_g4 = json.loads(m_p_g4.read_text(encoding="utf-8")) if m_p_g4.is_file() else None
            if not _is_valid_g2_dual_export_record(
                cmp_doc_g4,
                m_doc_g4,
                gs,
                g2_diag_dir,
                require_local_summaries=False,
                require_hf_archived=False,
            ):
                raise RuntimeError(f"G4 retained bundle {gs.run_id} has incomplete or invalid G2 dual-export record!")
            exp_g2_w = str(cmp_doc_g4["source_weights_sha256"])
            exp_g2_th = str(cmp_doc_g4["training_hash"])
            if (
                str(g_meta.get("weights_sha256") or "") != exp_g2_w
                or str(g_man.get("weights_sha256") or "") != exp_g2_w
                or str(g_meta.get("training_hash") or "") != exp_g2_th
                or str(g_man.get("training_hash") or "") != exp_g2_th
            ):
                raise RuntimeError(
                    f"G4 retained bundle {gs.run_id} hash mismatch vs verified G2 comparison record: "
                    f"bundle=({g_meta.get('weights_sha256')}, {g_meta.get('training_hash')}) vs g2=({exp_g2_w}, {exp_g2_th})"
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

    return {
        "phase": phase,
        "frozen_decision_rules": G4_FROZEN_DECISION_RULES,
        "evaluated_bundle_count": evaluated_bundle_count,
        "completed": scheduled,
        "skipped_reaped_bundles": skipped_reaped,
    }


def _is_valid_g2_dual_export_record(
    cmp_j: Any,
    m_j: Optional[Dict[str, Any]],
    sp: ExperimentSpec,
    diag_dir: Path,
    *,
    require_local_summaries: bool = True,
    require_hf_archived: bool = False,
) -> bool:
    """Strict validator for G2 dual-export comparison evidence before reuse or G4 consumption."""
    from neo_modern.orchestrator import validate_export_probe_gate_evidence

    if not isinstance(cmp_j, dict):
        return False
    if cmp_j.get("run_id") != sp.run_id:
        return False
    if cmp_j.get("spec_hash") and cmp_j.get("spec_hash") != sp.spec_hash:
        return False
    if cmp_j.get("obs1_export_mode") != "in_process_export" or cmp_j.get("obs2_export_mode") != "saved_bundle_remerge":
        return False
    src_w = str(cmp_j.get("source_weights_sha256") or "")
    tr_h = str(cmp_j.get("training_hash") or "")
    if len(src_w) != 64 or any(c not in "0123456789abcdefABCDEF" for c in src_w):
        return False
    if len(tr_h) < 16 or any(c not in "0123456789abcdefABCDEF" for c in tr_h):
        return False
    if require_hf_archived and cmp_j.get("hf_archived") is not True:
        return False
    tc = cmp_j.get("tensor_comparison")
    if not isinstance(tc, dict):
        return False
    try:
        n_t = int(tc.get("n_tensors") or 0)
        m_diff = float(tc["max_abs_diff"])
        sha_a = str(tc.get("dir_a_weights_sha256") or "")
        sha_b = str(tc.get("dir_b_weights_sha256") or "")
    except Exception:
        return False
    if n_t <= 0 or (not math.isfinite(m_diff)) or m_diff < 0.0 or len(sha_a) != 64 or len(sha_b) != 64:
        return False
    if not validate_export_probe_gate_evidence(
        cmp_j.get("obs1_probe_gate"),
        expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
    ):
        return False
    if not validate_export_probe_gate_evidence(
        cmp_j.get("obs2_probe_gate"),
        expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
    ):
        return False
    if m_j is not None:
        if not isinstance(m_j, dict) or m_j.get("run_id") != sp.run_id or not m_j.get("benchmarks"):
            return False
        m_prov = m_j.get("provenance") or {}
        if m_prov.get("source_weights_sha256") != src_w or m_prov.get("training_hash") != tr_h:
            return False
        if (m_j.get("export_path_mode") or m_prov.get("export_path_mode")) != "in_process_export":
            return False
        if not validate_export_probe_gate_evidence(
            m_prov.get("export_probe_consistency_gate") or m_j.get("export_probe_consistency_gate"),
            expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
        ):
            return False
    if require_local_summaries:
        s1_f = diag_dir / str(cmp_j.get("obs1_summary_file") or "")
        s2_f = diag_dir / str(cmp_j.get("obs2_summary_file") or "")
        if not (s1_f.is_file() and s2_f.is_file()):
            return False
        raw_obs1 = list(diag_dir.glob(f"forensic_texts_{sp.run_id}_obs1_in_process_export_*.jsonl.*"))
        raw_obs2 = list(diag_dir.glob(f"forensic_texts_{sp.run_id}_obs2_saved_bundle_remerge_*.jsonl.*"))
        if not raw_obs1 or not raw_obs2:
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
        hf_c_up = resolve_hf_sync_client(hf_sync=True)
        obs_artifacts = [
            diag_dir / f"forensic_summary_{sp.run_id}_obs1_in_process_export.json",
            diag_dir / f"forensic_summary_{sp.run_id}_obs2_saved_bundle_remerge.json",
            *sorted(diag_dir.glob(f"forensic_texts_{sp.run_id}_obs*.jsonl.*")),
        ]
        # Upload all summary JSONs and raw generation archives FIRST before writing/publishing the completion comparison record!
        if hf_c_up.available:
            for up_p in obs_artifacts:
                if not up_p.is_file():
                    raise RuntimeError(f"Missing expected G2 forensic artifact before upload: {up_p}")
                ok = hf_c_up.upload_file(
                    up_p,
                    f"{hf_c_up.subdir}/forensics_wave3/{up_p.name}",
                    commit_message=f"neo_modern: archive G2 dual-export forensic {up_p.name}",
                )
                if not ok:
                    raise RuntimeError(f"Failed to archive G2 forensic artifact {up_p.name} to Private HF!")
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
            "raw_text_files": [p.name for p in sorted(diag_dir.glob(f"forensic_texts_{sp.run_id}_obs*.jsonl.*"))],
            "hf_archived": bool(hf_c_up.available),
        }
        cmp_out = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.json"
        tmp_c = diag_dir / f"g2_dual_export_comparison_{sp.run_id}.json.tmp"
        tmp_c.write_text(json.dumps(pair_record, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_c), str(cmp_out))
        if hf_c_up.available:
            ok_cmp = hf_c_up.upload_file(
                cmp_out,
                f"{hf_c_up.subdir}/forensics_wave3/{cmp_out.name}",
                commit_message=f"neo_modern: archive G2 dual-export comparison {cmp_out.name}",
            )
            if not ok_cmp:
                cmp_out.unlink(missing_ok=True)
                raise RuntimeError(f"Failed to archive G2 comparison record {cmp_out.name} to Private HF!")
        return pair_record
    finally:
        shutil.rmtree(live_inproc_export_dir, ignore_errors=True)
        shutil.rmtree(remerged_dir, ignore_errors=True)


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
            hf_c = resolve_hf_sync_client(hf_sync=True)
            # First recover remote completed G2 dual-export evidence on a fresh node BEFORE resetting any state!
            if hf_c.available and (not cmp_done_p.is_file() or not m_done_p.is_file()):
                r_cmp_p = f"{hf_c.subdir}/forensics_wave3/{cmp_done_p.name}"
                r_m_p = f"{hf_c.subdir}/runs/{sp.run_id}/metrics_{sp.run_id}.json"
                if hf_c.file_exists(r_cmp_p) and hf_c.file_exists(r_m_p):
                    if not cmp_done_p.is_file() and not hf_c.download_file(r_cmp_p, cmp_done_p):
                        raise RuntimeError(f"Remote G2 comparison {r_cmp_p} exists but download failed; refusing destructive reset!")
                    if not m_done_p.is_file() and not hf_c.download_file(r_m_p, m_done_p):
                        raise RuntimeError(f"Remote G2 metrics {r_m_p} exists but download failed; refusing destructive reset!")
                    try:
                        _rc_doc = json.loads(cmp_done_p.read_text(encoding="utf-8"))
                        for _fn in [
                            str(_rc_doc.get("obs1_summary_file") or ""),
                            str(_rc_doc.get("obs2_summary_file") or ""),
                            *[str(x) for x in (_rc_doc.get("raw_text_files") or [])],
                        ]:
                            if _fn and not (diag_dir / _fn).is_file():
                                _rf = f"{hf_c.subdir}/forensics_wave3/{_fn}"
                                if hf_c.file_exists(_rf):
                                    hf_c.download_file(_rf, diag_dir / _fn)
                    except Exception:
                        pass
                    # Also restore retained adapter bundle for subsequent G4 if missing locally
                    b_loc_restore = runs_dir / sp.run_id
                    r_bund = f"{hf_c.subdir}/runs/{sp.run_id}/train_done_adapter.tar.zst"
                    if not (b_loc_restore / "adapter_weights.safetensors").is_file() and hf_c.file_exists(r_bund):
                        b_loc_restore.mkdir(parents=True, exist_ok=True)
                        _tar_tmp = b_loc_restore / "train_done_adapter.tar.zst"
                        if hf_c.download_file(r_bund, _tar_tmp):
                            from neo_modern.orchestrator import _unpack_bundle_tar_zst

                            _unpack_bundle_tar_zst(_tar_tmp, b_loc_restore)
                            _tar_tmp.unlink(missing_ok=True)

            if cmp_done_p.is_file() and m_done_p.is_file():
                try:
                    cmp_j = json.loads(cmp_done_p.read_text(encoding="utf-8"))
                    m_j = json.loads(m_done_p.read_text(encoding="utf-8"))
                except Exception:
                    cmp_j, m_j = None, None
                if _is_valid_g2_dual_export_record(
                    cmp_j,
                    m_j,
                    sp,
                    diag_dir,
                    require_local_summaries=True,
                    require_hf_archived=bool(hf_c.available),
                ):
                    executed.append({"run_id": sp.run_id, "forced_mb": f_mb, "status": "already_verified_dual_export"})
                    continue
            # CRITICAL P0-5 RESTART INTEGRITY:
            # If a previous interrupted run left `TRAIN_DONE.json` or `adapter_meta.json` WITHOUT completing both
            # the live `in_process_export` observation AND the dual-export comparison, reset the local/remote final
            # bundle (while preserving the step-600 encrypted recovery checkpoint!) so Observation #1 is GUARANTEED to come
            # from a live `in_process_export` rather than silently substituting a second `saved_bundle_remerge`!
            b_local = runs_dir / sp.run_id
            if b_local.exists():
                for fn in ("TRAIN_DONE.json", "EVAL_DONE.json", "VERIFIED.json", "adapter_meta.json", "adapter_weights.safetensors"):
                    (b_local / fn).unlink(missing_ok=True)
            m_done_p.unlink(missing_ok=True)
            cmp_done_p.unlink(missing_ok=True)
            if hf_c.available:
                for r_stale in (
                    f"{hf_c.subdir}/runs/{sp.run_id}/train_done_adapter.tar.zst",
                    f"{hf_c.subdir}/runs/{sp.run_id}/metrics_{sp.run_id}.json",
                    f"{hf_c.subdir}/runs/{sp.run_id}/EVAL_DONE.json",
                    f"{hf_c.subdir}/runs/{sp.run_id}/VERIFIED.json",
                ):
                    if hf_c.file_exists(r_stale):
                        hf_c.delete_file(r_stale, commit_message=f"neo_modern: reset incomplete G2 dual-export {sp.run_id}")

        env = dict(os.environ)
        env["NEO_FORCE_MB"] = str(f_mb)
        env["NEO_FORCE_SAVED_BUNDLE_MERGE"] = use_saved_merge_in_orch
        env["NEO_KEEP_MERGED_EXPORT"] = "1" if is_g2 else "0"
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
