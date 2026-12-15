"""Wave-3 Post-Audit Decisive Verification & Deconfounding Suite (`G1 -> G2 -> G3 -> G4 -> H3`).

Hardened after `gpt-6.3-astra @ ultra` Round-1 Pre-Flight Audit (`17_astra_ultra_wave3_preflight_gate.md`):
  1. Uses canonical `ExperimentSpec.__post_init__` `spec_hash` (9/9+ round-trip verified).
  2. Exposes explicit `G1` (historical cohort saved-bundle re-merge + `probe/ce <= 0.01` gate),
     `G2` (4 clean datacenter training states x BOTH `in_process_export` AND `saved_bundle_remerge` = 8 observations),
     `G3` (3 `muA` scaling comparison arms at `r=64`, `mb=4`),
     `G4` (same-weight 5-interface comparison with frozen `>=10 pp` / `<=3 pp` overwrite decision rules),
     and `H3` (complete clean `mb=4` `standard`-EOS `2x2` trajectory x probability factorial, adding matched `self/self` arm `Z`).
  3. Enforces datacenter GPU allowlist (`>=75 GiB`, zero consumer `RTX 5090`), `--save_every_steps 100`,
     dataset identity validation, and budget-accurate GPU-hour accounting.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neo_modern.orchestrator import ExperimentSpec, _unpack_bundle_tar_zst, resolve_hf_sync_client

# Frozen G4 Overwrite Decision Thresholds (pre-registered before Wave-3 execution)
G4_FROZEN_DECISION_RULES = {
    "overwrite_supported_min_pp": 10.0,
    "overwrite_falsified_max_pp": 3.0,
    "metric": "strict_first_minus_last_pp",
    "interface_recovery_supported_min_pp": 15.0,
    "interface_recovery_falsified_max_pp": 5.0,
}

# Historical G1 / G4 Cohort Registry (verifies availability in local disk or Private HF before running!)
HISTORICAL_G1_G4_COHORT: Tuple[Dict[str, Any], ...] = (
    {
        "label": "hist_orig_qwen3_1p7b_base",
        "source": "Qwen/Qwen3-1.7B-Base",
        "is_bundle": False,
        "expected_source_weights_sha256": None,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_skl_r8_lr2e-05_s42",
        "run_id": "s2a_qwen3_1p7b_skl_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "65d967e0",  # prefix or full match when archived
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
        "run_id": "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": "e1e83d458a0dd31c294171be9c6f661f6b24b0987eee2d2ffea9401b8c82e4ee",
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r8_lr2e-05_s43",
        "run_id": "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s43",
        "is_bundle": True,
        "expected_source_weights_sha256": "cc6f0458f9c0d1e0",
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_seqkd_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": None,
        "in_g1": True,
        "in_g4": False,
    },
    {
        "label": "hist_s2a_pakd_align0_ce_only_r8_lr2e-05_s42",
        "run_id": "s2a_qwen3_1p7b_pakd_align0_ce_only_r8_lr2e-05_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": None,
        "in_g1": True,
        "in_g4": False,
    },
    {
        "label": "hist_s2a_pakd_align1_ce_only_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": None,
        "in_g1": True,
        "in_g4": True,
    },
    {
        "label": "hist_s2a_skl_r64_lr0p0002_s42",
        "run_id": "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42",
        "is_bundle": True,
        "expected_source_weights_sha256": None,
        "in_g1": False,
        "in_g4": True,
    },
)


def build_wave3_specs() -> List[ExperimentSpec]:
    """Return all Wave-3 training specs (`G2` 4 arms, `G3` 3 arms, `H3` 3 arms) with canonical `spec_hash`."""
    specs: List[ExperimentSpec] = []

    # G2: Clean-Hardware (A100/PRO6000/H200) LR x Micro-Batch 2x2 Deconfounding Matrix
    # Evaluates live in-process export FIRST, then re-evaluates saved-bundle re-merge in G2 dual-export check!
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

    # H3: Trajectory x Token-Logit Complete Matched 2x2 Factorial (reusing G2 (2e-5, mb=4) as 8B/8B cell,
    # adding Arm X [8B traj, 1.7B prob], Arm Y [1.7B traj, 8B prob], and matched Arm Z [1.7B traj, 1.7B prob, standard EOS, mb=4]!)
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
    stage2_runs_dir: Path,
    hf_sync: bool = True,
) -> Optional[Tuple[str, bool, Optional[str]]]:
    """Locate a historical model (HF repo or retained/vaulted Stage-2 bundle); skip gracefully if reaped."""
    if not entry.get("is_bundle"):
        return str(entry["source"]), False, None
    rid = str(entry["run_id"])
    bdir = stage2_runs_dir / rid
    if not (bdir / "adapter_meta.json").is_file() or not (bdir / "adapter_weights.safetensors").is_file():
        if hf_sync:
            hf = resolve_hf_sync_client(hf_sync=True)
            rem = f"{hf.subdir}/runs/{rid}/train_done_adapter.tar.zst"
            if hf.file_exists(rem):
                bdir.mkdir(parents=True, exist_ok=True)
                arc = bdir / "_hist_restore.tar.zst"
                if hf.download_file(rem, arc):
                    _unpack_bundle_tar_zst(arc, bdir)
                    arc.unlink(missing_ok=True)
    if not (bdir / "adapter_meta.json").is_file() or not (bdir / "adapter_weights.safetensors").is_file():
        return None
    meta = json.loads((bdir / "adapter_meta.json").read_text(encoding="utf-8"))
    w_sha = str(meta.get("weights_sha256") or "")
    exp_prefix = entry.get("expected_source_weights_sha256")
    full_exp: Optional[str] = None
    if exp_prefix:
        if not w_sha.startswith(str(exp_prefix)):
            raise RuntimeError(
                f"Historical bundle {rid} weights_sha256={w_sha} does not match expected prefix {exp_prefix}!"
            )
        full_exp = w_sha
    return str(bdir), True, full_exp


def run_historical_forensic_phase(
    phase: str,
    work_root: Path,
    *,
    dry_run: bool = False,
    hf_sync: bool = True,
) -> Dict[str, Any]:
    """Execute `G1` (4shot_plain saved-bundle re-merge check) or `G4` (5-interface diagnostic check)."""
    assert phase in ("G1", "G4")
    stage2_runs = work_root / "runs_stage2"
    diag_dir = work_root / f"forensics_wave3_{phase.lower()}"
    pr_file = work_root / "data_cache" / "qwen3_probe.jsonl"
    ifaces = "4shot_plain" if phase == "G1" else "4shot_plain,0shot_template_only,4shot_counterbalanced,0shot_cot_instruct,chat_template"
    key_flag = "in_g1" if phase == "G1" else "in_g4"

    scheduled = []
    skipped_reaped = []
    for entry in HISTORICAL_G1_G4_COHORT:
        if not entry.get(key_flag):
            continue
        if dry_run:
            scheduled.append({"label": entry["label"], "interfaces": ifaces})
            continue
        resolved = _resolve_historical_bundle(entry, stage2_runs, hf_sync=hf_sync)
        if resolved is None:
            skipped_reaped.append(entry["label"])
            continue
        src_path, is_b, full_exp_sha = resolved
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
        scheduled.append({"label": entry["label"], "source": src_path, "status": "ok"})
    return {
        "phase": phase,
        "frozen_decision_rules": G4_FROZEN_DECISION_RULES,
        "completed": scheduled,
        "skipped_reaped_bundles": skipped_reaped,
    }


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
        # CRITICAL G2 CAUSAL CONTROL:
        # For G2, Observation #1 runs via LIVE `in_process_export` (`NEO_FORCE_SAVED_BUNDLE_MERGE=0`) inside orchestrator,
        # and Observation #2 immediately reconstructs the independent `saved_bundle_remerge` via `diag_math_forensics`
        # on the exact same trained state (`4` trainings -> `8` dual-export observations + probe CE consistency gate on both!).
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

        env = dict(os.environ)
        env["NEO_FORCE_MB"] = str(f_mb)
        env["NEO_FORCE_SAVED_BUNDLE_MERGE"] = use_saved_merge_in_orch
        env["NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT"] = "1"
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"Wave-3 spec {sp.run_id} failed with rc={rc}")

        if is_g2:
            # Observation #2 on the identical G2 trained state: independent saved-bundle FP32->BF16 re-merge + full raw text!
            f_cmd = [
                sys.executable,
                "-m",
                "neo_modern.tools.diag_math_forensics",
                "--label",
                f"{sp.run_id}_saved_remerge",
                "--model_or_bundle",
                str(runs_dir / sp.run_id),
                "--is_bundle",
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
            subprocess.run(f_cmd, env=env, check=True)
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
