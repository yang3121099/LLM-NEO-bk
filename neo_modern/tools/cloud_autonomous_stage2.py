#!/usr/bin/env python3
"""100% Cloud-Autonomous, Mac-Offline-Resilient Stage-2 Master Driver for Nebius / Vast H200 Nodes.

Executes the entire Pre-Flight-Approved Stage-2 campaign (`102` train + `40` eval-only = `181` variants)
without requiring the user's Mac to stay online, enforcing cryptographic blind-freeze isolation on
`2D.1` (22 candidates) and `2D.2` (15 candidates), packaging lightweight (<2 MB/file, zero weights)
results onto persistent disk / optional Private GitHub vault branch, and executing `sudo shutdown -h now`
(`poweroff`) upon 100% verified completion so GPU compute burn drops to `$0.00/h` immediately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

EXPECTED_CORE6_HASH = "bc4005e786aa9e9668b0f8db3416c361da3bece898d346091b834e1a88471a18"
FORBIDDEN_WEIGHT_EXTS = (".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".tar.zst", ".tgz")
MAX_VAULT_FILE_BYTES = 2_000_000

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPILER_SCRIPT = Path(__file__).resolve().parent / "compile_master_results.py"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str, log_file: Path | None = None) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _run_step(
    label: str,
    cmd: Sequence[str],
    *,
    env: Dict[str, str],
    cwd: Path,
    log_file: Path,
    dry_run: bool = False,
) -> None:
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    _log(f"START [{label}]: {cmd_str}", log_file)
    if dry_run:
        _log(f"DRY-RUN OK [{label}]", log_file)
        return
    t0 = time.time()
    proc = subprocess.run(list(cmd), cwd=str(cwd), env=env)
    el = round(time.time() - t0, 1)
    if proc.returncode != 0:
        _log(f"FAILED [{label}] rc={proc.returncode} after {el}s", log_file)
        raise SystemExit(proc.returncode)
    _log(f"DONE [{label}] in {el}s", log_file)


def package_lightweight_vault(work_root: Path, bundle_path: Path, log_file: Path) -> Dict[str, object]:
    """Package ONLY <2 MB JSON/JSONL/ZST telemetry & paired records (ZERO weights) with SHA-256 manifest."""
    files_added: List[Dict[str, object]] = []
    for sub_name in ("results_stage2", "runs_stage2", "blind_freeze", "compiled_stage2"):
        sub = work_root / sub_name
        if not sub.exists():
            continue
        for fp in sorted(sub.rglob("*")):
            if not fp.is_file():
                continue
            low = fp.name.lower()
            if any(low.endswith(ext) for ext in FORBIDDEN_WEIGHT_EXTS):
                continue
            sz = fp.stat().st_size
            if sz <= 0 or sz >= MAX_VAULT_FILE_BYTES:
                continue
            if low.endswith((".json", ".jsonl", ".jsonl.zst", ".jsonl.gz", ".md", ".sha256")):
                rel = str(fp.relative_to(work_root))
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                files_added.append({"path": rel, "bytes": sz, "sha256": sha})

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "created_utc": _utc_now(),
        "core6_eval_hash": EXPECTED_CORE6_HASH,
        "file_count": len(files_added),
        "total_uncompressed_bytes": sum(int(x["bytes"]) for x in files_added),
        "files": files_added,
    }
    manifest_path = work_root / "STAGE2_VAULT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with tarfile.open(bundle_path, mode="w:gz") as tf:
        tf.add(str(manifest_path), arcname="STAGE2_VAULT_MANIFEST.json")
        for item in files_added:
            rel_p = str(item["path"])
            tf.add(str(work_root / rel_p), arcname=rel_p)

    bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    (bundle_path.parent / f"{bundle_path.name}.sha256").write_text(
        f"{bundle_sha}  {bundle_path.name}\n", encoding="utf-8"
    )
    _log(
        f"Packaged lightweight vault {bundle_path} ({bundle_path.stat().st_size} bytes, "
        f"{len(files_added)} files, zero weights, sha256={bundle_sha[:16]}...)",
        log_file,
    )
    return {"bundle": str(bundle_path), "bundle_bytes": bundle_path.stat().st_size, "sha256": bundle_sha, "files": len(files_added)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="100% Cloud-Autonomous Stage-2 Driver with Auto-Poweroff.")
    p.add_argument("--work_root", default="/var/tmp/llm_neo_stage2", help="Persistent disk working root.")
    p.add_argument(
        "--mode",
        choices=[
            "all_h200",
            "h200_no_q35",
            "only_2d3",
            "node_5090_2b_lora",
            "pro6000_4x_2c_2b_2d1",
            "node_h200_2c",
            "node_pro6000_2d1",
            "node_a100_2a_2b_2d2",
            "a100_node",
            "h200_node",
            "a100_2a_2d2",
            "a100_2b_2d3",
            "pro6000_8x_main",
            "pro6000_2x_arch",
        ],
        default="all_h200",
        help="all_h200 runs all 102+40 specs; h200_no_q35 + only_2d3 split FlashAttn venv vs Qwen3.5 venv>=5.0.",
    )
    p.add_argument("--dataset_jsonl", default=None, help="Path to qwen3_8b_10k.jsonl (auto-generated if missing).")
    p.add_argument("--probe_jsonl", default=None, help="Path to qwen3_probe.jsonl (auto-generated if missing).")
    p.add_argument("--auto_poweroff", action="store_true", help="Execute `sync && sudo shutdown -h now` on 100% verified completion.")
    p.add_argument("--enable_hf_sync", action="store_true", help="Enable Private HF 100-step checkpoint & verified result sync.")
    p.add_argument("--save_every_steps", type=int, default=100, help="Mid-run rolling checkpoint interval.")
    p.add_argument("--git_vault_branch", default="", help="Optional private git branch to push lightweight <25MB results archive before poweroff.")
    p.add_argument("--no_final_done_marker", action="store_true", help="Do not emit ALL_STAGE2_DONE.json yet (used when chaining h200_no_q35 -> only_2d3).")
    p.add_argument("--compile_all_at_end", action="store_true", help="Run full Stage-2 table compilation at end of this phase.")
    p.add_argument("--dry_run", action="store_true", help="Validate all phases and commands without launching GPU jobs.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    work_root = Path(args.work_root).resolve()
    data_dir = work_root / "data_cache"
    runs_dir = work_root / "runs_stage2"
    res_dir = work_root / "results_stage2"
    freeze_dir = work_root / "blind_freeze"
    compiled_dir = work_root / "compiled_stage2"
    log_file = work_root / "logs" / "cloud_autonomous_stage2.log"

    for d in (data_dir, runs_dir, res_dir, freeze_dir, compiled_dir, log_file.parent):
        d.mkdir(parents=True, exist_ok=True)

    ds_jsonl = Path(args.dataset_jsonl) if args.dataset_jsonl else (data_dir / "qwen3_8b_10k.jsonl")
    pr_jsonl = Path(args.probe_jsonl) if args.probe_jsonl else (data_dir / "qwen3_probe.jsonl")

    py = sys.executable
    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{REPO_ROOT}:{base_env.get('PYTHONPATH', '')}".rstrip(":")
    base_env["NEO_REPO_ROOT"] = str(REPO_ROOT)
    if not args.enable_hf_sync:
        base_env["HF_TOKEN"] = ""
    else:
        import importlib.util

        base_env.pop("HF_HUB_OFFLINE", None)
        base_env.setdefault("NEO_HF_SUBDIR", "llm_neo_stage2_2027")
        if importlib.util.find_spec("hf_transfer") is not None:
            base_env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        else:
            base_env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    # Phase 0: Strict On-Node Invariant & Core6 Hash Gate
    hash_check_py = (
        "from neo_modern.eval_harness import compute_core6_eval_protocol_hash; "
        f"h = compute_core6_eval_protocol_hash('P0_default'); "
        f"assert h == '{EXPECTED_CORE6_HASH}', f'Core6 hash mismatch: {{h}}'; "
        "print('CORE6_HASH_VERIFIED=' + h)"
    )
    _run_step("phase0_core6_hash", [py, "-c", hash_check_py], env=base_env, cwd=REPO_ROOT, log_file=log_file, dry_run=args.dry_run)
    pytest_env = {
        **base_env,
        "HF_HUB_OFFLINE": "1",
        "HF_TOKEN": "",
        "HUGGING_FACE_HUB_TOKEN": "",
        "NEO_ALLOW_94G_FOR_130G_SPECS": "0",
        "NEO_HF_SUBDIR": "llm_neo_2027",
    }
    first_vis = str(base_env.get("CUDA_VISIBLE_DEVICES", "")).split(",")[0].strip()
    if first_vis:
        pytest_env["CUDA_VISIBLE_DEVICES"] = first_vis
    else:
        pytest_env.pop("CUDA_VISIBLE_DEVICES", None)
    _run_step(
        "phase0_pytest_65",
        [py, "-m", "pytest", "-q", str(REPO_ROOT / "neo_modern" / "tests" / "test_invariants.py")],
        env=pytest_env,
        cwd=REPO_ROOT,
        log_file=log_file,
        dry_run=args.dry_run,
    )

    # Phase 0.5: Prepare all required trajectories, probes & benchmark dataset caches upfront (online public pull, HF_TOKEN="")
    if not args.dry_run:
        bench_warm_py = (
            "from neo_modern.data_pipeline import load_benchmark_suites_from_hf; "
            "s = load_benchmark_suites_from_hf(names=['mmlu','arc_challenge','gsm8k','math500','humaneval_plus','mbpp_plus']); "
            "print('BENCHMARKS_CACHED:', {k: len(v) for k, v in s.items()})"
        )
        _run_step("phase05a_cache_6_benchmarks", [py, "-c", bench_warm_py], env=base_env, cwd=REPO_ROOT, log_file=log_file, dry_run=False)

        if not ds_jsonl.is_file() or not pr_jsonl.is_file():
            _run_step(
                "phase05b_prepare_qwen3_10k",
                [
                    py, "-m", "neo_modern.data_pipeline",
                    "--mode", "teacher",
                    "--model", "Qwen/Qwen3-8B",
                    "--output_path", str(data_dir),
                    "--dataset_tag", "qwen3_8b_10k",
                    "--probe_tag", "qwen3_probe",
                    "--train_out_jsonl", str(ds_jsonl),
                    "--probe_out_jsonl", str(pr_jsonl),
                    "--expected_count", "10000",
                    "--seed", "42",
                ],
                env=base_env,
                cwd=REPO_ROOT,
                log_file=log_file,
                dry_run=False,
            )

        if args.mode in ("all_h200", "h200_no_q35", "a100_node", "a100_2a_2d2", "pro6000_8x_main", "node_a100_2a_2b_2d2"):
            self_ds = data_dir / "self_kd_orig_1p7b_10k.jsonl"
            if not self_ds.is_file():
                _run_step(
                    "phase05c_prepare_self_kd_10k",
                    [
                        py, "-m", "neo_modern.data_pipeline",
                        "--mode", "self_kd",
                        "--model", "Qwen/Qwen3-1.7B-Base",
                        "--output_path", str(self_ds),
                        "--source_train_jsonl", str(ds_jsonl),
                        "--dataset_tag", "self_kd_orig_1p7b_10k",
                        "--expected_count", "10000",
                        "--seed", "42",
                    ],
                    env=base_env,
                    cwd=REPO_ROOT,
                    log_file=log_file,
                    dry_run=False,
                )
        if args.mode in ("all_h200", "h200_no_q35", "a100_node", "a100_2a_2d2", "pro6000_2x_arch", "node_a100_2a_2b_2d2"):
            olmo_ds = data_dir / "olmo2_7b_10k.jsonl"
            olmo_pr = data_dir / "olmo2_probe.jsonl"
            if not olmo_ds.is_file() or not olmo_pr.is_file():
                _run_step(
                    "phase05d_prepare_olmo2_10k",
                    [
                        py, "-m", "neo_modern.data_pipeline",
                        "--mode", "teacher",
                        "--model", "allenai/OLMo-2-1124-7B-Instruct",
                        "--output_path", str(data_dir),
                        "--dataset_tag", "olmo2_7b_10k",
                        "--probe_tag", "olmo2_probe",
                        "--train_out_jsonl", str(olmo_ds),
                        "--probe_out_jsonl", str(olmo_pr),
                        "--expected_count", "10000",
                        "--seed", "42",
                    ],
                    env=base_env,
                    cwd=REPO_ROOT,
                    log_file=log_file,
                    dry_run=False,
                )
        if args.mode in ("all_h200", "only_2d3", "a100_node", "a100_2b_2d3", "pro6000_2x_arch"):
            q35_ds = data_dir / "qwen35_9b_10k.jsonl"
            q35_pr = data_dir / "qwen35_probe.jsonl"
            if not q35_ds.is_file() or not q35_pr.is_file():
                _run_step(
                    "phase05e_prepare_qwen35_10k",
                    [
                        py, "-m", "neo_modern.data_pipeline",
                        "--mode", "teacher",
                        "--model", "Qwen/Qwen3.5-9B",
                        "--output_path", str(data_dir),
                        "--dataset_tag", "qwen35_9b_10k",
                        "--probe_tag", "qwen35_probe",
                        "--train_out_jsonl", str(q35_ds),
                        "--probe_out_jsonl", str(q35_pr),
                        "--expected_count", "10000",
                        "--seed", "42",
                    ],
                    env=base_env,
                    cwd=REPO_ROOT,
                    log_file=log_file,
                    dry_run=False,
                )

        if args.mode == "node_h200_2c":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
            ]
            ev_warm_groups = ["2C"]
        elif args.mode == "node_5090_2b_lora":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
            ]
            ev_warm_groups = []
        elif args.mode == "node_pro6000_2d1":
            warm_models = [
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
            ]
            ev_warm_groups = ["2D.1"]
        elif args.mode == "node_a100_2a_2b_2d2":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "unsloth/Llama-3.2-1B",
            ]
            ev_warm_groups = ["2A", "2D.2"]
        elif args.mode == "pro6000_4x_2c_2b_2d1":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
            ]
            ev_warm_groups = ["2C", "2D.1"]
        elif args.mode == "pro6000_8x_main":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
                "unsloth/Llama-3.2-1B",
            ]
            ev_warm_groups = ["2A", "2C", "2D.1"]
        elif args.mode == "pro6000_2x_arch":
            warm_models = [
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
            ]
            ev_warm_groups = ["2D.2", "2D.3"]
        elif args.mode == "a100_2a_2d2":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "unsloth/Llama-3.2-1B",
            ]
            ev_warm_groups = ["2A", "2D.2"]
        elif args.mode == "a100_2b_2d3":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
            ]
            ev_warm_groups = ["2D.3"]
        elif args.mode == "h200_no_q35":
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "unsloth/Llama-3.2-1B",
            ]
            ev_warm_groups = ["2C", "2D.1", "2A", "2D.2"]
        elif args.mode == "only_2d3":
            warm_models = [
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
            ]
            ev_warm_groups = ["2D.3"]
        elif args.mode in ("all_h200", "a100_node"):
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
                "unsloth/Llama-3.2-1B",
            ]
            ev_warm_groups = ["2A", "2D.2", "2D.3"] if args.mode == "a100_node" else None
        else:
            warm_models = [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3-8B",
            ]
            ev_warm_groups = ["2C", "2D.1"]
        # Verify/warm student & teacher HF snapshots into local cache
        from neo_modern.stage2_specs import build_stage2_eval_only_manifest
        if ev_warm_groups != []:
            for esp in build_stage2_eval_only_manifest(batch_groups=ev_warm_groups):
                src = getattr(esp, "eval_only_model_source", None)
                if src and "/" in src and src not in warm_models:
                    warm_models.append(src)
        warm_py = (
            "import concurrent.futures, os; os.environ['HF_TOKEN']=''; os.environ.pop('HUGGING_FACE_HUB_TOKEN', None); "
            "from huggingface_hub import snapshot_download; "
            f"models = {warm_models!r}; "
            "dl = lambda m: (m, snapshot_download(repo_id=m, ignore_patterns=['*.gguf','*.msgpack','*.h5'], max_workers=8)); "
            "ex = concurrent.futures.ThreadPoolExecutor(max_workers=4); "
            "[print('CACHED_MODEL:', m, p, flush=True) for m, p in ex.map(dl, models)]; ex.shutdown(wait=True)"
        )
        _run_step("phase05f_cache_hf_models", [py, "-c", warm_py], env=base_env, cwd=REPO_ROOT, log_file=log_file, dry_run=False)

    non_blind_regex = ""
    if args.mode == "all_h200":
        non_blind_groups = "2C,2B,2A,2D.3"
        blind_list = [("2D.1", "s2d1_", "22"), ("2D.2", "s2d2_", "15")]
        eval_only_groups = "2C,2D.1,2A,2D.2,2D.3"
    elif args.mode == "h200_no_q35":
        non_blind_groups = "2C,2B,2A"
        blind_list = [("2D.1", "s2d1_", "22"), ("2D.2", "s2d2_", "15")]
        eval_only_groups = "2C,2D.1,2A,2D.2"
    elif args.mode == "only_2d3":
        non_blind_groups = "2D.3"
        blind_list = []
        eval_only_groups = "2D.3"
    elif args.mode == "node_5090_2b_lora":
        non_blind_groups = "2B"
        non_blind_regex = r"^s2b_qwen3_1p7b_(skl_lowlr|skl_full623|u1|u05)_"
        blind_list = []
        eval_only_groups = ""
    elif args.mode == "pro6000_4x_2c_2b_2d1":
        non_blind_groups = "2C,2B"
        blind_list = [("2D.1", "s2d1_", "22")]
        eval_only_groups = "2C,2D.1"
    elif args.mode == "node_h200_2c":
        non_blind_groups = "2C"
        blind_list = []
        eval_only_groups = "2C"
    elif args.mode == "node_pro6000_2d1":
        non_blind_groups = ""
        blind_list = [("2D.1", "s2d1_", "22")]
        eval_only_groups = "2D.1"
    elif args.mode == "node_a100_2a_2b_2d2":
        non_blind_groups = "2A,2B"
        blind_list = [("2D.2", "s2d2_", "15")]
        eval_only_groups = "2A,2D.2"
    elif args.mode == "pro6000_8x_main":
        non_blind_groups = "2A,2B,2C"
        blind_list = [("2D.1", "s2d1_", "22")]
        eval_only_groups = "2A,2C,2D.1"
    elif args.mode == "pro6000_2x_arch":
        non_blind_groups = "2D.3"
        blind_list = [("2D.2", "s2d2_", "15")]
        eval_only_groups = "2D.2,2D.3"
    elif args.mode == "a100_node":
        non_blind_groups = "2A,2B,2D.3"
        blind_list = [("2D.2", "s2d2_", "15")]
        eval_only_groups = "2A,2D.2,2D.3"
    elif args.mode == "a100_2a_2d2":
        non_blind_groups = "2A"
        blind_list = [("2D.2", "s2d2_", "15")]
        eval_only_groups = "2A,2D.2"
    elif args.mode == "a100_2b_2d3":
        non_blind_groups = "2B,2D.3"
        blind_list = []
        eval_only_groups = "2D.3"
    else:
        non_blind_groups = "2C"
        blind_list = [("2D.1", "s2d1_", "22")]
        eval_only_groups = "2C,2D.1"

    common_packer = [
        py, "-m", "neo_modern.stage2_packer",
        "--dataset_jsonl", str(ds_jsonl),
        "--probe_jsonl", str(pr_jsonl),
        "--output_root", str(runs_dir),
        "--results_dir", str(res_dir),
        "--save_every_steps", str(args.save_every_steps),
        *([] if args.enable_hf_sync else ["--no_hf_sync"]),
    ]
    if args.dry_run:
        common_packer.append("--dry_run")
        common_packer.append("--no_strict_arch_check")

    # Phase 1A: Non-blind batches in a single barrier-free work-stealing queue (no multi-GPU wait between 2C and 2B!)
    if non_blind_groups:
        p1a_cmd = [*common_packer, "--manifest", "stage2", "--batch_groups", non_blind_groups, "--prepare_family_assets_if_missing"]
        if non_blind_regex:
            p1a_cmd.extend(["--run_id_regex", non_blind_regex])
        _run_step(
            f"phase1a_train_eval_{non_blind_groups.replace(',', '_')}",
            p1a_cmd,
            env=base_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=False if args.dry_run else False,
        )

    # Lock offline mode once public model/dataset caches & family trajectories are staged (unless Private HF sync is active)
    offline_env = ({**base_env, "HF_HUB_OFFLINE": "1"} if (not args.dry_run and not args.enable_hf_sync) else base_env)

    # Phase 1B -> Phase 2 -> Phase 3: Strict 3-Stage Blind Isolation per blind batch (`2D.1`, `2D.2`)
    freeze_files: List[Tuple[str, Path, str]] = []
    for grp, prefix, exp_n in blind_list:
        f_json = freeze_dir / f"frozen_blind_{grp.lower().replace('.', '')}.json"
        freeze_files.append((grp, f_json, exp_n))
        # Fail-closed pre-train contamination check: refuse to launch blind training if any prior eval/partial outcome exists
        if not args.dry_run:
            prior_blind_evals: List[str] = []
            for p_hit in (
                *list(work_root.rglob(f"metrics_{prefix}*.json")),
                *list(work_root.rglob(f"paired_{prefix}*.jsonl*")),
                *list(work_root.rglob(f"*{prefix}*partial*.json")),
            ):
                prior_blind_evals.append(str(p_hit))
            for mk_hit in (*list(work_root.rglob("EVAL_DONE.json")), *list(work_root.rglob("VERIFIED.json"))):
                if mk_hit.parent.name.startswith(prefix):
                    prior_blind_evals.append(str(mk_hit))
            if prior_blind_evals:
                raise RuntimeError(
                    f"Blind contamination guard ({grp}): refusing Phase 1B --train_only_no_eval because prior evaluation/partial outcomes "
                    f"already exist and must NEVER be erased before blind freezing: {prior_blind_evals[:5]}"
                )
        # Stage 1: Train ONLY (zero final benchmark evaluation!)
        _run_step(
            f"phase1b_blind_train_only_{grp}",
            [*common_packer, "--manifest", "stage2", "--batch_groups", grp, "--train_only_no_eval"],
            env=offline_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=False,
        )
        # Stage 2: Cryptographic On-Node Blind Freeze (locks SHA-256 + 9/9 training fields BEFORE any eval!)
        _run_step(
            f"phase2_blind_freeze_{grp}",
            [
                py, str(COMPILER_SCRIPT),
                "--stage2_root", str(work_root),
                "--freeze_blind_rankings", str(f_json),
                "--batch_prefix", prefix,
                "--expected_candidates", exp_n,
            ],
            env=offline_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=args.dry_run,
        )
        if not args.dry_run and f_json.is_file():
            f_sha = hashlib.sha256(f_json.read_bytes()).hexdigest()
            (freeze_dir / f"{f_json.name}.sha256").write_text(f"{f_sha}  {f_json.name}\n", encoding="utf-8")
            _log(f"FROZEN BLIND RANKING {grp}: {f_json} external_sha256={f_sha}", log_file)

        # Stage 3: Unlock Pending Evaluation strictly gated by `--require_blind_freeze_json`
        _run_step(
            f"phase3_blind_eval_unlock_{grp}",
            [
                *common_packer,
                "--manifest", "stage2",
                "--batch_groups", grp,
                "--eval_pending_only",
                "--require_blind_freeze_json", str(f_json),
            ],
            env=offline_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=args.dry_run,
        )

    # Phase 3B: Pure Evaluation Suite (`stage2_eval_only`: Orig/Teacher 7-bench + 32 P0..P3 code units)
    if eval_only_groups:
        _run_step(
            f"phase3b_eval_only_{eval_only_groups}",
            [
                py, "-m", "neo_modern.orchestrator",
                "--manifest", "stage2_eval_only",
                "--batch_groups", eval_only_groups,
                "--output_root", str(runs_dir),
                "--results_dir", str(res_dir),
                *([] if args.enable_hf_sync else ["--no_hf_sync"]),
                *(["--dry_run", "--no_strict_arch_check"] if args.dry_run else []),
            ],
            env=base_env,  # allows pulling Orig/Teacher public HF repos if not yet cached
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=False,
        )

    # Phase 4: On-Node Deterministic Statistical Compilation, Blind Regret@k Scoring & Lightweight Vault Packaging
    if args.mode == "all_h200" or args.compile_all_at_end:
        _run_step(
            "phase4a_compile_stage2_tables",
            [
                py, str(COMPILER_SCRIPT),
                "--stage2_root", str(work_root),
                "--mode", "stage2",
                "--out_dir", str(compiled_dir),
                "--num_bootstrap", "20000",
            ],
            env=offline_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=args.dry_run,
        )
    for grp, f_json, exp_n in freeze_files:
        _run_step(
            f"phase4b_score_blind_{grp}",
            [
                py, str(COMPILER_SCRIPT),
                "--stage2_root", str(work_root),
                "--score_blind_rankings", str(f_json),
                "--expected_candidates", exp_n,
                "--out_dir", str(compiled_dir),
            ],
            env=offline_env,
            cwd=REPO_ROOT,
            log_file=log_file,
            dry_run=args.dry_run,
        )

    if args.dry_run:
        _log("ALL CLOUD-AUTONOMOUS STAGE-2 PHASES DRY-RUN PASSED!", log_file)
        return

    if args.no_final_done_marker:
        (work_root / f"PHASE_DONE_{args.mode}.json").write_text(
            json.dumps({"status": "PHASE_DONE", "mode": args.mode, "completed_utc": _utc_now()}, indent=2),
            encoding="utf-8",
        )
        _log(f"Phase {args.mode} completed (--no_final_done_marker set; chaining next phase).", log_file)
        return

    vault_info = package_lightweight_vault(work_root, work_root / "stage2_lightweight_vault.tar.gz", log_file)
    done_marker = {
        "status": "ALL_STAGE2_DONE",
        "mode": args.mode,
        "completed_utc": _utc_now(),
        "core6_eval_hash": EXPECTED_CORE6_HASH,
        "vault": vault_info,
    }
    (work_root / "ALL_STAGE2_DONE.json").write_text(json.dumps(done_marker, indent=2), encoding="utf-8")
    subprocess.run(["sync"], check=False)

    if args.git_vault_branch:
        _log(f"Attempting optional lightweight vault push to branch {args.git_vault_branch}...", log_file)
        # Never fatal so poweroff always proceeds cleanly
        subprocess.run(
            [
                "bash", "-c",
                f"cd {shlex.quote(str(REPO_ROOT))} && "
                f"git checkout -B {shlex.quote(args.git_vault_branch)} && "
                f"mkdir -p cloud_vault_stage2 && "
                f"cp {shlex.quote(str(work_root / 'stage2_lightweight_vault.tar.gz'))} "
                f"{shlex.quote(str(work_root / 'stage2_lightweight_vault.tar.gz.sha256'))} "
                f"{shlex.quote(str(work_root / 'ALL_STAGE2_DONE.json'))} cloud_vault_stage2/ && "
                f"git add -f cloud_vault_stage2/ && "
                f"git -c user.name='neo-cloud-bot' -c user.email='neo@cloud.local' commit -m 'vault(stage2): autonomous completion lightweight archive' && "
                f"git push -f origin {shlex.quote(args.git_vault_branch)}"
            ],
            check=False,
        )

    if args.auto_poweroff:
        _log("ALL_STAGE2_DONE verified! Executing `sync && sudo shutdown -h now` to drop GPU burn to $0.00/h...", log_file)
        subprocess.run(["sync"], check=False)
        subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)


if __name__ == "__main__":
    main()
