#!/usr/bin/env python3
"""Universal OOM-Safe Multi-GPU Secondary Companion Stream for Stage-2 Saturation.

Runs 1 companion `neo_modern.orchestrator` worker per physical GPU alongside Primary `stage2_packer`,
pushing per-GPU VRAM to 80%–92% and SM to 96%–100% across `2× H100 NVL`, `4× A100 80GB`, or `2× H200`
with per-run `fcntl.flock` coordination, adaptive vLLM memory, and 100-step Private HF checkpoint sync.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neo_modern.orchestrator import (
    _expected_benchmarks_for_spec,
    _expected_core6_eval_hash_for_spec,
    _expected_eval_hash_for_spec,
    is_run_completed,
    is_train_completed,
)
from neo_modern.stage2_packer import build_default_dataset_map
from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest

CLAIM_LOCK = threading.Lock()
INFLIGHT_SEC: set[str] = set()


def _gpu_free_gib(gpu_id: int) -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out) / 1024.0
    except Exception:
        return 40.0


def _gpu_total_gib(gpu_id: int) -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out) / 1024.0
    except Exception:
        return 80.0


def _gpu_has_heavy_single_stream_job(gpu_id: str, tot_g: float = 96.0, work_root: Optional[Path] = None) -> bool:
    """Return True if an exclusive heavy TRAINING job (Batch 2C `s2c_`, 4B Full-KD, or 1.7B Full/Dense-KD on <=88G) is active on `gpu_id`.
    Once `TRAIN_DONE.json` exists, the run is in lightweight vLLM evaluation (~35 GiB) and safe for secondary co-scheduling if free VRAM >= min_free_req.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False
    heavy_tags = [" s2c_", "4b_fullkd_", "4b_densekd_", "4b_skl_full"]
    if tot_g < 88.0:
        heavy_tags.extend(["1p7b_fullkd_", "1p7b_densekd_"])
    for p in proc_root.iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd_raw = (p / "cmdline").read_bytes()
            if b"neo_modern.orchestrator" not in cmd_raw:
                continue
            cmd_str = cmd_raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "--eval_only_dir" in cmd_str:
                continue
            if not any(tag in cmd_str for tag in heavy_tags):
                continue
            if work_root is not None and "--single_run_id " in cmd_str:
                rid_part = cmd_str.split("--single_run_id ", 1)[1].strip().split(" ", 1)[0].strip()
                if rid_part and (work_root / "runs_stage2" / rid_part / "TRAIN_DONE.json").is_file():
                    continue
            env_raw = (p / "environ").read_bytes().split(b"\x00")
            for kv in env_raw:
                if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                    vis = kv.split(b"=", 1)[1].decode("utf-8", errors="ignore").strip()
                    if vis == str(gpu_id):
                        return True
        except Exception:
            continue
    return False


def _build_candidates(work_root: Path, mode: str):
    cache = work_root / "data_cache"
    ds_map = build_default_dataset_map(
        str(cache / "qwen3_8b_10k.jsonl"),
        str(cache / "qwen3_probe.jsonl"),
        cache,
    )
    queue = []
    if mode in ("all_h200", "h200_no_q35"):
        # H200 140G: co-schedule 2D.1 4B-LoRA blind train alongside Primary 2C (~76G + ~36G = 112G/140G!), banking smallest ranks first
        uk_inflight = {"s2d1_qwen3_4b_skl_std_r8_lr2e-05_s42", "s2d1_qwen3_4b_skl_u1_r8_lr4e-05_s42"}
        for sp in sorted(build_stage2_manifest(batch_groups=["2D.1"]), key=lambda s: (1 if s.run_id in uk_inflight else 0, s.lora_rank, s.run_id)):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for grp in ("2B", "2A"):
            for sp in reversed(build_stage2_manifest(batch_groups=[grp])):
                if sp.parameterization != "full":
                    queue.append((sp, False, ds_map[sp.dataset_tag]))
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.2"])):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        ev_grps = ["2C", "2D.1", "2A", "2D.2"]
        if mode == "all_h200":
            for sp in reversed(build_stage2_manifest(batch_groups=["2D.3"])):
                if sp.parameterization != "full":
                    queue.append((sp, False, ds_map[sp.dataset_tag]))
            ev_grps.append("2D.3")
        for esp in build_stage2_eval_only_manifest(batch_groups=ev_grps):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "only_2d3":
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.3"])):
            if sp.parameterization != "full":
                queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2D.3"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "node_pro6000_2d1":
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.1"])):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2D.1"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "node_a100_2a_2b_2d2":
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.2"])):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for grp in ("2B", "2A"):
            for sp in reversed(build_stage2_manifest(batch_groups=[grp])):
                if sp.parameterization != "full":
                    queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2A", "2D.2"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode in ("h200_node", "pro6000_4x_2c_2b_2d1"):
        # Bank fast low/mid-rank 2D.1 4B-LoRA blind train runs first (resuming any rolling_mid_ckpt), then r=256 and 2B LoRA fallback
        uk_inflight = {"s2d1_qwen3_4b_skl_std_r8_lr2e-05_s42", "s2d1_qwen3_4b_skl_u1_r8_lr4e-05_s42"}
        for sp in sorted(build_stage2_manifest(batch_groups=["2D.1"]), key=lambda s: (1 if s.run_id in uk_inflight else 0, s.lora_rank, s.run_id)):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for sp in reversed(build_stage2_manifest(batch_groups=["2B"])):
            if sp.parameterization != "full":
                queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2C", "2D.1"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "pro6000_8x_main":
        # Drain 2D.1 LoRA blind train runs + reversed 2B/2A non-blind runs + pure HF base eval-only specs
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.1"])):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for grp in ("2B", "2A"):
            for sp in reversed(build_stage2_manifest(batch_groups=[grp])):
                if sp.parameterization != "full":
                    queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2A", "2C", "2D.1"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "pro6000_2x_arch":
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.2"])):
            if sp.parameterization != "full":
                queue.append((sp, True, ds_map[sp.dataset_tag]))
        for sp in reversed(build_stage2_manifest(batch_groups=["2D.3"])):
            if sp.parameterization != "full":
                queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2D.2", "2D.3"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "a100_2a_2d2":
        for sp in build_stage2_manifest(batch_groups=["2D.2"]):
            queue.append((sp, True, ds_map[sp.dataset_tag]))
        for sp in reversed(build_stage2_manifest(batch_groups=["2A"])):
            queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2A", "2D.2"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    elif mode == "a100_2b_2d3":
        for grp in ("2D.3", "2B"):
            for sp in reversed(build_stage2_manifest(batch_groups=[grp])):
                queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2D.3"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    else:
        for sp in build_stage2_manifest(batch_groups=["2D.2"]):
            queue.append((sp, True, ds_map[sp.dataset_tag]))
        for grp in ("2D.3", "2B", "2A"):
            for sp in reversed(build_stage2_manifest(batch_groups=[grp])):
                queue.append((sp, False, ds_map[sp.dataset_tag]))
        for esp in build_stage2_eval_only_manifest(batch_groups=["2A", "2D.2", "2D.3"]):
            if "/" in str(esp.eval_only_model_source or ""):
                queue.append((esp, False, (str(cache / "qwen3_8b_10k.jsonl"), None)))
    return queue


def _claim_next(work_root: Path, mode: str):
    runs_dir = work_root / "runs_stage2"
    res_dir = work_root / "results_stage2"
    skip_file = work_root / "SKIP_OFFLOADED_RUN_IDS.txt"
    offloaded_ids = (
        {ln.strip() for ln in skip_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
        if skip_file.is_file()
        else set()
    )
    with CLAIM_LOCK:
        for sp, train_only, (ds_p, pr_p) in _build_candidates(work_root, mode):
            rid = sp.run_id
            if rid in INFLIGHT_SEC or rid in offloaded_ids:
                continue
            if not Path(ds_p).is_file():
                continue
            rdir = runs_dir / rid
            exp_pr_sha = (
                hashlib.sha256(Path(pr_p).read_bytes()).hexdigest()
                if (pr_p and Path(pr_p).is_file())
                else "__MISSING_SUPPLIED_PROBE__"
            )
            if train_only:
                if is_train_completed(
                    rid,
                    runs_dir,
                    expected_spec_hash=sp.spec_hash,
                    require_steps_and_weights=True,
                    expected_probe_sha256=exp_pr_sha,
                    require_probe_trace=True,
                ):
                    continue
            else:
                if is_run_completed(
                    rid,
                    res_dir,
                    runs_dir,
                    require_eval=True,
                    expected_spec_hash=sp.spec_hash,
                    expected_eval_hash=_expected_eval_hash_for_spec(sp),
                    expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp),
                    wise_ft_lambdas=sp.wise_ft_lambdas,
                    expected_benchmarks=_expected_benchmarks_for_spec(sp, None),
                    eval_only_source=(sp.eval_only_model_source if sp.stage == "stage2_eval_only" else None),
                    require_export_probe_gate=bool(sp.stage != "stage2_eval_only"),
                    expected_probe_sha256=(exp_pr_sha if sp.stage != "stage2_eval_only" else None),
                ):
                    continue
            if rdir.exists() and not (rdir / ".secondary_stream.marker").exists():
                continue
            INFLIGHT_SEC.add(rid)
            return sp, train_only, ds_p, pr_p
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", default="/root/neo_stage2")
    ap.add_argument(
        "--mode",
        choices=[
            "all_h200",
            "h200_no_q35",
            "only_2d3",
            "pro6000_4x_2c_2b_2d1",
            "node_pro6000_2d1",
            "node_a100_2a_2b_2d2",
            "a100_node",
            "h200_node",
            "a100_2a_2d2",
            "a100_2b_2d3",
            "pro6000_8x_main",
            "pro6000_2x_arch",
        ],
        default="a100_node",
    )
    ap.add_argument("--enable_hf_sync", action="store_true")
    ap.add_argument("--num_gpus", type=int, default=0)
    ap.add_argument("--gpus", default="", help="Optional comma-separated physical GPU IDs (e.g. '1,2,3').")
    args = ap.parse_args()

    work_root = Path(args.work_root).resolve()
    runs_dir = work_root / "runs_stage2"
    res_dir = work_root / "results_stage2"
    done_json = work_root / "ALL_STAGE2_DONE.json"
    log_f = work_root / "logs" / "secondary_dual_stream.log"
    log_f.parent.mkdir(parents=True, exist_ok=True)

    sec_lock_f = open("/tmp/neo_secondary_daemon.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(sec_lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[secondary] Another secondary_dual_stream daemon holds /tmp/neo_secondary_daemon.lock; exiting.")
        return

    raw_vis_env = args.gpus.strip() or os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_vis_env:
        phys_gpus = [g.strip() for g in raw_vis_env.split(",") if g.strip()]
    elif args.num_gpus > 0:
        phys_gpus = [str(i) for i in range(args.num_gpus)]
    else:
        import torch

        phys_gpus = [str(i) for i in range(max(1, torch.cuda.device_count()))]

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        with log_f.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def worker(gpu_id: str) -> None:
        tot_g = _gpu_total_gib(int(gpu_id))
        min_free_req = 30.0 if args.mode in ("all_h200", "h200_no_q35", "h200_node", "pro6000_4x_2c_2b_2d1", "pro6000_8x_main", "node_pro6000_2d1") else 24.0
        log(f"[GPU-{gpu_id}] Secondary stream active (mode={args.mode}, total={tot_g:.1f}G, min_free={min_free_req}G)")
        while not done_json.is_file():
            Path("/tmp/neo_dual_stream_active.flag").write_text("active\n", encoding="utf-8")
            # Wait until Primary stage2_packer has actually started so we never interfere with initial corpus DP generation!
            out_ps = subprocess.check_output(["ps", "-eo", "args"], text=True, errors="ignore")
            if "neo_modern.stage2_packer" not in out_ps:
                time.sleep(8)
                continue
            if tot_g < 125.0:
                if _gpu_has_heavy_single_stream_job(str(gpu_id), tot_g, work_root):
                    time.sleep(12)
                    continue
                # Give Primary stage2_packer an 8s head-start on empty cards to claim any pending >=70G 2C/4B-Full job first!
                if _gpu_free_gib(int(gpu_id)) > (tot_g - 4.0):
                    time.sleep(8)
                    if _gpu_has_heavy_single_stream_job(str(gpu_id), tot_g, work_root):
                        time.sleep(12)
                        continue
            free_g = _gpu_free_gib(int(gpu_id))
            if free_g < min_free_req:
                time.sleep(12)
                continue
            claimed = _claim_next(work_root, args.mode)
            if claimed is None:
                time.sleep(20)
                continue
            sp, train_only, ds_p, pr_p = claimed
            rid = sp.run_id
            rdir = runs_dir / rid
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / ".secondary_stream.marker").write_text("1\n", encoding="utf-8")

            max_mb = "1" if ("4B" in sp.student_model and free_g < 40.0) else ("2" if ("4B" in sp.student_model or free_g < 36.0) else "4")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["TORCH_COMPILE_DISABLE"] = "1"
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["NEO_SECONDARY_STREAM"] = "1"
            env["NEO_SECONDARY_MAX_MB"] = max_mb
            env["NEO_NONBLOCK_SKIP_LOCKED"] = "1"
            env["NEO_EVAL_MAX_UTIL"] = "0.36"
            if args.enable_hf_sync:
                import importlib.util

                env.pop("HF_HUB_OFFLINE", None)
                env.setdefault("NEO_HF_SUBDIR", "llm_neo_stage2_2027")
                if importlib.util.find_spec("hf_transfer") is not None:
                    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
                else:
                    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
            else:
                env["HF_TOKEN"] = ""

            cmd = [
                sys.executable,
                "-m",
                "neo_modern.orchestrator",
                "--manifest",
                ("stage2_eval_only" if sp.stage == "stage2_eval_only" else "stage2"),
                "--single_run_id",
                rid,
                "--tier",
                sp.tier,
                "--spec_json",
                json.dumps(asdict(sp)),
                "--dataset_jsonl",
                ds_p,
                "--output_root",
                str(runs_dir),
                "--results_dir",
                str(res_dir),
                "--save_every_steps",
                "100",
                *([] if args.enable_hf_sync else ["--no_hf_sync"]),
            ]
            if pr_p and sp.stage != "stage2_eval_only":
                cmd.extend(["--probe_jsonl", pr_p, "--require_probe"])
            if train_only:
                cmd.append("--train_only_no_eval")

            log(f"[GPU-{gpu_id}] LAUNCH secondary {rid} (train_only={train_only}, max_mb={max_mb}, free={free_g:.1f}G)")
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
            el = round(time.time() - t0, 1)
            with CLAIM_LOCK:
                INFLIGHT_SEC.discard(rid)
            if proc.returncode == 0:
                log(f"[GPU-{gpu_id}] DONE secondary {rid} in {el}s")
            else:
                tail_err = (proc.stderr or proc.stdout or "")[-260:].strip()
                log(f"[GPU-{gpu_id}] WARN secondary {rid} rc={proc.returncode} after {el}s: {tail_err}")
                time.sleep(15)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in phys_gpus]
    for t in threads:
        t.start()
        time.sleep(1.5)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
