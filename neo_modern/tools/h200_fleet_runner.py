#!/usr/bin/env python3
"""
Clean H200 NVL (143.8 GiB, ECC=0) Multi-Stream Saturation Runner
================================================================
- Strictly binds ONLY to assigned physical GPU IDs:
  * vast-66043186: GPUs 2, 3, 4, 5, 6, 7 (leaving GPUs 0 & 1 100% untouched for Shadow-FT & PTQTP!)
  * vast-66043164: GPU 0 (100% exclusive)
- Uses /dev/shm/neo_hf_cache when /dev/shm >= 250 GiB (752 GiB on vast-66043186 -> 0 GB on shared 140G '/' disk!).
- Runs Primary + Companion dual/triple streams per H200 (target 100-128 GiB / 143.8 GiB, 95-100% SM).
- Executes Wave-3 (G1, G2, G3, G4, H3 via wave3_decisive_verification.py) AND clean H200 replacements
  for ALL quarantined vast_65875732 runs without skipping due to old tainted HF JSONs.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

for _cand_repo in (
    Path(__file__).resolve().parents[2],
    Path("/var/tmp/neo_h200/LLM-Neo"),
    Path("/var/tmp/neo_kr/LLM-Neo"),
    Path("/root/LLM-Neo"),
):
    if (_cand_repo / "neo_modern").is_dir() and str(_cand_repo) not in sys.path:
        sys.path.insert(0, str(_cand_repo))
        break

from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256
from neo_modern.orchestrator import (
    _expected_benchmarks_for_spec,
    _expected_core6_eval_hash_for_spec,
    _expected_eval_hash_for_spec,
    is_run_completed,
    resolve_hf_sync_client,
)
from neo_modern.stage2_specs import build_stage2_eval_only_manifest, build_stage2_manifest
from neo_modern.tools.wave3_decisive_verification import build_wave3_specs

PY = "/opt/opd-env/venv-fa/bin/python3"
_ALL_W3_SPECS = build_wave3_specs()
W3_G2_RUN_IDS = tuple(s.run_id for s in _ALL_W3_SPECS if s.batch_group == "W3_G2")
W3_G3_RUN_IDS = tuple(s.run_id for s in _ALL_W3_SPECS if s.batch_group == "W3_G3")
W3_H3_RUN_IDS = tuple(s.run_id for s in _ALL_W3_SPECS if s.batch_group == "W3_H3")
AUTHORIZED_WAVE3_PHASE_OWNERS: dict[str, tuple[str, ...]] = {
    "G1": ("H200_8X_GPUS_2_7", "H200_8X", "GPU7_G1_RUNNER", "H200_GPU_7"),
    "G2": ("KR_PRO6000_GPU_1", "PL_A100_GPU_0"),
    "G4": ("KR_PRO6000_GPU_1", "PL_A100_GPU_0"),
    "G3": ("JP_PRO6000_GPU_0",),
    "H3": ("JP_PRO6000_GPU_0",),
}


def _current_wave3_attempt_id() -> str:
    att = str(os.environ.get("NEO_WAVE3_ATTEMPT_ID") or "").strip()
    if not att:
        raise RuntimeError(
            "Missing mandatory NEO_WAVE3_ATTEMPT_ID shared launch identity; refusing unbound Wave-3 phase marker transition!"
        )
    return att

if __name__ == "__main__":
    ROLE = sys.argv[1]  # "H200_8X_GPUS_2_7", "H200_1X_GPU_0", "KR_PRO6000_GPU_1", "KR_PRO6000_GPU_0", "JP_PRO6000_GPU_0", or "FR_PRO6000_GPU_0"
    if ROLE == "JP_PRO6000_GPU_0":
        WORK = Path("/var/tmp/neo_jp")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    elif ROLE.startswith("KR_PRO6000"):
        WORK = Path("/var/tmp/neo_kr")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    elif ROLE.startswith("FR_PRO6000"):
        WORK = Path("/var/tmp/neo_fr")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    elif ROLE == "PL_A100_GPU_0":
        WORK = Path("/var/tmp/neo_pl")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    elif ROLE == "AU2_PRO6000_GPU_0":
        WORK = Path("/var/tmp/neo_au2")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    elif ROLE == "FR2_A100_GPU_0":
        WORK = Path("/var/tmp/neo_fr2")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = WORK / "merged_scratch"
    else:
        WORK = Path("/var/tmp/neo_h200")
        REPO = WORK / "LLM-Neo"
        MERGED_ROOT = Path("/dev/shm/neo_h200_merged")
    RUNS_DIR = WORK / "runs_stage2"
    RES_DIR = WORK / "results_stage2"
    DATA_DIR = WORK / "data_cache"
    LOG_DIR = WORK / "logs"

    for d in (WORK, RUNS_DIR, RES_DIR, DATA_DIR, LOG_DIR, MERGED_ROOT):
        d.mkdir(parents=True, exist_ok=True)

    # Point results_wave3 directly to results_stage2 so tiny_json_collector streams all Wave-3 metrics!
    w3_res_link = WORK / "results_wave3"
    if not w3_res_link.exists():
        w3_res_link.symlink_to(RES_DIR)

    shm_total_gb = shutil.disk_usage("/dev/shm").total / (1024 ** 3)
    if ROLE == "H200_8X_GPUS_2_7" and shm_total_gb >= 250.0:
        HF_CACHE = Path("/dev/shm/neo_hf_cache")
        SHM_TMP = Path("/dev/shm/neo_tmp")
    else:
        HF_CACHE = WORK / "hf_cache"
        SHM_TMP = WORK / "tmp"
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    SHM_TMP.mkdir(parents=True, exist_ok=True)

    if ROLE == "H200_8X_GPUS_2_7":
        ASSIGNED_GPUS = [2, 3, 4, 5, 6, 7]
    elif ROLE == "KR_PRO6000_GPU_1":
        ASSIGNED_GPUS = [1]
    else:
        ASSIGNED_GPUS = [0]

    _tok_p = (WORK / ".hf_token_stage2") if (WORK / ".hf_token_stage2").is_file() else Path("/root/.hf_token_stage2")
    HF_TOKEN = _tok_p.read_text().strip()
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN
    ENC_PASSPHRASE = hashlib.sha256((HF_TOKEN + "::neo_wave3_aes256_ctr_hmac_v1").encode("utf-8")).hexdigest()

    _is_pro6000 = (
        ROLE.startswith("KR_PRO6000")
        or ROLE.startswith("JP_PRO6000")
        or ROLE.startswith("FR_PRO6000")
        or ROLE.startswith("AU2_PRO6000")
        or ROLE == "FR2_A100_GPU_0"
        or ROLE == "PL_A100_GPU_0"
    )
    BASE_ENV = dict(os.environ)
    BASE_ENV.update({
        "PYTHONPATH": str(REPO),
        "NEO_REPO_ROOT": str(REPO),
        "HF_HOME": str(HF_CACHE),
        "TMPDIR": str(SHM_TMP),
        "NEO_MERGED_ROOT": str(MERGED_ROOT),
        "HF_TOKEN": HF_TOKEN,
        "NEO_HF_SUBDIR": "llm_neo_stage2_2027",
        "NEO_ALLOW_80G_ALL_STAGE2": "1",
        "NEO_ALLOW_94G_FOR_130G_SPECS": "1",
        "NEO_FORCE_SAVED_BUNDLE_MERGE": "1",
        "NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT": "1",
        "NEO_CONSERVE_HF_COMMITS": "1",
        "NEO_CKPT_PASSPHRASE": ENC_PASSPHRASE,
        "NEO_PUBLIC_CKPT_REPO": "yang31210999/tmp-ckpt-scratch-a",
        "NEO_ORCH_VLLM_UTIL": "0.35" if _is_pro6000 else "0.38",
        "NEO_FORENSIC_VLLM_UTIL": "0.33" if _is_pro6000 else "0.34",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "NCCL_P2P_DISABLE": "1",
        "TORCH_COMPILE_DISABLE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })

    # 1. Start lightweight keepalive ONLY on ASSIGNED_GPUS during 60-90s shared prewarm
    KeepaliveProcs: list[subprocess.Popen] = []
    keep_code = (
        "import time, torch; "
        "x = torch.randn(4096, 4096, device='cuda:0', dtype=torch.bfloat16); "
        "t0 = time.time()\n"
        "while time.time() - t0 < 600:\n"
        "    torch.mm(x, x); torch.cuda.synchronize(); time.sleep(0.03)\n"
    )
    for gid in ASSIGNED_GPUS:
        ek = dict(BASE_ENV)
        ek["CUDA_VISIBLE_DEVICES"] = str(gid)
        KeepaliveProcs.append(subprocess.Popen([PY, "-c", keep_code], env=ek))

    print(f"[{ROLE}] Keepalive active on GPUs {ASSIGNED_GPUS} (HF_HOME={HF_CACHE}). Pre-staging corpora + models...", flush=True)

    try:
        corpora_csv = (
            "qwen3_8b_10k,self_kd_orig_1p7b_10k,olmo2_7b_10k,qwen35_9b_10k"
            if ROLE == "H200_8X_GPUS_2_7"
            else "qwen3_8b_10k,qwen35_9b_10k"
            if ROLE == "KR_PRO6000_GPU_0"
            else "qwen3_8b_10k,olmo2_7b_10k"
            if ROLE in ("FR_PRO6000_GPU_0", "FR2_A100_GPU_0", "KR_PRO6000_GPU_1")
            else "qwen3_8b_10k,self_kd_orig_1p7b_10k"
            if ROLE == "JP_PRO6000_GPU_0"
            else "qwen3_8b_10k"
        )
        gpus_csv = ",".join(str(g) for g in ASSIGNED_GPUS)
        subprocess.run(
            [PY, "-m", "neo_modern.tools.prepare_and_sync_stage2_corpora", "--data_dir", str(DATA_DIR), "--corpora", corpora_csv, "--gpus", gpus_csv],
            cwd=str(REPO),
            env=BASE_ENV,
            check=True,
        )
        subprocess.run(
            [
                PY, "-c",
                "from neo_modern.data_pipeline import load_benchmark_suites_from_hf; "
                "s = load_benchmark_suites_from_hf(names=['mmlu','arc_challenge','gsm8k','math500','humaneval_plus','mbpp_plus']); "
                "print('BENCH_OK', len(s))"
            ],
            cwd=str(REPO),
            env=BASE_ENV,
            check=True,
        )
        env_pub = dict(BASE_ENV)
        env_pub["HF_TOKEN"] = ""
        env_pub.pop("HUGGING_FACE_HUB_TOKEN", None)
        models_to_warm = (
            [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3-4B-Base",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
            ]
            if ROLE == "H200_8X_GPUS_2_7"
            else [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3-4B-Base",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
            ]
            if ROLE == "KR_PRO6000_GPU_0"
            else [
                "Qwen/Qwen3-1.7B-Base",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3-4B-Base",
                "allenai/OLMo-2-0425-1B",
                "allenai/OLMo-2-1124-7B-Instruct",
            ]
            if ROLE in ("FR_PRO6000_GPU_0", "FR2_A100_GPU_0")
            else ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B"]
            if ROLE == "KR_PRO6000_GPU_1"
            else ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-4B-Base"]
        )
        subprocess.run(
            [
                PY, "-c",
                "import concurrent.futures; from huggingface_hub import snapshot_download; "
                f"models = {models_to_warm!r}; "
                "ex = concurrent.futures.ThreadPoolExecutor(max_workers=3); "
                "list(ex.map(lambda m: snapshot_download(m, ignore_patterns=['*.gguf','*.msgpack','*.h5'], max_workers=8), models)); "
                "print('MODELS_WARMED', len(models))"
            ],
            cwd=str(REPO),
            env=env_pub,
            check=True,
        )
    finally:
        for kp in KeepaliveProcs:
            try:
                kp.terminate()
                kp.wait(timeout=5)
            except Exception:
                pass

    sys.path.insert(0, str(REPO))
    ALL_TRAIN = {s.run_id: s for s in build_stage2_manifest()}
    ALL_EVAL = {s.run_id: s for s in build_stage2_eval_only_manifest()}
    HF_CLIENT: Any = resolve_hf_sync_client(hf_sync=True, hf_repo_id="yang31210999/gemini-icml2027-ops", subdir="llm_neo_stage2_2027")
else:
    ROLE = "IMPORTED_LIB"
    WORK = Path("/var/tmp/neo_h200")
    REPO = WORK / "LLM-Neo"
    MERGED_ROOT = Path("/dev/shm/neo_h200_merged")
    RUNS_DIR = WORK / "runs_stage2"
    RES_DIR = WORK / "results_stage2"
    DATA_DIR = WORK / "data_cache"
    LOG_DIR = WORK / "logs"
    ASSIGNED_GPUS = [0]
    BASE_ENV = dict(os.environ)
    ALL_TRAIN = {}
    ALL_EVAL = {}
    HF_CLIENT = None

CORPUS_MAP = {
    "qwen3_8b_10k": (str(DATA_DIR / "qwen3_8b_10k.jsonl"), str(DATA_DIR / "qwen3_probe.jsonl")),
    "self_kd_orig_1p7b_10k": (str(DATA_DIR / "self_kd_orig_1p7b_10k.jsonl"), str(DATA_DIR / "qwen3_probe.jsonl")),
    "olmo2_7b_10k": (str(DATA_DIR / "olmo2_7b_10k.jsonl"), str(DATA_DIR / "olmo2_probe.jsonl")),
    "qwen35_9b_10k": (str(DATA_DIR / "qwen35_9b_10k.jsonl"), str(DATA_DIR / "qwen35_probe.jsonl")),
}


def gpu_free_gib(phys_gpu: int) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(phys_gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out) / 1024.0


def cleanup_run_scratch(rid: str, stream_runs_dir: Path | None = None, completed_ok: bool = False) -> None:
    for root_d in (MERGED_ROOT, Path("/dev/shm/neo_merged")):
        if root_d.exists():
            for p in root_d.glob(f"{rid}*"):
                shutil.rmtree(p, ignore_errors=True)
    if completed_ok and stream_runs_dir is not None:
        rdir = stream_runs_dir / rid
        if (rdir / "TRAIN_DONE.json").is_file():
            # Free multi-GB optimizer resume_state.pt (and evaluated dense weights) once safely archived
            (rdir / "resume_state.pt").unlink(missing_ok=True)
            (rdir / "resume_state.pt.tmp").unlink(missing_ok=True)
            (rdir / "_restored_resume_state.pt.tmp").unlink(missing_ok=True)
            w_dense = rdir / "tuned_weights.safetensors"
            if w_dense.is_file() and (rdir / "EVAL_DONE.json").is_file() and (rdir / "VERIFIED.json").is_file():
                td_p = rdir / "TRAIN_DONE.json"
                am_p = rdir / "adapter_meta.json"
                if td_p.is_file() and am_p.is_file():
                    td_j = json.loads(td_p.read_text(encoding="utf-8"))
                    am_j = json.loads(am_p.read_text(encoding="utf-8"))
                    w_name = str(am_j.get("weights_file") or "tuned_weights.safetensors")
                    td_w_sha = str(td_j.get("weights_sha256") or "")
                    td_th = str(td_j.get("training_hash") or "")
                    td_ds = str(td_j.get("dataset_sha256") or "")
                    if w_name == "tuned_weights.safetensors" and len(td_w_sha) == 64 and td_th and len(td_ds) == 64:
                        reap_payload = {
                            "run_id": rid,
                            "status": "weights_reaped",
                            "reaped_file": w_name,
                            "reaped_weights_sha256": td_w_sha,
                            "training_hash": td_th,
                            "dataset_sha256": td_ds,
                            "spec_hash": str(am_j.get("spec_hash") or (td_j.get("provenance") or {}).get("spec_hash") or ""),
                            "reason": "post_eval_verified_dense_cleanup",
                            "ts": time.time(),
                        }
                        reap_tmp = rdir / "WEIGHTS_REAPED.json.tmp"
                        reap_tmp.write_text(json.dumps(reap_payload, indent=2), encoding="utf-8")
                        os.replace(str(reap_tmp), str(rdir / "WEIGHTS_REAPED.json"))
                        w_dense.unlink(missing_ok=True)


WORKER_ERRORS: list[str] = []
WORKER_ERRORS_LOCK = threading.Lock()
GLOBAL_WAVE3_ABORT = threading.Event()
WAVE3_PHASE_DONE_EVENTS: dict[str, threading.Event] = {
    ph: threading.Event() for ph in ("G1", "G2", "G3", "H3", "G4")
}
WAVE3_PREDECESSORS: dict[str, tuple[str, ...]] = {
    "G1": (),
    "G2": ("G1",),
    "G3": ("G1",),
    "H3": ("G1",),
    "G4": ("G1", "G2"),
}
SCHEDULED_WAVE3_PHASES: set[str] = set()


def record_worker_error(msg: str) -> None:
    with WORKER_ERRORS_LOCK:
        WORKER_ERRORS.append(msg)


def sync_forensic_jsons() -> None:
    require_hf = os.environ.get("NEO_ALLOW_OFFLINE_FORENSIC_SYNC") != "1"
    found_any = False
    for fdir in WORK.glob("forensics_wave3*"):
        for pat in ("*.json", "*.jsonl.zst", "*.jsonl.gz"):
            for jf in sorted(fdir.glob(pat)):
                if (
                    jf.name.endswith(".tmp")
                    or jf.name.startswith("PHASE_")
                    or jf.name.startswith("g2_dual_export_comparison_")
                    or jf.stat().st_size == 0
                ):
                    continue
                found_any = True
                if require_hf and (HF_CLIENT is None or not HF_CLIENT.available):
                    raise RuntimeError(
                        "Private HF sync client is unavailable; refusing to mark Wave-3 forensic phase complete without durable remote archival!"
                    )
                dst = RES_DIR / f"forensic_{fdir.name}_{jf.name}"
                up_marker = RES_DIR / f".uploaded_{dst.name}.sha256"
                jf_sha = compute_bytes_sha256(jf)
                shutil.copy2(jf, dst)
                rem_res_path = f"llm_neo_stage2_2027/results/{dst.name}"
                rem_fw3_path = f"llm_neo_stage2_2027/forensics_wave3/{jf.name}"
                if HF_CLIENT is not None and HF_CLIENT.available:
                    remote_res_present = HF_CLIENT.file_exists(rem_res_path)
                    already_uploaded = (
                        remote_res_present
                        and up_marker.is_file()
                        and up_marker.read_text(encoding="utf-8").strip() == jf_sha
                    )
                    if not already_uploaded:
                        ok = HF_CLIENT.upload_file(
                            dst,
                            rem_res_path,
                            commit_message=f"neo_modern: archive {dst.name}",
                        )
                        if not ok:
                            dst.unlink(missing_ok=True)
                            up_marker.unlink(missing_ok=True)
                            raise RuntimeError(f"Failed uploading forensic artifact {dst.name} to Private HF")
                        up_marker.write_text(f"{jf_sha}\n", encoding="utf-8")
                    # Always verify remote forensics_wave3/ byte digest before skipping upload so stale/zero-byte remote files are refreshed!
                    need_fw3_upload = True
                    if HF_CLIENT.file_exists(rem_fw3_path):
                        chk_fw3_tmp = fdir / f".chk_rem_fw3_{jf.name}.{os.getpid()}.tmp"
                        try:
                            if (
                                HF_CLIENT.download_file(rem_fw3_path, chk_fw3_tmp)
                                and chk_fw3_tmp.is_file()
                                and chk_fw3_tmp.stat().st_size > 0
                                and compute_bytes_sha256(chk_fw3_tmp) == jf_sha
                            ):
                                need_fw3_upload = False
                        finally:
                            chk_fw3_tmp.unlink(missing_ok=True)
                    if need_fw3_upload:
                        if not HF_CLIENT.upload_file(
                            jf,
                            rem_fw3_path,
                            commit_message=f"neo_modern: archive forensics_wave3/{jf.name}",
                        ):
                            raise RuntimeError(f"Failed uploading forensic artifact {rem_fw3_path} to Private HF")
    if require_hf and (HF_CLIENT is None or not HF_CLIENT.available) and not found_any:
        raise RuntimeError("Private HF sync client is unavailable during Wave-3 forensic archival check!")


G1_REQUIRED_TARGETS = (
    "g1_hist_orig_qwen3_1p7b_base",
    "g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
)
from neo_modern.tools.wave3_decisive_verification import G4_REQUIRED_INTERFACES

G1_REQUIRED_SUMMARIES = tuple(f"forensic_summary_{t}.json" for t in G1_REQUIRED_TARGETS)
G4_REQUIRED_TARGETS = (
    "g4_hist_orig_qwen3_1p7b_base",
    "g4_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100",
    *[f"g4_{rid}" for rid in W3_G2_RUN_IDS],
)
G4_REQUIRED_SUMMARIES = tuple(f"forensic_summary_{t}.json" for t in G4_REQUIRED_TARGETS)


def _validate_forensic_target_summary_identity(
    phase: str,
    target_label: str,
    obj: dict[str, Any],
    *,
    w3_specs_by_id: dict[str, Any],
    eff_work: Path,
) -> None:
    from neo_modern.orchestrator import validate_export_probe_gate_evidence
    from neo_modern.stage2_specs import build_stage2_manifest
    from neo_modern.tools.diag_math_forensics import compute_diagnostic_protocol_hash
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_DATASET_SHA256,
        CANONICAL_QWEN3_PROBE_SHA256,
        HISTORICAL_G1_G4_COHORT,
        _is_valid_g2_dual_export_record,
        expected_training_hash_for_wave3_spec,
        forced_mb_for_wave3_spec,
        validate_g2_immutable_manifest,
    )

    exp_proto_ifaces = ["4shot_plain"] if phase == "G1" else list(G4_REQUIRED_INTERFACES)
    exp_diag_proto_sha = compute_diagnostic_protocol_hash(exp_proto_ifaces, ["math500", "gsm8k"], 2048)
    got_diag_proto_sha = str(obj.get("diagnostic_protocol_hash") or "").strip()
    if got_diag_proto_sha != exp_diag_proto_sha:
        raise RuntimeError(
            f"Wave-3 {phase} summary {target_label!r} diagnostic_protocol_hash={got_diag_proto_sha!r} != canonical {exp_diag_proto_sha!r}!"
        )

    pref = f"{phase.lower()}_"
    if not target_label.startswith(pref):
        raise RuntimeError(f"Wave-3 {phase} target {target_label!r} missing expected phase prefix {pref!r}!")
    stem_label = target_label[len(pref) :]
    hist_by_lbl = {str(e["label"]): e for e in HISTORICAL_G1_G4_COHORT}
    s2_by_id = {s.run_id: s for s in build_stage2_manifest()}

    if stem_label in hist_by_lbl:
        hent = hist_by_lbl[stem_label]
        if not bool(hent.get("is_bundle")):
            exp_src = str(hent["source"])
            if (
                obj.get("is_bundle") is not False
                or str(obj.get("source") or "").strip() != exp_src
                or obj.get("export_path_mode") not in (None, "hf_base_model")
                or obj.get("bundle_weights_sha256") is not None
                or obj.get("training_hash") is not None
                or obj.get("training_provenance") is not None
                or bool(obj.get("probe_consistency_gate"))
            ):
                raise RuntimeError(
                    f"Wave-3 {phase} historical base summary {target_label!r} failed base-model identity validation!"
                )
            return

        exp_rid = str(hent["run_id"])
        exp_w_sha = str(hent["expected_source_weights_sha256"])
        exp_tr_h = str(hent["expected_training_hash"])
        exp_pr_sha = str(hent["expected_probe_sha256"])
        src_val = str(obj.get("source") or "").strip()
        if (
            obj.get("is_bundle") is not True
            or not src_val
            or src_val == "Qwen/Qwen3-1.7B-Base"
            or Path(src_val.rstrip("/")).name != exp_rid
            or obj.get("export_path_mode") not in ((None, "saved_bundle_remerge") if phase == "G1" else ("saved_bundle_remerge",))
        ):
            raise RuntimeError(
                f"Wave-3 {phase} historical bundle summary {target_label!r} has spoofed/invalid source={src_val!r} or export_path_mode={obj.get('export_path_mode')!r}!"
            )
        if str(obj.get("bundle_weights_sha256") or "") != exp_w_sha:
            raise RuntimeError(
                f"Wave-3 {phase} historical bundle summary {target_label!r} bundle_weights_sha256={obj.get('bundle_weights_sha256')!r} != {exp_w_sha!r}!"
            )
        eval_exp_w_hist = obj.get("evaluated_export_weights_sha256")
        if phase == "G4" or eval_exp_w_hist is not None:
            if (
                not isinstance(eval_exp_w_hist, str)
                or len(eval_exp_w_hist) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in eval_exp_w_hist)
            ):
                raise RuntimeError(
                    f"Wave-3 {phase} historical bundle summary {target_label!r} missing valid 64-hex evaluated_export_weights_sha256!"
                )
        got_th = obj.get("training_hash")
        if phase == "G4" and got_th != exp_tr_h:
            raise RuntimeError(
                f"Wave-3 G4 historical bundle summary {target_label!r} training_hash={got_th!r} != {exp_tr_h!r}!"
            )
        if got_th is not None and str(got_th) != exp_tr_h:
            raise RuntimeError(
                f"Wave-3 {phase} historical bundle summary {target_label!r} training_hash={got_th!r} != {exp_tr_h!r}!"
            )
        tp = obj.get("training_provenance")
        if phase == "G4" and not isinstance(tp, dict):
            raise RuntimeError(f"Wave-3 G4 historical bundle summary {target_label!r} missing training_provenance!")
        if tp is not None:
            if not isinstance(tp, dict):
                raise RuntimeError(f"Wave-3 {phase} historical bundle summary {target_label!r} malformed training_provenance!")
            reg_sp = s2_by_id.get(exp_rid)
            if (
                tp.get("run_id") != exp_rid
                or (reg_sp is not None and tp.get("spec_hash") != reg_sp.spec_hash)
                or tp.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
                or (tp.get("probe_sha256") is not None and tp.get("probe_sha256") != exp_pr_sha)
                or tp.get("completed_steps") != 625
                or tp.get("target_steps") != 625
            ):
                raise RuntimeError(
                    f"Wave-3 {phase} historical bundle summary {target_label!r} failed registry training_provenance check!"
                )
        hist_bdir: Path | None = None
        for cand_r in (eff_work / "runs_stage2" / exp_rid, eff_work / "runs_wave3" / exp_rid):
            if (cand_r / "train_manifest.json").is_file() and (cand_r / "probe_trace.jsonl").is_file():
                hist_bdir = cand_r
                break
        if phase == "G4" and hist_bdir is None:
            raise RuntimeError(
                f"Wave-3 G4 historical bundle summary {target_label!r} requires co-located authenticated training bundle "
                f"(train_manifest.json + probe_trace.jsonl) for {exp_rid!r}!"
            )
        if not validate_export_probe_gate_evidence(
            obj.get("probe_consistency_gate"),
            expected_probe_sha256=exp_pr_sha,
            expected_completed_steps=625,
            train_manifest_path=(hist_bdir / "train_manifest.json") if hist_bdir is not None else None,
            probe_trace_path=(hist_bdir / "probe_trace.jsonl") if hist_bdir is not None else None,
            expected_run_id=exp_rid,
            expected_exported_weights_sha256=(str(eval_exp_w_hist) if isinstance(eval_exp_w_hist, str) and len(eval_exp_w_hist) == 64 else None),
            expected_source_weights_sha256=exp_w_sha,
            expected_training_hash=exp_tr_h,
            require_identity_fields=True,
        ):
            raise RuntimeError(
                f"Wave-3 {phase} historical bundle summary {target_label!r} missing or failed probe_consistency_gate receipt!"
            )
        return

    if phase == "G4" and stem_label in w3_specs_by_id:
        sp_w3 = w3_specs_by_id[stem_label]
        exp_th_w3 = expected_training_hash_for_wave3_spec(sp_w3)
        exp_mb_w3 = forced_mb_for_wave3_spec(stem_label)
        exp_ga_w3 = 16 // exp_mb_w3
        src_val = str(obj.get("source") or "").strip()
        bw_sha = str(obj.get("bundle_weights_sha256") or "").strip()
        eval_exp_w_g2 = str(obj.get("evaluated_export_weights_sha256") or "").strip()
        tp = obj.get("training_provenance")
        if (
            obj.get("is_bundle") is not True
            or not src_val
            or src_val == "Qwen/Qwen3-1.7B-Base"
            or Path(src_val.rstrip("/")).name != stem_label
            or obj.get("export_path_mode") != "saved_bundle_remerge"
            or len(bw_sha) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in bw_sha)
            or len(eval_exp_w_g2) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in eval_exp_w_g2)
            or obj.get("training_hash") != exp_th_w3
            or not isinstance(tp, dict)
            or tp.get("run_id") != stem_label
            or tp.get("spec_hash") != sp_w3.spec_hash
            or tp.get("dataset_sha256") != CANONICAL_QWEN3_DATASET_SHA256
            or tp.get("probe_sha256") != CANONICAL_QWEN3_PROBE_SHA256
            or tp.get("completed_steps") != 625
            or tp.get("target_steps") != 625
            or tp.get("per_device_batch_size") != exp_mb_w3
            or tp.get("grad_accum_steps") != exp_ga_w3
        ):
            raise RuntimeError(
                f"Wave-3 G4 retained G2 target summary {target_label!r} failed canonical identity/provenance validation!"
            )
        # Mandatory authoritative G2 dual-export comparison + authenticated training bundle binding (NEVER optional!)
        g2_cmp_p = eff_work / "forensics_wave3" / f"g2_dual_export_comparison_{stem_label}.json"
        if not g2_cmp_p.is_file():
            raise RuntimeError(
                f"Wave-3 G4 missing mandatory authoritative G2 comparison record {g2_cmp_p} for {target_label!r}!"
            )
        w3_runs_g4 = eff_work / "runs_wave3"
        w3_res_g4 = eff_work / "results_wave3"
        if not w3_res_g4.exists():
            w3_res_g4 = eff_work / "results_stage2"
        g2_m_p = w3_res_g4 / f"metrics_{stem_label}.json"
        g2_b_dir = w3_runs_g4 / stem_label
        if (
            not g2_m_p.is_file()
            or not (g2_b_dir / "train_manifest.json").is_file()
            or not (g2_b_dir / "probe_trace.jsonl").is_file()
            or not (g2_b_dir / "TRAIN_DONE.json").is_file()
            or not (g2_b_dir / "adapter_meta.json").is_file()
            or not (g2_b_dir / "adapter_weights.safetensors").is_file()
        ):
            raise RuntimeError(
                f"Wave-3 G4 missing authenticated G2 training bundle / metrics evidence for {stem_label!r} under {eff_work}!"
            )
        g2_cmp_obj = json.loads(g2_cmp_p.read_text(encoding="utf-8"))
        g2_m_obj = json.loads(g2_m_p.read_text(encoding="utf-8"))
        req_hf_g4 = bool(HF_CLIENT is not None and HF_CLIENT.available)
        if req_hf_g4:
            exp_sub_g4 = getattr(HF_CLIENT, "subdir", None) or "llm_neo_stage2_2027"
            if validate_g2_immutable_manifest(sp_w3, g2_cmp_obj, expected_subdir=exp_sub_g4) is None:
                raise RuntimeError(
                    f"Wave-3 G4 G2 comparison {g2_cmp_p} lacks valid 17-entry immutable manifest!"
                )
        if not _is_valid_g2_dual_export_record(
            g2_cmp_obj,
            g2_m_obj,
            sp_w3,
            eff_work / "forensics_wave3",
            runs_dir=w3_runs_g4,
            res_dir=w3_res_g4,
            require_local_summaries=False,
            require_hf_archived=req_hf_g4,
        ):
            raise RuntimeError(
                f"Wave-3 G4 authoritative G2 comparison {g2_cmp_p} failed strict dual-export validation!"
            )
        if g2_cmp_obj.get("source_weights_sha256") != bw_sha:
            raise RuntimeError(
                f"Wave-3 G4 retained G2 summary {target_label!r} bundle_weights_sha256={bw_sha!r} != G2 comparison {g2_cmp_obj.get('source_weights_sha256')!r}!"
            )
        exp_dir_b_w = str(((g2_cmp_obj.get("tensor_comparison") or {}) if isinstance(g2_cmp_obj.get("tensor_comparison"), dict) else {}).get("dir_b_weights_sha256") or "")
        if not exp_dir_b_w or eval_exp_w_g2 != exp_dir_b_w:
            raise RuntimeError(
                f"Wave-3 G4 retained G2 summary {target_label!r} evaluated_export_weights_sha256={eval_exp_w_g2!r} != G2 saved-bundle export {exp_dir_b_w!r}!"
            )
        pg_ret = obj.get("probe_consistency_gate")
        if (
            not isinstance(pg_ret, dict)
            or str(pg_ret.get("exported_weights_sha256") or "").strip() != eval_exp_w_g2
            or str(pg_ret.get("run_id") or "").strip() != stem_label
            or not validate_export_probe_gate_evidence(
                pg_ret,
                expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
                expected_completed_steps=625,
                train_manifest_path=g2_b_dir / "train_manifest.json",
                probe_trace_path=g2_b_dir / "probe_trace.jsonl",
                expected_run_id=stem_label,
                expected_exported_weights_sha256=eval_exp_w_g2,
                expected_source_weights_sha256=bw_sha,
                expected_training_hash=exp_th_w3,
            )
        ):
            raise RuntimeError(
                f"Wave-3 G4 retained G2 summary {target_label!r} missing or failed authenticated probe_consistency_gate receipt!"
            )
        return

    raise RuntimeError(f"Wave-3 {phase} unexpected unregistered forensic target {target_label!r}!")


def _validate_forensic_cohort_summary_accounting(phase: str, sum_obj: dict[str, Any]) -> tuple[str, ...]:
    """Validate `frozen_decision_rules`, `completed`, `skipped_reaped_bundles`, and `evaluated_bundle_count`, returning all completed target labels (`g1_*` / `g4_*`)."""
    from neo_modern.tools.wave3_decisive_verification import (
        G4_FROZEN_DECISION_RULES,
        HISTORICAL_G1_G4_COHORT,
    )

    if sum_obj.get("frozen_decision_rules") != G4_FROZEN_DECISION_RULES:
        raise RuntimeError(
            f"Wave-3 {phase} cohort summary frozen_decision_rules={sum_obj.get('frozen_decision_rules')!r} "
            f"!= canonical {G4_FROZEN_DECISION_RULES!r}!"
        )
    comp_raw = sum_obj.get("completed")
    skip_raw = sum_obj.get("skipped_reaped_bundles")
    eval_b_cnt = sum_obj.get("evaluated_bundle_count")
    if (
        not isinstance(comp_raw, list)
        or not comp_raw
        or not isinstance(skip_raw, list)
        or type(eval_b_cnt) is not int
    ):
        raise RuntimeError(f"Wave-3 {phase} cohort summary has malformed completed/skipped/evaluated_bundle_count fields!")
    key_flag = "in_g1" if phase == "G1" else "in_g4"
    reg_hist = {str(e["label"]): e for e in HISTORICAL_G1_G4_COHORT if e.get(key_flag)}
    comp_labels: list[str] = []
    actual_bundle_cnt = 0
    for c_ent in comp_raw:
        if not isinstance(c_ent, dict) or c_ent.get("status") != "ok" or not isinstance(c_ent.get("is_bundle"), bool):
            raise RuntimeError(f"Wave-3 {phase} cohort summary contains invalid completed entry {c_ent!r}!")
        lbl = str(c_ent.get("label") or "").strip()
        if not lbl or lbl in comp_labels:
            raise RuntimeError(f"Wave-3 {phase} cohort summary contains empty or duplicate completed label {lbl!r}!")
        if lbl in W3_G2_RUN_IDS:
            exp_is_b = True
        elif lbl in reg_hist:
            exp_is_b = bool(reg_hist[lbl].get("run_id"))
        else:
            raise RuntimeError(f"Wave-3 {phase} cohort summary contains unregistered completed label {lbl!r}!")
        if c_ent["is_bundle"] is not exp_is_b:
            raise RuntimeError(
                f"Wave-3 {phase} cohort summary entry {lbl!r} has wrong is_bundle={c_ent['is_bundle']!r} != registry {exp_is_b!r}!"
            )
        comp_labels.append(lbl)
        if exp_is_b:
            actual_bundle_cnt += 1
    if eval_b_cnt != actual_bundle_cnt:
        raise RuntimeError(
            f"Wave-3 {phase} cohort summary evaluated_bundle_count={eval_b_cnt} != actual completed bundles {actual_bundle_cnt}!"
        )
    skip_labels = [str(x).strip() for x in skip_raw]
    if any(not x for x in skip_labels) or len(set(skip_labels)) != len(skip_labels):
        raise RuntimeError(f"Wave-3 {phase} cohort summary contains empty or duplicate skipped_reaped_bundles {skip_raw!r}!")
    comp_set = set(comp_labels)
    skip_set = set(skip_labels)
    if comp_set & skip_set:
        raise RuntimeError(f"Wave-3 {phase} cohort summary has overlapping completed and skipped labels: {sorted(comp_set & skip_set)}!")

    mand_hist = {lbl for lbl, e in reg_hist.items() if bool(e.get("mandatory"))}
    if not mand_hist.issubset(comp_set):
        raise RuntimeError(
            f"Wave-3 {phase} cohort summary missing mandatory historical targets: {sorted(mand_hist - comp_set)}!"
        )
    for sk_lbl in skip_set:
        if sk_lbl not in reg_hist or not bool(reg_hist[sk_lbl].get("reaped_pre_vault")):
            raise RuntimeError(f"Wave-3 {phase} cohort summary skipped non-reaped or unknown target {sk_lbl!r}!")
    if phase == "G1":
        if (comp_set | skip_set) != set(reg_hist.keys()) or actual_bundle_cnt < 1:
            raise RuntimeError("Wave-3 G1 cohort accounting mismatch vs registered historical G1 registry!")
    elif phase == "G4":
        g2_req_set = set(W3_G2_RUN_IDS)
        if not g2_req_set.issubset(comp_set):
            raise RuntimeError(
                f"Wave-3 G4 cohort summary missing mandatory retained G2 arms: {sorted(g2_req_set - comp_set)}!"
            )
        hist_comp = comp_set - g2_req_set
        if (hist_comp | skip_set) != set(reg_hist.keys()) or actual_bundle_cnt < 5:
            raise RuntimeError("Wave-3 G4 cohort accounting mismatch vs registered historical + G2 registry!")
    pref = f"{phase.lower()}_"
    return tuple(f"{pref}{lbl}" for lbl in comp_labels)


def _collect_validated_phase_artifacts_sha256(phase: str, *, work_dir: Path | None = None) -> dict[str, str]:
    from neo_modern.tools.wave3_decisive_verification import (
        CANONICAL_QWEN3_PROBE_SHA256,
        _decompress_and_verify_forensic_raw_archive,
        _is_valid_g2_dual_export_record,
        validate_g2_immutable_manifest,
    )

    eff_work = Path(work_dir) if work_dir is not None else WORK
    w3_specs_by_id = {s.run_id: s for s in _ALL_W3_SPECS}
    digests: dict[str, str] = {}
    if phase == "G1":
        fdir = eff_work / "forensics_wave3_g1"
        g1_sum_p = fdir / "w3_g1_historical_forensics_summary.json"
        if not g1_sum_p.is_file():
            raise RuntimeError(f"Wave-3 G1 missing mandatory cohort summary {g1_sum_p} before PHASE_DONE publication!")
        g1_sum_obj = json.loads(g1_sum_p.read_text(encoding="utf-8"))
        cohort_arts = g1_sum_obj.get("artifacts_sha256") if isinstance(g1_sum_obj, dict) else None
        if not isinstance(g1_sum_obj, dict) or g1_sum_obj.get("phase") != "G1" or not isinstance(cohort_arts, dict) or not cohort_arts:
            raise RuntimeError(f"Wave-3 G1 summary {g1_sum_p} is malformed or missing artifacts_sha256!")
        g1_targets_to_verify = _validate_forensic_cohort_summary_accounting("G1", g1_sum_obj)
        digests[g1_sum_p.name] = compute_bytes_sha256(g1_sum_p)
        canon_g1_gold: dict[str, dict[str, str]] | None = None
        seen_g1_bundle_shas: set[str] = set()
        seen_g1_gate_sigs: set[tuple[Any, ...]] = set()
        expected_g1_art_keys: set[str] = set()
        for g1_t in g1_targets_to_verify:
            fn = f"forensic_summary_{g1_t}.json"
            p = fdir / fn
            if not p.is_file():
                raise RuntimeError(f"Wave-3 G1 missing mandatory summary {p} before PHASE_DONE publication!")
            obj = json.loads(p.read_text(encoding="utf-8"))
            ifaces_d = obj.get("interfaces") if isinstance(obj, dict) else None
            raw_map = obj.get("raw_text_archives_by_interface") if isinstance(obj, dict) else None
            if (
                not isinstance(obj, dict)
                or obj.get("label") != g1_t
                or not isinstance(ifaces_d, dict)
                or not isinstance(ifaces_d.get("4shot_plain"), dict)
                or not isinstance(raw_map, dict)
                or "4shot_plain" not in raw_map
                or not obj.get("diagnostic_protocol_hash")
            ):
                raise RuntimeError(f"Wave-3 G1 summary {p} malformed, label-mismatched, or lacks valid 4shot_plain interface/archive!")
            _validate_forensic_target_summary_identity("G1", g1_t, obj, w3_specs_by_id=w3_specs_by_id, eff_work=eff_work)
            if obj.get("is_bundle") is True:
                bw_g1 = str(obj.get("bundle_weights_sha256") or "")
                pg_g1 = obj.get("probe_consistency_gate") or {}
                gsig_g1 = (
                    pg_g1.get("exported_weights_sha256"),
                    pg_g1.get("exported_probe_ce"),
                    pg_g1.get("inproc_final_probe_ce"),
                )
                if bw_g1 in seen_g1_bundle_shas or gsig_g1 in seen_g1_gate_sigs:
                    raise RuntimeError(f"Wave-3 G1 detected reused bundle weights or probe gate receipt on {g1_t}!")
                seen_g1_bundle_shas.add(bw_g1)
                seen_g1_gate_sigs.add(gsig_g1)
            fn_sha = compute_bytes_sha256(p)
            if cohort_arts.get(fn) != fn_sha:
                raise RuntimeError(f"Wave-3 G1 summary {fn} digest {fn_sha} != cohort summary digest {cohort_arts.get(fn)!r}!")
            digests[fn] = fn_sha
            expected_g1_art_keys.add(fn)
            arc_fn = Path(str(raw_map["4shot_plain"])).name
            if arc_fn not in (f"forensic_texts_{g1_t}_4shot_plain.jsonl.zst", f"forensic_texts_{g1_t}_4shot_plain.jsonl.gz"):
                raise RuntimeError(f"Wave-3 G1 summary {fn} references unexpected raw archive {arc_fn!r}!")
            arc_p = fdir / arc_fn
            cur_g1_gold: dict[str, dict[str, str]] = {}
            if not _decompress_and_verify_forensic_raw_archive(
                arc_p,
                expected_label=g1_t,
                expected_interface="4shot_plain",
                expected_bench_summary=ifaces_d["4shot_plain"],
                require_bench_summary=True,
                out_gold_by_bench=cur_g1_gold,
                rescore_generations=True,
            ):
                raise RuntimeError(f"Wave-3 G1 raw archive {arc_p} failed bound label/interface/rescored-generation verification!")
            if canon_g1_gold is None:
                canon_g1_gold = {k: dict(v) for k, v in cur_g1_gold.items()}
            elif cur_g1_gold != canon_g1_gold:
                raise RuntimeError(f"Wave-3 G1 inconsistent item-to-gold mapping across archives at {arc_p}!")
            arc_sha = compute_bytes_sha256(arc_p)
            if cohort_arts.get(arc_fn) != arc_sha:
                raise RuntimeError(f"Wave-3 G1 raw archive {arc_fn} digest {arc_sha} != cohort summary digest {cohort_arts.get(arc_fn)!r}!")
            digests[arc_fn] = arc_sha
            expected_g1_art_keys.add(arc_fn)
        if set(cohort_arts.keys()) != expected_g1_art_keys:
            raise RuntimeError(
                f"Wave-3 G1 cohort artifacts_sha256 keys {sorted(cohort_arts.keys())} != expected {sorted(expected_g1_art_keys)}!"
            )
        return digests

    if phase == "G2":
        fdir = eff_work / "forensics_wave3"
        w3_runs = eff_work / "runs_wave3"
        w3_res = eff_work / "results_wave3"
        exp_sub = getattr(HF_CLIENT, "subdir", None) or "llm_neo_stage2_2027"
        for rid in W3_G2_RUN_IDS:
            sp_g2 = w3_specs_by_id[rid]
            fn = f"g2_dual_export_comparison_{rid}.json"
            p = fdir / fn
            mp = w3_res / f"metrics_{rid}.json"
            if not p.is_file() or not mp.is_file():
                raise RuntimeError(f"Wave-3 G2 missing mandatory comparison {p} or metrics {mp} before PHASE_DONE publication!")
            obj = json.loads(p.read_text(encoding="utf-8"))
            m_obj = json.loads(mp.read_text(encoding="utf-8"))
            if validate_g2_immutable_manifest(sp_g2, obj, expected_subdir=exp_sub) is None:
                raise RuntimeError(
                    f"Wave-3 G2 comparison {p} missing valid 17-entry attempt-scoped immutable manifest under {exp_sub}/forensics_wave3/g2_attempts/{rid}/!"
                )
            if not _is_valid_g2_dual_export_record(
                obj,
                m_obj,
                sp_g2,
                fdir,
                runs_dir=w3_runs,
                res_dir=w3_res,
                require_local_summaries=True,
                require_hf_archived=True,
            ):
                raise RuntimeError(f"Wave-3 G2 comparison {p} failed strict canonical validation!")
            digests[fn] = compute_bytes_sha256(p)
        return digests

    if phase in ("G3", "H3"):
        req_rids = W3_G3_RUN_IDS if phase == "G3" else W3_H3_RUN_IDS
        sum_fn = "w3_g3_counterbalanced_summary.json" if phase == "G3" else "w3_h3_1024_ablation_summary.json"
        fdir = eff_work / "forensics_wave3"
        w3_runs = eff_work / "runs_wave3"
        w3_res = eff_work / "results_wave3"
        if not w3_res.exists():
            w3_res = eff_work / "results_stage2"
        sum_p = fdir / sum_fn
        if not sum_p.is_file():
            raise RuntimeError(f"Wave-3 {phase} missing mandatory summary {sum_p} before PHASE_DONE publication!")
        sum_obj = json.loads(sum_p.read_text(encoding="utf-8"))
        if not isinstance(sum_obj, dict) or sum_obj.get("phase") != phase or sum_obj.get("run_ids") != list(req_rids):
            raise RuntimeError(f"Wave-3 {phase} summary {sum_p} is malformed or incomplete!")
        digests[sum_fn] = compute_bytes_sha256(sum_p)
        for rid in req_rids:
            sp_gh = w3_specs_by_id[rid]
            if not is_run_completed(
                rid,
                w3_res,
                w3_runs,
                require_eval=True,
                expected_spec_hash=sp_gh.spec_hash,
                expected_eval_hash=_expected_eval_hash_for_spec(sp_gh),
                expected_core6_eval_hash=_expected_core6_eval_hash_for_spec(sp_gh),
                wise_ft_lambdas=sp_gh.wise_ft_lambdas,
                expected_benchmarks=_expected_benchmarks_for_spec(sp_gh, None),
                require_export_probe_gate=True,
                expected_probe_sha256=CANONICAL_QWEN3_PROBE_SHA256,
            ):
                raise RuntimeError(f"Wave-3 {phase} child {rid} failed strict completion validation before PHASE_DONE!")
            mp = w3_res / f"metrics_{rid}.json"
            mp_sha = compute_bytes_sha256(mp)
            digests[mp.name] = mp_sha
            if HF_CLIENT is not None and HF_CLIENT.available:
                rem_m_fw3 = f"llm_neo_stage2_2027/forensics_wave3/{mp.name}"
                need_m_up = True
                if HF_CLIENT.file_exists(rem_m_fw3):
                    chk_m_tmp = fdir / f".chk_rem_m_{mp.name}.{os.getpid()}.tmp"
                    try:
                        if (
                            HF_CLIENT.download_file(rem_m_fw3, chk_m_tmp)
                            and chk_m_tmp.is_file()
                            and chk_m_tmp.stat().st_size > 0
                            and compute_bytes_sha256(chk_m_tmp) == mp_sha
                        ):
                            need_m_up = False
                    finally:
                        chk_m_tmp.unlink(missing_ok=True)
                if need_m_up:
                    if not HF_CLIENT.upload_file(mp, rem_m_fw3, commit_message=f"neo_modern: archive {phase} {mp.name}"):
                        raise RuntimeError(f"Failed archiving {rem_m_fw3} to Private HF!")
        return digests

    if phase == "G4":
        fdir = eff_work / "forensics_wave3_g4"
        sum_p = fdir / "w3_g4_variance_decomposition.json"
        if not sum_p.is_file():
            raise RuntimeError(f"Wave-3 G4 missing mandatory summary {sum_p} before PHASE_DONE publication!")
        sum_obj = json.loads(sum_p.read_text(encoding="utf-8"))
        cohort_arts_g4 = sum_obj.get("artifacts_sha256") if isinstance(sum_obj, dict) else None
        if not isinstance(sum_obj, dict) or sum_obj.get("phase") != "G4" or not isinstance(cohort_arts_g4, dict) or not cohort_arts_g4:
            raise RuntimeError(f"Wave-3 G4 summary {sum_p} is malformed or missing artifacts_sha256!")
        g4_targets_to_verify = _validate_forensic_cohort_summary_accounting("G4", sum_obj)
        # Explicitly verify all 4 authoritative G2 comparison files exist upfront before scanning G4 target summaries!
        for g2_req_rid in W3_G2_RUN_IDS:
            req_cmp_p = eff_work / "forensics_wave3" / f"g2_dual_export_comparison_{g2_req_rid}.json"
            if not req_cmp_p.is_file():
                raise RuntimeError(f"Wave-3 G4 missing mandatory authoritative G2 comparison file {req_cmp_p}!")
        digests[sum_p.name] = compute_bytes_sha256(sum_p)
        canon_g4_gold: dict[str, dict[str, str]] | None = None
        seen_g4_bundle_shas: set[str] = set()
        seen_g4_export_shas: set[str] = set()
        seen_g4_gate_sigs: set[tuple[Any, ...]] = set()
        expected_g4_art_keys: set[str] = set()
        for g4_t in g4_targets_to_verify:
            fn = f"forensic_summary_{g4_t}.json"
            p = fdir / fn
            if not p.is_file():
                raise RuntimeError(f"Wave-3 G4 missing mandatory target summary {p} before PHASE_DONE publication!")
            obj = json.loads(p.read_text(encoding="utf-8"))
            ifaces_g4 = obj.get("interfaces") if isinstance(obj, dict) else None
            raw_map_g4 = obj.get("raw_text_archives_by_interface") if isinstance(obj, dict) else None
            if (
                not isinstance(obj, dict)
                or obj.get("label") != g4_t
                or not isinstance(ifaces_g4, dict)
                or set(ifaces_g4.keys()) != set(G4_REQUIRED_INTERFACES)
                or not isinstance(raw_map_g4, dict)
                or set(raw_map_g4.keys()) != set(G4_REQUIRED_INTERFACES)
                or not obj.get("diagnostic_protocol_hash")
            ):
                raise RuntimeError(f"Wave-3 G4 summary {p} is empty, label-mismatched, or lacks exact 5 required interfaces!")
            _validate_forensic_target_summary_identity("G4", g4_t, obj, w3_specs_by_id=w3_specs_by_id, eff_work=eff_work)
            if obj.get("is_bundle") is True:
                bw_g4 = str(obj.get("bundle_weights_sha256") or "")
                ew_g4 = str(obj.get("evaluated_export_weights_sha256") or "")
                pg_g4 = obj.get("probe_consistency_gate") or {}
                gsig_g4 = (
                    pg_g4.get("exported_weights_sha256"),
                    pg_g4.get("exported_probe_ce"),
                    pg_g4.get("inproc_final_probe_ce"),
                )
                if bw_g4 in seen_g4_bundle_shas or ew_g4 in seen_g4_export_shas or gsig_g4 in seen_g4_gate_sigs:
                    raise RuntimeError(
                        f"Wave-3 G4 detected reused bundle/export weights or probe_consistency_gate receipt on {g4_t}!"
                    )
                seen_g4_bundle_shas.add(bw_g4)
                seen_g4_export_shas.add(ew_g4)
                seen_g4_gate_sigs.add(gsig_g4)
            fn_sha = compute_bytes_sha256(p)
            if cohort_arts_g4.get(fn) != fn_sha:
                raise RuntimeError(f"Wave-3 G4 summary {fn} digest {fn_sha} != cohort summary digest {cohort_arts_g4.get(fn)!r}!")
            digests[fn] = fn_sha
            expected_g4_art_keys.add(fn)
            for g4_if in G4_REQUIRED_INTERFACES:
                if not isinstance(ifaces_g4.get(g4_if), dict) or not raw_map_g4.get(g4_if):
                    raise RuntimeError(f"Wave-3 G4 target {g4_t} has null or missing interface {g4_if!r}!")
                arc_fn = Path(str(raw_map_g4[g4_if])).name
                if arc_fn not in (f"forensic_texts_{g4_t}_{g4_if}.jsonl.zst", f"forensic_texts_{g4_t}_{g4_if}.jsonl.gz"):
                    raise RuntimeError(f"Wave-3 G4 summary {fn} references unexpected raw archive {arc_fn!r} for {g4_if}!")
                arc_p = fdir / arc_fn
                cur_g4_gold: dict[str, dict[str, str]] = {}
                if not _decompress_and_verify_forensic_raw_archive(
                    arc_p,
                    expected_label=g4_t,
                    expected_interface=g4_if,
                    expected_bench_summary=ifaces_g4[g4_if],
                    require_bench_summary=True,
                    out_gold_by_bench=cur_g4_gold,
                    rescore_generations=True,
                ):
                    raise RuntimeError(f"Wave-3 G4 raw archive {arc_p} failed bound label/interface/rescored-generation verification!")
                if canon_g4_gold is None:
                    canon_g4_gold = {k: dict(v) for k, v in cur_g4_gold.items()}
                elif cur_g4_gold != canon_g4_gold:
                    raise RuntimeError(f"Wave-3 G4 inconsistent item-to-gold mapping across archives at {arc_p}!")
                arc_sha = compute_bytes_sha256(arc_p)
                if cohort_arts_g4.get(arc_fn) != arc_sha:
                    raise RuntimeError(f"Wave-3 G4 raw archive {arc_fn} digest {arc_sha} != cohort summary digest {cohort_arts_g4.get(arc_fn)!r}!")
                digests[arc_fn] = arc_sha
                expected_g4_art_keys.add(arc_fn)
        if set(cohort_arts_g4.keys()) != expected_g4_art_keys:
            raise RuntimeError(
                f"Wave-3 G4 cohort artifacts_sha256 keys {sorted(cohort_arts_g4.keys())} != expected {sorted(expected_g4_art_keys)}!"
            )
        return digests

    raise ValueError(f"Unknown Wave-3 phase {phase!r}")


def _is_valid_phase_done_marker_doc(
    pred: str,
    doc: Any,
    *,
    expected_attempt_id: str | None = None,
    expected_owner_token: str | None = None,
) -> bool:
    if not isinstance(doc, dict) or doc.get("phase") != pred or doc.get("status") != "done":
        return False
    allowed_owners = AUTHORIZED_WAVE3_PHASE_OWNERS.get(pred)
    if not allowed_owners:
        return False
    doc_role = doc.get("role")
    if not isinstance(doc_role, str) or not doc_role.strip() or doc_role not in allowed_owners:
        return False
    doc_attempt = doc.get("attempt_id")
    if not isinstance(doc_attempt, str) or not doc_attempt.strip():
        return False
    doc_owner = doc.get("owner_token")
    if not isinstance(doc_owner, str) or not doc_owner.strip():
        return False
    req_attempt = expected_attempt_id if expected_attempt_id is not None else os.environ.get("NEO_WAVE3_ATTEMPT_ID")
    if not req_attempt or not str(req_attempt).strip() or doc_attempt.strip() != str(req_attempt).strip():
        return False
    if expected_owner_token is not None and doc_owner.strip() != str(expected_owner_token).strip():
        return False
    arts = doc.get("artifacts_sha256")
    if not isinstance(arts, dict) or not arts:
        return False
    for k, v in arts.items():
        if not isinstance(k, str) or not k or Path(k).name != k or k.endswith(".tmp"):
            return False
        if not isinstance(v, str) or len(v) != 64:
            return False
        if any(c not in "0123456789abcdefABCDEF" for c in v):
            return False
    if pred == "G1":
        if "w3_g1_historical_forensics_summary.json" not in arts:
            return False
        if not all(fn in arts for fn in G1_REQUIRED_SUMMARIES):
            return False
        for g1_t in G1_REQUIRED_TARGETS:
            if not any(
                f"forensic_texts_{g1_t}_4shot_plain{ext}" in arts for ext in (".jsonl.zst", ".jsonl.gz")
            ):
                return False
    elif pred == "G2":
        if not all(f"g2_dual_export_comparison_{rid}.json" in arts for rid in W3_G2_RUN_IDS):
            return False
    elif pred == "G3":
        if "w3_g3_counterbalanced_summary.json" not in arts:
            return False
        if not all(f"metrics_{rid}.json" in arts for rid in W3_G3_RUN_IDS):
            return False
    elif pred == "H3":
        if "w3_h3_1024_ablation_summary.json" not in arts:
            return False
        if not all(f"metrics_{rid}.json" in arts for rid in W3_H3_RUN_IDS):
            return False
    elif pred == "G4":
        if "w3_g4_variance_decomposition.json" not in arts:
            return False
        if not all(fn in arts for fn in G4_REQUIRED_SUMMARIES):
            return False
        for g4_t in G4_REQUIRED_TARGETS:
            for g4_if in G4_REQUIRED_INTERFACES:
                if not any(
                    f"forensic_texts_{g4_t}_{g4_if}{ext}" in arts for ext in (".jsonl.zst", ".jsonl.gz")
                ):
                    return False
    return True


def _require_hf_revision(eff_hf: Any, context: str) -> str:
    get_rev = getattr(eff_hf, "get_repo_revision", None)
    if not callable(get_rev):
        raise RuntimeError(f"Refusing {context}: HF client does not expose mandatory get_repo_revision() for CAS!")
    rev = get_rev()
    if not rev or not str(rev).strip():
        raise RuntimeError(f"Refusing {context}: Private HF revision SHA unavailable for mandatory CAS!")
    return str(rev).strip()


def _cas_upload_phase_marker(eff_hf: Any, local_p: Path, remote_p: str, commit_msg: str, *, parent_rev: str) -> bool:
    """Strictly upload a phase marker using mandatory revision-pinned CAS (never falling back to unconditional upload!)."""
    if not parent_rev or not str(parent_rev).strip():
        raise RuntimeError(f"Refusing CAS upload of {remote_p} without non-empty parent_rev!")
    return bool(
        eff_hf.upload_file(
            local_p,
            remote_p,
            commit_message=commit_msg,
            parent_commit=str(parent_rev).strip(),
            require_cas=True,
        )
    )


def _cas_delete_phase_marker(eff_hf: Any, remote_p: str, commit_msg: str, *, parent_rev: str) -> bool:
    """Strictly delete a phase marker using mandatory revision-pinned CAS (never performing unconditional delete!)."""
    if not parent_rev or not str(parent_rev).strip():
        raise RuntimeError(f"Refusing CAS delete of {remote_p} without non-empty parent_rev!")
    return bool(
        eff_hf.delete_file(
            remote_p,
            commit_message=commit_msg,
            parent_commit=str(parent_rev).strip(),
            require_cas=True,
        )
    )


def _begin_wave3_phase_attempt(
    phase: str,
    *,
    role: str | None = None,
    work_dir: Path | None = None,
    hf_client: Any = None,
    attempt_id: str | None = None,
    owner_token: str | None = None,
) -> tuple[str, str]:
    """Publish PHASE_IN_PROGRESS FIRST with unique per-start owner_token via mandatory CAS, then CAS-clear stale terminal markers."""
    eff_role = role if role is not None else ROLE
    allowed_owners = AUTHORIZED_WAVE3_PHASE_OWNERS.get(phase, ())
    if eff_role not in allowed_owners:
        raise RuntimeError(f"Role {eff_role!r} is NOT an authorized single-writer owner for Wave-3 phase {phase!r} (allowed={allowed_owners})!")
    eff_work = Path(work_dir) if work_dir is not None else WORK
    eff_hf = hf_client if hf_client is not None else HF_CLIENT
    eff_attempt_id = str(attempt_id).strip() if (attempt_id and str(attempt_id).strip()) else _current_wave3_attempt_id()
    eff_owner_token = (
        str(owner_token).strip()
        if (owner_token and str(owner_token).strip())
        else f"{eff_attempt_id}:{eff_role}:{os.getpid()}:{os.urandom(8).hex()}"
    )
    m_dir = eff_work / "forensics_wave3"
    m_dir.mkdir(parents=True, exist_ok=True)
    inprog_fn = f"PHASE_IN_PROGRESS_{phase}.json"
    inprog_p = m_dir / inprog_fn
    inprog_tmp = m_dir / f".{inprog_fn}.tmp"
    inprog_tmp.write_text(
        json.dumps(
            {
                "phase": phase,
                "role": eff_role,
                "attempt_id": eff_attempt_id,
                "owner_token": eff_owner_token,
                "status": "in_progress",
                "ts": time.time(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(str(inprog_tmp), str(inprog_p))
    rem_inprog = f"llm_neo_stage2_2027/forensics_wave3/{inprog_fn}"
    if eff_hf is not None and eff_hf.available:
        cas_ok = False
        for _cas_try in range(20):
            cur_rev = _require_hf_revision(eff_hf, f"begin_wave3_phase_attempt({phase})")
            if _cas_upload_phase_marker(
                eff_hf,
                inprog_p,
                rem_inprog,
                f"neo_modern: wave3 {inprog_fn} ({eff_owner_token})",
                parent_rev=cur_rev,
            ):
                cas_ok = True
                break
            if "PYTEST_CURRENT_TEST" not in os.environ and _cas_try < 19:
                time.sleep(0.8 + random.uniform(0.3, 1.8))
        if not cas_ok:
            raise RuntimeError(f"Failed mandatory CAS publication of {inprog_fn} to Private HF!")
    for stale_fn in (f"PHASE_DONE_{phase}.json", f"PHASE_FAILED_{phase}.json"):
        (m_dir / stale_fn).unlink(missing_ok=True)
        if eff_hf is not None and eff_hf.available:
            rem_stale = f"llm_neo_stage2_2027/forensics_wave3/{stale_fn}"
            del_done = False
            for _cas_try in range(20):
                del_rev = _require_hf_revision(eff_hf, f"clear_stale_{stale_fn}")
                cur_ip = _read_phase_marker_doc(
                    inprog_fn, hf_client=eff_hf, work_dir=eff_work, revision=del_rev, require_revision=True
                )
                if not isinstance(cur_ip, dict) or cur_ip.get("owner_token") != eff_owner_token:
                    raise RuntimeError(
                        f"Phase {phase} attempt {eff_owner_token!r} superseded while clearing stale {stale_fn}!"
                    )
                if not eff_hf.file_exists(rem_stale, revision=del_rev, require_revision=True):
                    del_done = True
                    break
                if _cas_delete_phase_marker(
                    eff_hf,
                    rem_stale,
                    f"neo_modern: invalidate stale {stale_fn} ({eff_owner_token})",
                    parent_rev=del_rev,
                ):
                    del_done = True
                    break
                if "PYTEST_CURRENT_TEST" not in os.environ and _cas_try < 19:
                    time.sleep(0.8 + random.uniform(0.3, 1.8))
            if not del_done:
                raise RuntimeError(f"Failed CAS deletion of stale remote {stale_fn} before starting Wave-3 {phase}!")
    return eff_attempt_id, eff_owner_token


def _publish_wave3_phase_marker(
    phase: str,
    *,
    succeeded: bool,
    detail: str = "",
    artifacts_sha256: dict[str, str] | None = None,
    role: str | None = None,
    work_dir: Path | None = None,
    hf_client: Any = None,
    attempt_id: str | None = None,
    owner_token: str | None = None,
) -> None:
    eff_role = role if role is not None else ROLE
    eff_work = Path(work_dir) if work_dir is not None else WORK
    eff_hf = hf_client if hf_client is not None else HF_CLIENT
    eff_attempt_id = str(attempt_id).strip() if (attempt_id and str(attempt_id).strip()) else _current_wave3_attempt_id()
    eff_owner_token = str(owner_token or "").strip()
    if not eff_owner_token:
        raise RuntimeError(f"Refusing to publish Wave-3 {phase} marker without unique per-start owner_token!")
    m_dir = eff_work / "forensics_wave3"
    m_dir.mkdir(parents=True, exist_ok=True)
    fn = f"PHASE_DONE_{phase}.json" if succeeded else f"PHASE_FAILED_{phase}.json"
    p = m_dir / fn
    payload: dict[str, object] = {
        "phase": phase,
        "role": eff_role,
        "attempt_id": eff_attempt_id,
        "owner_token": eff_owner_token,
        "status": "done" if succeeded else "failed",
        "detail": detail,
        "ts": time.time(),
    }
    if succeeded:
        if eff_role not in AUTHORIZED_WAVE3_PHASE_OWNERS.get(phase, ()):
            raise RuntimeError(f"Unauthorized role {eff_role!r} cannot publish PHASE_DONE_{phase}.json!")
        payload["artifacts_sha256"] = dict(artifacts_sha256 or {})
        if not _is_valid_phase_done_marker_doc(
            phase, payload, expected_attempt_id=eff_attempt_id, expected_owner_token=eff_owner_token
        ):
            raise RuntimeError(f"Refusing to publish incomplete PHASE_DONE_{phase}.json payload!")

    if eff_hf is None or not eff_hf.available:
        live_inprog_loc = _read_phase_marker_doc(f"PHASE_IN_PROGRESS_{phase}.json", hf_client=None, work_dir=eff_work)
        if not isinstance(live_inprog_loc, dict) or live_inprog_loc.get("owner_token") != eff_owner_token:
            raise RuntimeError(
                f"Refusing local publication of {fn} for superseded/unbound owner_token={eff_owner_token!r}!"
            )

    tmp = m_dir / f".{fn}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if eff_hf is not None and eff_hf.available:
        # Commit terminal marker FIRST with ownership check & CAS bound to the EXACT SAME revision!
        rem_fn = f"llm_neo_stage2_2027/forensics_wave3/{fn}"
        committed_terminal = False
        for _cas_try in range(20):
            cur_rev = _require_hf_revision(eff_hf, f"publish_{fn}")
            live_ip = _read_phase_marker_doc(
                f"PHASE_IN_PROGRESS_{phase}.json",
                hf_client=eff_hf,
                work_dir=eff_work,
                revision=cur_rev,
                require_revision=True,
            )
            if (
                not isinstance(live_ip, dict)
                or str(live_ip.get("attempt_id") or "").strip() != eff_attempt_id
                or str(live_ip.get("owner_token") or "").strip() != eff_owner_token
            ):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Refusing to publish {fn} for superseded owner_token={eff_owner_token!r} "
                    f"(active={live_ip.get('owner_token') if isinstance(live_ip, dict) else None!r})!"
                )
            if succeeded:
                if not _reconcile_phase_done_remote_artifacts(
                    phase,
                    {"artifacts_sha256": dict(artifacts_sha256 or {})},
                    hf_client=eff_hf,
                    work_dir=eff_work,
                    revision=cur_rev,
                ):
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Refusing to publish PHASE_DONE_{phase}.json: remote artifact map or byte-digest authentication failed at revision {cur_rev}!"
                    )
            if _cas_upload_phase_marker(
                eff_hf,
                tmp,
                rem_fn,
                f"neo_modern: wave3 {fn} ({eff_owner_token})",
                parent_rev=cur_rev,
            ):
                committed_terminal = True
                break
            if "PYTEST_CURRENT_TEST" not in os.environ and _cas_try < 19:
                time.sleep(0.8 + random.uniform(0.3, 1.8))
        if not committed_terminal:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Failed mandatory CAS publication of Wave-3 phase marker {fn} to Private HF!")

        stale_opposite = f"PHASE_FAILED_{phase}.json" if succeeded else f"PHASE_DONE_{phase}.json"
        for rem_to_clear in (
            f"llm_neo_stage2_2027/forensics_wave3/{stale_opposite}",
            f"llm_neo_stage2_2027/forensics_wave3/PHASE_IN_PROGRESS_{phase}.json",
        ):
            for _cas_try in range(20):
                cl_rev = _require_hf_revision(eff_hf, f"cleanup_after_{fn}")
                cur_term = _read_phase_marker_doc(
                    fn, hf_client=eff_hf, work_dir=eff_work, revision=cl_rev, require_revision=True
                )
                if not isinstance(cur_term, dict) or cur_term.get("owner_token") != eff_owner_token:
                    break
                if rem_to_clear.endswith(f"PHASE_IN_PROGRESS_{phase}.json"):
                    cur_ip2 = _read_phase_marker_doc(
                        f"PHASE_IN_PROGRESS_{phase}.json",
                        hf_client=eff_hf,
                        work_dir=eff_work,
                        revision=cl_rev,
                        require_revision=True,
                    )
                    if not isinstance(cur_ip2, dict) or cur_ip2.get("owner_token") != eff_owner_token:
                        break
                elif not eff_hf.file_exists(rem_to_clear, revision=cl_rev, require_revision=True):
                    break
                if _cas_delete_phase_marker(
                    eff_hf,
                    rem_to_clear,
                    f"neo_modern: clear {Path(rem_to_clear).name} ({eff_owner_token})",
                    parent_rev=cl_rev,
                ):
                    break
                if "PYTEST_CURRENT_TEST" not in os.environ and _cas_try < 19:
                    time.sleep(0.8 + random.uniform(0.3, 1.8))

        # Mandatory post-cleanup ownership & terminal consistency confirmation before releasing local markers/events!
        fin_rev = _require_hf_revision(eff_hf, f"confirm_terminal_{fn}")
        fin_term = _read_phase_marker_doc(
            fn, hf_client=eff_hf, work_dir=eff_work, revision=fin_rev, require_revision=True
        )
        fin_ip = _read_phase_marker_doc(
            f"PHASE_IN_PROGRESS_{phase}.json",
            hf_client=eff_hf,
            work_dir=eff_work,
            revision=fin_rev,
            require_revision=True,
        )
        fin_opp = _read_phase_marker_doc(
            stale_opposite,
            hf_client=eff_hf,
            work_dir=eff_work,
            revision=fin_rev,
            require_revision=True,
        )
        if (
            not isinstance(fin_term, dict)
            or str(fin_term.get("attempt_id") or "").strip() != eff_attempt_id
            or str(fin_term.get("owner_token") or "").strip() != eff_owner_token
            or fin_ip is not None
            or fin_opp is not None
            or (
                succeeded
                and (
                    fin_term.get("artifacts_sha256") != dict(artifacts_sha256 or {})
                    or not _reconcile_phase_done_remote_artifacts(
                        phase,
                        fin_term,
                        hf_client=eff_hf,
                        work_dir=eff_work,
                        revision=fin_rev,
                    )
                )
            )
        ):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Terminal cleanup/ownership/artifact readback failed for {fn} at revision {fin_rev} "
                f"(owner={fin_term.get('owner_token') if isinstance(fin_term, dict) else None!r}, "
                f"in_progress_present={fin_ip is not None}, opposite_present={fin_opp is not None})!"
            )

    os.replace(str(tmp), str(p))
    if succeeded:
        (m_dir / f"PHASE_FAILED_{phase}.json").unlink(missing_ok=True)
    else:
        (m_dir / f"PHASE_DONE_{phase}.json").unlink(missing_ok=True)
    local_inprog_p = m_dir / f"PHASE_IN_PROGRESS_{phase}.json"
    if local_inprog_p.is_file():
        try:
            loc_ip = json.loads(local_inprog_p.read_text(encoding="utf-8"))
            if isinstance(loc_ip, dict) and str(loc_ip.get("owner_token") or "").strip() == eff_owner_token:
                local_inprog_p.unlink(missing_ok=True)
        except Exception:
            pass


def _read_phase_marker_doc(
    fn: str,
    *,
    hf_client: Any = None,
    work_dir: Path | None = None,
    revision: str | None = None,
    require_revision: bool = False,
) -> dict | None:
    eff_work = Path(work_dir) if work_dir is not None else WORK
    eff_hf = hf_client if hf_client is not None else HF_CLIENT
    remote_p = f"llm_neo_stage2_2027/forensics_wave3/{fn}"
    if eff_hf is not None and eff_hf.available:
        try:
            if revision is not None:
                exists_ok = eff_hf.file_exists(remote_p, revision=revision, require_revision=require_revision)
            else:
                exists_ok = eff_hf.file_exists(remote_p)
        except Exception:
            return {"status": "exists_check_failed"}
        if not exists_ok:
            return None
        dl_tmp = eff_work / "forensics_wave3" / f".remote_check_{fn}.{os.getpid()}.tmp"
        dl_tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            if revision is not None:
                dl_ok = eff_hf.download_file(remote_p, dl_tmp, revision=revision, require_revision=require_revision)
            else:
                dl_ok = eff_hf.download_file(remote_p, dl_tmp)
            if not dl_ok:
                return {"status": "download_failed"}
            obj = json.loads(dl_tmp.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {"status": "malformed"}
        except Exception:
            return {"status": "malformed"}
        finally:
            dl_tmp.unlink(missing_ok=True)
    local_p = eff_work / "forensics_wave3" / fn
    if local_p.is_file():
        try:
            obj = json.loads(local_p.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {"status": "malformed"}
        except Exception:
            return {"status": "malformed"}
    return None


def _reconcile_phase_done_remote_artifacts(
    pred: str,
    done_doc: dict,
    *,
    hf_client: Any = None,
    work_dir: Path | None = None,
    revision: str | None = None,
) -> bool:
    eff_work = Path(work_dir) if work_dir is not None else WORK
    eff_hf = hf_client if hf_client is not None else HF_CLIENT
    if eff_hf is None or not eff_hf.available:
        return True
    arts = done_doc.get("artifacts_sha256")
    if not isinstance(arts, dict) or not arts:
        return False
    for art_k, art_v in arts.items():
        if (
            not isinstance(art_k, str)
            or not art_k
            or Path(art_k).name != art_k
            or art_k.endswith(".tmp")
            or not isinstance(art_v, str)
            or len(art_v) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in art_v)
        ):
            return False
    if pred == "G1":
        if "w3_g1_historical_forensics_summary.json" not in arts or not all(fn in arts for fn in G1_REQUIRED_SUMMARIES):
            return False
        for g1_t in G1_REQUIRED_TARGETS:
            if not any(f"forensic_texts_{g1_t}_4shot_plain{ext}" in arts for ext in (".jsonl.zst", ".jsonl.gz")):
                return False
    elif pred == "G2":
        if set(arts.keys()) != {f"g2_dual_export_comparison_{rid}.json" for rid in W3_G2_RUN_IDS}:
            return False
    elif pred == "G3":
        if "w3_g3_counterbalanced_summary.json" not in arts or not all(f"metrics_{rid}.json" in arts for rid in W3_G3_RUN_IDS):
            return False
    elif pred == "H3":
        if "w3_h3_1024_ablation_summary.json" not in arts or not all(f"metrics_{rid}.json" in arts for rid in W3_H3_RUN_IDS):
            return False
    elif pred == "G4":
        if "w3_g4_variance_decomposition.json" not in arts or not all(fn in arts for fn in G4_REQUIRED_SUMMARIES):
            return False
        for g4_t in G4_REQUIRED_TARGETS:
            for g4_if in G4_REQUIRED_INTERFACES:
                if not any(f"forensic_texts_{g4_t}_{g4_if}{ext}" in arts for ext in (".jsonl.zst", ".jsonl.gz")):
                    return False
    from neo_modern.tools.wave3_decisive_verification import validate_g2_immutable_manifest

    w3_specs_by_id_rec = {s.run_id: s for s in _ALL_W3_SPECS}
    exp_sub_rec = getattr(eff_hf, "subdir", None) or "llm_neo_stage2_2027"
    for art_fn, exp_sha in sorted(arts.items()):
        # G2 comparison pointers MUST reside exclusively at their canonical CAS path (zero fallback to convenience mirrors)!
        if pred == "G2" or art_fn.startswith("g2_dual_export_comparison_"):
            rem_candidates: tuple[str, ...] = (f"{exp_sub_rec}/forensics_wave3/{art_fn}",)
        else:
            rem_candidates = (
                f"{exp_sub_rec}/forensics_wave3/{art_fn}",
                f"{exp_sub_rec}/results/forensic_forensics_wave3_{art_fn}",
                f"{exp_sub_rec}/results/forensic_forensics_wave3_{pred.lower()}_{art_fn}",
                f"{exp_sub_rec}/results/forensic_g1_{art_fn}",
            )
        matched_rem: str | None = None
        for rc_p in rem_candidates:
            try:
                ex = (
                    eff_hf.file_exists(rc_p, revision=revision, require_revision=True)
                    if revision is not None
                    else eff_hf.file_exists(rc_p)
                )
            except Exception:
                return False
            if ex:
                matched_rem = rc_p
                break
        if matched_rem is None:
            return False
        dl_tmp = eff_work / "forensics_wave3" / f".verify_art_{Path(art_fn).name}.{os.getpid()}.tmp"
        dl_tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            dl_ok = (
                eff_hf.download_file(matched_rem, dl_tmp, revision=revision, require_revision=True)
                if revision is not None
                else eff_hf.download_file(matched_rem, dl_tmp)
            )
            if not dl_ok:
                return False
            if (not dl_tmp.is_file()) or dl_tmp.stat().st_size <= 0 or compute_bytes_sha256(dl_tmp) != exp_sha:
                return False
            if pred == "G2" and art_fn.startswith("g2_dual_export_comparison_") and art_fn.endswith(".json"):
                g2_rid_rec = art_fn[len("g2_dual_export_comparison_") : -len(".json")]
                sp_g2_rec = w3_specs_by_id_rec.get(g2_rid_rec)
                if sp_g2_rec is None:
                    return False
                cmp_doc_rec = json.loads(dl_tmp.read_text(encoding="utf-8"))
                val_imm_rec = validate_g2_immutable_manifest(sp_g2_rec, cmp_doc_rec, expected_subdir=exp_sub_rec)
                if val_imm_rec is None:
                    return False
                imm_pref_rec, imm_shas_rec, _, _ = val_imm_rec
                for imm_fn_rec, exp_imm_sha in sorted(imm_shas_rec.items()):
                    rem_imm_rec = f"{imm_pref_rec}/{imm_fn_rec}"
                    ex_imm = (
                        eff_hf.file_exists(rem_imm_rec, revision=revision, require_revision=True)
                        if revision is not None
                        else eff_hf.file_exists(rem_imm_rec)
                    )
                    if not ex_imm:
                        return False
                    imm_dl_tmp = eff_work / "forensics_wave3" / f".verify_imm_{Path(imm_fn_rec).name}.{os.getpid()}.tmp"
                    try:
                        dl_imm_ok = (
                            eff_hf.download_file(rem_imm_rec, imm_dl_tmp, revision=revision, require_revision=True)
                            if revision is not None
                            else eff_hf.download_file(rem_imm_rec, imm_dl_tmp)
                        )
                        if (
                            not dl_imm_ok
                            or not imm_dl_tmp.is_file()
                            or imm_dl_tmp.stat().st_size <= 0
                            or compute_bytes_sha256(imm_dl_tmp) != exp_imm_sha
                        ):
                            return False
                    finally:
                        imm_dl_tmp.unlink(missing_ok=True)
        except Exception:
            return False
        finally:
            dl_tmp.unlink(missing_ok=True)
    return True


def _is_cross_role_wave3_predecessor_failed(pred: str, hf_client: Any = None, work_dir: Path | None = None) -> bool:
    if _read_phase_marker_doc(f"PHASE_FAILED_{pred}.json", hf_client=hf_client, work_dir=work_dir) is not None:
        return True
    if _read_phase_marker_doc(f"PHASE_IN_PROGRESS_{pred}.json", hf_client=hf_client, work_dir=work_dir) is not None:
        return False
    done_doc = _read_phase_marker_doc(f"PHASE_DONE_{pred}.json", hf_client=hf_client, work_dir=work_dir)
    if done_doc is not None and not _is_valid_phase_done_marker_doc(pred, done_doc):
        return True
    return False


def _is_cross_role_wave3_predecessor_completed(pred: str, hf_client: Any = None, work_dir: Path | None = None) -> bool:
    eff_hf = hf_client if hf_client is not None else HF_CLIENT
    pin_rev: str | None = None
    if eff_hf is not None and eff_hf.available:
        get_rev = getattr(eff_hf, "get_repo_revision", None)
        if not callable(get_rev):
            return False
        raw_r1 = get_rev()
        if not raw_r1 or not str(raw_r1).strip():
            return False
        pin_rev = str(raw_r1).strip()

    for _stable_try in range(20):
        req_rev = pin_rev is not None
        if _read_phase_marker_doc(
            f"PHASE_FAILED_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev, require_revision=req_rev
        ) is not None:
            return False
        if _read_phase_marker_doc(
            f"PHASE_IN_PROGRESS_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev, require_revision=req_rev
        ) is not None:
            return False
        done_doc = _read_phase_marker_doc(
            f"PHASE_DONE_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev, require_revision=req_rev
        )
        if not _is_valid_phase_done_marker_doc(pred, done_doc):
            return False
        assert isinstance(done_doc, dict)
        init_attempt_id = str(done_doc.get("attempt_id") or "").strip()
        init_owner_token = str(done_doc.get("owner_token") or "").strip()
        init_arts = dict(done_doc.get("artifacts_sha256") or {})
        if not _reconcile_phase_done_remote_artifacts(pred, done_doc, hf_client=eff_hf, work_dir=work_dir, revision=pin_rev):
            return False
        if eff_hf is None or not eff_hf.available:
            if _read_phase_marker_doc(f"PHASE_FAILED_{pred}.json", hf_client=None, work_dir=work_dir) is not None:
                return False
            if _read_phase_marker_doc(f"PHASE_IN_PROGRESS_{pred}.json", hf_client=None, work_dir=work_dir) is not None:
                return False
            post_loc = _read_phase_marker_doc(f"PHASE_DONE_{pred}.json", hf_client=None, work_dir=work_dir)
            return bool(
                _is_valid_phase_done_marker_doc(
                    pred, post_loc, expected_attempt_id=init_attempt_id, expected_owner_token=init_owner_token
                )
                and isinstance(post_loc, dict)
                and post_loc.get("artifacts_sha256") == init_arts
            )
        raw_r2 = eff_hf.get_repo_revision()
        if not raw_r2 or not str(raw_r2).strip():
            return False
        pin_rev2 = str(raw_r2).strip()
        if pin_rev2 == pin_rev:
            return True
        # Repository HEAD moved during reconciliation: revalidate BOTH markers AND mutable/immutable artifact bytes at pin_rev2!
        if _read_phase_marker_doc(
            f"PHASE_FAILED_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev2, require_revision=True
        ) is not None:
            return False
        if _read_phase_marker_doc(
            f"PHASE_IN_PROGRESS_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev2, require_revision=True
        ) is not None:
            return False
        post_done_doc = _read_phase_marker_doc(
            f"PHASE_DONE_{pred}.json", hf_client=eff_hf, work_dir=work_dir, revision=pin_rev2, require_revision=True
        )
        if not _is_valid_phase_done_marker_doc(
            pred, post_done_doc, expected_attempt_id=init_attempt_id, expected_owner_token=init_owner_token
        ):
            return False
        assert isinstance(post_done_doc, dict)
        if post_done_doc.get("artifacts_sha256") != init_arts:
            return False
        pin_rev = pin_rev2
    return False


def wait_for_wave3_predecessors(phase: str, phys_gpu: int, stream_tag: str) -> None:
    preds = list(WAVE3_PREDECESSORS.get(phase, ()))
    poll_sec = float(os.environ.get("NEO_WAVE3_CROSS_ROLE_POLL_SEC", "5.0"))
    timeout_sec = float(os.environ.get("NEO_WAVE3_CROSS_ROLE_TIMEOUT_SEC", "21600.0"))
    for pred in preds:
        if pred in SCHEDULED_WAVE3_PHASES:
            ev = WAVE3_PHASE_DONE_EVENTS[pred]
            while not ev.is_set():
                if GLOBAL_WAVE3_ABORT.is_set():
                    raise RuntimeError(
                        f"WAVE3 PHASE {phase} on GPU {phys_gpu} ({stream_tag}) aborted because predecessor/fleet phase failed!"
                    )
                ev.wait(timeout=1.0)
        # Always verify authoritative phase completion & reconciled artifact digests (even for same-node G2 -> G4)!
        t_wait0 = time.time()
        while True:
            if GLOBAL_WAVE3_ABORT.is_set() or _is_cross_role_wave3_predecessor_failed(pred):
                GLOBAL_WAVE3_ABORT.set()
                raise RuntimeError(
                    f"WAVE3 PHASE {phase} on GPU {phys_gpu} ({stream_tag}) aborted because predecessor {pred} failed!"
                )
            if _is_cross_role_wave3_predecessor_completed(pred):
                break
            if pred in SCHEDULED_WAVE3_PHASES or (time.time() - t_wait0) >= timeout_sec:
                GLOBAL_WAVE3_ABORT.set()
                raise RuntimeError(
                    f"WAVE3 PHASE {phase} on GPU {phys_gpu} ({stream_tag}) failed or timed out verifying predecessor {pred}!"
                )
            time.sleep(poll_sec)
    if GLOBAL_WAVE3_ABORT.is_set():
        raise RuntimeError(
            f"WAVE3 PHASE {phase} on GPU {phys_gpu} ({stream_tag}) aborted due to fleet-wide WAVE3 failure!"
        )


def run_one_item(phys_gpu: int, rid: str, stream_tag: str, is_companion: bool = False) -> None:
    env = dict(BASE_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    if is_companion:
        env["NEO_SECONDARY_STREAM"] = "1"

    if rid.startswith("WAVE3_PHASE:"):
        phase = rid.split(":", 1)[1]
        wait_for_wave3_predecessors(phase, phys_gpu, stream_tag)
        active_attempt_id, active_owner_token = _begin_wave3_phase_attempt(phase)
        log_file = LOG_DIR / f"gpu{phys_gpu}_{stream_tag}_wave3_{phase}.log"
        cmd = [
            PY, "-m", "neo_modern.tools.wave3_decisive_verification",
            "--phase", phase,
            "--work_root", str(WORK),
        ]
        print(
            f"[GPU{phys_gpu}-{stream_tag}] LAUNCH WAVE3 PHASE {phase} (attempt={active_attempt_id}, owner={active_owner_token})",
            flush=True,
        )
        with log_file.open("w") as lf:
            rc = subprocess.call(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
        print(f"[GPU{phys_gpu}-{stream_tag}] DONE WAVE3 PHASE {phase} rc={rc}", flush=True)
        # Handle subprocess failure FIRST before syncing any partial forensic artifacts!
        if rc != 0:
            GLOBAL_WAVE3_ABORT.set()
            try:
                _publish_wave3_phase_marker(
                    phase,
                    succeeded=False,
                    detail=f"rc={rc}",
                    attempt_id=active_attempt_id,
                    owner_token=active_owner_token,
                )
            except Exception:
                pass
            raise RuntimeError(f"WAVE3 PHASE {phase} on GPU {phys_gpu} failed with rc={rc} (see {log_file})")
        try:
            sync_forensic_jsons()
            phase_arts = _collect_validated_phase_artifacts_sha256(phase)
            _publish_wave3_phase_marker(
                phase,
                succeeded=True,
                detail="ok",
                artifacts_sha256=phase_arts,
                attempt_id=active_attempt_id,
                owner_token=active_owner_token,
            )
        except Exception as sync_exc:
            GLOBAL_WAVE3_ABORT.set()
            try:
                _publish_wave3_phase_marker(
                    phase,
                    succeeded=False,
                    detail=str(sync_exc),
                    attempt_id=active_attempt_id,
                    owner_token=active_owner_token,
                )
            except Exception:
                pass
            raise
        if phase in WAVE3_PHASE_DONE_EVENTS:
            WAVE3_PHASE_DONE_EVENTS[phase].set()
        return

    sp = ALL_TRAIN.get(rid) or ALL_EVAL.get(rid)
    if sp is None:
        raise RuntimeError(f"[GPU{phys_gpu}-{stream_tag}] Unknown run_id {rid} in fleet plan!")

    is_train = rid in ALL_TRAIN
    is_2d1 = (sp.batch_group == "2D.1") and is_train
    is_2d2 = (sp.batch_group == "2D.2") and is_train
    ds_tag = getattr(sp, "dataset_tag", "qwen3_8b_10k") or "qwen3_8b_10k"
    if is_train and ds_tag not in CORPUS_MAP:
        raise RuntimeError(f"[GPU{phys_gpu}-{stream_tag}] Unmapped dataset_tag {ds_tag!r} for {rid}!")
    ds_p, pr_p = CORPUS_MAP.get(ds_tag, CORPUS_MAP["qwen3_8b_10k"])

    stream_runs_dir = WORK / f"runs_gpu{phys_gpu}_{stream_tag}"
    stream_runs_dir.mkdir(parents=True, exist_ok=True)

    req_eval = not (is_2d1 or is_2d2)
    req_ce_gate = bool(is_train and req_eval)
    exp_probe_sha = (
        (compute_bytes_sha256(pr_p) if Path(pr_p).is_file() else "__MISSING_SUPPLIED_PROBE__")
        if is_train
        else None
    )
    if is_run_completed(
        sp.run_id,
        RES_DIR,
        stream_runs_dir,
        require_eval=req_eval,
        expected_spec_hash=sp.spec_hash,
        expected_eval_hash=(_expected_eval_hash_for_spec(sp) if req_eval else None),
        expected_core6_eval_hash=(_expected_core6_eval_hash_for_spec(sp) if req_eval else None),
        wise_ft_lambdas=sp.wise_ft_lambdas,
        expected_benchmarks=(_expected_benchmarks_for_spec(sp, None) if req_eval else None),
        eval_only_source=(sp.eval_only_model_source if not is_train else None),
        require_export_probe_gate=req_ce_gate,
        expected_probe_sha256=exp_probe_sha,
    ):
        print(f"[GPU{phys_gpu}-{stream_tag}] ALREADY_VERIFIED_DONE {rid}", flush=True)
        return

    # Guarantee clean mb=4 on >=80GB datacenter cards for all replaced 1.7B/OLMo offline LoRA runs
    if is_train and sp.parameterization == "lora" and sp.on_policy_prob == 0.0 and "4b" not in rid:
        env["NEO_FORCE_MB"] = "4"

    save_steps_str = (
        "0" if (is_train and sp.parameterization in ("full", "full_kd", "same_module_dense")) else "100"
    )
    log_file = LOG_DIR / f"gpu{phys_gpu}_{stream_tag}_{rid}.log"
    cmd = [
        PY, "-m", "neo_modern.orchestrator",
        "--manifest", "stage2" if is_train else "stage2_eval_only",
        "--single_run_id", sp.run_id,
        "--tier", sp.tier,
        "--spec_json", json.dumps(asdict(sp)),
        "--output_root", str(stream_runs_dir),
        "--results_dir", str(RES_DIR),
        "--save_every_steps", save_steps_str,
    ]
    if is_train:
        cmd.extend(["--dataset_jsonl", ds_p, "--probe_jsonl", pr_p, "--require_probe"])
    if is_2d1 or is_2d2:
        cmd.append("--train_only_no_eval")

    print(f"[GPU{phys_gpu}-{stream_tag}] LAUNCH {rid} (ds={ds_tag})", flush=True)
    with log_file.open("w") as lf:
        rc = subprocess.call(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[GPU{phys_gpu}-{stream_tag}] DONE {rid} rc={rc}", flush=True)
    cleanup_run_scratch(rid, stream_runs_dir=stream_runs_dir, completed_ok=(rc == 0))
    if rc != 0:
        raise RuntimeError(f"Run {rid} on GPU {phys_gpu} ({stream_tag}) failed with rc={rc} (see {log_file})")


def run_gpu_dual_triple_streams(phys_gpu: int, pri_queue: list[str], comp1_queue: list[str], comp2_queue: list[str] | None = None) -> None:
    solo_heavy_active = threading.Event()
    comp_lock = threading.Lock()
    active_companions = [0]

    def companion_worker(q: list[str], tag: str, min_free_gib: float, delay_sec: float):
        try:
            time.sleep(delay_sec)
            for rid in q:
                if GLOBAL_WAVE3_ABORT.is_set():
                    if rid.startswith("WAVE3_PHASE:"):
                        record_worker_error(f"GPU{phys_gpu}-{tag} aborted dependent {rid} after fleet WAVE3 failure")
                    break
                req_free_gib = 52.0 if "qwen3_4b" in rid else min_free_gib
                while True:
                    if GLOBAL_WAVE3_ABORT.is_set():
                        break
                    if not solo_heavy_active.is_set() and gpu_free_gib(phys_gpu) >= req_free_gib:
                        with comp_lock:
                            if not solo_heavy_active.is_set():
                                active_companions[0] += 1
                                break
                    time.sleep(12)
                if GLOBAL_WAVE3_ABORT.is_set():
                    break
                try:
                    run_one_item(phys_gpu, rid, stream_tag=tag, is_companion=True)
                except BaseException as exc:
                    err_s = f"[GPU{phys_gpu}-{tag}] ERROR {rid}: {exc}"
                    print(err_s, flush=True)
                    record_worker_error(err_s)
                    if rid.startswith("WAVE3_PHASE:"):
                        GLOBAL_WAVE3_ABORT.set()
                        break
                finally:
                    with comp_lock:
                        active_companions[0] = max(0, active_companions[0] - 1)
                time.sleep(3)
        except BaseException as outer_exc:
            err_outer = f"[GPU{phys_gpu}-{tag}] FATAL WORKER EXCEPTION: {outer_exc}"
            print(err_outer, flush=True)
            record_worker_error(err_outer)
            GLOBAL_WAVE3_ABORT.set()

    threads: list[threading.Thread] = []
    try:
        if comp1_queue:
            t1 = threading.Thread(target=companion_worker, args=(comp1_queue, "COMP1", 34.0, 16.0), daemon=False)
            t1.start()
            threads.append(t1)
        if comp2_queue:
            t2 = threading.Thread(target=companion_worker, args=(comp2_queue, "COMP2", 38.0, 38.0), daemon=False)
            t2.start()
            threads.append(t2)

        for rid in pri_queue:
            if GLOBAL_WAVE3_ABORT.is_set() and rid.startswith("WAVE3_PHASE:"):
                err_ab = f"[GPU{phys_gpu}-PRI] ABORTING dependent {rid} after fleet WAVE3_PHASE failure!"
                print(err_ab, flush=True)
                record_worker_error(err_ab)
                break
            needs_solo = ("4b_fullkd" in rid) or ("4b_densekd" in rid)
            if needs_solo:
                solo_heavy_active.set()
                while True:
                    with comp_lock:
                        if active_companions[0] == 0:
                            break
                    time.sleep(5)
            try:
                run_one_item(phys_gpu, rid, stream_tag="PRI", is_companion=False)
            except BaseException as exc:
                err_s = f"[GPU{phys_gpu}-PRI] ERROR {rid}: {exc}"
                print(err_s, flush=True)
                record_worker_error(err_s)
                if rid.startswith("WAVE3_PHASE:"):
                    GLOBAL_WAVE3_ABORT.set()
                    break
            finally:
                if needs_solo:
                    solo_heavy_active.clear()
    except BaseException as pri_outer_exc:
        err_p = f"[GPU{phys_gpu}-PRI] FATAL STREAM EXCEPTION: {pri_outer_exc}"
        print(err_p, flush=True)
        record_worker_error(err_p)
        GLOBAL_WAVE3_ABORT.set()
    finally:
        for t in threads:
            t.join()
    print(f"[GPU{phys_gpu}] STREAM THREADS FINISHED (errors={len(WORKER_ERRORS)})", flush=True)


if ROLE == "H200_8X_GPUS_2_7":
    GPU_PLAN = {
        2: (
            # Single-writer ownership: H200_8X owns ONLY Wave-3 G1 (G2/G4 owned by KR_PRO6000_GPU_1; G3/H3 owned by JP_PRO6000_GPU_0)
            ["WAVE3_PHASE:G1"],
            # Clean H200 replacements: Batch 2B lowlr r=4 + u05_r64
            [
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr1e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr2p5e-06_s42",
                "s2b_qwen3_1p7b_u05_r64_lr7p07107e-06_s42",
            ],
            [
                "s2eval_base_qwen3_1p7b_base_7bench_s42",
                "s2eval_code_qwen3_1p7b_orig_P0_default_s42",
                "s2eval_code_qwen3_1p7b_orig_P1_no_fence_stop_s42",
                "s2eval_code_qwen3_1p7b_orig_P2_plain_unopened_s42",
                "s2eval_code_qwen3_1p7b_orig_P3_chat_template_s42",
            ],
        ),
        3: (
            # Clean H200 replacements: Batch 2B full623_r8 + lowlr r=8/16 (zero Wave-3 multi-writer collision!)
            [
                "s2b_qwen3_1p7b_skl_full623_r8_lr0p0002_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr1e-05_s42",
            ],
            [
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr2p5e-06_s42",
            ],
            [
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr1e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr2p5e-06_s42",
            ],
        ),
        4: (
            # Clean H200 replacements: Batch 2A PA-KD r=64 + SeqKD r=64
            [
                "s2a_qwen3_1p7b_pakd_align0_ce_only_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align1_standard_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_seqkd_r64_lr0p0002_s42",
            ],
            # Clean H200 replacements: SeqKD r=8 s43/s44 + Self-KD r=8/r=64
            [
                "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s43",
                "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s44",
                "s2a_qwen3_1p7b_selfkd_origtraj_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_selfkd_origtraj_r64_lr0p0002_s42",
            ],
            [
                "s2eval_code_qwen3_1p7b_pakd_r64_lr2e-04_P0_default_s42",
                "s2eval_code_qwen3_1p7b_pakd_r64_lr2e-04_P1_no_fence_stop_s42",
                "s2eval_code_qwen3_1p7b_pakd_r64_lr2e-04_P2_plain_unopened_s42",
                "s2eval_code_qwen3_1p7b_pakd_r64_lr2e-04_P3_chat_template_s42",
            ],
        ),
        5: (
            # Clean H200 verification: SKL r=64 multi-lambda + PA-KD r=8
            [
                "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align0_ce_only_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align1_standard_r8_lr2e-05_s42",
            ],
            [
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s43",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s44",
            ],
            [
                "s2eval_code_qwen3_1p7b_skl_r64_lr2e-04_P0_default_s42",
                "s2eval_code_qwen3_1p7b_skl_r64_lr2e-04_P1_no_fence_stop_s42",
                "s2eval_code_qwen3_1p7b_skl_r64_lr2e-04_P2_plain_unopened_s42",
                "s2eval_code_qwen3_1p7b_skl_r64_lr2e-04_P3_chat_template_s42",
            ],
        ),
        6: (
            # Rescue JP's 4B Full-KD 5e-6 + high-rank r=512 Batch 2B arms
            [
                "s2d1_qwen3_4b_fullkd_lr5e-06_s42",
                "s2b_qwen3_1p7b_u05_r512_lr2p5e-06_s42",
                "s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s43",
                "s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s44",
            ],
            # Clean H200 replacements: Batch 2B u1 r=32, 64 (3 seeds), 128
            [
                "s2b_qwen3_1p7b_u1_r32_lr5e-06_s42",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s42",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s43",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s44",
                "s2b_qwen3_1p7b_u1_r128_lr1p25e-06_s42",
            ],
            [],
        ),
        7: (
            # Clean H200 replacements: ALL 15 Batch 2D.2 OLMo-2-1B <- 7B runs + teacher/pruned base evals!
            [
                "s2d2_olmo2_fkl_r64_lr2e-05_s42",
                "s2d2_olmo2_fkl_r64_lr2e-05_s43",
                "s2d2_olmo2_fkl_r64_lr2e-05_s44",
                "s2d2_olmo2_fkl_r64_lr7e-05_s42",
                "s2d2_olmo2_rkl_r64_lr2e-05_s42",
                "s2d2_olmo2_rkl_r64_lr2e-05_s43",
                "s2d2_olmo2_rkl_r64_lr2e-05_s44",
                "s2d2_olmo2_rkl_r64_lr7e-05_s42",
            ],
            [
                "s2d2_olmo2_rkl_r8_lr2e-05_s42",
                "s2d2_olmo2_rkl_r8_lr2e-05_s43",
                "s2d2_olmo2_rkl_r8_lr2e-05_s44",
                "s2d2_olmo2_rkl_r256_lr2e-05_s42",
                "s2d2_olmo2_rkl_u1_r256_lr5e-06_s42",
                "s2d2_olmo2_seqkd_r64_lr2e-05_s42",
                "s2d2_olmo2_skl_r64_lr2e-05_s42",
            ],
            [
                "s2eval_base_olmo2_7b_teacher_7bench_s42",
                "s2eval_base_llama3_pruned_1b_base_7bench_s42",
            ],
        ),
    }
elif ROLE == "KR_PRO6000_GPU_1":
    # On-Demand Zero-Preemption Korea RTX PRO 6000 Blackwell Max-Q 95.6GB (GPU 1 ONLY; single-writer owner of G2 -> G4!)
    GPU_PLAN = {
        1: (
            # Primary Stream: Single-writer Wave-3 G2 (2x2 mb=1 vs mb=4 x dual-export + tensor comparison) -> G4
            ["WAVE3_PHASE:G2", "WAVE3_PHASE:G4"],
            # Companion Stream: Resume banked 100-step encrypted checkpoints + clean 2A/2B anchors
            [
                "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s43",
                "s2a_qwen3_1p7b_seqkd_r8_lr2e-05_s44",
                "s2b_qwen3_1p7b_skl_full623_r8_lr0p0002_s42",
                "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align0_ce_only_r64_lr0p0002_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr1e-05_s42",
                "s2b_qwen3_1p7b_u1_r32_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr1e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr2p5e-06_s42",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s42",
            ],
            [],
        )
    }
elif ROLE == "KR_PRO6000_GPU_0":
    # Card D (80GB A100 or 96GB PRO 6000): Strictly disjoint shard 4/4:
    # Remaining Batch 2C mid-ckpts + Batch 2D.3 Qwen3.5 Gated DeltaNet + remaining 2B r=16 low-LR & 2D.1 4B LoRA
    GPU_PLAN = {
        0: (
            [
                "s2c_qwen3_1p7b_gkd_skl_ce05_r8_lr2e-05_s42",
                "s2c_qwen3_1p7b_gkd_skl_ce05_r64_lr0p0002_s42",
                "s2c_qwen3_1p7b_offline_mixed_srkl_r8_lr2e-05_s42",
                "s2d3_qwen35_seqkd_r64_lr2e-05_s42",
                "s2d3_qwen35_fkl_r64_lr2e-05_s42",
                "s2d3_qwen35_skl_r8_lr2e-05_s42",
                "s2d3_qwen35_skl_r64_lr2e-05_s42",
                "s2d3_qwen35_skl_r256_lr2e-05_s42",
                "s2d3_qwen35_pakd_r16_lr2e-05_s42",
                "s2d3_qwen35_skl_r64_lr0p0002_s42",
            ],
            [
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr1e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r16_lr2p5e-06_s42",
                "s2d1_qwen3_4b_skl_lowlr_r16_lr1e-05_s42",
                "s2d1_qwen3_4b_skl_r16_lr2e-05_s42",
                "s2d1_qwen3_4b_skl_r16_lr2e-05_s44",
                "s2d1_qwen3_4b_skl_r64_lr2e-05_s43",
                "s2d1_qwen3_4b_skl_r64_lr2e-05_s44",
                "s2d1_qwen3_4b_seqkd_r16_lr2e-05_s44",
                "s2d1_qwen3_4b_fkl_r16_lr2e-05_s44",
            ],
            [],
        )
    }
elif ROLE == "JP_PRO6000_GPU_0":
    # Card 1 (France 96GB RTX PRO 6000): Strictly disjoint shard 1/6:
    # Wave-3 G3 (gamma05 @ step 200) -> Wave-3 H3 + Dense-KD (1e-6/2.5e-6/5e-6) + PA-KD r=64 (@ step 500) + skl_lowlr_r16_lr5e-6
    GPU_PLAN = {
        0: (
            [
                "WAVE3_PHASE:G3",
                "WAVE3_PHASE:H3",
                "s2b_qwen3_1p7b_densekd_lr1e-06_s42",
                "s2b_qwen3_1p7b_densekd_lr2p5e-06_s42",
                "s2b_qwen3_1p7b_densekd_lr5e-06_s42",
            ],
            [
                "s2a_qwen3_1p7b_selfkd_origtraj_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align1_standard_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_pakd_align0_ce_only_r64_lr0p0002_s42",
                "s2a_qwen3_1p7b_skl_r64_lr0p0002_s42",
                "s2d1_qwen3_4b_skl_lowlr_r16_lr5e-06_s42",
            ],
            [],
        )
    }
elif ROLE == "FR_PRO6000_GPU_0":
    # Card 2 (Australia #1 96GB PRO 6000): Strictly disjoint shard 2/6:
    # Batch 2C SRKL (5 runs) + first 9 Batch 2D.2 OLMo-2-1B blind runs
    GPU_PLAN = {
        0: (
            [
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr0p0002_s42",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr2e-05_s42",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr0p0002_s42",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s43",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s44",
            ],
            [
                "s2d2_olmo2_fkl_r64_lr2e-05_s42",
                "s2d2_olmo2_fkl_r64_lr2e-05_s43",
                "s2d2_olmo2_fkl_r64_lr2e-05_s44",
                "s2d2_olmo2_fkl_r64_lr7e-05_s42",
                "s2d2_olmo2_rkl_r64_lr2e-05_s42",
                "s2d2_olmo2_rkl_r64_lr2e-05_s43",
                "s2d2_olmo2_rkl_r64_lr2e-05_s44",
                "s2d2_olmo2_rkl_r64_lr7e-05_s42",
                "s2d2_olmo2_rkl_r8_lr2e-05_s42",
            ],
            [],
        )
    }
elif ROLE == "PL_A100_GPU_0":
    # Card 4 (Poland 80GB A100 SXM4): Strictly disjoint shard 4/6:
    # Wave-3 G2 -> Wave-3 G4 + full623/u1_r32 + PA-KD r=8 + low-LR r=4 + 3 Batch 2D.1 r=16 blind runs
    GPU_PLAN = {
        0: (
            [
                "WAVE3_PHASE:G2",
                "WAVE3_PHASE:G4",
                "s2b_qwen3_1p7b_skl_full623_r8_lr0p0002_s42",
                "s2b_qwen3_1p7b_u1_r32_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r8_lr2p5e-06_s42",
            ],
            [
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s43",
                "s2a_qwen3_1p7b_pakd_align1_ce_only_r8_lr2e-05_s44",
                "s2a_qwen3_1p7b_pakd_align0_ce_only_r8_lr2e-05_s42",
                "s2a_qwen3_1p7b_pakd_align1_standard_r8_lr2e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr1e-05_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr5e-06_s42",
                "s2b_qwen3_1p7b_skl_lowlr_r4_lr2p5e-06_s42",
                "s2d1_qwen3_4b_fkl_r16_lr2e-05_s42",
                "s2d1_qwen3_4b_fkl_r16_lr2e-05_s43",
                "s2d1_qwen3_4b_rkl_r16_lr2e-05_s42",
            ],
            [],
        )
    }
elif ROLE == "AU2_PRO6000_GPU_0":
    # Card 5 (Australia #2 96GB RTX PRO 6000, $0.61/h): Strictly disjoint shard 5/6:
    # Runs 1.7B Full/Dense-KD dual-stream alongside COMP1 first, then runs 4B Full-KD solo (~76 GiB / 95 GiB, zero OOM!)
    GPU_PLAN = {
        0: (
            [
                "s2b_qwen3_1p7b_fullkd_lr5e-06_s44",
                "s2b_qwen3_1p7b_fullkd_lr5e-06_s43",
                "s2b_qwen3_1p7b_densekd_lr1e-05_s42",
                "s2d1_qwen3_4b_fullkd_lr5e-06_s42",
                "s2d1_qwen3_4b_fullkd_lr2e-05_s42",
            ],
            [
                "s2d1_qwen3_4b_skl_u1_r8_lr4e-05_s42",
                "s2d1_qwen3_4b_skl_u1_r64_lr5e-06_s42",
                "s2d1_qwen3_4b_skl_r16_lr2e-05_s43",
                "s2b_qwen3_1p7b_u05_r64_lr7p07107e-06_s42",
                "s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s43",
                "s2b_qwen3_1p7b_u05_r512_lr2p5e-06_s42",
                "s2d1_qwen3_4b_skl_std_r8_lr2e-05_s42",
                "s2d1_qwen3_4b_seqkd_r16_lr2e-05_s43",
                "s2d1_qwen3_4b_seqkd_r16_lr2e-05_s42",
            ],
            [],
        )
    }
elif ROLE == "FR2_A100_GPU_0":
    # Card 6 (France #2 80GB A100 SXM4, $0.48/h): Strictly disjoint shard 6/6 (reverse-stealing FR's U-law tail + remaining 6 OLMo-2 & 3 4B r=64 runs!):
    GPU_PLAN = {
        0: (
            [
                "s2b_qwen3_1p7b_u1_r512_lr3p125e-07_s42",
                "s2b_qwen3_1p7b_u1_r128_lr1p25e-06_s42",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s44",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s43",
                "s2b_qwen3_1p7b_u1_r64_lr2p5e-06_s42",
            ],
            [
                "s2d1_qwen3_4b_seqkd_r64_lr2e-05_s42",
                "s2d1_qwen3_4b_fkl_r64_lr2e-05_s42",
                "s2d1_qwen3_4b_skl_r64_lr2e-05_s42",
                "s2d2_olmo2_skl_r64_lr2e-05_s42",
                "s2d2_olmo2_seqkd_r64_lr2e-05_s42",
                "s2d2_olmo2_rkl_u1_r256_lr5e-06_s42",
                "s2d2_olmo2_rkl_r256_lr2e-05_s42",
                "s2d2_olmo2_rkl_r8_lr2e-05_s44",
                "s2d2_olmo2_rkl_r8_lr2e-05_s43",
            ],
            [],
        )
    }
else:
    # 1x H200 NVL (vast-66043164): Fast Batch 2C completion (allowing UK slow PCIe A100 retirement!) + remaining 2D.1 support
    GPU_PLAN = {
        0: (
            [
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr0p0002_s42",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr0p0002_s42",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s43",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r8_lr2e-05_s44",
                "s2c_qwen3_1p7b_gkd_srkl_ce0_r64_lr2e-05_s42",
            ],
            [
                "s2d1_qwen3_4b_skl_r64_lr2e-05_s42",
                "s2d1_qwen3_4b_fkl_r64_lr2e-05_s42",
                "s2d1_qwen3_4b_seqkd_r64_lr2e-05_s42",
            ],
            [],
        )
    }

if __name__ == "__main__":
    for _gid, (_pq, _c1q, _c2q) in GPU_PLAN.items():
        for _item in (*_pq, *_c1q, *(_c2q or [])):
            if _item.startswith("WAVE3_PHASE:"):
                SCHEDULED_WAVE3_PHASES.add(_item.split(":", 1)[1])

    gpu_threads = []
    for g_id, (p_q, c1_q, c2_q) in GPU_PLAN.items():
        th = threading.Thread(target=run_gpu_dual_triple_streams, args=(g_id, p_q, c1_q, c2_q), daemon=False)
        th.start()
        gpu_threads.append(th)

    for th in gpu_threads:
        th.join()

    if WORKER_ERRORS:
        (WORK / "ALL_H200_DONE.json").unlink(missing_ok=True)
        (WORK / "ALL_H200_FAILED.json").write_text(
            json.dumps({"role": ROLE, "status": "failed", "errors": WORKER_ERRORS, "ts": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[{ROLE}] FAILED WITH {len(WORKER_ERRORS)} ERRORS: {WORKER_ERRORS[:5]}", flush=True)
        sys.exit(1)

    (WORK / "ALL_H200_DONE.json").write_text(json.dumps({"role": ROLE, "status": "done", "ts": time.time()}), encoding="utf-8")
    print(f"[{ROLE}] ALL_H200_DONE!", flush=True)
