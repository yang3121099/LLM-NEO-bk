"""Dedicated GPU 7 H200 Triple-Stream Runner: Wave-3 G1 (vllm_util=0.34) + Clean Batch 2D.2 OLMo-2 Dual-Stream."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from neo_modern.tools.h200_fleet_runner import (
    _begin_wave3_phase_attempt,
    _collect_validated_phase_artifacts_sha256,
    _is_cross_role_wave3_predecessor_completed,
    _is_valid_phase_done_marker_doc,
    _publish_wave3_phase_marker,
)


def main() -> None:
    py = "/opt/opd-env/venv-fa/bin/python3"
    work = Path("/var/tmp/neo_h200")
    repo = work / "LLM-Neo"
    res_dir = work / "results_stage2"
    data_dir = work / "data_cache"
    log_dir = work / "logs"
    hf_cache = Path("/dev/shm/neo_hf_cache")
    hf_token = (work / ".hf_token_stage2").read_text().strip()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    enc_passphrase = hashlib.sha256((hf_token + "::neo_wave3_aes256_ctr_hmac_v1").encode("utf-8")).hexdigest()

    base_env = dict(os.environ)
    base_env.update({
        "CUDA_VISIBLE_DEVICES": "7",
        "PYTHONPATH": str(repo),
        "NEO_REPO_ROOT": str(repo),
        "HF_HOME": str(hf_cache),
        "HF_TOKEN": hf_token,
        "NEO_HF_SUBDIR": "llm_neo_stage2_2027",
        "NEO_ALLOW_80G_ALL_STAGE2": "1",
        "NEO_FORCE_SAVED_BUNDLE_MERGE": "1",
        "NEO_FORCE_MB": "4",
        "NEO_FORENSIC_VLLM_UTIL": "0.34",
        "NEO_ENABLE_ENCRYPTED_PUBLIC_CKPT": "1",
        "NEO_CKPT_PASSPHRASE": enc_passphrase,
        "NEO_PUBLIC_CKPT_REPO": "yang31210999/tmp-ckpt-scratch-a",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "NCCL_P2P_DISABLE": "1",
        "TORCH_COMPILE_DISABLE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })

    sys.path.insert(0, str(repo))
    from neo_modern.encrypted_ckpt_transport import compute_bytes_sha256
    from neo_modern.orchestrator import (
        _expected_benchmarks_for_spec,
        _expected_core6_eval_hash_for_spec,
        _expected_eval_hash_for_spec,
        is_run_completed,
        resolve_hf_sync_client,
    )
    from neo_modern.stage2_specs import build_stage2_manifest

    all_train = {s.run_id: s for s in build_stage2_manifest()}
    hf_client = resolve_hf_sync_client(hf_sync=True, hf_repo_id="yang31210999/gemini-icml2027-ops", subdir="llm_neo_stage2_2027")

    g1_req_summaries = (
        "forensic_summary_g1_hist_orig_qwen3_1p7b_base.json",
        "forensic_summary_g1_hist_s2a_seqkd_r8_lr2e-05_s42_clean_a100.json",
    )

    def _publish_g1_phase_marker(
        *,
        succeeded: bool,
        detail: str,
        artifacts_sha256: dict[str, str] | None = None,
        attempt_id: str | None = None,
        owner_token: str | None = None,
    ) -> None:
        _publish_wave3_phase_marker(
            "G1",
            succeeded=succeeded,
            detail=detail,
            artifacts_sha256=artifacts_sha256,
            role="GPU7_G1_RUNNER",
            work_dir=work,
            hf_client=hf_client,
            attempt_id=attempt_id,
            owner_token=owner_token,
        )

    def run_g1() -> None:
        g1_att, g1_owner = _begin_wave3_phase_attempt("G1", role="GPU7_G1_RUNNER", work_dir=work, hf_client=hf_client)
        print(f"[GPU7-G1] LAUNCH WAVE3 G1 (vllm_util=0.34, attempt={g1_att}, owner={g1_owner})", flush=True)
        with (log_dir / "gpu7_G1_forensics.log").open("w") as lf:
            rc = subprocess.call(
                [py, "-m", "neo_modern.tools.wave3_decisive_verification", "--phase", "G1", "--work_root", str(work)],
                cwd=str(repo),
                env=base_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        if rc != 0:
            try:
                _publish_g1_phase_marker(succeeded=False, detail=f"rc={rc}", attempt_id=g1_att, owner_token=g1_owner)
            except Exception:
                pass
            raise RuntimeError(f"Wave-3 G1 forensic phase failed with non-zero exit code rc={rc}")
        fdir = work / "forensics_wave3_g1"
        require_hf = os.environ.get("NEO_ALLOW_OFFLINE_FORENSIC_SYNC") != "1"
        try:
            if require_hf and not hf_client.available:
                raise RuntimeError(
                    "Private HF sync client is unavailable; refusing to mark Wave-3 G1 complete without durable remote archival!"
                )
            if not fdir.is_dir():
                raise RuntimeError(f"Wave-3 G1 output directory {fdir} missing!")
            for pat in ("*.json", "*.jsonl.zst", "*.jsonl.gz"):
                for jf in sorted(fdir.glob(pat)):
                    if jf.name.endswith(".tmp") or jf.name.startswith("PHASE_") or jf.stat().st_size == 0:
                        continue
                    jf_sha = compute_bytes_sha256(jf)
                    dst = res_dir / f"forensic_g1_{jf.name}"
                    up_marker = res_dir / f".uploaded_{dst.name}.sha256"
                    shutil.copy2(jf, dst)
                    rem_res_p = f"llm_neo_stage2_2027/results/{dst.name}"
                    rem_fw3_p = f"llm_neo_stage2_2027/forensics_wave3/{jf.name}"
                    if hf_client.available:
                        already_up = (
                            hf_client.file_exists(rem_res_p)
                            and up_marker.is_file()
                            and up_marker.read_text(encoding="utf-8").strip() == jf_sha
                        )
                        if not already_up:
                            ok = hf_client.upload_file(
                                dst,
                                rem_res_p,
                                commit_message=f"neo_modern: archive Wave-3 G1 {dst.name}",
                            )
                            if not ok:
                                dst.unlink(missing_ok=True)
                                up_marker.unlink(missing_ok=True)
                                raise RuntimeError(f"Failed uploading G1 forensic artifact {dst.name} to Private HF")
                            up_marker.write_text(f"{jf_sha}\n", encoding="utf-8")
                        need_g1_fw3_up = True
                        if hf_client.file_exists(rem_fw3_p):
                            chk_g1_tmp = fdir / f".chk_rem_g1_{jf.name}.{os.getpid()}.tmp"
                            try:
                                if (
                                    hf_client.download_file(rem_fw3_p, chk_g1_tmp)
                                    and chk_g1_tmp.is_file()
                                    and chk_g1_tmp.stat().st_size > 0
                                    and compute_bytes_sha256(chk_g1_tmp) == jf_sha
                                ):
                                    need_g1_fw3_up = False
                            finally:
                                chk_g1_tmp.unlink(missing_ok=True)
                        if need_g1_fw3_up:
                            if not hf_client.upload_file(
                                jf,
                                rem_fw3_p,
                                commit_message=f"neo_modern: archive Wave-3 G1 forensics_wave3/{jf.name}",
                            ):
                                raise RuntimeError(f"Failed uploading G1 forensic artifact {rem_fw3_p} to Private HF")
            g1_digests = _collect_validated_phase_artifacts_sha256("G1", work_dir=work)
            _publish_g1_phase_marker(
                succeeded=True,
                detail="ok",
                artifacts_sha256=g1_digests,
                attempt_id=g1_att,
                owner_token=g1_owner,
            )
        except Exception as g1_exc:
            try:
                _publish_g1_phase_marker(succeeded=False, detail=str(g1_exc), attempt_id=g1_att, owner_token=g1_owner)
            except Exception:
                pass
            raise
        print(f"[GPU7-G1] DONE rc={rc}", flush=True)

    def run_olmo(rid: str, tag: str, is_comp: bool = False) -> None:
        sp = all_train[rid]
        sdir = work / f"runs_gpu7_{tag}_clean"
        sdir.mkdir(parents=True, exist_ok=True)
        olmo_pr = data_dir / "olmo2_probe.jsonl"
        exp_olmo_psha = compute_bytes_sha256(olmo_pr) if olmo_pr.is_file() else "__MISSING_SUPPLIED_PROBE__"
        if is_run_completed(
            sp.run_id,
            res_dir,
            sdir,
            require_eval=False,
            expected_spec_hash=sp.spec_hash,
            expected_eval_hash=None,
            expected_core6_eval_hash=None,
            wise_ft_lambdas=sp.wise_ft_lambdas,
            expected_benchmarks=None,
            require_export_probe_gate=False,
            expected_probe_sha256=exp_olmo_psha,
        ):
            return
        env = dict(base_env)
        if is_comp:
            env["NEO_SECONDARY_STREAM"] = "1"
        cmd = [
            py, "-m", "neo_modern.orchestrator",
            "--manifest", "stage2",
            "--single_run_id", sp.run_id,
            "--tier", sp.tier,
            "--spec_json", json.dumps(asdict(sp)),
            "--dataset_jsonl", str(data_dir / "olmo2_7b_10k.jsonl"),
            "--probe_jsonl", str(data_dir / "olmo2_probe.jsonl"),
            "--require_probe",
            "--train_only_no_eval",
            "--output_root", str(sdir),
            "--results_dir", str(res_dir),
            "--save_every_steps", "100",
        ]
        print(f"[GPU7-{tag}] LAUNCH {rid}", flush=True)
        with (log_dir / f"gpu7_{tag}_clean_{rid}.log").open("w") as lf:
            rc = subprocess.call(cmd, cwd=str(repo), env=env, stdout=lf, stderr=subprocess.STDOUT)
        print(f"[GPU7-{tag}] DONE {rid} rc={rc}", flush=True)
        if rc != 0:
            raise RuntimeError(f"OLMo-2 run {rid} ({tag}) failed with rc={rc}")

    olmo_a = [
        "s2d2_olmo2_fkl_r64_lr2e-05_s42",
        "s2d2_olmo2_fkl_r64_lr2e-05_s43",
        "s2d2_olmo2_fkl_r64_lr2e-05_s44",
        "s2d2_olmo2_fkl_r64_lr7e-05_s42",
        "s2d2_olmo2_rkl_r64_lr2e-05_s42",
        "s2d2_olmo2_rkl_r64_lr2e-05_s43",
        "s2d2_olmo2_rkl_r64_lr2e-05_s44",
        "s2d2_olmo2_rkl_r64_lr7e-05_s42",
    ]
    olmo_b = [
        "s2d2_olmo2_rkl_r8_lr2e-05_s42",
        "s2d2_olmo2_rkl_r8_lr2e-05_s43",
        "s2d2_olmo2_rkl_r8_lr2e-05_s44",
        "s2d2_olmo2_rkl_r256_lr2e-05_s42",
        "s2d2_olmo2_rkl_u1_r256_lr5e-06_s42",
        "s2d2_olmo2_seqkd_r64_lr2e-05_s42",
        "s2d2_olmo2_skl_r64_lr2e-05_s42",
    ]

    worker_errs: list[str] = []
    err_lock = threading.Lock()

    def _run_queue(items: list[str], tag: str, is_comp: bool, delay: float = 0.0) -> None:
        if delay > 0:
            time.sleep(delay)
        for r in items:
            try:
                run_olmo(r, tag, is_comp)
            except Exception as exc:
                with err_lock:
                    worker_errs.append(f"{tag}:{r}:{exc}")
                raise

    t_a = threading.Thread(target=_run_queue, args=(olmo_a, "OLMO_A", False, 0.0), daemon=False)
    t_b = threading.Thread(target=_run_queue, args=(olmo_b, "OLMO_B", True, 10.0), daemon=False)
    t_a.start()
    t_b.start()
    try:
        run_g1()
    except Exception as exc:
        with err_lock:
            worker_errs.append(f"G1:{exc}")
        raise
    finally:
        t_a.join()
        t_b.join()
    if worker_errs:
        raise RuntimeError(f"GPU7 worker failures: {worker_errs}")
    print("[GPU7] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
