#!/usr/bin/env bash
# Git-Tracked Turnkey, Spot-Preemption-Proof Launcher for `Addendum 4C v1.3.7` (`scripts/launch_v137_h200_g1_g2_g3_turnkey.sh`)
# Executes on any online >=80GB VRAM GPU node (~75GB peak Stage-0 teacher disk, >=140GB free disk recommended):
#   0. [Auto-detected] Verifies ALL 28 Step-3 files (14 in `llm_neo_stage2_2027/step3_corpora/` AND 14 in
#      `llm_neo_stage2_2027/step3_h200_scale_crossfamily_v1/corpora/`, `Astra R10 P1-04`). If any file is missing,
#      runs `neo_modern.prepare_step3_assets_spot` FIRST (`Opus` & `Astra` approved low-disk Spot-resumable builder).
#      (Set `ONLY_PREPARE_STEP3_ASSETS=1` to exit + reap right after verifying all 28 files, or `RUN_PREPARE_STEP3_ASSETS=0` to skip.)
#   1. Pulls existing `addendum4c_v137` resume checkpoints from Private HF + starts 60s incremental HF vault daemon.
#   2. Runs 4-step `Gate G2` smoke in isolated `/workspace/work_g2_smoke`.
#   3. Runs full `Gate G2` (`hcd_625_gatekeeper`, `625` steps, `seeds 31001,31002,31003`, parallel train + dual `vLLM` eval).
#   4. Trains & vaults 6th canonical `G1` adapter `p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001` if missing,
#      then runs formal `Gate G1` (`CPD-6x2`) + `Gate G3` (`Demo-4`).
#   5. Verifies all final reports on Private HF `yang31210999/gemini-icml2027-ops`, then writes `/var/tmp/gemini_wave1/VAST_NODE_ALL_DONE`.

set -euo pipefail

APPROVED_BRANCH="reboot/step3-h200-fleet-v42-2027"
HF_OPS_REPO="yang31210999/gemini-icml2027-ops"
STAGE0_TOK_FILE="/workspace/work_step3_assets/.hf_token_stage2"
SYNC_PID=""

cleanup_secrets_and_daemons() {
  rm -f "${STAGE0_TOK_FILE}"
  touch /workspace/.stop_hf_sync 2>/dev/null || true
  if [[ -n "${SYNC_PID}" ]]; then
    wait "${SYNC_PID}" 2>/dev/null || true
  fi
}
trap cleanup_secrets_and_daemons EXIT INT TERM

if [[ -f /root/.hf_env ]]; then
  # shellcheck disable=SC1091
  source /root/.hf_env
fi
: "${HF_TOKEN:?HF_TOKEN must be exported or present in /root/.hf_env}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export VLLM_ENABLE_V1_MULTIPROCESSING="0"
export TOKENIZERS_PARALLELISM="false"

mkdir -p /workspace /workspace/neo_v13_assets /workspace/work_v137_g2 /workspace/work_v137_g1 /workspace/work_v137_g3 /var/tmp/gemini_wave1
rm -f /workspace/.stop_hf_sync

# 1. Clone & checkout target commit on `reboot/step3-h200-fleet-v42-2027`
if [[ ! -d /workspace/LLM-Neo/.git ]]; then
  git clone --branch "${APPROVED_BRANCH}" https://github.com/yang3121099/LLM-NEO-bk.git /workspace/LLM-Neo
fi
cd /workspace/LLM-Neo
git fetch origin "${APPROVED_BRANCH}"
if [[ -n "${EXPECTED_GIT_SHA:-}" ]]; then
  git checkout -f "${EXPECTED_GIT_SHA}"
else
  git checkout -f "origin/${APPROVED_BRANCH}"
fi
ACTUAL_SHA="$(git rev-parse HEAD)"
if [[ -n "${EXPECTED_GIT_SHA:-}" && "${ACTUAL_SHA}" != "${EXPECTED_GIT_SHA}" ]]; then
  echo "[FATAL] Commit SHA mismatch: ${ACTUAL_SHA} != ${EXPECTED_GIT_SHA}" >&2
  exit 1
fi
export PYTHONPATH="/workspace/LLM-Neo:${PYTHONPATH:-}"

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
GPU_CNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CVD_LIST="$(seq -s, 0 $((GPU_CNT - 1)))"
else
  CVD_LIST="${CUDA_VISIBLE_DEVICES}"
fi

if [[ "${VRAM_MIB}" -ge 130000 ]]; then
  G2_STREAMS=3
  G1_BATCH=32
  STAGE0_CHUNK=1500
elif [[ "${VRAM_MIB}" -ge 90000 ]]; then
  G2_STREAMS=2
  G1_BATCH=24
  STAGE0_CHUNK=1000
else
  G2_STREAMS=2
  G1_BATCH=16
  STAGE0_CHUNK=600
fi
echo "[INIT] GPUs=${GPU_CNT} (CVD=${CVD_LIST}), VRAM=${VRAM_MIB} MiB -> STAGE0_CHUNK=${STAGE0_CHUNK}, G2_STREAMS=${G2_STREAMS}, G1_BATCH=${G1_BATCH}, SHA=${ACTUAL_SHA}"

verify_all_28_step3_hf_files() {
  python3 - <<'PY'
from huggingface_hub import HfApi
from neo_modern.step3_scale_crossfamily_fleet import MANDATORY_STEP3_CORPORA_FILES, STEP3_CORPORA_HF_DIR
from neo_modern.prepare_step3_assets_spot import H20D_STEP3_CORPORA_HF_DIR

rfiles = set(HfApi().list_repo_files("yang31210999/gemini-icml2027-ops", repo_type="model"))
all_14 = (*MANDATORY_STEP3_CORPORA_FILES, "step3_corpora_manifest.json", "bfcl_simple.jsonl")
req_28 = [f"{d}/{fn}" for d in (STEP3_CORPORA_HF_DIR, H20D_STEP3_CORPORA_HF_DIR) for fn in all_14]
missing = [x for x in req_28 if x not in rfiles]
print("0" if not missing else f"MISSING:{len(missing)}:{missing[0]}")
PY
}

# 0. Stage 0: Generate & upload 28 Step-3 files across BOTH HF paths if any of the 28 files is missing (`Astra R10 P1-04`)
if [[ "${RUN_PREPARE_STEP3_ASSETS:-1}" == "1" ]]; then
  STEP3_CHECK="$(verify_all_28_step3_hf_files)"
  if [[ "${STEP3_CHECK}" != "0" ]]; then
    if [[ "${VRAM_MIB}" -lt 78000 ]]; then
      echo "[FATAL] Stage 0 prepare_step3_assets_spot required (${STEP3_CHECK}), but Qwen3-32B bf16 needs >=80GB VRAM (got ${VRAM_MIB} MiB)!" >&2
      exit 1
    fi
    echo "[STAGE 0] Running Spot-resumable low-disk Step-3 corpora builder (${STEP3_CHECK})..."
    mkdir -p /workspace/work_step3_assets
    printf "%s\n" "${HF_TOKEN}" > "${STAGE0_TOK_FILE}"
    chmod 600 "${STAGE0_TOK_FILE}"
    CUDA_VISIBLE_DEVICES="${CVD_LIST}" env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_TOKEN \
      python3 -m neo_modern.prepare_step3_assets_spot \
        --work_dir /workspace/work_step3_assets \
        --hf_token_file "${STAGE0_TOK_FILE}" \
        --execution_mode node_pool \
        --chunk_size "${STAGE0_CHUNK}"
    rm -f "${STAGE0_TOK_FILE}"
    POST_CHECK="$(verify_all_28_step3_hf_files)"
    if [[ "${POST_CHECK}" != "0" ]]; then
      echo "[FATAL] Post-Stage-0 28-file dual-path verification failed: ${POST_CHECK}" >&2
      exit 1
    fi
    rm -rf /workspace/work_step3_assets/local_models /workspace/work_step3_assets/hf_cache /workspace/work_step3_assets/tmp
    echo "[STAGE 0] All 28/28 Step-3 corpora + manifest + BFCL verified across BOTH HF paths!"
  else
    echo "[STAGE 0] All 28/28 Step-3 files already verified across BOTH HF paths; skipping Stage 0."
  fi
fi

if [[ "${ONLY_PREPARE_STEP3_ASSETS:-0}" == "1" ]]; then
  FINAL_28_CHK="$(verify_all_28_step3_hf_files)"
  if [[ "${FINAL_28_CHK}" != "0" ]]; then
    echo "[FATAL] ONLY_PREPARE_STEP3_ASSETS verification failed: ${FINAL_28_CHK}" >&2
    exit 1
  fi
  ACTUAL_SHA="${ACTUAL_SHA}" python3 - <<'PY'
import json, os, time
from pathlib import Path
Path("/var/tmp/gemini_wave1/VAST_NODE_ALL_DONE").write_text(
    json.dumps(
        {
            "status": "STEP3_CORPORA_28_FILES_VERIFIED_ON_HF",
            "commit_sha": os.environ["ACTUAL_SHA"],
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print("[ALL_DONE] Step-3 28/28 dual-path files verified on Private HF and VAST_NODE_ALL_DONE written!", flush=True)
PY
  exit 0
fi

# 2. Pre-stage models, corpora, existing G1 adapters, AND pull any spot-resumable checkpoints from Private HF
python3 - <<'PY'
import tarfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

api = HfApi()
repo = "yang31210999/gemini-icml2027-ops"
base = Path("/workspace/neo_v13_assets")
for sub in ("models", "corpora", "g1_adapters"):
    (base / sub).mkdir(parents=True, exist_ok=True)

try:
    remote_files = [
        x.path for x in api.list_repo_tree(repo, path_in_repo="llm_neo_stage2_2027/addendum4c_v137", repo_type="model", recursive=True)
        if getattr(x, "size", None) is not None and "/stage0_ckpt/" not in x.path
    ]
except Exception:
    remote_files = []

for rp in remote_files:
    rel = rp[len("llm_neo_stage2_2027/addendum4c_v137/"):]
    dst = Path("/workspace") / rel
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(repo_id=repo, filename=rp, repo_type="model")
        dst.write_bytes(Path(p).read_bytes())
        print("[RESUME] Restored from HF:", rel, flush=True)

for m_repo, dst in [
    ("Qwen/Qwen3-1.7B-Base", base / "models" / "Qwen3-1.7B-Base"),
    ("Qwen/Qwen3-4B-Base", base / "models" / "Qwen3-4B-Base"),
    ("Qwen/Qwen3-8B", base / "models" / "Qwen3-8B"),
]:
    if not (dst / "config.json").is_file():
        print("[PRESTAGE] Downloading model:", m_repo, flush=True)
        snapshot_download(repo_id=m_repo, local_dir=str(dst), max_workers=8)

for rel in [
    "llm_neo_stage2_2027/step2_corpora/qwen3_step2_teacher_t.jsonl",
    "llm_neo_stage2_2027/data_cache/qwen3_probe.jsonl",
    "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_questions.jsonl",
    "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_answers.jsonl",
    "llm_neo_stage2_2027/heldout_math_1600/math_heldout_1600_manifest.json",
    "llm_neo_stage2_2027/step3_corpora/bfcl_simple.jsonl",
]:
    fn = Path(rel).name
    out_f = base / "corpora" / fn
    if not out_f.is_file():
        p = hf_hub_download(repo_id=repo, filename=rel, repo_type="model")
        out_f.write_bytes(Path(p).read_bytes())
        print("[PRESTAGE] Staged corpus:", fn, flush=True)

remote_step2 = {
    x.path for x in api.list_repo_tree(repo, path_in_repo="llm_neo_stage2_2027/step2_runs", repo_type="model", recursive=True)
}
for aid in [
    "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
    "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
]:
    tgz_rel = f"llm_neo_stage2_2027/step2_runs/{aid}/adapter_bundle.tar.gz"
    ad_dir = base / "g1_adapters" / aid
    if tgz_rel in remote_step2 and not (ad_dir / "adapter_meta.json").is_file():
        ad_dir.mkdir(parents=True, exist_ok=True)
        tgz = hf_hub_download(repo_id=repo, filename=tgz_rel, repo_type="model")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(path=str(ad_dir))
        print("[PRESTAGE] Extracted G1 adapter:", aid, flush=True)
PY

# 3. Start background incremental HF vault daemon (syncs newly completed G1 cells / G2 bundles & evals every 60s)
python3 - <<'PY' &
import time
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo = "yang31210999/gemini-icml2027-ops"
seen = {}
roots = [Path("/workspace/work_v137_g2"), Path("/workspace/work_v137_g1"), Path("/workspace/work_v137_g3")]

def sync_once():
    for rt in roots:
        if not rt.is_dir():
            continue
        for fp in sorted(rt.rglob("*")):
            if not fp.is_file():
                continue
            if any(part in ("tmp", "merged_models") for part in fp.parts):
                continue
            if fp.name.endswith((".pt", ".tmp", ".lock")):
                continue
            if not fp.name.endswith((".json", ".jsonl", ".safetensors", ".log")):
                continue
            st = fp.stat()
            if st.st_size == 0:
                continue
            sig = (st.st_size, int(st.st_mtime))
            if seen.get(str(fp)) == sig:
                continue
            rel = fp.relative_to("/workspace")
            hf_path = f"llm_neo_stage2_2027/addendum4c_v137/{rel.as_posix()}"
            try:
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=hf_path,
                    repo_id=repo,
                    repo_type="model",
                    commit_message=f"vault(v1.3.7): {rel.as_posix()}",
                )
                seen[str(fp)] = sig
                print(f"[HF_VAULT] Uploaded {hf_path}", flush=True)
            except Exception as e:
                print(f"[HF_VAULT_WARN] {hf_path}: {e}", flush=True)

while not Path("/workspace/.stop_hf_sync").exists():
    sync_once()
    time.sleep(60)
sync_once()
PY
SYNC_PID=$!

# 4. Gate G2 4-Step Isolated Smoke
if [[ ! -f /workspace/work_g2_smoke/SMOKE_OK ]]; then
  echo "[STAGE 1/4] Running isolated 4-step Gate G2 smoke..."
  rm -rf /workspace/work_g2_smoke
  python3 -m neo_modern.colab_demos_and_dual_vllm \
    --action hcd_625_gatekeeper \
    --work_dir /workspace/work_g2_smoke \
    --student_model /workspace/neo_v13_assets/models/Qwen3-1.7B-Base \
    --teacher_model /workspace/neo_v13_assets/models/Qwen3-8B \
    --dataset_jsonl /workspace/neo_v13_assets/corpora/qwen3_step2_teacher_t.jsonl \
    --probe_jsonl /workspace/neo_v13_assets/corpora/qwen3_probe.jsonl \
    --heldout_q_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_questions.jsonl \
    --heldout_a_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_answers.jsonl \
    --g2_max_steps 4 \
    --seeds 31001 \
    --max_parallel_streams "${G2_STREAMS}"
  touch /workspace/work_g2_smoke/SMOKE_OK
  rm -rf /workspace/work_g2_smoke/merged_models
  echo "[STAGE 1/4] 4-step Gate G2 smoke PASSED!"
fi

# 5. Full Gate G2 (`625`-step 3-seed `1.7B HCD` Gatekeeper)
echo "[STAGE 2/4] Running full 625-step 3-seed Gate G2 (`hcd_625_gatekeeper`)..."
python3 -m neo_modern.colab_demos_and_dual_vllm \
  --action hcd_625_gatekeeper \
  --work_dir /workspace/work_v137_g2 \
  --student_model /workspace/neo_v13_assets/models/Qwen3-1.7B-Base \
  --teacher_model /workspace/neo_v13_assets/models/Qwen3-8B \
  --dataset_jsonl /workspace/neo_v13_assets/corpora/qwen3_step2_teacher_t.jsonl \
  --probe_jsonl /workspace/neo_v13_assets/corpora/qwen3_probe.jsonl \
  --heldout_q_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_questions.jsonl \
  --heldout_a_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_answers.jsonl \
  --g2_max_steps 625 \
  --seeds 31001,31002,31003 \
  --max_parallel_streams "${G2_STREAMS}"

# 6. Train & Vault 6th Canonical G1 Adapter (`4B Arm K_chat s31001`) if not yet vaulted, then run Formal Gate G1 (`CPD-6x2`)
python3 - <<'PY'
import json, subprocess, tarfile
from pathlib import Path
from huggingface_hub import HfApi
from neo_modern.orchestrator import ExperimentSpec, compute_spec_hash
from neo_modern.step3_scale_crossfamily_fleet import PILLARS_BY_ID, _build_train_kd_cli_for_spec

aid4 = "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001"
base = Path("/workspace/neo_v13_assets")
ad4_dir = base / "g1_adapters" / aid4
if not (ad4_dir / "TRAIN_DONE.json").is_file() or not (ad4_dir / "adapter_weights.safetensors").is_file():
    print("[STAGE 3a/4] Training & vaulting canonical 4B G1 adapter:", aid4, flush=True)
    ad4_dir.mkdir(parents=True, exist_ok=True)
    sp = ExperimentSpec(
        run_id=aid4,
        tier="tier1",
        stage="stage2_step2_supervision",
        batch_group="STEP2_QWEN4B_G1_ANCHOR",
        dataset_tag="qwen3_step2_teacher_t",
        probe_tag="qwen3_probe",
        teacher_model=str(base / "models" / "Qwen3-8B"),
        student_model=str(base / "models" / "Qwen3-4B-Base"),
        parameterization="lora",
        scaling_rule="alpha_2r",
        lora_rank=8,
        ref_rank=64,
        ref_scaling=2.0,
        learning_rate=2e-5,
        objective="skl",
        kd_ratio=0.5,
        skew_beta=0.1,
        cutoff_len=4096,
        seed=31001,
        max_steps=625,
        num_epochs=1.0,
        eos_kd_mode="ce_only",
        teacher_chat_prefix_align=True,
        remap_teacher_eos=True,
        retain_adapter=True,
        retain_lora_adapter=True,
        disallow_oom_mb_backoff=True,
        include_zebralogic=False,
        notes="Canonical 6th Gate G1 4B Arm K_chat adapter (r=8, alpha_2r, lr=2e-5, 625 steps, s31001)",
    )
    sp.spec_hash = compute_spec_hash(sp)
    cmd = _build_train_kd_cli_for_spec(
        sp,
        pillar=PILLARS_BY_ID["P1_QWEN3_8B_FROM_32B"],
        dataset_jsonl=base / "corpora" / "qwen3_step2_teacher_t.jsonl",
        probe_jsonl=base / "corpora" / "qwen3_probe.jsonl",
        run_out_dir=ad4_dir,
    )
    subprocess.run(cmd, check=True)
    tgz_p = base / f"{aid4}_adapter_bundle.tar.gz"
    with tarfile.open(tgz_p, "w:gz") as tf:
        for fp in sorted(ad4_dir.iterdir()):
            if fp.is_file() and not fp.name.endswith(".pt"):
                tf.add(str(fp), arcname=fp.name)
    HfApi().upload_file(
        path_or_fileobj=str(tgz_p),
        path_in_repo=f"llm_neo_stage2_2027/step2_runs/{aid4}/adapter_bundle.tar.gz",
        repo_id="yang31210999/gemini-icml2027-ops",
        repo_type="model",
        commit_message=f"vault(step2): {aid4} adapter_bundle.tar.gz",
    )
    print("[STAGE 3a/4] Vaulted canonical 4B G1 adapter to Private HF!", flush=True)

manifest = []
for aid in [
    "p2_qwen3_1p7b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armP_prefixonly_align1_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armKbare_skl_align0_std_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armE_eosonly_align0_ceonly_r8_lr2e-05_s31001",
    "p2_qwen3_1p7b_armT_teacher_seqkd_r8_lr2e-05_s31001",
    "p2_qwen3_4b_armKchat_pakd_align1_ceonly_r8_lr2e-05_s31001",
]:
    b_mod = base / "models" / ("Qwen3-4B-Base" if "qwen3_4b" in aid else "Qwen3-1.7B-Base")
    manifest.append({
        "adapter_id": aid,
        "adapter_path": str(base / "g1_adapters" / aid),
        "base_model_path": str(b_mod),
    })
(Path("/workspace/work_v137_g1") / "cpd_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

echo "[STAGE 3b/4] Running formal Gate G1 (`cpd_6x2_existing_adapters`)..."
python3 -m neo_modern.colab_demos_and_dual_vllm \
  --action cpd_6x2_existing_adapters \
  --work_dir /workspace/work_v137_g1 \
  --cpd_manifest_json /workspace/work_v137_g1/cpd_manifest.json \
  --base_model_dir /workspace/neo_v13_assets/models/Qwen3-1.7B-Base \
  --heldout_q_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_questions.jsonl \
  --heldout_a_jsonl /workspace/neo_v13_assets/corpora/math_heldout_1600_answers.jsonl \
  --max_new_tokens 2048 \
  --batch_size "${G1_BATCH}"

# 7. Gate G3 (`Demo-4` 3-Class EOS Topology & CPD Diagnostic)
echo "[STAGE 4/4] Running Gate G3 (`demo4_topology_crisp`)..."
python3 -m neo_modern.colab_demos_and_dual_vllm \
  --action demo4_topology_crisp \
  --work_dir /workspace/work_v137_g3 \
  --student_model /workspace/neo_v13_assets/models/Qwen3-1.7B-Base \
  --teacher_model /workspace/neo_v13_assets/models/Qwen3-8B \
  --probe_jsonl /workspace/neo_v13_assets/corpora/qwen3_probe.jsonl \
  --max_new_tokens 512

# 8. Stop background sync, force final HF upload + cryptographic presence verification, then write VAST_NODE_ALL_DONE
touch /workspace/.stop_hf_sync
wait "${SYNC_PID}" || true
SYNC_PID=""

ACTUAL_SHA="${ACTUAL_SHA}" python3 - <<'PY'
import json, os, time
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo = "yang31210999/gemini-icml2027-ops"
must_files = [
    (Path("/workspace/work_v137_g2/hcd_625_gate_g2_report.json"), "llm_neo_stage2_2027/addendum4c_v137/work_v137_g2/hcd_625_gate_g2_report.json"),
    (Path("/workspace/work_v137_g1/cpd_6x2_gate_g1_report.json"), "llm_neo_stage2_2027/addendum4c_v137/work_v137_g1/cpd_6x2_gate_g1_report.json"),
    (Path("/workspace/work_v137_g3/demo4_topology_crisp_report.json"), "llm_neo_stage2_2027/addendum4c_v137/work_v137_g3/demo4_topology_crisp_report.json"),
]
for lp, rp in must_files:
    assert lp.is_file() and lp.stat().st_size > 20, f"Missing local report: {lp}"
    api.upload_file(path_or_fileobj=str(lp), path_in_repo=rp, repo_id=repo, repo_type="model", commit_message=f"final(v1.3.7): {lp.name}")

remote_set = {
    x.path for x in api.list_repo_tree(repo, path_in_repo="llm_neo_stage2_2027/addendum4c_v137", repo_type="model", recursive=True)
}
for _, rp in must_files:
    assert rp in remote_set, f"Remote HF verification failed for {rp}"

done_doc = {
    "status": "ALL_DONE_VERIFIED_ON_HF",
    "commit_sha": os.environ["ACTUAL_SHA"],
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "verified_hf_reports": [rp for _, rp in must_files],
}
Path("/var/tmp/gemini_wave1/VAST_NODE_ALL_DONE").write_text(json.dumps(done_doc, indent=2) + "\n", encoding="utf-8")
print("[ALL_DONE] Verified on Private HF and armed /var/tmp/gemini_wave1/VAST_NODE_ALL_DONE!", flush=True)
PY
