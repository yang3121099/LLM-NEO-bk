#!/usr/bin/env bash
# 60-second Cloud Bootstrap for neo_modern (A100 / H100 / H200 / B200 / B300)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${NEO_VENV_DIR:-.venv_neo}"
DATA_DIR="${NEO_DATA_DIR:-data_cache}"
RUN_TIER="${NEO_TIER:-tier0}"
SKIP_CANARY=0
TESTS_ONLY=0
SKIP_DATA=0
ENABLE_COMPANION=0
NODE_SHARD="${NEO_NODE_SHARD:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tests-only) TESTS_ONLY=1; shift ;;
    --skip-canary) SKIP_CANARY=1; shift ;;
    --skip-data) SKIP_DATA=1; shift ;;
    --enable-companion) ENABLE_COMPANION=1; shift ;;
    --tier) RUN_TIER="$2"; shift 2 ;;
    --node-shard) NODE_SHARD="$2"; shift 2 ;;
    *) echo "Unknown flag: $1"; exit 1 ;;
  esac
done

echo "[neo_modern] Repo root: ${REPO_ROOT}"

# 1. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  echo "[neo_modern] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

# 2. Detect GPU compute capability (Hopper/Ampere vs Blackwell sm_100+)
IS_BLACKWELL=0
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[neo_modern] Detected GPUs:"
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader
  MAX_CAP_MAJOR=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk -F'.' '{print $1}' | sort -nr | head -n1 || echo "0")
  if [[ "${MAX_CAP_MAJOR}" -ge 10 ]]; then
    IS_BLACKWELL=1
    echo "[neo_modern] Blackwell sm_100+ detected (compute_cap major=${MAX_CAP_MAJOR}) -> selecting CUDA 12.8 PyTorch wheel!"
  fi
else
  echo "[neo_modern] WARNING: nvidia-smi not found (CPU/dry-run mode)."
fi

# 3. Create venv and install dependencies via uv
if [[ ! -d "${VENV_DIR}" ]]; then
  uv venv --python 3.12 "${VENV_DIR}"
fi
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

if [[ "${IS_BLACKWELL}" -eq 1 ]]; then
  uv pip install --upgrade --pre torch --index-url https://download.pytorch.org/whl/cu128
else
  uv pip install --upgrade "torch>=2.5.0"
fi

uv pip install -r neo_modern/requirements.txt
uv pip install "huggingface_hub>=0.26.0" "zstandard>=0.23.0"

if command -v nvidia-smi >/dev/null 2>&1; then
  uv pip install "vllm>=0.8.0" || echo "[neo_modern] WARNING: vllm install failed; check CUDA wheel compatibility."
fi

# 4. Pre-flight invariant tests (must 100% pass before touching GPU compute)
echo "[neo_modern] Running pre-flight invariant unit tests..."
PYTHONPATH="${REPO_ROOT}" pytest -v neo_modern/tests/test_invariants.py

if [[ "${TESTS_ONLY}" -eq 1 ]]; then
  echo "[neo_modern] --tests-only set; exiting cleanly."
  exit 0
fi

# 5. Hardware profile & Blackwell architecture sanity gate
echo "[neo_modern] Inspecting hardware profile..."
PYTHONPATH="${REPO_ROOT}" python -m neo_modern.orchestrator --tier "${RUN_TIER}" --dry_run

if [[ "${SKIP_DATA}" -eq 0 ]] && [[ ! -f "${DATA_DIR}/train_10k.jsonl" ]]; then
  echo "[neo_modern] Generating 10,000 non-thinking Qwen3-8B teacher trajectories in ${DATA_DIR}..."
  PYTHONPATH="${REPO_ROOT}" python - <<PY
from neo_modern.data_pipeline import generate_teacher_trajectories_vllm
generate_teacher_trajectories_vllm("${DATA_DIR}", teacher_model="Qwen/Qwen3-8B", total_samples=10000, cutoff_len=4096, seed=42)
PY
fi

if [[ "${SKIP_CANARY}" -eq 1 ]]; then
  echo "[neo_modern] --skip-canary set; bootstrap finished."
  exit 0
fi

# 6. Run Tier-0 Canary Gate (or requested tier)
ORCH_ARGS=(--tier "${RUN_TIER}" --dataset_jsonl "${DATA_DIR}/train_10k.jsonl" --probe_jsonl "${DATA_DIR}/probe.jsonl")
if [[ -n "${NODE_SHARD}" ]]; then
  ORCH_ARGS+=(--node_shard "${NODE_SHARD}")
fi
if [[ "${ENABLE_COMPANION}" -eq 1 ]]; then
  ORCH_ARGS+=(--enable_companion_stream)
fi

echo "[neo_modern] Launching orchestrator: ${ORCH_ARGS[*]}"
PYTHONPATH="${REPO_ROOT}" python -m neo_modern.orchestrator "${ORCH_ARGS[@]}"
