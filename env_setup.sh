#!/usr/bin/env bash
set -euo pipefail

# One-time setup script for Plaksha HPC (run on a login node with internet).
# Creates a local virtualenv inside pilot/.venv, installs pinned deps,
# checks GPU/disk readiness, and pre-caches Qwen2.5-3B-Instruct into $HF_HOME.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer /scratch/$USER when available on Plaksha HPC to avoid small $HOME quotas
if [ -n "${WORK_DIR:-}" ]; then
  BASE_WORK="$WORK_DIR"
elif [ -d "/scratch/$USER" ]; then
  BASE_WORK="/scratch/$USER/lic_pilot"
else
  BASE_WORK="$SCRIPT_DIR"
fi
mkdir -p "$BASE_WORK"

VENV_DIR="${VENV_DIR:-$BASE_WORK/.venv}"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
mkdir -p "$HF_HOME"

echo "[setup] Repo directory:  $SCRIPT_DIR"
echo "[setup] Scratch workdir: $BASE_WORK"
echo "[setup] Venv:            $VENV_DIR"
echo "[setup] HF_HOME:         $HF_HOME"
echo "[setup] Disk free:"
df -h "$BASE_WORK" || true

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Load a Python module first (e.g., module load python/3.11)."
  exit 1
fi

echo "[setup] Python: $($PYTHON_BIN --version)"

if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Creating virtual environment at $VENV_DIR ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip wheel
python -m pip install -r "$SCRIPT_DIR/requirements.txt"

echo "[setup] Verifying PyTorch & dependencies..."
python -c "
import torch, transformers, peft, sklearn, numpy, scipy, matplotlib, yaml
print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
print('peft:', peft.__version__)
print('sklearn:', sklearn.__version__)
"

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  MODEL_NAME="$(python -c "import yaml; print(yaml.safe_load(open('$SCRIPT_DIR/configs/pilot.yaml'))['model']['name'])")"
  # Disable hf_xet (causes OSError 14 Bad address on Lustre /scratch filesystems)
  export HF_HUB_DISABLE_XET=1
  export HF_HUB_ENABLE_HF_TRANSFER=0
  echo "[setup] Pre-caching model ($MODEL_NAME) to HF_HOME=$HF_HOME (hf_xet disabled for Lustre)..."
  python -c "
from huggingface_hub import snapshot_download
import os
snapshot_download(repo_id='$MODEL_NAME', local_dir_use_symlinks=False, max_workers=1)
print('Model cached successfully in', os.environ.get('HF_HOME'))
"
else
  echo "[setup] SKIP_DOWNLOAD=1 set; skipping model pre-download."
fi

echo "[setup] Done! Next step: run the quick test with:"
echo "    sbatch $SCRIPT_DIR/submit_slurm.sh --smoke"
echo "  (or check Slurm account/QoS first with: sacctmgr show user \"\$USER\" withassoc format=User,Account,Partition,QOS,DefaultQOS)"
