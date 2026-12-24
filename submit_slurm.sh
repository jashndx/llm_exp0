#!/bin/bash
#SBATCH --job-name=lic_pilot
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=11:30:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# =============================================================================
# Plaksha HPC Slurm Runner — "Lost in Compression" Minimal Pilot (Env A)
# Free student tier: partition=rtx, account=general, qos=general (max 12h, 1 GPU)
# Hardware slice:    cn02 (gpu:2g.48gb:1 = 48 GB VRAM)
# Preemption safety: REQUEUE-enabled with atomic checkpoint/resume every 10 steps
#
# Usage:
#   Full pilot:   sbatch submit_slurm.sh
#   Smoke test:   sbatch --time=00:20:00 submit_slurm.sh --smoke
#   Local test:   bash submit_slurm.sh --smoke
# =============================================================================

set -euo pipefail

# Determine absolute directory of pilot/ (works under both sbatch and direct bash)
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  PILOT_DIR="$SLURM_SUBMIT_DIR"
else
  PILOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$PILOT_DIR"

# Prefer /scratch/$USER when available on Plaksha HPC to avoid small $HOME quotas
if [ -n "${WORK_DIR:-}" ]; then
  BASE_WORK="$WORK_DIR"
elif [ -d "/scratch/$USER" ]; then
  BASE_WORK="/scratch/$USER/lic_pilot"
else
  BASE_WORK="$PILOT_DIR"
fi

VENV_DIR="${VENV_DIR:-$BASE_WORK/.venv}"
mkdir -p "$PILOT_DIR/logs" "$BASE_WORK/outputs"

MODE="full"
EXTRA_FLAG=""
if [ "${1:-}" = "--smoke" ]; then
  MODE="smoke"
  EXTRA_FLAG="--smoke"
fi

# Stable RUN_ID across Slurm requeues so checkpoints resume automatically
export RUN_ID="${RUN_ID:-pilot_${MODE}_v1}"
export RUN_DIR="$BASE_WORK/outputs/$RUN_ID"
mkdir -p "$RUN_DIR"

# Offline-safe HF cache populated by env_setup.sh
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Activate virtualenv
if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  echo "[ERROR] Virtualenv not found at $VENV_DIR. Run: bash env_setup.sh"
  exit 1
fi

echo "============================================================"
echo "JOB_ID=${SLURM_JOB_ID:-local}  NODE=$(hostname)  MODE=$MODE"
echo "RUN_ID=$RUN_ID  BASE_WORK=$BASE_WORK  RUN_DIR=$RUN_DIR"
echo "HF_HOME=$HF_HOME  RESTARTS=${SLURM_RESTART_COUNT:-0}"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
nvidia-smi || true

# Helper: use srun under Slurm, plain python locally
RUN_CMD=()
if [ -n "${SLURM_JOB_ID:-}" ] && command -v srun >/dev/null 2>&1; then
  RUN_CMD=(srun --unbuffered python)
else
  RUN_CMD=(python -u)
fi

# Stage 1: Deterministic Environment A Data Generation (idempotent)
if [ ! -f "$RUN_DIR/data/train.jsonl" ]; then
  echo "[stage 1/3] Generating Environment A dataset..."
  "${RUN_CMD[@]}" "$PILOT_DIR/generate_data.py" \
    --config "$PILOT_DIR/configs/pilot.yaml" \
    --out-dir "$RUN_DIR/data" \
    --run-id "$RUN_ID" \
    $EXTRA_FLAG
else
  echo "[stage 1/3] Data already present at $RUN_DIR/data — skipping."
fi

# Stage 2: Unpenalized GRPO KL Sweep (resumes automatically after preemption!)
echo "[stage 2/3] Running GRPO KL sweep..."
"${RUN_CMD[@]}" "$PILOT_DIR/train_grpo.py" \
  --config "$PILOT_DIR/configs/pilot.yaml" \
  --data-dir "$RUN_DIR/data" \
  --out-dir "$RUN_DIR/checkpoints" \
  --run-id "$RUN_ID" \
  $EXTRA_FLAG

# Stage 3: Full Diagnostic Evaluation (validity, drift, probes, geometry, plots)
echo "[stage 3/3] Running pilot evaluation suite..."
"${RUN_CMD[@]}" "$PILOT_DIR/eval_pilot.py" \
  --config "$PILOT_DIR/configs/pilot.yaml" \
  --data-dir "$RUN_DIR/data" \
  --ckpt-dir "$RUN_DIR/checkpoints" \
  --out-dir "$RUN_DIR/eval" \
  --run-id "$RUN_ID" \
  $EXTRA_FLAG

# Package compact results bundle (no giant model weights!) for easy transfer back
BUNDLE_PATH="$BASE_WORK/results_bundle_${RUN_ID}.tar.gz"
echo "[pack] Creating $BUNDLE_PATH ..."
tar -czf "$BUNDLE_PATH" \
  -C "$RUN_DIR" \
  eval \
  $(find "$RUN_DIR/checkpoints" -maxdepth 2 -name "metrics.jsonl" -o -name "train_meta.json" | sed "s|^$RUN_DIR/||") \
  || tar -czf "$BUNDLE_PATH" -C "$RUN_DIR" eval

echo "============================================================"
echo "DONE! Send back this single file:"
echo "  $BUNDLE_PATH"
ls -lh "$BUNDLE_PATH"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
