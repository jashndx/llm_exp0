#!/bin/bash
#SBATCH --job-name=lic_diag_v2
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-diagv2-%j.out
#SBATCH --error=logs/slurm-diagv2-%j.err

# Fast diagnostic job (~15-25 min):
#   1. rewrite_test.py on cached Pilot v1 ref rollouts (LaTeX -> ASCII, forward passes only)
#   2. calibrate_steps.py on pi_0 (steps=8 vs 6 at max_new_tokens=1024)
#
# Usage:
#   WORK_DIR="/scratch/$USER/lic_pilot" sbatch submit_diag_v2.sh
set -euo pipefail

PILOT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$PILOT_DIR"

if [ -n "${WORK_DIR:-}" ]; then
  BASE_WORK="$WORK_DIR"
elif [ -d "/scratch/$USER" ]; then
  BASE_WORK="/scratch/$USER/lic_pilot"
else
  BASE_WORK="$PILOT_DIR"
fi

export RUN_ID="${RUN_ID:-diag_v2}"
export OUT_DIR="$BASE_WORK/outputs/$RUN_ID"
export CALIB_DIR="$OUT_DIR/calib"
export OLD_ROLLOUTS="${OLD_ROLLOUTS:-$BASE_WORK/outputs/eval_v2_on_v1/eval_v2/rollouts}"
export N_CALIB="${N_CALIB:-200}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$OUT_DIR" "$CALIB_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "============================================================"
echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID"
echo "OLD_ROLLOUTS=$OLD_ROLLOUTS N_CALIB=$N_CALIB BATCH_SIZE=$BATCH_SIZE"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
nvidia-smi || true

echo "[stage 1/2] Running LaTeX -> ASCII rewrite test on cached ref rollouts..."
srun --unbuffered python "$PILOT_DIR/rewrite_test.py" \
  --config "$PILOT_DIR/configs/pilot.yaml" \
  --rollouts "$OLD_ROLLOUTS" \
  --cap 512 \
  --out "$OUT_DIR/rewrite_test.json"

echo "[stage 2/2] Running step calibration (steps=8 vs 6, max_new_tokens=1024)..."
srun --unbuffered python "$PILOT_DIR/calibrate_steps.py" \
  --config "$PILOT_DIR/configs/pilot.yaml" \
  --out-dir "$CALIB_DIR" \
  --n "$N_CALIB" \
  --steps 8 6 \
  --max-new-tokens 1024 \
  --batch-size "$BATCH_SIZE"

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}.tar.gz"
tar -czf "$BUNDLE" -C "$OUT_DIR" rewrite_test.json calib/calibration.json

echo "============================================================"
echo "DONE! Send back this single file:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
