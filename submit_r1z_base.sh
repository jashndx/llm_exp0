#!/bin/bash
#SBATCH --job-name=lic_r1z_v2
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
#SBATCH --output=logs/slurm-r1z-v2-%j.out
#SBATCH --error=logs/slurm-r1z-v2-%j.err

# P2 + P3: Single-arm pure-outcome Dr. GRPO on Qwen/Qwen2.5-3B Base (beta=0.0, 600 steps)
# followed by cached full 2x2 eval (run submit_r1z_calib.sh P1 FIRST!).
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

export RUN_ID="${RUN_ID:-r1z_base_v2}"
export BETA="${BETA:-0.0}"
export STEPS="${STEPS:-600}"
export LR="${LR:-5e-5}"
export DATA_DIR="$BASE_WORK/outputs/$RUN_ID/data"
export OUT_DIR="$BASE_WORK/outputs/$RUN_ID"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$OUT_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID BETA=$BETA STEPS=$STEPS LR=$LR RESTARTS=${SLURM_RESTART_COUNT:-0}"
nvidia-smi || true

srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --mode train \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --beta "$BETA" \
  --steps "$STEPS" \
  --lr "$LR" \
  --temperature 1.0 \
  --max-new-tokens 768 \
  --run-id "$RUN_ID"

srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --mode eval \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --beta "$BETA" \
  --temperature 1.0 \
  --max-new-tokens 768 \
  --batch-size 32 \
  --run-id "$RUN_ID"

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}_p2p3.tar.gz"
tar -czf "$BUNDLE" -C "$OUT_DIR" \
  r1z_summary.json \
  sample_cots_r1z.md \
  $( [ -f "$OUT_DIR/p1_calib_report.json" ] && echo "p1_calib_report.json" || true ) \
  $( find "$OUT_DIR/checkpoints" -maxdepth 2 \( -name "metrics.jsonl" -o -name "train_meta.json" \) 2>/dev/null | sed "s|^$OUT_DIR/||" || true )

echo "DONE! Bundle: $BUNDLE"
ls -lh "$BUNDLE"
