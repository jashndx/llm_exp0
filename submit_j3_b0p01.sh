#!/bin/bash
#SBATCH --job-name=lic_j3_b0p01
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
#SBATCH --output=logs/slurm-j3-b0p01-%j.out
#SBATCH --error=logs/slurm-j3-b0p01-%j.err

# Job 3/5 (P2b): KL-anchored control Dr. GRPO on Qwen/Qwen2.5-3B Base (beta=0.01, 500 steps, train-only)
# Exact same seed, data, LR, and p1_selected_tasks.json as Job 2.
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
export BETA="0.01"
export STEPS="${STEPS:-500}"
export LR="${LR:-5e-5}"
export SEED="${SEED:-2028}"
export DATA_DIR="$BASE_WORK/outputs/$RUN_ID/data"
export OUT_DIR="$BASE_WORK/outputs/$RUN_ID"
export BUNDLES_DIR="$BASE_WORK/bundles"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$OUT_DIR" "$BUNDLES_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} JOB=J3_B0P01_TRAIN NODE=$(hostname) RUN_ID=$RUN_ID BETA=$BETA STEPS=$STEPS LR=$LR SEED=$SEED RESTARTS=${SLURM_RESTART_COUNT:-0} DATE=$(date -Iseconds)"
nvidia-smi || true

if [ ! -f "$OUT_DIR/p1_selected_tasks.json" ]; then
  echo "[J3][ERROR] Missing $OUT_DIR/p1_selected_tasks.json — refusing to train on unfiltered tasks!" >&2
  exit 1
fi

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
  --micro-batch-rollouts 2 \
  --seed "$SEED" \
  --run-id "$RUN_ID"

BUNDLE="$BUNDLES_DIR/03_p2b_b0p01_train.tar.gz"
FILES=()
for rel in p1_selected_tasks.json r1z_train.log.jsonl; do
  [ -f "$OUT_DIR/$rel" ] && FILES+=("$rel") || true
done
while IFS= read -r rel; do
  [ -n "$rel" ] && FILES+=("$rel") || true
done < <(find "$OUT_DIR/checkpoints" -maxdepth 2 \( -name "metrics.jsonl" -o -name "train_meta.json" \) 2>/dev/null | sed "s|^$OUT_DIR/||" || true)

if [ "${#FILES[@]}" -gt 0 ]; then
  tar -czf "$BUNDLE" -C "$OUT_DIR" "${FILES[@]}" || true
fi

echo "DONE J3! Bundle: $BUNDLE"
ls -lh "$BUNDLE" || true
echo "DATE=$(date -Iseconds)"
