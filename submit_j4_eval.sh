#!/bin/bash
#SBATCH --job-name=lic_j4_eval
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-j4-eval-%j.out
#SBATCH --error=logs/slurm-j4-eval-%j.err

# Job 4/5 (P3): Unified 2x2 mechanistic evaluation for ref, beta=0.0, and beta=0.01
# Generates ref rollouts ONCE (sha1-stamped cache) and writes r1z_summary.json + per-arm backups.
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

echo "JOB_ID=${SLURM_JOB_ID:-local} JOB=J4_EVAL NODE=$(hostname) RUN_ID=$RUN_ID RESTARTS=${SLURM_RESTART_COUNT:-0} DATE=$(date -Iseconds)"
nvidia-smi || true

srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --mode eval \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --betas 0.0 0.01 \
  --temperature 1.0 \
  --max-new-tokens 768 \
  --batch-size 32 \
  --seed "$SEED" \
  --run-id "$RUN_ID"

BUNDLE="$BUNDLES_DIR/04_p3_rlvr_eval.tar.gz"
FILES=()
for rel in r1z_summary.json sample_cots_r1z.md r1z_eval.log.jsonl p1_selected_tasks.json p1_calib_report.json data/r1z_data_manifest.json; do
  [ -f "$OUT_DIR/$rel" ] && FILES+=("$rel") || true
done
while IFS= read -r rel; do
  [ -n "$rel" ] && FILES+=("$rel") || true
done < <(find "$OUT_DIR" -maxdepth 1 -name "r1z_summary_*.json" 2>/dev/null | sed "s|^$OUT_DIR/||" || true)
while IFS= read -r rel; do
  [ -n "$rel" ] && FILES+=("$rel") || true
done < <(find "$OUT_DIR/checkpoints" -maxdepth 2 \( -name "metrics.jsonl" -o -name "train_meta.json" \) 2>/dev/null | sed "s|^$OUT_DIR/||" || true)

if [ "${#FILES[@]}" -gt 0 ]; then
  tar -czf "$BUNDLE" -C "$OUT_DIR" "${FILES[@]}" || true
fi

echo "DONE J4! Bundle: $BUNDLE"
ls -lh "$BUNDLE" || true
echo "DATE=$(date -Iseconds)"
