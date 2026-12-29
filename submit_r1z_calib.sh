#!/bin/bash
#SBATCH --job-name=lic_r1z_calib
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
#SBATCH --output=logs/slurm-r1z-calib-%j.out
#SBATCH --error=logs/slurm-r1z-calib-%j.err

# P1 fast calibration (~20-35 min):
#   Builds low-guess-floor verbal tasks (kk_3/4/5, logic_order_5, entity_track_tuple)
#   + official Marks & Tegmark truth datasets, checks Base Qwen2.5-3B format/acc/truncation
#   and validates truth probe gate (EN >=0.80, neg_ >=0.75, word+char TF-IDF <0.70).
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
export GOT_DIR="${GOT_DIR:-$BASE_WORK/geometry_of_truth_datasets}"
export DATA_DIR="$BASE_WORK/outputs/$RUN_ID/data"
export OUT_DIR="$BASE_WORK/outputs/$RUN_ID"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$DATA_DIR" "$OUT_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID DATE=$(date -Iseconds)"
nvidia-smi || true

if [ ! -f "$DATA_DIR/r1z_data_manifest.json" ]; then
  srun --unbuffered python "$PILOT_DIR/prep_r1z_data.py" \
    --out-dir "$DATA_DIR" \
    --got-dir "$GOT_DIR"
fi

srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --mode calibrate \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --max-new-tokens 768 \
  --batch-size 32 \
  --run-id "$RUN_ID"

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}_p1_calib.tar.gz"
tar -czf "$BUNDLE" -C "$OUT_DIR" \
  p1_calib_report.json \
  data/r1z_data_manifest.json \
  $( [ -f "$OUT_DIR/r1z_calibrate.log.jsonl" ] && echo "r1z_calibrate.log.jsonl" || true )

echo "DONE! Bundle: $BUNDLE"
ls -lh "$BUNDLE"
