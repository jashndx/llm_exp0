#!/bin/bash
#SBATCH --job-name=lic_j1_calib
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
#SBATCH --output=logs/slurm-j1-calib-%j.out
#SBATCH --error=logs/slurm-j1-calib-%j.err

# Job 1/5 (P1): Fast calibration on Qwen/Qwen2.5-3B Base (~30-40 min)
#   - Builds 5-task pool (kk_3/4/5, logic_order_5, entity_track_tuple) + Marks & Tegmark EN truth CSVs
#   - Runs Base calibration + truth probe gate
#   - Writes p1_selected_tasks.json and rebuilds filtered train/test/anchor splits for J2/J3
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
export BUNDLES_DIR="$BASE_WORK/bundles"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$DATA_DIR" "$OUT_DIR" "$BUNDLES_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} JOB=J1_CALIB NODE=$(hostname) RUN_ID=$RUN_ID RESTARTS=${SLURM_RESTART_COUNT:-0} DATE=$(date -Iseconds)"
echo "DATA_DIR=$DATA_DIR OUT_DIR=$OUT_DIR GOT_DIR=$GOT_DIR"
nvidia-smi || true

if [ ! -f "$DATA_DIR/r1z_data_manifest.json" ] || [ ! -f "$DATA_DIR/calib.jsonl" ]; then
  echo "[J1] Building RLVR dataset + Marks & Tegmark EN truth splits..."
  srun --unbuffered python "$PILOT_DIR/prep_r1z_data.py" \
    --out-dir "$DATA_DIR" \
    --got-dir "$GOT_DIR"
else
  echo "[J1] Dataset manifest already exists at $DATA_DIR/r1z_data_manifest.json — skipping prep."
fi

echo "[J1] Running mode=calibrate..."
srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --mode calibrate \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --max-new-tokens 768 \
  --batch-size 32 \
  --seed 2028 \
  --run-id "$RUN_ID"

if [ ! -f "$OUT_DIR/p1_selected_tasks.json" ]; then
  echo "[J1][ERROR] Missing $OUT_DIR/p1_selected_tasks.json after calibrate!" >&2
  exit 1
fi

BUNDLE="$BUNDLES_DIR/01_p1_calib.tar.gz"
FILES=()
for rel in p1_calib_report.json p1_selected_tasks.json data/r1z_data_manifest.json r1z_calibrate.log.jsonl; do
  [ -f "$OUT_DIR/$rel" ] && FILES+=("$rel") || true
done
if [ "${#FILES[@]}" -gt 0 ]; then
  tar -czf "$BUNDLE" -C "$OUT_DIR" "${FILES[@]}" || true
fi

echo "DONE J1! Bundle: $BUNDLE"
ls -lh "$BUNDLE" || true
echo "DATE=$(date -Iseconds)"
