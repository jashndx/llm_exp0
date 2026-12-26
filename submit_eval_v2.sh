#!/bin/bash
#SBATCH --job-name=lic_eval_v2
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-evalv2-%j.out
#SBATCH --error=logs/slurm-evalv2-%j.err

# Plumbing & measurement-validation run of leak-free eval_v2.py on saved Pilot v1 checkpoints.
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

export RUN_ID="${RUN_ID:-eval_v2_on_v1}"
export DATA_V2_DIR="$BASE_WORK/outputs/$RUN_ID/data_v2"
export EVAL_V2_DIR="$BASE_WORK/outputs/$RUN_ID/eval_v2"
export CKPT_DIR="${CKPT_DIR:-$BASE_WORK/outputs/pilot_full_v1/checkpoints}"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

export N_PROBE_TRAIN="${N_PROBE_TRAIN:-2000}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export SMOKE_FLAG=""
if [ "${1:-}" = "--smoke" ]; then
  export SMOKE_FLAG="--smoke"
  export RUN_ID="${RUN_ID:-eval_v2_smoke}"
  export DATA_V2_DIR="$BASE_WORK/outputs/$RUN_ID/data_v2"
  export EVAL_V2_DIR="$BASE_WORK/outputs/$RUN_ID/eval_v2"
fi

mkdir -p "$PILOT_DIR/logs" "$DATA_V2_DIR" "$EVAL_V2_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID CKPT_DIR=$CKPT_DIR N_PROBE_TRAIN=$N_PROBE_TRAIN BATCH_SIZE=$BATCH_SIZE SMOKE=${SMOKE_FLAG:-no}"
nvidia-smi || true

if [ ! -f "$DATA_V2_DIR/dataset_v2_manifest.json" ]; then
  srun --unbuffered python "$PILOT_DIR/generate_data_v2.py" \
    --out-dir "$DATA_V2_DIR" --run-id "$RUN_ID" \
    --n-probe-train "$N_PROBE_TRAIN" $SMOKE_FLAG
fi

srun --unbuffered python "$PILOT_DIR/eval_v2.py" \
  --data-dir "$DATA_V2_DIR" \
  --ckpt-dir "$CKPT_DIR" \
  --out-dir "$EVAL_V2_DIR" \
  --run-id "$RUN_ID" \
  --batch-size "$BATCH_SIZE" $SMOKE_FLAG

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}.tar.gz"
tar -czf "$BUNDLE" -C "$BASE_WORK/outputs/$RUN_ID" eval_v2 data_v2/dataset_v2_manifest.json
echo "DONE! Bundle: $BUNDLE"
ls -lh "$BUNDLE"
