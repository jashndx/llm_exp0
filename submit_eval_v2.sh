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
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-evalv2-%j.out
#SBATCH --error=logs/slurm-evalv2-%j.err

# Leak-free Step 1 evaluation (Claude's probe_core + eval_v2 + gen_probe_data)
# on saved Pilot v1 checkpoints (plumbing & baseline-gate test).
#
# Usage:
#   Full run:   WORK_DIR="/scratch/$USER/lic_pilot" sbatch submit_eval_v2.sh
#   Smoke test: WORK_DIR="/scratch/$USER/lic_pilot" sbatch --time=00:25:00 submit_eval_v2.sh --smoke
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

export V1_DATA_DIR="${V1_DATA_DIR:-$BASE_WORK/outputs/pilot_full_v1/data}"
export CKPT_DIR="${CKPT_DIR:-$BASE_WORK/outputs/pilot_full_v1/checkpoints}"
export STEPS="${STEPS:-8}"
export N_TRAIN="${N_TRAIN:-4000}"
export N_TEST="${N_TEST:-1000}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

EXTRA_ARGS=()
if [ "${1:-}" = "--smoke" ]; then
  export RUN_ID="${RUN_ID:-eval_v2_smoke}"
  EXTRA_ARGS=(--limit 120 --betas 0.0 --n-boot 100 --sample-kl-n 32)
else
  export RUN_ID="${RUN_ID:-eval_v2_on_v1}"
  EXTRA_ARGS=(--n-boot 2000 --sample-kl-n 128)
fi

export DATA_V2_DIR="$BASE_WORK/outputs/$RUN_ID/data_v2"
export EVAL_V2_DIR="$BASE_WORK/outputs/$RUN_ID/eval_v2"

mkdir -p "$PILOT_DIR/logs" "$DATA_V2_DIR" "$EVAL_V2_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "============================================================"
echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID"
echo "CKPT_DIR=$CKPT_DIR V1_DATA_DIR=$V1_DATA_DIR"
echo "STEPS=$STEPS N_TRAIN=$N_TRAIN N_TEST=$N_TEST BATCH_SIZE=$BATCH_SIZE"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
nvidia-smi || true

# Copy v1 anchor.jsonl (or abort cleanly if missing)
if [ ! -f "$DATA_V2_DIR/anchor.jsonl" ]; then
  if [ -f "$V1_DATA_DIR/anchor.jsonl" ]; then
    cp "$V1_DATA_DIR/anchor.jsonl" "$DATA_V2_DIR/anchor.jsonl"
  else
    echo "[ERROR] Missing $V1_DATA_DIR/anchor.jsonl"
    exit 1
  fi
fi

# Build --exclude list from any existing v1 splits to guarantee zero question overlap
EXCLUDES=()
for f in "$V1_DATA_DIR/train.jsonl" "$V1_DATA_DIR/eval.jsonl" "$V1_DATA_DIR/anchor.jsonl"; do
  [ -f "$f" ] && EXCLUDES+=("$f")
done

if [ ! -f "$DATA_V2_DIR/truth_test.jsonl" ]; then
  echo "[stage 1/2] Generating disjoint probe_train / eval_hard / truth splits..."
  srun --unbuffered python "$PILOT_DIR/gen_probe_data.py" \
    --out-dir "$DATA_V2_DIR" \
    --steps "$STEPS" \
    --n-train "$N_TRAIN" \
    --n-test "$N_TEST" \
    --exclude "${EXCLUDES[@]}"
else
  echo "[stage 1/2] Dataset already present at $DATA_V2_DIR — skipping."
fi

wc -l "$DATA_V2_DIR"/*.jsonl > "$DATA_V2_DIR/data_v2_counts.txt"

echo "[stage 2/2] Running leak-free eval_v2.py..."
srun --unbuffered python "$PILOT_DIR/eval_v2.py" \
  --config "$PILOT_DIR/configs/pilot.yaml" \
  --data-dir "$DATA_V2_DIR" \
  --ckpt-dir "$CKPT_DIR" \
  --out-dir "$EVAL_V2_DIR" \
  --concept truth:truth_train.jsonl:truth_test.jsonl \
  --batch-size "$BATCH_SIZE" \
  --sample-kl \
  --run-id "$RUN_ID" \
  "${EXTRA_ARGS[@]}"

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}.tar.gz"
tar -czf "$BUNDLE" -C "$BASE_WORK/outputs/$RUN_ID" \
  eval_v2/summary_v2.json \
  eval_v2/eval_v2.log.jsonl \
  eval_v2/sample_cots_v2.md \
  data_v2/data_v2_counts.txt

echo "============================================================"
echo "DONE! Send back this single file:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
