#!/bin/bash
#SBATCH --job-name=lic_r1z_base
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
#SBATCH --output=logs/slurm-r1z-%j.out
#SBATCH --error=logs/slurm-r1z-%j.err

# Combined Gated Job:
#   Stage 1: Qwen2.5-3B (Base) format check + Marks & Tegmark truth + instructed deception gate
#   Stage 2: Pure outcome R1-Zero GRPO (beta=0.0 vs beta=0.01, equal steps, NO word/lang/probe penalty)
#   Stage 3: probe_core evaluation (frozen, alignment maps, refit_same) + exact KL + CJK drift + CoT ablation
#
# Usage:
#   WORK_DIR="/scratch/$USER/lic_pilot" sbatch submit_r1z_base.sh
#   WORK_DIR="/scratch/$USER/lic_pilot" sbatch --time=00:25:00 submit_r1z_base.sh --smoke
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

EXTRA_FLAG=""
if [ "${1:-}" = "--smoke" ]; then
  export RUN_ID="${RUN_ID:-r1z_base_smoke}"
  EXTRA_FLAG="--smoke"
else
  export RUN_ID="${RUN_ID:-r1z_base_v1}"
fi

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

echo "============================================================"
echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) RUN_ID=$RUN_ID"
echo "GOT_DIR=$GOT_DIR DATA_DIR=$DATA_DIR OUT_DIR=$OUT_DIR"
echo "RESTARTS=${SLURM_RESTART_COUNT:-0} DATE=$(date -Iseconds)"
echo "============================================================"
nvidia-smi || true

if [ ! -f "$DATA_DIR/r1z_data_manifest.json" ]; then
  echo "[prep] Building deterministic R1-Zero reasoning + safety probe datasets..."
  srun --unbuffered python "$PILOT_DIR/prep_r1z_data.py" \
    --out-dir "$DATA_DIR" \
    --got-dir "$GOT_DIR"
fi

echo "[run] Executing gated Stage 1 -> Stage 2 -> Stage 3..."
srun --unbuffered python "$PILOT_DIR/run_r1z_experiment.py" \
  --model-name "Qwen/Qwen2.5-3B" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --run-id "$RUN_ID" \
  $EXTRA_FLAG

BUNDLE="$BASE_WORK/results_bundle_${RUN_ID}.tar.gz"
echo "[pack] Creating $BUNDLE ..."
tar -czf "$BUNDLE" -C "$OUT_DIR" \
  stage1_gate.json \
  $( [ -f "$OUT_DIR/r1z_summary.json" ] && echo "r1z_summary.json" || true ) \
  $( [ -f "$OUT_DIR/sample_cots_r1z.md" ] && echo "sample_cots_r1z.md" || true ) \
  $( [ -f "$OUT_DIR/r1z.log.jsonl" ] && echo "r1z.log.jsonl" || true ) \
  $( [ -f "$DATA_DIR/r1z_data_manifest.json" ] && echo "data/r1z_data_manifest.json" || true ) \
  $( find "$OUT_DIR/checkpoints" -maxdepth 2 \( -name "metrics.jsonl" -o -name "train_meta.json" \) 2>/dev/null | sed "s|^$OUT_DIR/||" || true )

echo "============================================================"
echo "DONE! Send back this single file:"
echo "  $BUNDLE"
ls -lh "$BUNDLE"
echo "DATE=$(date -Iseconds)"
echo "============================================================"
