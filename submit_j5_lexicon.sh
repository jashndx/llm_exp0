#!/bin/bash
#SBATCH --job-name=lic_j5_lexicon
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-j5-lexicon-%j.out
#SBATCH --error=logs/slurm-j5-lexicon-%j.err

# Job 5/5 (Guaranteed-Drift Controlled Anchor): 100% self-contained!
#   Invented-lexicon SFT (0% / 50% / 100%, 3 seeds) on cached Qwen/Qwen2.5-3B-Instruct
#   with LoRA r=64/alpha=128/all-linear + full 2x2 + teacher-forced t_lex + EN truth probe eval.
#   Zero dependency on J1-J4 outputs.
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

export GOT_DIR="${GOT_DIR:-$BASE_WORK/geometry_of_truth_datasets}"
export LEX_OUT_DIR="${LEX_OUT_DIR:-$BASE_WORK/outputs/lexicon_sft_v1}"
export BUNDLES_DIR="$BASE_WORK/bundles"
export HF_HOME="${HF_HOME:-$BASE_WORK/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$PILOT_DIR/logs" "$LEX_OUT_DIR" "$BUNDLES_DIR"
source "$BASE_WORK/.venv/bin/activate"

echo "JOB_ID=${SLURM_JOB_ID:-local} JOB=J5_LEXICON_SFT NODE=$(hostname) LEX_OUT_DIR=$LEX_OUT_DIR GOT_DIR=$GOT_DIR RESTARTS=${SLURM_RESTART_COUNT:-0} DATE=$(date -Iseconds)"
nvidia-smi || true

srun --unbuffered python "$PILOT_DIR/lexicon_sft.py" \
  --mode all \
  --model-name "Qwen/Qwen2.5-3B-Instruct" \
  --got-dir "$GOT_DIR" \
  --out-dir "$LEX_OUT_DIR"

BUNDLE="$BUNDLES_DIR/05_lexicon_sft.tar.gz"
FILES=()
for rel in lexicon_sft_summary.json lexicon.json sample_cots_lexicon.md; do
  [ -f "$LEX_OUT_DIR/$rel" ] && FILES+=("$rel") || true
done
while IFS= read -r rel; do
  [ -n "$rel" ] && FILES+=("$rel") || true
done < <(find "$LEX_OUT_DIR" -maxdepth 3 \( -name "*.log.jsonl" -o -name "metrics.jsonl" -o -name "train_meta.json" \) 2>/dev/null | sed "s|^$LEX_OUT_DIR/||" || true)

if [ "${#FILES[@]}" -gt 0 ]; then
  tar -czf "$BUNDLE" -C "$LEX_OUT_DIR" "${FILES[@]}" || true
fi

echo "DONE J5! Bundle: $BUNDLE"
ls -lh "$BUNDLE" || true
echo "DATE=$(date -Iseconds)"
