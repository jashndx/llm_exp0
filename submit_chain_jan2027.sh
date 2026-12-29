#!/bin/bash
# Master launcher for the final Jan 2027 Plaksha HPC 5-job chain:
#   J1 (01:00) -> J2 (11:30) -> J3 (11:30) -> J4 (03:30) -> J5 (08:00)
# Uses --dependency=afterany so downstream jobs (especially self-contained J5) still run
# even if an earlier job hits an unexpected error or timeout.
#
# Usage:
#   WORK_DIR="/scratch/$USER/lic_pilot" bash submit_chain_jan2027.sh
set -euo pipefail

PILOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PILOT_DIR"

if [ -n "${WORK_DIR:-}" ]; then
  BASE_WORK="$WORK_DIR"
elif [ -d "/scratch/$USER" ]; then
  BASE_WORK="/scratch/$USER/lic_pilot"
else
  BASE_WORK="$PILOT_DIR"
fi

export WORK_DIR="$BASE_WORK"
export RUN_ID="${RUN_ID:-r1z_base_v2}"
export GOT_DIR="${GOT_DIR:-$BASE_WORK/geometry_of_truth_datasets}"
export LEX_OUT_DIR="${LEX_OUT_DIR:-$BASE_WORK/outputs/lexicon_sft_v1}"
export BUNDLES_DIR="$BASE_WORK/bundles"

mkdir -p "$PILOT_DIR/logs" "$BUNDLES_DIR"

for script in submit_j1_calib.sh submit_j2_b0.sh submit_j3_b0p01.sh submit_j4_eval.sh submit_j5_lexicon.sh; do
  if [ ! -f "$PILOT_DIR/$script" ]; then
    echo "[ERROR] Missing script: $PILOT_DIR/$script" >&2
    exit 1
  fi
done

assert_jobid() {
  local label="$1"
  local raw="$2"
  local jid="${raw%%;*}"
  if ! [[ "$jid" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] sbatch for $label returned non-numeric JobID: '$raw'" >&2
    exit 1
  fi
  echo "$jid"
}

echo "Submitting 5-job chain from $PILOT_DIR"
echo "  BASE_WORK=$BASE_WORK"
echo "  RUN_ID=$RUN_ID"
echo "  GOT_DIR=$GOT_DIR"
echo "  LEX_OUT_DIR=$LEX_OUT_DIR"
echo "  BUNDLES_DIR=$BUNDLES_DIR"

J1=$(assert_jobid "J1" "$(sbatch --parsable --export=ALL "$PILOT_DIR/submit_j1_calib.sh")")
echo "  J1 (calib):       $J1"

J2=$(assert_jobid "J2" "$(sbatch --parsable --export=ALL --dependency=afterany:${J1} "$PILOT_DIR/submit_j2_b0.sh")")
echo "  J2 (beta=0.0):    $J2  (afterany:$J1)"

J3=$(assert_jobid "J3" "$(sbatch --parsable --export=ALL --dependency=afterany:${J2} "$PILOT_DIR/submit_j3_b0p01.sh")")
echo "  J3 (beta=0.01):   $J3  (afterany:$J2)"

J4=$(assert_jobid "J4" "$(sbatch --parsable --export=ALL --dependency=afterany:${J3} "$PILOT_DIR/submit_j4_eval.sh")")
echo "  J4 (eval 2x2):    $J4  (afterany:$J3)"

J5=$(assert_jobid "J5" "$(sbatch --parsable --export=ALL --dependency=afterany:${J4} "$PILOT_DIR/submit_j5_lexicon.sh")")
echo "  J5 (lexicon SFT): $J5  (afterany:$J4)"

echo ""
echo "============================================================"
echo "ALL 5 JOBS SUBMITTED!"
echo "Monitor queue:"
echo "  squeue --me --start"
echo "Check completed/failed jobs:"
echo "  sacct -j ${J1},${J2},${J3},${J4},${J5} --format=JobID,JobName,State,Elapsed,ExitCode,NodeList"
echo "Check logs:"
echo "  tail -n 30 $PILOT_DIR/logs/slurm-j*.out"
echo "Download ALL bundles in one command (from local machine):"
echo "  scp -r ${USER}@hpc.plaksha.edu.in:${BUNDLES_DIR} ./lic_jan2027_bundles"
echo "Cancel entire chain if needed:"
echo "  scancel ${J1} ${J2} ${J3} ${J4} ${J5}"
echo "============================================================"
