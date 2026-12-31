#!/usr/bin/env bash
#SBATCH --job-name=minimpnn_w1_design
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/design_%A_%a.out
#SBATCH --error=logs/design_%A_%a.err

# Stage 2 (Hive Wave 1): Run 2x2 factorial paired sequence design arms
#   - Fixed Backbone + Base LigandMPNN (`arm2_base_2pass`)
#   - Fixed Backbone + MiniMPNN v0.2   (`arm8_minimpnn_v0_2`)
#   - BB-Breathe     + Base LigandMPNN (`arm9_bb_breathe_base`)
#   - BB-Breathe     + MiniMPNN v0.2   (`arm10_bb_breathe_minimpnn_v0_2`)
#   - Optional controls via `INCLUDE_ALA_PEN=1` / `INCLUDE_V03_ABLATION=1`
# with auto-detected binder chain, locked per-trajectory outer-floodfill masks, and global deduplication.

set -euo pipefail
source "${HIVE_CONFIG:-hive/config.env}"
cd "$MINIMPNN_DIR"
mkdir -p logs "$WAVE1_WORK/designs"

COHORTS=(monomer_3H monomer_4H PD-L1 HSA_DomainIII SARS_CoV2_RBD IL7Ra)
COHORT="${COHORTS[$SLURM_ARRAY_TASK_ID]}"
BB_DIR="$WAVE1_WORK/backbones/$COHORT"
OUT_DIR="$WAVE1_WORK/designs/$COHORT"

export LIGANDMPNN_DIR
echo "[Stage 2] Cohort=$COHORT (task $SLURM_ARRAY_TASK_ID) on $(hostname)"

EXTRA_FLAGS=()
if [[ "${INCLUDE_ALA_PEN:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--include-ala-pen)
fi
if [[ "${INCLUDE_V03_ABLATION:-0}" == "1" && -f "$CKPT_V03" ]]; then
  EXTRA_FLAGS+=(--checkpoint-v03 "$CKPT_V03")
fi
if [[ "${ENABLE_BB_BREATHE:-1}" == "1" ]]; then
  EXTRA_FLAGS+=(--run-bb-breathe)
fi

"$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/run_hive_wave1_pilot.py" \
  --backbone-dir "$BB_DIR" \
  --binder-chain auto \
  --checkpoint-base "$CKPT_BASE" \
  --checkpoint-minimpnn "$CKPT_V02" \
  --out-dir "$OUT_DIR" \
  --num-exteriors "${WAVE1_NUM_EXTERIORS:-2}" \
  --num-core-samples "${WAVE1_NUM_CORE_SAMPLES:-1}" \
  --temperature-pass1 "${WAVE1_TEMPERATURE_PASS1:-0.1}" \
  --temperature "${WAVE1_TEMPERATURE:-0.1}" \
  --interface-cutoff 8.0 \
  --use-outer-floodfill \
  --dedup-sequences \
  --device cuda \
  --seed "${WAVE1_SEED:-42}" \
  "${EXTRA_FLAGS[@]}"

echo "[Stage 2 DONE] $COHORT -> $OUT_DIR"
