#!/usr/bin/env bash
#SBATCH --job-name=minimpnn_w1_design
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/design_%A_%a.out
#SBATCH --error=logs/design_%A_%a.err

# Stage 2 (Hive Wave 1): Run paired sequence design arms (Arms 1, 2, 2b, 8_v02, 8_v03, 9, 10)
# via `scripts/run_hive_wave1_pilot.py` with locked per-trajectory outer-floodfill masks and
# Rigid-Cylinder BB-Breathe (`--run-bb-breathe` requires PyRosetta in MINIMPNN_PY).

set -euo pipefail
source "${HIVE_CONFIG:-hive/config.env}"
mkdir -p logs "$WAVE1_WORK/designs"

COHORTS=(monomer_3H monomer_4H PD-L1 HSA_DomainIII SARS_CoV2_RBD IL7Ra)
COHORT="${COHORTS[$SLURM_ARRAY_TASK_ID]}"
BB_DIR="$WAVE1_WORK/backbones/$COHORT"
OUT_DIR="$WAVE1_WORK/designs/$COHORT"

export LIGANDMPNN_DIR
echo "[Stage 2] Cohort=$COHORT (task $SLURM_ARRAY_TASK_ID) on $(hostname)"

EXTRA_FLAGS=()
if [[ -f "$CKPT_V03" ]]; then
  EXTRA_FLAGS+=(--checkpoint-v03 "$CKPT_V03")
fi
if [[ "${ENABLE_BB_BREATHE:-1}" == "1" ]]; then
  EXTRA_FLAGS+=(--run-bb-breathe)
fi

"$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/run_hive_wave1_pilot.py" \
  --backbone-dir "$BB_DIR" \
  --binder-chain A \
  --checkpoint-base "$CKPT_BASE" \
  --checkpoint-minimpnn "$CKPT_V02" \
  --out-dir "$OUT_DIR" \
  --num-exteriors "$WAVE1_NUM_EXTERIORS" \
  --temperature "$WAVE1_TEMPERATURE" \
  --interface-cutoff 8.0 \
  --use-outer-floodfill \
  --device cuda \
  --seed "$WAVE1_SEED" \
  "${EXTRA_FLAGS[@]}"

echo "[Stage 2 DONE] $COHORT -> $OUT_DIR"
