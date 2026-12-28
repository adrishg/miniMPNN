#!/usr/bin/env bash
#SBATCH --job-name=minimpnn_w1_rfdiff
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/rfdiff_%A_%a.out
#SBATCH --error=logs/rfdiff_%A_%a.err

# Stage 1 (Hive Wave 1): Generate 30 fresh poly-Gly RFdiffusion backbones per cohort/target:
#   0: monomer_3H        (55-68 aa, 3-helix bundle)
#   1: monomer_4H        (70-90 aa, 4-helix bundle)
#   2: PD-L1             (5O4Y chain B, res 18-135, hotspots B54,B56,B115,B121,B123)
#   3: HSA_DomainIII     (1E7I chain A, res 383-582, hotspots A411,A414,A489,A492 + STE HETATM reattachment)
#   4: SARS_CoV2_RBD     (6M0J chain E, res 333-526, hotspots E455,E486,E489,E493,E501 + NAG HETATM reattachment)
#   5: IL7Ra             (3DI3 chain B, res 17-209, hotspots B82,B84,B190)

set -euo pipefail
source "${HIVE_CONFIG:-hive/config.env}"
mkdir -p logs "$WAVE1_WORK/backbones"

COHORTS=(monomer_3H monomer_4H PD-L1 HSA_DomainIII SARS_CoV2_RBD IL7Ra)
COHORT="${COHORTS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="$WAVE1_WORK/backbones/$COHORT"
mkdir -p "$OUT_DIR"

echo "[Stage 1] Cohort=$COHORT (task $SLURM_ARRAY_TASK_ID) on $(hostname)"

case "$COHORT" in
  monomer_3H)
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/monomer_3H" \
      'contigmap.contigs=[55-68]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    ;;
  monomer_4H)
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/monomer_4H" \
      'contigmap.contigs=[70-90]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    ;;
  PD-L1)
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/PD-L1" \
      inference.input_pdb="$WAVE1_TARGETS_CLEAN/PD-L1_5O4Y_chainB.pdb" \
      'contigmap.contigs=[B18-135/0 60-85]' \
      'ppi.hotspot_res=[B54,B56,B115,B121,B123]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    ;;
  HSA_DomainIII)
    TARGET_PDB="$WAVE1_TARGETS_CLEAN/HSA_DomainIII_1E7I_chainA.pdb"
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/HSA_DomainIII" \
      inference.input_pdb="$TARGET_PDB" \
      'contigmap.contigs=[A383-582/0 60-85]' \
      'ppi.hotspot_res=[A411,A414,A489,A492]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    # Reattach STE 1003-1006 HETATM ligands in the exact diffused target coordinate frame
    for pdb in "$OUT_DIR"/HSA_DomainIII_*.pdb; do
      "$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/prepare_wave1_targets.py" \
        --reattach-hetatm \
        --diffused-pdb "$pdb" \
        --clean-target-pdb "$TARGET_PDB" \
        --out-pdb "$pdb" \
        --diffused-target-chain B
    done
    ;;
  SARS_CoV2_RBD)
    TARGET_PDB="$WAVE1_TARGETS_CLEAN/SARS_CoV2_RBD_6M0J_chainE.pdb"
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/SARS_CoV2_RBD" \
      inference.input_pdb="$TARGET_PDB" \
      'contigmap.contigs=[E333-526/0 60-85]' \
      'ppi.hotspot_res=[E455,E486,E489,E493,E501]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    # Reattach E:NAG601 glycan HETATM in the exact diffused target coordinate frame
    for pdb in "$OUT_DIR"/SARS_CoV2_RBD_*.pdb; do
      "$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/prepare_wave1_targets.py" \
        --reattach-hetatm \
        --diffused-pdb "$pdb" \
        --clean-target-pdb "$TARGET_PDB" \
        --out-pdb "$pdb" \
        --diffused-target-chain B
    done
    ;;
  IL7Ra)
    "$RFDIFFUSION_PY" "$RFDIFFUSION_DIR/scripts/run_inference.py" \
      inference.output_prefix="$OUT_DIR/IL7Ra" \
      inference.input_pdb="$WAVE1_TARGETS_CLEAN/IL7Ra_3DI3_chainB.pdb" \
      'contigmap.contigs=[B17-209/0 60-85]' \
      'ppi.hotspot_res=[B82,B84,B190]' \
      inference.num_designs=30 \
      denoiser.noise_scale_ca=0 \
      denoiser.noise_scale_frame=0
    ;;
esac

echo "[Stage 1 DONE] $COHORT -> $OUT_DIR"
