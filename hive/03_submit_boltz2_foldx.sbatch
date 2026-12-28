#!/usr/bin/env bash
#SBATCH --job-name=minimpnn_w1_eval
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/eval_%A_%a.out
#SBATCH --error=logs/eval_%A_%a.err

# Stage 3 (Hive Wave 1): Generate Boltz-2 YAML inputs for all paired designs, run Boltz-2
# structure prediction (monomer + complex), and aggregate paired core + 3D physics statistics
# via `scripts/score_wave1_results.py`.

set -euo pipefail
source "${HIVE_CONFIG:-hive/config.env}"
mkdir -p logs "$WAVE1_WORK/eval"

COHORTS=(monomer_3H monomer_4H PD-L1 HSA_DomainIII SARS_CoV2_RBD IL7Ra)
COHORT="${COHORTS[$SLURM_ARRAY_TASK_ID]}"
DESIGN_DIR="$WAVE1_WORK/designs/$COHORT"
YAML_DIR="$WAVE1_WORK/eval/$COHORT/boltz_yamls"
BOLTZ_OUT="$WAVE1_WORK/eval/$COHORT/boltz_preds"
SUMMARY_DIR="$WAVE1_WORK/eval/$COHORT/summary"
mkdir -p "$YAML_DIR" "$BOLTZ_OUT" "$SUMMARY_DIR"

echo "[Stage 3] Exporting Boltz-2 YAMLs for $COHORT..."
"$MINIMPNN_PY" - <<'PY' "$DESIGN_DIR" "$YAML_DIR" "$COHORT" "$WAVE1_TARGETS_CLEAN"
import json, sys
from pathlib import Path
from Bio.PDB import PDBParser

design_dir, yaml_dir, cohort, clean_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
AA3_TO_1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}

target_seq = None
manifest_path = clean_dir / "targets_prepared_manifest.json"
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    for t in manifest["targets"]:
        if t["name"] == cohort:
            struct = PDBParser(QUIET=True).get_structure(cohort, t["clean_pdb"])
            ch = next(struct.get_models())[t["chain"]]
            target_seq = "".join(AA3_TO_1[r.resname] for r in ch.get_residues() if r.id[0] == " " and r.resname in AA3_TO_1)
            break

n_written = 0
for dj in sorted(design_dir.rglob("wave1_designs.json")):
    d = json.loads(dj.read_text())
    stem = d["backbone"]
    for traj_pos, traj in enumerate(d["trajectories"]):
        s_idx = int(traj["trajectory"])
        for arm_name, seqs in d["arms"].items():
            seq = seqs[s_idx] if arm_name == "arm1_base_1pass" else seqs[traj_pos]
            did = f"{cohort}__{stem}__t{s_idx}__{arm_name}"
            lines = ["version: 1", "sequences:", "  - protein:", "      id: A", f"      sequence: {seq}"]
            if target_seq:
                lines += ["  - protein:", "      id: B", f"      sequence: {target_seq}"]
            (yaml_dir / f"{did}.yaml").write_text("\n".join(lines) + "\n")
            n_written += 1
print(f"[Stage 3] Wrote {n_written} Boltz-2 YAML files -> {yaml_dir}")
PY

if command -v "$BOLTZ_BIN" >/dev/null 2>&1; then
  echo "[Stage 3] Running Boltz-2 predictions for $COHORT..."
  "$BOLTZ_BIN" predict "$YAML_DIR" \
    --out_dir "$BOLTZ_OUT" \
    --recycling_steps 3 \
    --sampling_steps 200 \
    --diffusion_samples 1 \
    --accelerator gpu
else
  echo "[WARN] BOLTZ_BIN ($BOLTZ_BIN) not found; skipping Boltz-2 prediction and running composition scoring only."
fi

"$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/score_wave1_results.py" \
  --wave1-root "$DESIGN_DIR" \
  --backbone-root "$WAVE1_WORK/backbones" \
  --out-dir "$SUMMARY_DIR"

echo "[Stage 3 DONE] $COHORT -> $SUMMARY_DIR"
