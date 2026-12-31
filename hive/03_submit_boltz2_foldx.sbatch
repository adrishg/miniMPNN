#!/usr/bin/env bash
#SBATCH --job-name=minimpnn_w1_eval
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/eval_%A_%a.out
#SBATCH --error=logs/eval_%A_%a.err

# Stage 3 (Hive Wave 1):
#   1. Exports Boltz-2 YAML inputs for all unique/paired designs with valid MSA settings (`msa: empty`
#      for de novo binders, optional precomputed `.a3m` for targets) AND bound HETATM ligands (`STE`, `NAG`).
#   2. Runs `boltz predict` (with `--use_msa_server` if `BOLTZ_USE_MSA_SERVER=1`).
#   3. Parses Boltz-2 confidence JSONs & Kabsch binder scRMSD via `scripts/parse_boltz2_outputs.py`.
#   4. Aggregates paired core composition + Boltz-2 3D metrics & Wilcoxon stats via `scripts/score_wave1_results.py`.

set -euo pipefail
source "${HIVE_CONFIG:-hive/config.env}"
cd "$MINIMPNN_DIR"
mkdir -p logs "$WAVE1_WORK/eval"

COHORTS=(monomer_3H monomer_4H PD-L1 HSA_DomainIII SARS_CoV2_RBD IL7Ra)
COHORT="${COHORTS[$SLURM_ARRAY_TASK_ID]}"
DESIGN_DIR="$WAVE1_WORK/designs/$COHORT"
YAML_DIR="$WAVE1_WORK/eval/$COHORT/boltz_yamls"
BOLTZ_OUT="$WAVE1_WORK/eval/$COHORT/boltz_preds"
SUMMARY_DIR="$WAVE1_WORK/eval/$COHORT/summary"
BOLTZ_CSV="$SUMMARY_DIR/boltz_metrics.csv"
mkdir -p "$YAML_DIR" "$BOLTZ_OUT" "$SUMMARY_DIR"

echo "[Stage 3] Exporting Boltz-2 YAMLs (including MSA & HETATM ligands) for $COHORT..."
"$MINIMPNN_PY" - <<'PY' "$DESIGN_DIR" "$YAML_DIR" "$COHORT" "$WAVE1_TARGETS_CLEAN" "${BOLTZ_TARGET_MSA_DIR:-}"
import json, sys
from pathlib import Path
from Bio.PDB import PDBParser

design_dir, yaml_dir, cohort, clean_dir, msa_dir_s = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5]
AA3_TO_1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}

target_seq = None
target_ligands = []
manifest_path = clean_dir / "targets_prepared_manifest.json"
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    for t in manifest["targets"]:
        if t["name"] == cohort:
            clean_pdb = Path(t["clean_pdb"])
            if not clean_pdb.exists():
                clean_pdb = clean_dir / clean_pdb.name
            struct = PDBParser(QUIET=True).get_structure(cohort, str(clean_pdb))
            ch = next(struct.get_models())[t["chain"]]
            target_seq = "".join(AA3_TO_1[r.resname] for r in ch.get_residues() if r.id[0] == " " and r.resname in AA3_TO_1)
            for het in t.get("kept_hetatms", []):
                target_ligands.append(het["resname"])
            break

target_msa = "empty"
if msa_dir_s:
    cand_a3m = Path(msa_dir_s) / f"{cohort}.a3m"
    if cand_a3m.exists():
        target_msa = str(cand_a3m)

lig_chain_letters = [chr(c) for c in range(ord("C"), ord("Z") + 1)]
n_written = 0
for dj in sorted(design_dir.rglob("wave1_designs.json")):
    d = json.loads(dj.read_text())
    stem = d["backbone"]
    trajs = d["trajectories"]
    arms = d["arms"]
    p1_list = arms["arm1_base_1pass"]
    sym_p1 = len(p1_list) == len(trajs)
    for traj_pos, traj in enumerate(trajs):
        s_idx = int(traj["trajectory"])
        for arm_name, seqs in arms.items():
            seq = (p1_list[traj_pos] if sym_p1 else p1_list[s_idx]) if arm_name == "arm1_base_1pass" else seqs[traj_pos]
            did = f"{cohort}__{stem}__t{s_idx}__{arm_name}"
            lines = [
                "version: 1",
                "sequences:",
                "  - protein:",
                "      id: A",
                f"      sequence: {seq}",
                "      msa: empty",
            ]
            if target_seq:
                lines += [
                    "  - protein:",
                    "      id: B",
                    f"      sequence: {target_seq}",
                    f"      msa: {target_msa}",
                ]
            for l_idx, ccd in enumerate(target_ligands):
                lines += [
                    "  - ligand:",
                    f"      id: {lig_chain_letters[l_idx]}",
                    f"      ccd: {ccd}",
                ]
            (yaml_dir / f"{did}.yaml").write_text("\n".join(lines) + "\n")
            n_written += 1
print(f"[Stage 3] Wrote {n_written} Boltz-2 YAML files (ligands={target_ligands}) -> {yaml_dir}")
PY

BOLTZ_ARG=()
if command -v "$BOLTZ_BIN" >/dev/null 2>&1; then
  echo "[Stage 3] Running Boltz-2 predictions for $COHORT..."
  MSA_FLAGS=()
  if [[ "${BOLTZ_USE_MSA_SERVER:-0}" == "1" ]]; then
    MSA_FLAGS+=(--use_msa_server)
  fi
  "$BOLTZ_BIN" predict "$YAML_DIR" \
    --out_dir "$BOLTZ_OUT" \
    --recycling_steps 3 \
    --sampling_steps 200 \
    --diffusion_samples 1 \
    --accelerator gpu \
    "${MSA_FLAGS[@]}"

  "$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/parse_boltz2_outputs.py" \
    --boltz-out-dir "$BOLTZ_OUT" \
    --backbone-root "$WAVE1_WORK/backbones" \
    --out-csv "$BOLTZ_CSV"

  if [[ -f "$BOLTZ_CSV" ]]; then
    BOLTZ_ARG=(--boltz-csv "$BOLTZ_CSV")
  fi
else
  echo "[WARN] BOLTZ_BIN ($BOLTZ_BIN) not found; skipping Boltz-2 prediction and running composition scoring only."
fi

"$MINIMPNN_PY" "$MINIMPNN_DIR/scripts/score_wave1_results.py" \
  --wave1-root "$DESIGN_DIR" \
  --cohort-name "$COHORT" \
  --backbone-root "$WAVE1_WORK/backbones" \
  --deduplicate-arms \
  "${BOLTZ_ARG[@]}" \
  --out-dir "$SUMMARY_DIR"

echo "[Stage 3 DONE] $COHORT -> $SUMMARY_DIR"
