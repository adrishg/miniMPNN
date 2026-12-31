# Hive GPU Cluster Runbook — MiniMPNN Wave 1 (`2×2` Factorial & 10k-Unique Scaling)

Turnkey SLURM pipeline for the **`2 × 2` factorial** Wave 1 3D validation benchmark across `6` cohorts (`monomer_3H`, `monomer_4H`, `PD-L1`, `HSA_DomainIII`, `SARS_CoV2_RBD`, `IL7Ra`):

| Arm | Backbone State | Core Designer | Flag / Default |
| :--- | :--- | :--- | :--- |
| **`arm2_base_2pass`** | Fixed Backbone | `Base LigandMPNN` | Default (always on) |
| **`arm8_minimpnn_v0_2`** | Fixed Backbone | **`MiniMPNN v0.2`** | Default (always on) |
| **`arm9_bb_breathe_base`** | `Rigid-Cylinder BB-Breathe` | `Base LigandMPNN` | `ENABLE_BB_BREATHE=1` |
| **`arm10_bb_breathe_minimpnn_v0_2`** | `Rigid-Cylinder BB-Breathe` | **`MiniMPNN v0.2`** | `ENABLE_BB_BREATHE=1` |
| `arm2b_heuristic_ala_pen` *(optional)* | Fixed Backbone | `Base + Ala-Pen (-1.2)` | `INCLUDE_ALA_PEN=1` |
| `arm8_ablation_v0_3` *(optional)* | Fixed Backbone | `MiniMPNN v0.3` ablation | `INCLUDE_V03_ABLATION=1` |

All arms share **100% identical Pass-1 exteriors, locked outer-floodfill core masks, and locked Pass-2 decoding permutations**, with global per-arm sequence deduplication (`dedup_report.json` + `unique_<arm>.fasta`).

---

## 1. One-Time Setup on Hive

```bash
# 1. Clone repo and create required directories (including logs/ BEFORE sbatch!)
git clone https://github.com/adrishg/miniMPNN.git
cd miniMPNN
mkdir -p logs weights data/raw/base_weights outputs/wave1_targets

# 2. Copy checkpoints & cleaned target PDBs from your local Mac:
#   scp weights/minimpnn_v0_2.pt <user>@hive:~/miniMPNN/weights/
#   scp data/raw/base_weights/ligandmpnn_v_32_010_25.pt <user>@hive:~/miniMPNN/data/raw/base_weights/
#   scp -r outputs/wave1_targets/clean <user>@hive:~/miniMPNN/outputs/wave1_targets/

# 3. Verify SHA256 integrity of production checkpoints
sha256sum -c weights/SHA256SUMS.txt

# 4. Configure cluster paths & scale in hive/config.env
cp hive/config.env.example hive/config.env
$EDITOR hive/config.env

# 5. Run unit tests
"$MINIMPNN_PY" tests/test_dpo_and_burial.py
```

---

## 2. Scale Recipes (Fast Pilot vs. 10,000 Unique Sequences / Arm)

Configure in `hive/config.env`:
- **Fast Pilot (`360` sequences / arm):** `WAVE1_N_BACKBONES=30`, `WAVE1_NUM_EXTERIORS=2`, `WAVE1_NUM_CORE_SAMPLES=1`, `WAVE1_TEMPERATURE=0.1` (`180` backbones total).
- **Large-Scale `2×2` Factorial (`10,000` deduplicated unique sequences / arm):** `WAVE1_N_BACKBONES=200`, `WAVE1_NUM_EXTERIORS=5`, `WAVE1_NUM_CORE_SAMPLES=2`, `WAVE1_TEMPERATURE_PASS1=0.2`, `WAVE1_TEMPERATURE=0.2` (`1,200` backbones × `10` draws = `12,000` raw draws per arm → deduplicated via `--dedup-sequences` to `>= 10,000` unique sequences per arm).

---

## 3. Submit Staged Wave 1 Pipeline

Each array job runs indices `0..5` (`monomer_3H`, `monomer_4H`, `PD-L1`, `HSA_DomainIII`, `SARS_CoV2_RBD`, `IL7Ra`):

```bash
cd "$MINIMPNN_DIR"
source hive/config.env
mkdir -p logs

JID1=$(sbatch --parsable -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/01_submit_rfdiffusion.sbatch)
JID2=$(sbatch --parsable --dependency=afterok:${JID1} -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/02_submit_minimpnn_wave1.sbatch)
JID3=$(sbatch --parsable --dependency=afterok:${JID2} -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/03_submit_boltz2_foldx.sbatch)

echo "Submitted Wave 1 pipeline: RFdiffusion=$JID1 -> MiniMPNN=$JID2 -> Boltz2/Score=$JID3"
```

---

## 4. Target Panel Verification Summary (`benchmarks/wave1_targets.json`)

| Array ID | Cohort / Target | PDB & Chain | Residue Range (Length) | Kept `HETATM` | Verified Hotspots |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `monomer_3H` | *de novo* | `55–68 aa` | — | — |
| `1` | `monomer_4H` | *de novo* | `70–90 aa` | — | — |
| `2` | `PD-L1` | `5O4Y` chain `B` | `18–135` (`118 aa`, `0` gaps) | None | `B54, B56, B115, B121, B123` |
| `3` | `HSA_DomainIII` | `1E7I` chain `A` | `383–582` (`200 aa`, `0` gaps) | `STE 1003–1006` | `A411, A414, A489, A492` |
| `4` | `SARS_CoV2_RBD` | `6M0J` chain `E` | `333–526` (`194 aa`, `0` gaps) | `NAG 601` | `E455, E486, E489, E493, E501` |
| `5` | `IL7Ra` | `3DI3` chain `B` | `17–209` (`193 aa`, `0` gaps) | None | `B82, B84, B190` |
