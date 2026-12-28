# Hive GPU Cluster Runbook — MiniMPNN Wave 1 Validation (`v4.1`)

Turnkey SLURM pipeline for running the Wave 1 3D validation cohort (`60` *de novo* helical monomers + `120` binders across `4` verified commercial targets = `180` fresh `poly-Gly` `RFdiffusion` backbones) comparing:

- **Arm 1:** `Base LigandMPNN` (1-pass exterior + core)
- **Arm 2:** `Base LigandMPNN` (2-pass control on locked safe-core mask & Pass-2 decoding order)
- **Arm 2b:** `Base + Heuristic Ala-Pen (-1.2)`
- **Arm 8 (`Primary`):** `MiniMPNN v0.2` (`weights/minimpnn_v0_2.pt`, `lora_scale = 1.0`)
- **Arm 8 (`Ablation`):** `MiniMPNN v0.3` (`weights/minimpnn_v0_3.pt`, optional)
- **Arm 9 / Arm 10:** `Rigid-Cylinder BB-Breathe` (`bb_breathe_relax.py`) + `Base` vs. `MiniMPNN v0.2`

---

## 1. One-Time Setup on Hive

```bash
# 1. Clone repo and upstream LigandMPNN
git clone https://github.com/adrishg/miniMPNN.git
cd miniMPNN

# 2. Copy checkpoints from local machine (or download from GitHub Release)
# From your local Mac:
#   scp weights/minimpnn_v0_2.pt weights/minimpnn_v0_3.pt <user>@hive:~/miniMPNN/weights/
#   scp data/raw/base_weights/ligandmpnn_v_32_010_25.pt <user>@hive:~/miniMPNN/data/raw/base_weights/
#   scp -r outputs/wave1_targets/clean <user>@hive:~/miniMPNN/outputs/wave1_targets/

# 3. Verify SHA256 integrity of all checkpoints
sha256sum -c weights/SHA256SUMS.txt

# 4. Configure cluster paths & SLURM account
cp hive/config.env.example hive/config.env
$EDITOR hive/config.env

# 5. Run unit tests (8/8)
python3 tests/test_dpo_and_burial.py
```

---

## 2. Submit Staged Wave 1 Pipeline

Each array job runs indices `0..5` (`monomer_3H`, `monomer_4H`, `PD-L1`, `HSA_DomainIII`, `SARS_CoV2_RBD`, `IL7Ra`):

```bash
source hive/config.env

# Stage 1: Generate 180 fresh poly-Gly RFdiffusion backbones (+ HETATM reattachment on 1E7I & 6M0J)
JID1=$(sbatch --parsable -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/01_submit_rfdiffusion.sbatch)

# Stage 2: Run paired MiniMPNN arms + Rigid-Cylinder BB-Breathe after Stage 1 finishes
JID2=$(sbatch --parsable --dependency=afterok:${JID1} -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/02_submit_minimpnn_wave1.sbatch)

# Stage 3: Run Boltz-2 predictions + paired Wilcoxon aggregation after Stage 2 finishes
JID3=$(sbatch --parsable --dependency=afterok:${JID2} -p "$SLURM_PARTITION" -A "$SLURM_ACCOUNT" hive/03_submit_boltz2_foldx.sbatch)

echo "Submitted Wave 1 pipeline: RFdiffusion=$JID1 -> MiniMPNN=$JID2 -> Boltz2/Score=$JID3"
```

---

## 3. Target Panel Verification Summary (`benchmarks/wave1_targets.json`)

| Array ID | Cohort / Target | PDB & Chain | Residue Range (Length) | Kept `HETATM` | Verified Hotspots |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `monomer_3H` | *de novo* | `55–68 aa` | — | — |
| `1` | `monomer_4H` | *de novo* | `70–90 aa` | — | — |
| `2` | `PD-L1` | `5O4Y` chain `B` | `18–135` (`118 aa`, `0` gaps) | None | `B54, B56, B115, B121, B123` |
| `3` | `HSA_DomainIII` | `1E7I` chain `A` | `383–582` (`200 aa`, `0` gaps) | `STE 1003–1006` | `A411, A414, A489, A492` |
| `4` | `SARS_CoV2_RBD` | `6M0J` chain `E` | `333–526` (`194 aa`, `0` gaps) | `NAG 601` | `E455, E486, E489, E493, E501` |
| `5` | `IL7Ra` | `3DI3` chain `B` | `17–209` (`193 aa`, `0` gaps) | None | `B82, B84, B190` |
