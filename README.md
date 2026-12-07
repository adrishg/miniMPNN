# MiniMPNN

Thermodynamic preference-aligned inverse folding (**SFT + Direct Preference Optimization**) on top of **ProteinMPNN / LigandMPNN** (~1.7–2.6M parameters) for **small *de novo* proteins and miniprotein scaffolds (40–100 aa)**.

## Motivation: The Small-Core Alanine / Molten-Globule Trap

Standard inverse folding models (`ProteinMPNN`, `LigandMPNN`) are trained for native sequence recovery across the full PDB (average length ~250–400+ residues). In small *de novo* proteins (60–100 aa), the hydrophobic core often comprises only **10–18 buried residues**:

1. Standard MPNN weights frequently populate small helical cores with **excess Alanines**, which satisfy backbone geometry and achieve **high static structure-prediction confidence (`pLDDT > 90`)**.
2. Physically, however, short Alanine side chains lack side-chain interdigitation in such small volumes, leading to **molten-globule cores** characterized by broad conformational ensembles (e.g., high core fluctuation in **BioEmu**) and poor or non-cooperative thermal denaturation curves (**$T_m$**).
3. **MiniMPNN** aligns `LigandMPNN` directly against **experimental thermodynamic folding stability ($\Delta G$, $T_m$)** and **core conformational rigidity**, using **buried-core loss masking** so surface solubility and external functional residues remain unperturbed.

---

## Repository Structure

```text
miniMPNN/
├── docs/
│   ├── ARCHITECTURE_AND_CONTROLS.md   # SFT vs. DPO math, core-only loss masking, anti-shortcut controls
│   └── DATASETS.md                    # Public stability datasets (Tsuboyama 2023, MGnify 2026, Rocklin 2017, Cao 2022 SSM, FireProtDB)
├── minimpnn/
│   ├── __init__.py
│   ├── burial.py                      # Fast C-beta neighbor count & burial layer classification (Core / Boundary / Surface)
│   └── dpo_loss.py                    # Residue-masked SFT and Direct Preference Optimization (DPO) losses for MPNN
├── scripts/
│   └── 01_prepare_tsuboyama_pairs.py  # Local pipeline to filter 40-100 aa domains & build core-mutation DPO pairs
├── tests/
│   └── test_dpo_and_burial.py         # Unit tests for core masking and DPO loss gradients (runs locally on CPU/MPS)
├── data/                              # Git-ignored local staging for CSVs and PDB subsets
├── weights/                           # Git-ignored base and fine-tuned .pt checkpoints
└── requirements.txt
```

---

## Training Arms & Ablations

| Arm | Objective | Signal | Goal |
| :--- | :--- | :--- | :--- |
| **Base** | `LigandMPNN` / `SolubleMPNN` | Native PDB recovery | Baseline reference |
| **Heuristic** | Base + buried `Ala` logit penalty | Manual bias | Test if simple Ala suppression suffices without packing awareness |
| **Arm 1 (SFT)** | Core-masked Supervised Fine-Tuning | High-$\Delta G$ small domains (60–80 aa, MGnify 2026 / Rocklin) | Domain adaptation to high surface-to-volume miniprotein geometry |
| **Arm 2 (DPO / SFT+DPO)** | Core-masked Direct Preference Optimization | Same-backbone pairs $(y_w, y_l)$ from Tsuboyama $\Delta G$ (+ $T_m$ / BioEmu) | Explicitly penalize molten/underpacked cores while preserving base distribution via $\beta$-KL anchor |

---

## Quick Start (Local CPU / Apple Silicon `mps` / Single GPU)

```bash
# 1. Run unit tests locally
pytest tests/

# 2. Build buried-core preference pairs once Tsuboyama CSV + PDBs are placed in data/raw/
python3 scripts/01_prepare_tsuboyama_pairs.py \
  --csv data/raw/Tsuboyama2023_Dataset2_Dataset3.csv \
  --pdb-dir data/raw/AlphaFold_model_PDBs \
  --min-ddg 1.5 \
  --core-only \
  --out-jsonl data/processed/tsuboyama_core_dpo_pairs.jsonl
```

## Lab Notebook Tracking

Active experimental notes, dataset comparisons, and validation plans are tracked in `~/LabNotebook/26-12/miniMPNN/`.
