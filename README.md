# MiniMPNN (`minimpnn_v0.pt`)

**`Interface-First → MiniMPNN Core-Second`** thermodynamic core-packing specialist built on **`LigandMPNN`** (`2.68M` parameters) via **Decoder-Only LoRA (`59,560` params = `2.22%`) + Exact Conditional Direct Preference Optimization (DPO)**, merged back into a **100% drop-in 10.5 MB `LigandMPNN` `.pt` checkpoint** (`weights/minimpnn_v0.pt`).

---

## 1. Motivation: Eliminating Molten-Globule Helical Cores Without Touching Binding Interfaces

In small *de novo* proteins and miniprotein binders (**40–115 aa**), the true buried core (`rSASA < 10%`) typically comprises only **9–18 residues**:

1. **The Helical Alanine & Flexible Leucine Core Trap:** Pre-training audits across mega-scale DMS scaffolds (`Tsuboyama et al., Nature 2023`) and `2,163` modern `Proteinbase` designs (`RFdiffusion` / `BindCraft`) show that standard `ProteinMPNN`, `SolubleMPNN`, and `LigandMPNN` populate *de novo* helical cores with **`34%–37%` buried Alanine** and shift natural helical cores toward flexible `Leu` at the expense of $\beta$-branched `Ile/Val` and aromatic `Phe/Tyr`.
2. **Thermodynamic Cost:** MPNN's own confident ($T=0.1$) `Core Bulky → Ala` substitutions lose **`-0.76` to `-0.90 kcal/mol`** per mutation (`3–4×` worse than non-Ala swaps), while orthogonal `FireProtDB 2.0` confirms `Core Bulky → Ala` drops thermal melting temperature ($T_m$) by **`-7.4 °C`** (`-9.6 °C` median in proteins $\le 120$ aa).
3. **Why Global `Ala` Penalties Fail:** ~88% of buried WT Alanines sit in tight inter-helical crossings where forcing `Ala → LIVFM` induces steric clashes (`-1.23 kcal/mol` median loss in natural domains).
4. **Zero Interface Risk (`Interface-First → Core-Second`):** Standard `LigandMPNN` designs (or preserves, in `core_retrofit` mode) 100% of the target chain, binding interface (`< 8.0 Å` to target), and soluble surface/boundary first; **`MiniMPNN` (`minimpnn_v0.pt`)** then repacks **strictly the internal monomer core** (`rSASA_monomer < 10%` and `>= 8.0 Å` from target).

---

## 2. Held-Out 3-Gate Benchmark Summary (`minimpnn_v0.pt`)

Evaluated on strictly **3D-disjoint (`TM-score < 0.60`) and BLOSUM62-disjoint (`0` homologs)** held-out `Test` structures (`142` DMS scaffolds, `3,931` core pairs), orthogonal **`FireProtDB 2.0` direct thermal $\Delta T_m$ (`n = 124`)**, and **`23` modern 60–110 aa `Proteinbase` helical binders**:

| Benchmark Gate & Metric | Base `LigandMPNN` | `SolubleMPNN` | Heuristic `Ala`-Pen (`-1.2`) | **`MiniMPNN v0` (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Gate 1A:** All Held-Out 3D-Disjoint Test Pairs (`n=3,931`) | `42.64%` | `52.96%` | `55.10%` | **`67.01%`** |
| **Gate 1A:** Held-Out `All-α` Helical Pairs (`n=608`) | `46.71%` | `59.87%` | `67.93%` | **`79.44%`** |
| **Gate 1A:** 2-Mutant Core Epistasis Pairs (`n=3,663`) | `40.21%` | `51.05%` | `53.02%` | **`65.49%`** |
| **Gate 1A:** Cavity (`Bulky > Ala/Leu`, `n=2,013`) | `31.25%` | `39.69%` | `67.06%` | **`76.30%`** |
| **Gate 1A:** Tight Groove (`Ala > Clash`, `n=1,107`) | `39.84%` | `59.17%` | `23.49%` *(clashes)* | **`35.41%`** |
| **Gate 1B (`All-α` Full-Core $T=0.1$):** Mean Wet-Lab $\Delta\Delta G/\text{mut}$ | `-0.139 kcal/mol` | `-0.018` | `-0.175 kcal/mol` | **`+0.062 kcal/mol`** |
| **Gate 1B (`All-α` Full-Core $T=0.1$):** $\beta$-Branched `Ile+Val` / `Leu` | `37.5%` / `29.5%` | `38.8%` / `31.1%` | `37.5%` / `30.5%` | **`43.0%` / `25.8%`** |
| **Gate 1B (All 142 Test Scaffolds):** Wet-Lab $\Delta\Delta G/\text{mut}$ (Overstuffed `>1.12×`) | `-0.115` (`0.0%`) | `-0.252` (`0.0%`) | `-0.176` (`0.0%`) | **`-0.088` (`0.2%`)** |
| **Gate 2 (`FireProtDB 2.0`, `n=124`):** Spearman `r` with Direct $\Delta T_m$ (°C) | `0.411` ($2.1\times 10^{-6}$) | — | — | **`0.565` ($7.8\times 10^{-12}$)** |

---

## 3. Repository Structure

```text
miniMPNN/
├── docs/
│   ├── ARCHITECTURE_AND_CONTROLS.md        # Exact Interface-First conditional DPO math, Decoder-LoRA & anti-shortcut gates
│   └── DATASETS.md                         # Stability & binder benchmarks (Tsuboyama 2023, FireProtDB 2.0, Proteinbase)
├── minimpnn/
│   ├── __init__.py
│   ├── burial.py                           # Shrake-Rupley rSASA < 10%, 2-chain >= 8.0 A interface buffer, C-beta fallback
│   ├── dpo_loss.py                         # Interface-First decoding keys, shared-encoder scoring, exact conditional DPO
│   └── lora.py                             # Rank-8 Decoder-Only LoRA & algebraic merge into standard LigandMPNN .pt
├── scripts/
│   ├── 00a_audit_dataset_and_burial.py     # Pre-training burial & SASA calibration audit
│   ├── 00b_audit_mpnn_core_bias.py         # Base ProteinMPNN / SolubleMPNN / LigandMPNN core Ala/Leu bias audit
│   ├── 00c_plot_audit_figures.py           # 300-DPI pre-training diagnostic plots
│   ├── 01_build_splits_v2.py               # 3D TM-score >= 0.60 + BLOSUM62 + FireProtDB-isolated connected-component splits
│   ├── 02_build_pairs_v2.py                # Cys-safe 3-bucket bidirectional core DPO pairs (rescuing DS3 double mutants)
│   ├── 03_train_minimpnn_v0.py             # Decoder-LoRA conditional DPO training & merged .pt checkpoint export
│   ├── 04_benchmark_minimpnn_v0.py         # 3-gate held-out evaluation (Gate 1A pairs, Gate 1B full-core, Gate 2 FireProtDB dTm)
│   └── minimpnn_interface_first_design.py  # Production CLI (`interface_first` & `core_retrofit` modes)
├── tests/
│   └── test_dpo_and_burial.py              # Unit tests for 2-chain interface freezing, LoRA merge parity, and conditional DPO
└── weights/
    └── minimpnn_v0.pt                      # Merged drop-in LigandMPNN checkpoint (git-ignored locally)
```

---

## 4. Quick Start: `Interface-First → MiniMPNN Core-Second` Design & Core Retrofitting

```bash
# 1. Run unit tests
pytest tests/

# 2. Design a new 2-chain binder complex (Pass 1: LigandMPNN interface/surface -> Pass 2: MiniMPNN safe core)
LIGANDMPNN_DIR=/path/to/LigandMPNN python3 scripts/minimpnn_interface_first_design.py \
  --pdb complex.pdb \
  --binder-chain A \
  --mode interface_first \
  --checkpoint-base /path/to/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0.pt \
  --interface-cutoff 8.0 \
  --num-designs 8 \
  --temperature 0.1 \
  --ban-core-cys \
  --out-json designs_minimpnn.json

# 3. Retrofit ONLY the molten core of an existing binder while freezing 100% of its interface & surface
LIGANDMPNN_DIR=/path/to/LigandMPNN python3 scripts/minimpnn_interface_first_design.py \
  --pdb existing_binder_complex.pdb \
  --binder-chain A \
  --mode core_retrofit \
  --checkpoint-base /path/to/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0.pt \
  --ban-core-cys \
  --out-json retrofitted_core.json

# 4. Or use `weights/minimpnn_v0.pt` directly inside official LigandMPNN (`run.py`) with `--redesigned_residues` set to core residues!
```
