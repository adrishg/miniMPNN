# MiniMPNN (`minimpnn_v0_2.pt`)

**`Interface-First → MiniMPNN Core-Second`** thermodynamic core-packing specialist built on **`LigandMPNN`** (`2.68M` parameters) via **Decoder-Only LoRA (`59,560` params = `2.22%`) + Unbiased 20-AA Per-Order Conditional DPO + Token-Level Core KL**, algebraically merged at **`lora_scale = 1.0`** into a **100% drop-in 10.5 MB `LigandMPNN` `.pt` checkpoint** (`weights/minimpnn_v0_2.pt`).

---

## 1. Motivation & `Interface-First → Core-Second` Architecture

In small *de novo* proteins and miniprotein binders (**40–115 aa**), standard `ProteinMPNN`, `SolubleMPNN`, and `LigandMPNN` over-populate buried helical cores with **Alanine** and entropically flexible **Leucine** at the expense of rigid $\beta$-branched **`Ile/Val`** and aromatic **`Phe/Tyr/Trp`** anchors (`Core Bulky → Ala` loses `-0.76` to `-0.90 kcal/mol` in mega-scale DMS and `-7.4 °C` in `FireProtDB 2.0` $T_m$). However, ~88% of wild-type buried Alanines occupy tight inter-helical crossings (`Cβ–Cβ ≈ 4.0 Å`) where blind global `Ala` penalties induce steric clashes.

To eliminate underpacked cavities and floppy `Leu` cores with **zero risk to target-binding affinity**:
1. **Pass 1 (`Interface & Surface First`):** Standard `LigandMPNN` designs (or preserves, in `core_retrofit` mode) 100% of the target chain, all binder residues within `< 8.0 Å` of any target or non-water `HETATM` ligand/ion heavy atom, and all exposed surface residues.
2. **Pass 2 (`MiniMPNN Safe-Core Repack`):** Freezes 100% of target, interface/ligand-pocket (`< 8.0 Å`), and surface positions, and runs **`MiniMPNN v0.2`** (`minimpnn_v0_2.pt`, `ban_core_cys=True`, automatic virtual-$C_\beta$ fallback on raw `poly-Gly`/`poly-Ala` `RFdiffusion` backbones) strictly on the internal core (`rSASA < 10%` or `core_plus_inner_boundary` `rSASA < 16%`, `>= 8.0 Å` from target/ligands).

---

## 2. Reviewer-Audited Held-Out Benchmark Summary (`MiniMPNN v0.2`, Clean `lora_scale = 1.0`)

Evaluated on strictly **unbiased (`hard_mine = False`)** held-out `Test` pairs (`< 30.0%` unconditional global sequence identity across all splits; `TM_sym < 0.55` on 3D-disjoint stratum; `0` `FireProtDB` homologs in `Train/Val`):

| Benchmark Gate & Metric | Base `LigandMPNN` | `SolubleMPNN` | Heuristic `Ala`-Pen (`-1.2`) | **`MiniMPNN v0.2` ($\lambda=1.0$)** |
| :--- | :---: | :---: | :---: | :---: |
| **Gate 1A:** All Unbiased Held-Out Test Pairs (`n=465`) | `77.42%` | `79.14%` | `81.08%` | **`86.24%`** |
| **Gate 1A:** Strict 3D-Fold-Disjoint (`TM_sym < 0.55`, `n=455`) | `77.80%` | `79.12%` | `81.98%` | **`86.59%`** |
| **Gate 1A:** Pure *De Novo* Helical Holdout (`<30%` ID, `n=40`) | `75.00%` | `72.50%` | `72.50%` | **`82.50%`** |
| **Gate 1A:** 2-Mutant Core Epistasis (`n=280`) | `71.07%` | `74.29%` | `75.71%` | **`83.93%`** |
| **Gate 1A:** Cavity (`Bulky > Ala/Leu`, `n=196`) | `70.92%` | `70.92%` | `85.71%` | **`86.22%`** |
| **Gate 1A:** Site-Wise Tight Groove (`Ala/Val > Clash`, `n=151`) | `90.07%` | `92.72%` | `81.46%` | **`86.75%`** |
| **Gate 1B (`All-α` Full-Core $T=0.1$):** `Ile+Val` / `Leu` | `42.0%` / `36.4%` | `44.4%` / `32.3%` | `42.0%` / `36.4%` | **`46.3%` / `28.8%`** |
| **Gate 1B (All Test Cores):** Global & `8-Å` Over-Stuffing / Free `Cys` | `0.0%` / `0.43%` | `0.0%` / `0.79%` | `0.0%` / `0.65%` | **`0.0%` / `0.00%`** |
| **Gate 2 (`FireProtDB 2.0`, `n=277` Unique, `rSASA<10%`):** Pooled Spearman `r` | `0.592` ($1.2\times 10^{-27}$) | — | — | **`0.639` ($3.5\times 10^{-33}$)** |
| **Gate 2 (`FireProtDB 2.0` Excl. `1A0N`, `n=219` Across 13 PDBs):** Spearman `r` | `0.625` ($3.6\times 10^{-25}$) | — | — | **`0.676` ($1.4\times 10^{-30}$)** |
| **Gate 2 (`1L63` Helical T4 Lysozyme, `n=108` Unique):** Within-Protein `r` | `0.568` | — | — | **`0.614`** |

---

## 3. Quick Start

```bash
# 1. Run unit tests (verifies HETATM pocket protection, poly-Gly C-beta fallback, LoRA merge & 20-AA DPO)
pytest tests/

# 2. Design a 2-chain binder or ligand complex (supports raw poly-Gly RFdiffusion backbones + HETATM pockets)
LIGANDMPNN_DIR=/path/to/LigandMPNN python3 scripts/minimpnn_interface_first_design.py \
  --pdb complex.pdb \
  --binder-chain A \
  --mode interface_first \
  --repack-shell core_plus_inner_boundary \
  --checkpoint-base /path/to/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
  --interface-cutoff 8.0 \
  --num-designs 8 \
  --temperature 0.1 \
  --out-json designs_minimpnn_v0_2.json

# 3. Retrofit ONLY the internal core of an existing binder while freezing 100% of its interface & surface
LIGANDMPNN_DIR=/path/to/LigandMPNN python3 scripts/minimpnn_interface_first_design.py \
  --pdb existing_binder_complex.pdb \
  --binder-chain A \
  --mode core_retrofit \
  --checkpoint-base /path/to/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
  --out-json retrofitted_core.json
```
