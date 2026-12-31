# MiniMPNN (`v0.2`)

**`Interface-First → MiniMPNN Core-Second`** thermodynamic core-packing specialist built on **`LigandMPNN`** (`2.62M` base parameters) via **Decoder-Only LoRA (`59,560` trainable params = `2.22%` of LoRA model) + Unbiased 20-AA Per-Order Conditional DPO + Token-Level Core KL**, algebraically merged at **`lora_scale = 1.0`** into a **100% drop-in `10.54 MB` `LigandMPNN` `.pt` checkpoint** (`weights/minimpnn_v0_2.pt`).

> **Zero encoder modification:** `181 / 197` tensors — including `ProteinFeaturesLigand`, `W_e`, `W_v`, `W_s`, `encoder_layers`, `context_encoder_layers`, `y_context_encoder_layers`, all biases, and all LayerNorms — are **bit-for-bit identical (`max |Δ| == 0.0`)** to base `ligandmpnn_v_32_010_25.pt`. Only the `16` rank-8 decoder linear weight matrices (`decoder_layers.{0,1,2}.{W1,W2,W3,dense.W_in,dense.W_out}.weight` + `W_out.weight`) are updated.

---

## 1. Biophysical Motivation

In small *de novo* proteins and miniprotein binders (**40–115 aa**), standard `ProteinMPNN`, `SolubleMPNN`, and `LigandMPNN` exhibit a systematic **helical Alanine / flexible Leucine core trap**:

- Buried helical cores (`rSASA < 10%`) are over-populated with **Alanine** (`25.4%–27.2%` on paired `all-α` domains; `33%–37%` on *de novo* 3-helix bundles; `42.3%` on 3D `RFdiffusion` binder CIFs vs. `19.2%` in stable natural `all-α` domains) and entropically flexible **Leucine**, at the expense of rigid $\beta$-branched **`Ile/Val`** and aromatic **`Phe/Tyr/Trp`** anchors.
- Voluntary MPNN `Core Bulky → Ala` substitutions lose **`-0.76` to `-0.90 kcal/mol`** per site in mega-scale cDNA-display proteolysis (*Tsuboyama et al., Nature 2023*) and **`-7.4 °C`** median $\Delta T_m$ in `FireProtDB 2.0`.
- Naive global `Ala` logit penalties fail because many buried Alanines occupy tight *Alacoil*-like inter-helical crossings (`Cβ–Cβ ≈ 4.0 Å`) where forcing bulky sidechains causes steric clashes (`-9.5%` accuracy drop on tight-groove pairs: `90.00% → 80.50%`).

---

## 2. `Interface-First → MiniMPNN Core-Second` Architecture

To eliminate underpacked cavities and floppy `Leu` cores with **zero risk to target-binding interfaces, non-protein `HETATM` pockets, or soluble surfaces**:

```text
Input Structure (Monomer, 2-Chain Binder Complex, Ligand/Ion HETATM Complex, or raw poly-Gly RFdiffusion PDB)
  │
  ├─► Pass 1 (Interface & Surface First — Base LigandMPNN or existing sequence in `core_retrofit`)
  │     • Designs/locks 100% of target chains
  │     • Locks 100% of binder residues < 8.0 Å from any target or non-water HETATM heavy atom
  │     • Designs/locks 100% of solvent-exposed surface & boundary residues
  │
  ├─► [Optional] Rigid-Cylinder BB-Breathe (`scripts/bb_breathe_relax.py`)
  │     • Clamps target + HETATM + < 8.0 Å interface (σ = 0.32 Å) and intra-SSE H-bonds/dihedrals
  │     • Relaxes tight RFdiffusion helix-helix crossings using sequence-neutral Val/Leu core wedges
  │     • Restores Pass-1 core labels before Pass 2
  │
  └─► Pass 2 (MiniMPNN Core-Second — `weights/minimpnn_v0_2.pt`, `lora_scale = 1.0`, `ban_core_cys = True`)
        • Freezes 100% of target, interface (< 8.0 Å), and exterior residues (`order(exterior) < order(core)`)
        • Repacks strictly the internal safe core (`rSASA < 0.10` or `core_plus_inner_boundary` `< 0.16`)
        • Automatic virtual-Cβ fallback on raw `poly-Gly`/`poly-Ala` backbones (`Gly+Ala+X >= 85%`)
        • Optional 0.50 Å 3D bulk-solvent flood-fill + modal-Leu occlusion mask (`--use-outer-floodfill`)
```

See [docs/ARCHITECTURE_AND_CONTROLS.md](docs/ARCHITECTURE_AND_CONTROLS.md) for the exact 20-AA Jensen-unbiased per-order DPO + token-level Core KL formulation.

---

## 3. Audited Held-Out Benchmark Summary (`MiniMPNN v0.2`, `lora_scale = 1.0`)

Evaluated on the **corrected (`B-factor == 0.0` bug fixed)**, strictly **unbiased (`hard_mine = False`)** held-out `Test` set (`n = 609` pairs across `24` scaffolds; `< 30.0%` unconditional global sequence identity across all splits, verified max `29.79%`; `TM_sym < 0.55` on the 3D-fold-disjoint stratum, verified max `0.5431`; `0` `FireProtDB 2.0` homologs in `Train/Val`; `0` Rosetta-2017 `HHH_*` bundles in `Train`):

| Benchmark Gate & Metric | Base `LigandMPNN` | `SolubleMPNN` | Heuristic `Ala`-Pen (`-1.2`) | **`MiniMPNN v0.2` ($\lambda=1.0$)** |
| :--- | :---: | :---: | :---: | :---: |
| **Gate 1A:** All Unbiased Held-Out Test Pairs (`n=609`, `24` scaffs) | `77.83%` | `78.16%` | `80.62%` | **`89.98%`** |
| **Gate 1A:** Strict 3D-Fold-Disjoint (`TM_sym < 0.55`, `n=494`) | `79.35%` | `80.16%` | `80.57%` | **`89.07%`** |
| **Gate 1A:** Pure *De Novo* Helical (`2A3D + 4 HHH_*`, `n=185`) | `74.59%` | `71.89%` | `82.70%` | **`91.35%`** |
| **Gate 1A:** Zero-Shot Rescued `HHH_*` Only (`4` bundles, `n=145`) | `73.79%` | `71.03%` | `84.14%` | **`92.41%`** |
| **Gate 1A:** 2-Mutant Core Epistasis (`n=366`) | `72.13%` | `71.86%` | `74.86%` | **`88.25%`** |
| **Gate 1A:** Cavity (`Bulky > Ala/Leu`, `n=259`) | `71.04%` | `67.95%` | `85.33%` | **`89.96%`** |
| **Gate 1A:** Site-Wise Tight Groove (`Ala/Val > Clash`, `n=200`) | `90.00%` | `93.50%` | `80.50%` | **`93.00%`** |
| **Gate 1B (`All-α` Full-Core $T=0.1$, `12` scaffs):** `Ile+Val` / `Leu` | `34.1%` / `25.6%` | `37.3%` / `21.7%` | `33.7%` / `25.6%` | **`38.0%` / `21.8%`** |
| **Gate 1B (All `27` Test Cores):** Global & `8-Å` Over-Stuffing / Free `Cys` | `0.0%` / `0.34%` | `0.0%` / `0.62%` | `0.0%` / `0.50%` | **`0.0%` / `0.00%`** |
| **Gate 2 (`FireProtDB 2.0`, `n=277` Unique, `rSASA<10%`):** Pooled Spearman `r` | `0.592` ($1.2\times 10^{-27}$) | — | — | **`0.632` ($2.8\times 10^{-32}$)** |
| **Gate 2 (`FireProtDB 2.0` Excl. `1A0N`, `n=219` Across 13 PDBs):** Spearman `r` | `0.625` ($3.6\times 10^{-25}$) | — | — | **`0.671` ($5.0\times 10^{-30}$)** |
| **Gate 2 (`1L63` Helical T4 Lysozyme, `n=108` Unique):** Within-Protein `r` | `0.568` | — | — | **`0.590`** |

All audited result tables are archived under [`benchmarks/results/`](benchmarks/results/). Full checkpoint, split, and pipeline verification details are documented in [docs/REPO_AUDIT_REPORT.md](docs/REPO_AUDIT_REPORT.md).

---

## 4. Repository Layout

```text
miniMPNN/
├── minimpnn/                                 # Core Python package (installable via `pip install -e .`)
│   ├── burial.py                             # Shrake-Rupley rSASA, virtual-Cβ fallback, HETATM/interface protection, 6-conn 0.50 Å flood-fill
│   ├── design.py                             # Public Python API & `minimpnn-design` CLI (Interface-First -> Core-Second)
│   ├── dpo_loss.py                           # Interface-first decoding keys, standalone shared-encoder decoder, 20-AA Jensen-unbiased DPO + Core KL
│   └── lora.py                               # Decoder-only LoRA wrapper, L2 penalty, exact algebraic merge into drop-in LigandMPNN .pt
├── scripts/
│   ├── 01_build_splits_v2.py                 # Zero-leakage <30% seq-ID & TM_sym<0.55 split builder (FireProtDB-isolated)
│   ├── 02_build_pairs_v2.py                  # Unbiased Val/Test (hard_mine=False) & balanced 40:40:20 Train DPO pair builder
│   ├── 03_train_minimpnn_v0.py               # Self-calibrated Decoder-LoRA DPO trainer (--device {cpu,mps,cuda,auto}, --seed)
│   ├── 04_benchmark_minimpnn_v0.py           # Gate 1A & Gate 1B held-out evaluation script
│   ├── 04b_benchmark_fireprotdb_gate2.py     # Reproducible Gate 2 FireProtDB 2.0 direct thermal dTm evaluation script
│   ├── minimpnn_interface_first_design.py    # Backwards-compatible CLI shim for `minimpnn-design`
│   ├── bb_breathe_relax.py                   # Rigid-cylinder PyRosetta BB-Breathe pre-opening utility (requires PyRosetta)
│   ├── run_hive_wave1_pilot.py               # Turnkey GPU orchestrator for 2x2 factorial & 10k-unique deduplicated Wave 1 runs
│   ├── prepare_wave1_targets.py              # Wave 1 RCSB target cleaner, hotspot verifier & idempotent Kabsch HETATM reattacher
│   ├── parse_boltz2_outputs.py               # Boltz-2 confidence JSON & Kabsch binder scRMSD parser
│   ├── score_wave1_results.py                # Paired Wave 1 core/Boltz-2/FoldX aggregator & backbone-level Wilcoxon stats
│   ├── download_weights.sh                   # Fetches MiniMPNN v0.2 + base LigandMPNN weights & verifies SHA256SUMS
│   └── 00{a,b,c}_*.py, explore_thresholds_eda.py  # Dataset provenance & baseline MPNN core-bias audit scripts
├── hive/                                     # Turnkey SLURM array scripts (RFdiffusion -> MiniMPNN -> Boltz-2/Parse/Score) & runbook
├── tests/
│   ├── fixtures/mini_3h_polygly.pdb          # Ready-to-run 72-aa raw poly-Gly 3-helix bundle smoke-test fixture
│   └── test_dpo_and_burial.py                # 10 unit & regression tests (exact mt-Leu geometry, hollow cavity, causality, LoRA merge)
├── data/metadata/                            # Tracked splits_v0_2.json, training_history_v0_2.json, B-factor audit CSV
├── benchmarks/
│   ├── wave1_targets.json                    # Verified Wave 1 commercial target panel (PD-L1, HSA-DIII, SARS-CoV-2 RBD, IL7Ra + 3H/4H)
│   └── results/                              # Audited Gate 1A, Gate 1B, Gate 2, ThermoMPNN & RFdiffusion benchmark tables
├── docs/
│   ├── ARCHITECTURE_AND_CONTROLS.md          # Mathematical formulation & anti-shortcut controls
│   ├── TRAINING_AND_AUDIT_GUIDE.md           # Data manifest, reproduction commands & v0.4 cleanup backlog
│   ├── REPO_AUDIT_REPORT.md                  # End-to-end code, weight, split & local-GPU training audit report
│   └── DATASETS.md                           # Public stability & miniprotein dataset reference
├── weights/                                  # Local `.pt` checkpoints (git-ignored) + tracked `SHA256SUMS.txt`
└── LICENSE                                   # MIT License
```

---

## 5. Installation & Setup

> **Recommended Python:** `3.10–3.11` (upstream `LigandMPNN` depends on `ProDy`). Note that `minimpnn-design` expects `.pdb` inputs (convert `.cif` to `.pdb` first).

```bash
# 1. Clone MiniMPNN and upstream LigandMPNN
git clone https://github.com/adrishg/miniMPNN.git
cd miniMPNN
git clone https://github.com/dauparas/LigandMPNN.git

# 2. Install upstream LigandMPNN dependencies (ProDy, etc.) + MiniMPNN package & `minimpnn-design` CLI
pip install -r LigandMPNN/requirements.txt
pip install -e ".[dev]"

# 3. Point to LigandMPNN source (or keep it inside ./LigandMPNN)
export LIGANDMPNN_DIR="$PWD/LigandMPNN"

# 4. Download MiniMPNN v0.2 + base LigandMPNN weights and verify SHA256 checksums
bash scripts/download_weights.sh
```

> **Note on `v0.2` vs `v0.3`:** `weights/minimpnn_v0_2.pt` is the **locked production checkpoint** (`89.98%` Gate 1A, `92.41%` zero-shot `HHH_*`, `r = 0.671` FireProtDB). `weights/minimpnn_v0_3.pt` is an unpromoted experimental ablation retained only for Hive 3D comparison (`weights/SHA256SUMS_ablation.txt`).

---

## 6. Quick Start

### 1. Run Unit & Regression Tests (10/10)
```bash
pytest tests/ -v
# or directly without pytest:
python3 tests/test_dpo_and_burial.py
```

### 2. Instant Smoke Test on the Included Raw `poly-Gly` 3-Helix Fixture
```bash
minimpnn-design \
  --pdb tests/fixtures/mini_3h_polygly.pdb \
  --binder-chain A \
  --mode interface_first \
  --use-outer-floodfill \
  --checkpoint-base data/raw/base_weights/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
  --num-designs 4 \
  --temperature 0.1 \
  --device auto \
  --out-json outputs/smoke_3h.json \
  --out-fasta outputs/smoke_3h.fasta \
  --quiet
```

### 3. Retrofit Only the Internal Core of an Existing Binder (`core_retrofit`)
Freezes `100%` of the existing target, interface (`< 8.0 Å`), and surface sequence while optimizing only the buried core (`--checkpoint-base` is not required in `core_retrofit` mode):
```bash
minimpnn-design \
  --pdb existing_binder_complex.pdb \
  --binder-chain A \
  --mode core_retrofit \
  --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
  --out-json retrofitted_core.json \
  --out-fasta retrofitted_core.fasta
```

### 4. Run Paired `2 × 2` Factorial Wave 1 Pilot or 10k-Unique Library (`RFdiffusion` + `BB-Breathe`)
```bash
python3 scripts/run_hive_wave1_pilot.py \
  --backbone-dir /path/to/polygly_rfdiffusion_pdbs \
  --binder-chain auto \
  --checkpoint-base data/raw/base_weights/ligandmpnn_v_32_010_25.pt \
  --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
  --use-outer-floodfill \
  --run-bb-breathe \
  --dedup-sequences \
  --device auto \
  --out-dir outputs/wave1_pilot
```
See [hive/README.md](hive/README.md) for the full 3-stage SLURM array pipeline (`RFdiffusion → MiniMPNN / BB-Breathe → Boltz-2 / scRMSD / Wilcoxon`) and the `10,000`-unique-sequence `2 × 2` factorial recipe.

### 5. Reproduce Training & Held-Out Evaluation
Supports `--device cpu` (exact `v0.2` reference), `--device mps` (Apple Silicon GPU), and `--device cuda`:
```bash
python3 scripts/03_train_minimpnn_v0.py \
  --train-jsonl data/processed/v0_2_original/dpo_pairs_v0_2_train.jsonl \
  --val-jsonl data/processed/v0_2_original/dpo_pairs_v0_2_val.jsonl \
  --pdb-dir data/raw/tsuboyama_pdbs \
  --checkpoint-base data/raw/base_weights/ligandmpnn_v_32_010_25.pt \
  --out-checkpoint weights/minimpnn_v0_2_repro.pt \
  --device auto
```

See [docs/TRAINING_AND_AUDIT_GUIDE.md](docs/TRAINING_AND_AUDIT_GUIDE.md) for the complete reproduction pipeline (`01_build_splits_v2.py` → `04_benchmark_minimpnn_v0.py` + `04b_benchmark_fireprotdb_gate2.py`).

---

## 7. License & Third-Party Notices

- **MiniMPNN code & weights:** Released under the [MIT License](LICENSE).
- **Upstream `LigandMPNN`:** MIT License (`https://github.com/dauparas/LigandMPNN`).
- **Optional `BB-Breathe` (`scripts/bb_breathe_relax.py`):** Requires **PyRosetta**, which is distributed separately under its own academic/commercial license (`https://www.pyrosetta.org/`). Core `MiniMPNN` inference and training do **not** require PyRosetta.
