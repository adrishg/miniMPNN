# MiniMPNN Training Reproducibility, Data Manifest & Independent Audit Guide

**Last Updated:** `2026-12-26`  
**Primary Production Checkpoint:** `weights/minimpnn_v0_2.pt` (`10.54 MB`, exported at `lora_scale = 1.0`, best validation step `120 / 240`)  
**Experimental Ablation Checkpoint:** `weights/minimpnn_v0_3.pt` (`lora_scale = 1.0`, step `80 / 240`, trained after `B-factor == 0.0` rescue; retained strictly as a `Hive` 3D ablation — **not** promoted over `v0.2`)

---

## 1. Consolidated Repository Data & Artifact Layout

All lightweight metadata, zero-leakage splits, training histories, and benchmark tables are stored directly inside this repository (git-trackable), while multi-hundred-MB raw tables, PDB archives, and external `LigandMPNN` weights are linked under `.gitignore`-protected `data/raw/` and `data/processed/` paths:

### A. Tracked Metadata & Benchmark Artifacts Inside This Repository
- **`data/metadata/splits_v0_2.json`** — Exhaustive zero-leakage scaffold split table (`< 30.0%` unconditional global sequence identity across all splits, `max = 29.79%`; `TM_sym < 0.550` on 3D-disjoint `Test`, `max = 0.543`; `0` `FireProtDB 2.0` homologs in `Train/Val`).
- **`data/metadata/training_history_v0_2.json`** — Step-by-step validation trajectory (`step 0..240`, best checkpoint at `step 120`, `lora_scale = 1.0`, `beta = 0.55`, `core_kl_weight = 0.14`).
- **`data/metadata/audit_bfactor_zero_plddt_bug_824.csv`** — Scaffold-level audit of the `B-factor == 0.0` (`Rosetta 2017`) filter bug fixed in `minimpnn/burial.py`.
- **`benchmarks/results/benchmark_v0_2_vs_v0_3_summary.json`** — Authoritative post-`B-factor`-fix 3-Gate evaluation on the corrected **`n = 609`** unbiased `Test` pairs (`24` scaffolds including `2A3D.pdb` + `4` rescued `HHH_*` bundles), where **`MiniMPNN v0.2` scores `89.98%` overall, `91.35%` on pure *de novo* helical holdouts, and `92.41%` zero-shot on rescued `HHH_*`**.
- **`benchmarks/results/benchmark_v0_2_gate1a_test_pairs.csv`** (`465`-pair pre-rescue slice) & **`benchmarks/results/benchmark_v0_2_gate1b_full_core.csv`**.
- **`benchmarks/results/benchmark_v0_2_gate2_fireprotdb_dtm.csv`** & **`benchmarks/results/benchmark_v0_2_gate2_fireprotdb_with_thermompnn.csv`** — Deduplicated `14`-PDB (`n = 277` unique `rSASA < 0.10`) `FireProtDB 2.0` $\Delta T_m$ benchmark + `ThermoMPNN` comparison (note: `summary_thermompnn_vs_minimpnn.json` evaluates `n = 276` across `13` PDBs because `1H7M.pdb pos0=6 E->A` is absent from `ThermoMPNN`).
- **`benchmarks/results/benchmark_v0_2_vs_v0_3_rfdiffusion_binders.csv`** & **`benchmarks/results/proteinbase_v0_2_modern_binders_benchmark.csv`** — `16` 3D `RFdiffusion` binder CIFs & `23` `Proteinbase` helical binders.
- **`benchmarks/wave1_targets.json`** — Target manifest for `Hive` Wave 1 3D validation (`scripts/run_hive_wave1_pilot.py` & `scripts/bb_breathe_relax.py`).

### B. Local Symlinks (`data/raw/` & `data/processed/`, Ignored by Git)
Pointing to `/Users/ahernandezgonzalez/.gemini/antigravity/brain/9191cf31-ec2d-4b62-9dfd-9099e7247515/scratch/`:
- **Python Virtual Environment (PyTorch, Biopython, SciPy, Pandas, Pytest):**
  `/Users/ahernandezgonzalez/.gemini/antigravity/brain/9191cf31-ec2d-4b62-9dfd-9099e7247515/scratch/venv/bin/python`
- **Upstream `LigandMPNN` Source & Base Weights:**
  - `LIGANDMPNN_DIR`: `/Users/ahernandezgonzalez/.gemini/antigravity/brain/9191cf31-ec2d-4b62-9dfd-9099e7247515/scratch/LigandMPNN`
  - Base `LigandMPNN`: `.../scratch/weights/ligandmpnn_v_32_010_25.pt` (linked at `data/raw/base_weights/ligandmpnn_v_32_010_25.pt`)
  - Base `SolubleMPNN`: `.../scratch/weights/solublempnn_v_48_020.pt` (linked at `data/raw/base_weights/solublempnn_v_48_020.pt`)
  - Base `ProteinMPNN`: `.../scratch/weights/proteinmpnn_v_48_020.pt` (linked at `data/raw/base_weights/proteinmpnn_v_48_020.pt`)
- **Raw Experimental Datasets & 3D Coordinates (`data/raw/`):**
  - `Tsuboyama2023_Dataset1_20230416.csv` (`1.28 GB`) & `Tsuboyama2023_Dataset2_Dataset3_20230416.csv` (`698 MB`)
  - `pdbs/` (Tsuboyama AlphaFold/PDB/Rosetta monomer structures)
  - `fireprotdb2_dtm_train.parquet` & `fireprot_monomer_pdbs/` (`14` monomeric crystal structures)
  - `proteinbase_2026_12_01.parquet` & `proteinbase_cifs/` (`2,121` *de novo* helical binders + `3D` CIF structures)
- **Processed DPO Pair JSONLs (`data/processed/`):**
  - `v0_2_original/`: `dpo_pairs_v0_2_{train,val,test}.jsonl` (`2,030` Train / `230` Val / `465` Test, pre-`B-factor` patch) + `single_mutant_ddg_lookup_v0_2.csv`
  - `v0_3_rescued/`: `dpo_pairs_v0_2_{train,val,test}.jsonl` (`2,718` Train / `219` Val / **`609` Test** including `+4` rescued `HHH_*` bundles, post-`B-factor` patch; `Val` dropped from `230` to `219` groove pairs due to shared global RNG consumption across rescued scaffolds) + `single_mutant_ddg_lookup_v0_2.csv`

---

## 2. End-to-End Commands to Verify & Reproduce Everything

Set environment variables once:
```bash
export PY=/Users/ahernandezgonzalez/.gemini/antigravity/brain/9191cf31-ec2d-4b62-9dfd-9099e7247515/scratch/venv/bin/python
export LIGANDMPNN_DIR=/Users/ahernandezgonzalez/.gemini/antigravity/brain/9191cf31-ec2d-4b62-9dfd-9099e7247515/scratch/LigandMPNN
cd /Users/ahernandezgonzalez/Repositories/miniMPNN
```

1. **Run Unit Test Suite (`tests/test_dpo_and_burial.py`):**
   ```bash
   $PY -m pytest tests/ -v
   ```
   Verifies: (i) `B-factor == 0.0` core preservation, (ii) `< 8.0 Å` target + non-water `HETATM` pocket protection, (iii) `poly-Gly` virtual-$C_\beta$ SASA fallback, (iv) `order(exterior) < order(core)` causal keys, (v) 20-AA Jensen-unbiased per-order DPO loss invariance to exterior mutations, and (vi) exact algebraic LoRA merge equivalence (`lora_scale = 1.0`).

2. **Re-Verify `minimpnn_v0_2.pt` on the Corrected `609`-Pair Gate 1A & Gate 1B Benchmark (`scripts/04_benchmark_minimpnn_v0.py`):**
   *(Note: `04_benchmark_minimpnn_v0.py` reproduces Gate 1A & Gate 1B CSVs; Gate 2 `FireProtDB 2.0` precomputed tables are archived under `benchmarks/results/`.)*
   ```bash
   $PY scripts/04_benchmark_minimpnn_v0.py \
     --test-jsonl data/processed/v0_3_rescued/dpo_pairs_v0_2_test.jsonl \
     --splits-json data/metadata/splits_v0_2.json \
     --ddg-lookup-csv data/processed/v0_3_rescued/single_mutant_ddg_lookup_v0_2.csv \
     --pdb-dir data/raw/tsuboyama_pdbs \
     --fireprot-pdb-dir data/raw/fireprot_monomer_pdbs \
     --fireprotdb-parquet data/raw/fireprotdb2_dtm_train.parquet \
     --checkpoint-base data/raw/base_weights/ligandmpnn_v_32_010_25.pt \
     --checkpoint-soluble data/raw/base_weights/solublempnn_v_48_020.pt \
     --checkpoint-minimpnn weights/minimpnn_v0_2.pt \
     --out-dir /tmp/minimpnn_audit_verify
   ```

3. **Reproduce Training (`scripts/01_build_splits_v2.py` -> `02_build_pairs_v2.py` -> `03_train_minimpnn_v0.py`):**
   - `01_build_splits_v2.py`: Builds minimum-vertex-cover `< 30.0%` sequence-identity and `TM_sym < 0.55` 3D-disjoint splits.
   - `02_build_pairs_v2.py`: Builds `Train` (`40:40:20` buckets) and unbiased `Val`/`Test` (`hard_mine = False`) JSONL pairs.
   - `03_train_minimpnn_v0.py`: Trains `rank = 8, alpha = 16.0` Decoder-Only LoRA (`240` steps, `peak_lr = 3e-4`, `beta = 0.55`, `core_kl_weight = 0.14`, `lora_scale = 1.0`).

---

## 3. Audit Checklist & Known Code Findings to Inspect in the Dedicated Repository Chat

When auditing this repository end-to-end, verify both **what is currently locked for `v0.2`** and **which pipeline items require cleanup before any future `v0.4` retrain**:

1. **Verify `weights/minimpnn_v0_2.pt` Integrity:**
   - Confirm encoder weights (`W_e, W_v, W_s, encoder_layers, context_encoder_layers`) are bit-for-bit identical (`max |Δ| == 0.0`) to `ligandmpnn_v_32_010_25.pt`, and only `decoder_layers` + `W_out` differ.
   - Confirm `ckpt["minimpnn_metadata"]` records `best_step = 120`, `lora_scale = 1.0`, `beta = 0.55`, `core_kl_weight = 0.14`.
2. **Verify Zero-Leakage Split Invariants (`data/metadata/splits_v0_2.json`):**
   - Re-verify `< 30.0%` global sequence identity across all `Train × Test`, `Val × Test`, and `Train × Val` pairs, `TM_sym < 0.550` on the 3D-disjoint `Test` subset, and `0` homologs to the `14` `FireProtDB 2.0` PDBs in `Train/Val`.
3. **Inspect Known Pipeline Bugs Flagged During the `v0.3` Post-Mortem (Do NOT retrain `v0.2` before `Hive`, but verify/document or stage clean fixes for `v0.4`):**
   - `scripts/02_build_pairs_v2.py:168`: Filters on `win_dG >= 2.0` without enforcing scaffold-level `wt_dG >= 2.0` (which allowed `8 / 28` rescued Rosetta-2017 Train scaffolds in `v0.3` and `9 / 88` Natural/TrRosetta Train scaffolds in `v0.2` with `wt_dG < 2.0` whenever a mutant reached `>= 2.0`).
   - `scripts/02_build_pairs_v2.py:179`: `loser_pool = sorted_vars[:240]` slices a *descending*-sorted list, truncating the lowest-`dG` losers on scaffolds with `> 240` core variants (`16 / 116` Train scaffolds).
   - `scripts/02_build_pairs_v2.py:124, 224, 229`: Shared global `rng` across `sorted(scaff_meta)` caused `Val` to shift from `230` to `219` pairs in `v0_3_rescued`, and `randn_eval[:1]` scores `Train` hard-mining with 1 random decoding order after allocating 2.
   - `scripts/03_train_minimpnn_v0.py:159-176, 241, 324`: `8` `Val` scaffolds $\times$ `4` samples = `32` quantized samples (`3.125%` per sequence) with a hard `> 5.0%` cliff penalty caused premature step-80 stopping in `v0.3`; line 324 also hardcodes `"version": "minimpnn_v0_2_self_calibrated"` in exported metadata.
4. **Verify `Hive` Wave 1 Scripts & Git Hygiene:**
   - Audit `scripts/minimpnn_interface_first_design.py`, `scripts/bb_breathe_relax.py`, `scripts/run_hive_wave1_pilot.py`, and `benchmarks/wave1_targets.json` for syntax, CLI edge cases, `--locked-core-json` / `--locked-randn-pt` determinism, and clean `git status` / commits.
