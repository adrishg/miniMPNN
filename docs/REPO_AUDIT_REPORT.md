# MiniMPNN Independent Repository, Checkpoint, Training & Local-GPU Audit Report

**Audit Date:** `2026-12-27`  
**Repository:** `https://github.com/adrishg/miniMPNN` (`main`)  
**Locked Production Checkpoint:** `weights/minimpnn_v0_2.pt` (`10.54 MB`, `best_step = 120`, `lora_scale = 1.0`)  
**Overall Status:** **PASS — Ready for Hive Wave 1 3D Validation (`RFdiffusion` + `BB-Breathe` + `Boltz-2` / `FoldX`)**

---

## 1. Executive Summary

Every component of the MiniMPNN repository—core package (`minimpnn/`), data/training/benchmark pipeline (`scripts/01`–`04`), production & Hive Wave 1 inference stack (`minimpnn_interface_first_design.py`, `bb_breathe_relax.py`, `run_hive_wave1_pilot.py`), zero-leakage splits, DPO pair datasets, archived benchmark tables, and merged `.pt` checkpoints—has been independently audited end-to-end:

| Audit Area | Verification Method | Result |
| :--- | :--- | :---: |
| **Syntax & Unit / Regression Tests** | `py_compile` (`17` files) + `tests/test_dpo_and_burial.py` (`8/8`) + `poly-Gly` Hive dry-run + `core_retrofit` smoke test | **PASS** |
| **Checkpoint Integrity (`minimpnn_v0_2.pt`)** | Tensor-by-tensor diff & SVD vs. `ligandmpnn_v_32_010_25.pt` | **PASS** (`181/197` exact `max \|Δ\| == 0.0`; `16/16` SVD rank `8`) |
| **Zero-Leakage Splits (`splits_v0_2.json`)** | Recomputed BLOSUM62 global seq-ID, `TM_sym`, and `FireProtDB 2.0` local/global homology | **PASS** (`max 29.79%`, `TM_sym <= 0.5431`, `0` FireProtDB homologs) |
| **DPO Pair Invariants (`v0_2` & `v0_3`)** | Checked split purity, `hard_mine=False` on Val/Test, non-core identity, `win_dG`, `ddG`, `Cys`, groove `>= 20 Å³`, duplicates | **PASS** (`0` violations across all JSONLs) |
| **Benchmark Reproducibility (`04_benchmark_minimpnn_v0.py`)** | Live re-run on `609` Test pairs & `27` Test scaffolds vs. `benchmark_v0_2_vs_v0_3_summary.json` | **PASS** (`max \|Δ\| == 0.0000%` across all `32` Gate 1A cells) |
| **Local GPU Training (`Apple M4 MPS`)** | Full `240`-step training (`weights/minimpnn_v0_2_mps_repro.pt`) + `609`-pair Gate 1A/1B evaluation on MPS | **PASS** (`8m 18s` train, `1m 34s` eval, `88.67%` Gate 1A, `0.0%` over-stuff, `0.00%` Cys) |
| **Public Repo Hygiene** | `git grep` scan for personal user paths, local scratch UUIDs, and `.gitignore` coverage | **PASS** (`0` hardcoded personal paths remaining) |

---

## 2. Production Checkpoint Weight Audit (`weights/minimpnn_v0_2.pt`)

Compared directly against base `ligandmpnn_v_32_010_25.pt` (`2,618,693` base parameters; `atom_context_num = 25`, `num_edges = 32`):

- **Bit-for-bit frozen encoder & context (`181 / 197` tensors):** `ProteinFeaturesLigand`, `W_e`, `W_v`, `W_s`, `W_c`, `W_nodes_y`, `W_edges_y`, `V_C`, `V_C_norm`, `encoder_layers`, `context_encoder_layers`, `y_context_encoder_layers`, all biases, and all LayerNorms satisfy **`max |Δ| == 0.000000000000e+00`**.
- **Decoder-only rank-8 updates (`16 / 197` tensors):** Only `decoder_layers.{0,1,2}.{W1,W2,W3,dense.W_in,dense.W_out}.weight` and `W_out.weight` differ from base. Singular value decomposition confirms **exact numerical rank `8`** on all `16 / 16` matrices (`max s[8]/s[0] = 9.79 × 10^-7`, float32 precision floor), corresponding to **`59,560`** LoRA parameters (`2.224%` of the `2,678,253`-parameter LoRA model; `2.274%` of base).
- **Metadata consistency:** `ckpt["minimpnn_metadata"]` records `version = "minimpnn_v0_2_self_calibrated_unbiased_dpo"`, `best_step = 120`, `lora_scale = 1.0`, `lora_rank = 8`, `lora_alpha = 16.0`, `beta = 0.55`, `hamming_power = 0.0`, `core_kl_weight = 0.14`, `augment_eps = 0.15`, matching `data/metadata/training_history_v0_2.json` identically.
- **Ablation checkpoint (`weights/minimpnn_v0_3.pt`):** Also verified bit-for-bit identical on `181 / 197` encoder tensors (`max |Δ| == 0.0`, `best_step = 80`, `lora_scale = 1.0`). Retained strictly as a Hive 3D ablation, not promoted over `v0.2`.

---

## 3. Zero-Leakage Splits & DPO Dataset Verification

- **Splits (`data/metadata/splits_v0_2.json`, `824` total scaffolds):** `132` Train, `9` Val, `34` Test (`30` strict 3D-fold-disjoint), `649` excluded buffer.
  - Recomputed max unconditional global sequence identity (`BLOSUM62`, gap `-11/-1`, `/ min_len`) across all `175` active scaffolds: **`29.7872%`** (`0` cross-split pairs `>= 30.0%`).
  - Recomputed max `TM_sym` on the `30` 3D-fold-disjoint Test scaffolds vs. all `141` Train/Val scaffolds: **`0.5431`** (`0` violations `>= 0.55`).
  - `FireProtDB 2.0` (`19` benchmark/overlap PDBs) vs. `141` Train/Val scaffolds: **`0`** local alignment hits (`>= 70%` coverage & `>= 30%` identity); maximum global BLOSUM62 normalized score is `+0.140` (vs. `>= 1.30` homology threshold).
- **DPO Pairs (`v0_2_original` & `v0_3_rescued`):**
  - `v0_2_original`: `2,030` Train (`88` scaffolds, `0` Rosetta-2017 `HHH_*`), `230` Val (`8` scaffolds), `465` Test (`20` scaffolds).
  - `v0_3_rescued` (post `B-factor == 0.0` fix): `2,718` Train (`116` scaffolds), `219` Val (`8` scaffolds), **`609` Test (`24` scaffolds, including `+4` well-folded `HHH_*` bundles with `wt_dG = 2.47–3.23 kcal/mol`)**.
  - Zero violations across all JSONLs for split assignment, `hard_mine = False` (`ref_adv_lose == 0.0`) on Val/Test, `win_dG >= 2.0`, `ddG >= 1.0`, zero `Cys` in winning diffs, exact non-core identity, tight-groove `vol_l - vol_w >= 20 Å³`, zero duplicates, and zero cross-split PDB overlap.

---

## 4. Live Re-Verification of Held-Out Gate 1A & Gate 1B Benchmarks

Running `scripts/04_benchmark_minimpnn_v0.py` from scratch on `weights/minimpnn_v0_2.pt` against `data/processed/v0_3_rescued/dpo_pairs_v0_2_test.jsonl` (`n = 609`, `24` scaffolds) reproduced **every single one of the `32` (`8` slices × `4` models) Gate 1A metrics to `0.0000%` error** and reproduced Gate 1B (`27` Test cores, `12` `all-α`) to every decimal place (`37.99%` `Ile+Val`, `21.84%` `Leu`, `0.0%` global/local over-stuffing, `0.00%` free `Cys`).

---

## 5. Local Apple Silicon GPU (`MPS`) Training & Evaluation Verification

Hardware: **Apple M4 (10-core GPU, Metal 4), PyTorch `2.15.0` (`torch.backends.mps.is_available() == True`)**.

After adding `--device {auto,cuda,mps,cpu}` support to `scripts/03_train_minimpnn_v0.py` and `scripts/04_benchmark_minimpnn_v0.py`:

- **20-step speed comparison (Apple M4):** `89.4 s` on `mps` vs. `85.6 s` on `cpu` (`2` threads)—essentially parity on batch-2 single-graph training because tiny protein graphs (`L = 45–70`, `d = 128`) are launch-latency bound on Metal, while full `609`-pair Gate 1A/1B benchmarking ran faster on `mps` (`1m 34s` vs. `1m 50s` CPU).
- **Full `240`-step local MPS training run (`weights/minimpnn_v0_2_mps_repro.pt`, git-ignored; locked `v0.2` untouched):**
  - **Runtime:** **`8m 18s`** (`495.6 s` total, `~1.9 s/step` post-warmup).
  - **Weight integrity:** `181 / 197` encoder tensors bit-for-bit identical (`max |Δ| == 0.0`), `16 / 16` changed decoder weights exact SVD rank `8` (`max s[8]/s[0] = 1.10 × 10^-6`).
  - **Held-out Gate 1A (`n = 609`) & Gate 1B (`n = 27`):**

| Metric (`n = 609` Test / `27` Cores) | Base `LigandMPNN` (MPS) | Locked `minimpnn_v0_2.pt` (`step 120`, CPU) | Local MPS Repro (`step 80`, M4 GPU) |
| :--- | :---: | :---: | :---: |
| **Gate 1A:** All Test (`n=609`) | `77.18%` | **`89.98%`** | `88.67%` |
| **Gate 1A:** Strict 3D-Disjoint (`TM < 0.55`, `n=494`) | `79.15%` | **`89.07%`** | `88.06%` |
| **Gate 1A:** Pure *De Novo* Helical (`n=185`) | `72.97%` | **`91.35%`** | `89.19%` |
| **Gate 1A:** Zero-Shot `HHH_*` (`n=145`) | `71.72%` | **`92.41%`** | `90.34%` |
| **Gate 1A:** Cavity (`n=259`) / Tight Groove (`n=200`) | `70.27%` / `89.00%` | **`89.96%`** / `93.00%` | `88.80%` / **`93.50%`** |
| **Gate 1B:** `All-α` `Ile+Val` / `Leu` (`12` scaffs) | `34.1%` / `25.6%` | `38.0%` / `21.8%` | `42.2%` / `20.7%` |
| **Gate 1B:** Over-Stuffing (Global / `8 Å`) / Free `Cys` | `0.0%` / `0.0%` / `0.34%` | **`0.0%` / `0.0%` / `0.00%`** | **`0.0%` / `0.0%` / `0.00%`** |

*Note:* `weights/minimpnn_v0_2.pt` (`step 120`) remains the locked production checkpoint; the MPS PRNG stream triggered the known 8-scaffold `Val` over-stuffing cliff at `step 80` (`over = 3.1%` vs. `9.4%` at `step 120`), confirming that `v0.4` (if ever needed post-Hive) should replace the discrete `> 5.0%` cliff with a smooth penalty.

---

## 6. Issues Found & Resolved During Audit

1. **Fixed `poly-Gly` empty-core trap (`minimpnn/burial.py`, `scripts/run_hive_wave1_pilot.py`):** `run_hive_wave1_pilot.py` previously computed `use_outer_floodfill=True` before Pass 1 with `pass1_sequence=None`, causing `seq_ref[i] not in ("G", "P")` to drop 100% of residues on raw `RFdiffusion` `poly-Gly` PDBs. Fixed to run `Arm 1` first, lock `locked_safe_core_{s}.json` + `locked_pass2_randn_{s}.pt` per trajectory using `pass1_sequence`, and verified with an end-to-end `2A3D_polygly` dry-run (`2/2` trajectories, `5` paired arms, `100%` exterior conservation, `0%` core `Cys`).
2. **Fixed `core_retrofit` `KeyError: 'chain_mask'` (`scripts/minimpnn_interface_first_design.py`):** Pre-existing bug in `--mode core_retrofit` before `featurize()`; fixed and verified via smoke test.
3. **Fixed `BB-Breathe` mobile `anchor_atom` (`scripts/bb_breathe_relax.py`):** `CoordinateConstraint` now anchors strictly to a clamped target/interface residue or a temporary virtual root (`addVirtualResAsRoot`, deleted before `dump_pdb`), and supports `--pass1-sequence` threading for raw `poly-Gly` inputs.
4. **Removed all hardcoded personal paths:** Replaced local user paths in `scripts/00{a,b,c}_*.py`, `scripts/explore_thresholds_eda.py`, and `docs/TRAINING_AND_AUDIT_GUIDE.md` with env-var / repo-relative defaults (`0` matches left in `git grep`).
5. **Aligned documentation & package metadata:** Corrected `Gly + Ala + X >= 85%`, `219 Val` pairs in `v0_3_rescued`, Gate 1A/1B scope of `04_benchmark_minimpnn_v0.py`, `n = 276` ThermoMPNN slice note, `wt_dG < 2.0` scaffold counts (`9/88` in `v0.2`, `8/28` added in `v0.3`), and bumped `pyproject.toml` to `v0.2.0`.

---

## 7. Known `v0.4` Backlog (Deferred Until After Hive Wave 1 3D Physics)

Do **not** retrain on Tsuboyama before obtaining real 3D `FoldX` + `Boltz-2` + `BB-Breathe` feedback from Hive Wave 1. If a `v0.4` iteration is warranted afterward, address these items behind opt-in flags so `v0.2` remains reproducible:
- Enforce scaffold-level `wt_dG >= 2.0` in `02_build_pairs_v2.py`.
- Remove descending `loser_pool[:240]` truncation (`16 / 116` Train scaffolds) and use per-scaffold deterministic RNG + `4`-order `ref_scores`.
- Expand `Val` (or sample `16` sequences/scaffold at `T = 0.2`) and replace the discontinuous `> 5.0%` over-stuffing cliff in `03_train_minimpnn_v0.py` with a smooth hinge penalty; parameterize exported metadata `version`.
