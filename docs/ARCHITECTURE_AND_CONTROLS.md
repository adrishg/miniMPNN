# MiniMPNN v0.2 Architecture: `Interface-First -> Core-Second` Decoder-Only LoRA & Exact Per-Order Conditional DPO

## 1. Biophysical Failure Mode Addressed

In *de novo* miniproteins and binders (**40–115 aa**), the strictly buried hydrophobic core (`rSASA < 0.10`) typically comprises only **7–18 residues**:

* **The Helical Alanine / Flexible Leucine Core Trap:** Across `all-α` scaffolds (`n = 41`) and modern *de novo* helical binders (`n = 2,121` in `Proteinbase`), standard `ProteinMPNN`, `SolubleMPNN`, and `LigandMPNN` over-populate buried helical cores with **Alanine** (`25.4%–27.2%` on paired `all-α` scaffolds; `33%–37%` on *de novo* 3-helix bundles; `42.3%` on 3D `RFdiffusion` binder CIFs vs. `19.2%` in stable natural `all-α` domains) and entropically flexible **Leucine** at the expense of rigid $\beta$-branched **`Ile/Val`** and aromatic **`Phe/Tyr/Trp`** anchors.
* **Thermodynamic & Expression Cost vs. `pLDDT` Blind Spot:** Voluntary MPNN `Core Bulky -> Ala` substitutions lose **`-0.76` to `-0.90 kcal/mol`** per site in mega-scale cDNA-display proteolysis (`Tsuboyama et al., Nature 2023`) and **`-7.4 °C`** in `FireProtDB 2.0` $T_m$. Across `n = 351` single-antigen (`Nipah G`) helical binders, elevated Alanine artificially *increases* predicted `pLDDT` ($r = +0.33, p = 2.6 \times 10^{-10}$) while *cutting* median `splitGFP` soluble expression yield by **`60%`** ($r = -0.25, p = 1.6 \times 10^{-6}$).
* **Why Naive Global `Ala` Penalties Fail:** In natural proteins and `RFdiffusion` bundles, many buried Alanines occupy ultra-tight *Alacoil*-like inter-helical crossings (`median Cβ–Cβ = 4.04 Å`) where forcing `Ala -> LIVFYW` induces severe van der Waals clashes (`-9.5%` accuracy drop on held-out tight-groove pairs: `90.00% → 80.50%`). Resolving core underpacking requires **3D cavity-vs.-groove geometric discrimination**, not a blind logit offset.

---

## 2. `Interface-First -> MiniMPNN Core-Second` Two-Pass Design Architecture

To guarantee **zero degradation of target-binding interfaces, non-protein `HETATM` pockets, or soluble surfaces**:

1. **Pass 1 (`Interface & Surface First`):** Standard `LigandMPNN` (`ligandmpnn_v_32_010_25.pt`, or an existing binder sequence in `core_retrofit` mode) designs and locks **100%** of:
   - All target protein chains;
   - All binder residues within **`< 8.0 Å` heavy-atom distance** of any target chain or non-water `HETATM` ligand, cofactor, nucleotide, or metal ion;
   - All solvent-exposed surface and boundary residues (`rSASA_monomer >= 0.10` in `strict_core` mode, or `>= 0.16` in `core_plus_inner_boundary` mode).
2. **Pass 2 (`MiniMPNN Safe-Core Repack`):** All target, interface (`< 8.0 Å`), and surface tokens are frozen (`chain_mask = 0`) and decoded strictly first (`randn_exterior in [0.01, 0.50)` < `randn_core in [1.01, 2.00)`), while **`MiniMPNN v0.2` (`weights/minimpnn_v0_2.pt`, `lora_scale = 1.0`, `ban_core_cys = True`)** repacks strictly the internal monomer core (`>= 8.0 Å` from target/`HETATM`).
   - **Sequence-Free `poly-Gly`/`poly-Ala` Backbone Safety (`minimpnn/burial.py`):** Automatically triggers tetrahedral virtual-$C_\beta$ SASA fallback when `Gly + Ala + X >= 85%`, and applies `min_plddt` filtering *only* when PDB B-factors are non-zero (`plddt_norm.max() > 0.0`, preventing silent core zeroing on Rosetta/synthetic `B-factor == 0.0` coordinates).

---

## 3. Exact `v0.2` Mathematical Formulation (`minimpnn/dpo_loss.py` & `minimpnn/lora.py`)

### 20-AA Conditional Chain-Rule Factorization & Jensen-Unbiased Per-Order DPO
Let $M_{\text{core}}$ denote the safe core positions and $M_{\text{ext}}$ the frozen exterior (`~core_mask`). For any causal decoding permutation $o_m$ satisfying $o_m(j) < o_m(i)$ for all $j \in M_{\text{ext}}, i \in M_{\text{core}}$, and a pair $(y_w, y_l)$ identical on $M_{\text{ext}}$, all exterior conditional factors cancel out. Normalizing logits strictly over the **20 standard amino acids (`logits[:, :, :20]`)** (excluding index 20 `X`), the per-order core log-likelihood under order $o_m$ is:

$$\log \pi_\theta^{(m)}(y_{\text{core}} \mid y_{\text{ext}}, X) = \sum_{i \in M_{\text{core}}} \log \pi_\theta^{(20)}\!\left(y_i \mid y_{\text{ext}}, y_{\text{core}, \prec_m i}, X\right)$$

To avoid Jensen's inequality bias (`E_m[log P]` inside `logsigmoid`), `MiniMPNN v0.2` averages the DPO logistic loss **outside** $\log \sigma$ across $M$ synchronized causal permutations (`hamming_power = 0.0`, $\beta = 0.55$):

$$\mathcal{L}_{\text{DPO}}(\theta) = \frac{1}{M} \sum_{m=1}^{M} -\log \sigma\!\left(\beta \left[\left(\log \pi_\theta^{(m)}(y_w) - \log \pi_{\text{ref}}^{(m)}(y_w)\right) - \left(\log \pi_\theta^{(m)}(y_l) - \log \pi_{\text{ref}}^{(m)}(y_l)\right)\right]\right)$$

### Token-Level Core KL + Surface KL + Free-`Cys` Guard + LoRA $L_2$
`MiniMPNN v0.2` self-calibrates at **`lora_scale = 1.0`** (zero post-hoc weight interpolation) via direct token-level KL regularization on `core_mask` ($\lambda_{\text{KL,core}} = 0.14$), auxiliary `noncore_mask` KL ($\lambda_{\text{KL,surf}} = 0.05$), one-sided upward `Cys` log-probability penalty ($\lambda_{\text{Cys}} = 0.25$), and Frobenius LoRA weight decay ($\lambda_{L_2} = 2 \times 10^{-4}$):

$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{DPO}}(\theta) + \lambda_{\text{KL,core}} \, \overline{D}_{\text{KL}}^{(20)}(\pi_{\text{ref}} \,\|\, \pi_\theta)_{\text{core}} + \lambda_{\text{KL,surf}} \, \overline{D}_{\text{KL}}^{(20)}(\pi_{\text{ref}} \,\|\, \pi_\theta)_{\text{ext}} + \lambda_{\text{Cys}} \, \mathcal{P}_{\text{Cys}} + \lambda_{L_2} \|\Delta W\|_F^2$$

### Decoder-Only LoRA Merged at `lora_scale = 1.0`
* **100% Frozen Encoder:** `ProteinFeaturesLigand`, `W_e`, `W_v`, `W_s`, `encoder_layers`, and `context_encoder_layers` remain completely frozen (`0` encoder parameters modified).
* **Rank-8 Decoder-Only LoRA (`alpha = 16.0`, `dropout = 0.05`):** Injected strictly into the 3 `decoder_layers` (`W1, W2, W3, dense.W_in, dense.W_out`) and readout `W_out` (**`59,560 / 2,678,253` trainable parameters = `2.22%`**), then merged algebraically (`W_base + (alpha / rank) * B @ A` at `lora_scale = 1.0`) into a standard `10.54 MB` `LigandMPNN` `.pt` checkpoint (`weights/minimpnn_v0_2.pt`).

---

## 4. Zero-Leakage Splits & Bidirectional Anti-Shortcut Controls

1. **Balanced `40.5% : 35.7% : 23.7%` Site-Wise 3-Bucket Pairing (`scripts/02_build_pairs_v2.py`):**
   - **Bucket 1 — Cavity (`7/16` batch schedule):** `Bulky > Ala/Leu` (`n_ala_l > n_ala_w`, strict site-wise volume gain).
   - **Bucket 2 — Site-Wise Tight Groove (`6/16` batch schedule):** `Ala/Val > Steric Clash` (enforces `vol_l - vol_w >= 20 Å³` at *every* mutated position and `n_ala_w > n_ala_l`).
   - **Bucket 3 — Dehydration Guard (`3/16` batch schedule):** `Hydrophobic > Buried Polar/Charged/Gly/Pro`.
2. **Unbiased `Val` and `Test` Sampling (`hard_mine = False`):** Eliminates reference-disagreement selection bias on evaluation splits.
3. **Exhaustive Cross-Split Disjointness (`data/metadata/splits_v0_2.json`):** Minimum-vertex-cover buffer enforcing **`< 30.0%` unconditional global sequence identity** (`max 29.79%` across all `Train/Val/Test` pairs), **`TM_sym < 0.550`** (`max 0.543`) on the 3D-fold-disjoint `Test` stratum, and **`0` `FireProtDB 2.0` homologs** in `Train` or `Val`.
