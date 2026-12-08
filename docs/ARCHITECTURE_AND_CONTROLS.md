# MiniMPNN v2 Architecture: `Interface-First -> Core-Second` Decoder-LoRA & Exact Conditional DPO

## 1. Biophysical Failure Mode Addressed

In *de novo* miniproteins and binders (40–115 aa), the true hydrophobic core (`rSASA < 10%`) typically comprises only **9–16 buried sites** (~18% of the chain):

* **The Helical Alanine / Flexible Leucine Core Trap:** Across `all-α` scaffolds (`n = 41`), standard `ProteinMPNN`, `SolubleMPNN`, and `LigandMPNN` over-pack buried Alanine (`25.4%–27.2%` vs. `23.5%` WT; `34%–37%` on *de novo* helical geometries) and shift natural helical cores toward flexible `Leu` at the expense of $\beta$-branched `Ile` and aromatic `Phe`.
* **Thermodynamic Cost:** Wet-lab mega-scale DMS (`Tsuboyama et al., Nature 2023`) shows MPNN's own confident ($T=0.1$) `Core Bulky -> Ala` substitutions lose **`-0.76` to `-0.90 kcal/mol`** per mutation (`3–4×` worse than non-Ala swaps), and orthogonal `FireProtDB 2.0` confirms `Core Bulky -> Ala` drops $T_m$ by **`-7.4 °C`** (`-9.6 °C` median in domains $\le 120$ aa).
* **Why Naive Global `Ala` Penalties Fail:** ~88% of buried WT Alanines sit in tight inter-helical crossings where forcing `Ala -> LIVFM` causes steric clashes (`median ddG = -1.23 kcal/mol` in natural domains). Solving core underpacking requires **3D cavity-vs.-groove discrimination**, not a blind amino-acid logit offset.

---

## 2. `Interface-First -> MiniMPNN Core-Second` Two-Pass Design Architecture

To guarantee **zero degradation of target-binding interfaces** or soluble surfaces:

1. **Pass 1 (`Interface & Surface First`):** Standard `LigandMPNN` (or an existing binder sequence in `core_retrofit` mode) designs/locks 100% of the target chain, the binder interface (`< 8.0 Å` heavy-atom distance to target), and the binder boundary/surface (`rSASA_monomer >= 10%`).
2. **Pass 2 (`MiniMPNN Safe-Core Repack`):** All target, interface, boundary, and surface tokens are frozen (`chain_mask = 0`) and decoded strictly first (`randn_noncore < randn_core`), while **`MiniMPNN` (`minimpnn_v0.pt`)** repacks strictly the internal monomer core (`rSASA_monomer < 10%` and `>= 8.0 Å` from target).

---

## 3. Mathematical Formulation (`minimpnn/dpo_loss.py` & `minimpnn/lora.py`)

### Exact Conditional Chain-Rule Factorization
By enforcing `Interface/Surface-First` decoding orders (`~core_mask` strictly precedes `core_mask`) across $M = 4$ synchronized random core permutations for pairs $(y_w, y_l)$ that are identical on `~core_mask`, summing token log-probabilities over $M_{\text{core}}$ yields the exact normalized conditional log-likelihood with zero partition-function truncation:

$$\log \pi_\theta(y_{\text{core}} \mid y_{\text{noncore}}, X) = \frac{1}{M} \sum_{m=1}^{M} \sum_{i \in M_{\text{core}}} \log \pi_\theta\!\left(y_i \mid y_{\text{noncore}}, y_{\text{core}, \prec_m i}, X\right)$$

### Hamming-Scaled Conditional DPO + Symmetric Non-Core KL + Free-`Cys` Guard
With Hamming scaling $s = d_H(y_w, y_l)^{-0.5}$ across single- and double-mutant core pairs:

$$\mathcal{L}(\theta) = -\log \sigma\!\left(\beta \, s \left[\log \frac{\pi_\theta(y_{w,\text{core}} \mid y_{\text{nc}}, X)}{\pi_{\text{ref}}(y_{w,\text{core}} \mid y_{\text{nc}}, X)} - \log \frac{\pi_\theta(y_{l,\text{core}} \mid y_{\text{nc}}, X)}{\pi_{\text{ref}}(y_{l,\text{core}} \mid y_{\text{nc}}, X)}\right]\right) + \lambda_{\text{KL}} \, \overline{D}_{\text{KL}}^{(20\text{-AA})}(\pi_{\text{ref}} \,\|\, \pi_\theta)_{\text{nc}} + \lambda_{\text{Cys}} \, \mathcal{P}_{\text{Cys}} + \lambda_{L_2} \|\Delta W\|_F^2$$

### Decoder-Only LoRA Merged into Drop-In `.pt`
* **100% Frozen Encoder:** `ProteinFeaturesLigand`, `W_e`, `W_v`, `W_s`, `encoder_layers`, and `context_encoder_layers` remain completely frozen (`0` parameters modified).
* **Rank-8 Decoder LoRA:** Injected strictly into `decoder_layers` (`W1, W2, W3, dense.W_in, dense.W_out`) and `W_out` (`59,560 / 2,678,253` trainable parameters = `2.22%`), then merged algebraically (`W_base + (alpha/r) B @ A`) into a standard 10.6 MB `LigandMPNN` `.pt` file (`minimpnn_v0.pt`).

---

## 4. Bidirectional Anti-Shortcut Controls

1. **3-Bucket Bidirectional Core Pairing:** Per scaffold, DPO pairs are balanced across **~50% Cavity (`Bulky > Ala/Leu`)**, **~30% Tight Groove (`Ala > Steric Clash`)**, and **~20% Dehydration Guard (`Hydrophobic > Polar/Charged/Gly/Pro`)**, rescuing `Dataset 3` double-mutant core epistasis.
2. **Free-Cysteine Suppression:** `to_aa == 'C'` is banned from winning DPO pairs and upward `Cys` logit drift is explicitly penalized, preventing *in vitro* reduced-assay free-thiol artifacts.
3. **3D `TM-score >= 0.60` + BLOSUM62 Disjoint Splits & Orthogonal `FireProtDB 2.0` $\Delta T_m$ Gate:** Scaffolds sharing sequence homology or 3D structural similarity (`TM-score >= 0.60`) are merged into connected components prior to splitting, and all `FireProtDB 2.0` homologs are isolated strictly in `Test`.
