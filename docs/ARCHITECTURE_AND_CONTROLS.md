# MiniMPNN Architecture, Objectives & Anti-Shortcut Controls

## 1. Biophysical Failure Mode Addressed

In *de novo* miniproteins (40–100 aa), the interior core contains only ~10–18 buried sites.
Standard `ProteinMPNN` / `LigandMPNN` weights—trained across full-size PDB chains—frequently assign high probability to **Alanine** in buried helical positions:

* **Static Folding Prediction Blind Spot:** Because Alanine has high $\alpha$-helical propensity and produces zero steric clashes, static predictors (`AlphaFold2` / `AlphaFold3`) routinely assign `pLDDT > 90` to Alanine-heavy cores.
* **Thermodynamic Reality:** Without bulky, interdigitated side chains (`Leu`, `Ile`, `Val`, `Phe`), small cores behave as **molten globules**—displaying broad conformational fluctuations in **BioEmu** ensembles and depressed or non-cooperative thermal melting curves (**$T_m$**).

---

## 2. SFT vs. DPO Formulation

### Arm 1: Core-Masked Supervised Fine-Tuning (SFT)
Given a small domain backbone $X$ ($40 \le L \le 100$) with high experimental folding stability ($\Delta G \ge 3.0\text{ kcal/mol}$) and core mask $M_{\text{core}}$:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|M_{\text{core}}|} \sum_{i \in M_{\text{core}}} \log \pi_\theta(y_i \mid y_{<i}, X) + \lambda_{\text{surf}} \, D_{\text{KL}}\!\left(\pi_{\text{ref}}(\cdot \mid X)_{\text{surf}} \,\|\, \pi_\theta(\cdot \mid X)_{\text{surf}}\right)$$

### Arm 2: Core-Masked Direct Preference Optimization (DPO)
Given a backbone $X$ and an experimentally ranked pair $(y_w, y_l)$ where $\Delta G(y_w) - \Delta G(y_l) \ge \Delta_{\min}$ (or $T_m(y_w) > T_m(y_l)$):

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\!\left( \beta \left[ \sum_{i \in M_{\text{core}}} \log \frac{\pi_\theta(y_{w,i} \mid y_{w,<i}, X)}{\pi_{\text{ref}}(y_{w,i} \mid y_{w,<i}, X)} - \sum_{i \in M_{\text{core}}} \log \frac{\pi_\theta(y_{l,i} \mid y_{l,<i}, X)}{\pi_{\text{ref}}(y_{l,i} \mid y_{l,<i}, X)} \right] \right)$$

---

## 3. Three Controls Against Assay Shortcut Learning

High-throughput proteolysis datasets (Trypsin / Chymotrypsin) carry potential surface cleavage or solubility confounders. MiniMPNN enforces three orthogonal safeguards:

1. **Spatial Gradient Isolation (`minimpnn/burial.py`):** Virtual $C_\beta$ neighbor counts classify every backbone position into `Core` ($\ge 13$ neighbors within $10\text{ \AA}$), `Boundary` ($9\text{--}12$), and `Surface` ($< 9$). Loss gradients update core/boundary packing preferences while surface token distributions remain anchored to `LigandMPNN` / `SolubleMPNN`.
2. **Core-Only Preference Pairing (`--core-only`):** Same-backbone DPO pairs $(y_w, y_l)$ are restricted to variants differing exclusively at buried sites, guaranteeing $\Delta\Delta G$ reflects internal packing rather than surface charge or protease recognition motifs.
3. **Cross-Assay Orthogonal Validation:** Models trained on $25^\circ\text{C}$ proteolysis $\Delta G$ are evaluated on protease-free criteria:
   * Thermal denaturation **$T_m$** and unfolding cooperativity (`FireProtDB` small domains + internal CD/NanoDSF miniprotein data).
   * **BioEmu** equilibrium ensemble core RMSF and folded-state fraction.
   * Buried Alanine fraction, void volume / packing density, and preservation of surface net charge / hydropathy.
