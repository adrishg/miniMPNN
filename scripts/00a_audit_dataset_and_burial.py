#!/usr/bin/env python3
"""Step 3 Standalone Audit:
1. Tsuboyama 2023 dataset structure, origin biases, cluster imbalance, mutation types, dynamic range ceiling.
2. Exact Biopython Shrake-Rupley rSASA vs. virtual C-beta neighbor count calibration across 40-72 aa lengths.
3. Trypsin vs. Chymotrypsin protease bias on Surface vs. Core mutations.
4. Experimental dG / ddG impact of Core Hydrophobic -> Alanine (single & double core Ala) across fold classes.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

# Max Tien et al. (2013) empirical maximum SASA per residue (Angstrom^2) for computing rSASA
MAX_SASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
HYDROPHOBIC_BULKY = set("LIVFMWY")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("MINIMPNN_SCRATCH_DIR", str(REPO_ROOT / "data")))
CSV_PATH = SCRATCH / "raw" / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
PDB_DIR = SCRATCH / "raw" / "tsuboyama_pdbs"
OUT_DIR = Path(os.environ.get("MINIMPNN_OUT_DIR", str(REPO_ROOT / "outputs" / "audit")))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_cb_coordinates(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    b = ca - n
    c_vec = c - ca
    a = np.cross(b, c_vec)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_vec + ca


def estimate_secondary_structure_class(ca: np.ndarray, base_name: str) -> str:
    """Classify fold class using explicit Rocklin topology prefix when present, else CA geometry."""
    if base_name.startswith("HHH"):
        return "de_novo_all_alpha"
    if any(base_name.startswith(p) for p in ("EEHEE", "EHEE", "HEEH")):
        return "de_novo_alpha_beta"
    is_natural = len(base_name) == 4 and base_name[0].isdigit()

    # Local CA(i) - CA(i+3) distance (< 5.6 A indicates helical turn; extended > 8.5 A indicates beta)
    if len(ca) > 5:
        d3 = np.linalg.norm(ca[3:] - ca[:-3], axis=-1)
        frac_helix = float(np.mean(d3 < 5.6))
        frac_ext = float(np.mean(d3 > 8.2))
    else:
        frac_helix, frac_ext = 0.0, 0.0

    prefix = "natural" if is_natural else "de_novo_other"
    if frac_helix >= 0.50 and frac_ext < 0.15:
        return f"{prefix}_all_alpha"
    if frac_ext >= 0.35 and frac_helix < 0.20:
        return f"{prefix}_all_beta"
    return f"{prefix}_mixed"


def analyze_base_pdbs(base_pdbs: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()
    scaffold_rows = []
    per_res_tables: dict[str, pd.DataFrame] = {}

    for pdb_file in sorted(base_pdbs):
        path = PDB_DIR / pdb_file
        struct = parser.get_structure(pdb_file, str(path))
        model = next(struct.get_models())
        sr.compute(model, level="R")

        residues = [r for r in model.get_residues() if r.id[0] == " " and r.resname in MAX_SASA]
        n_list, ca_list, c_list, sasa_list, aa_list = [], [], [], [], []
        for r in residues:
            if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
                continue
            n_list.append(r["N"].coord)
            ca_list.append(r["CA"].coord)
            c_list.append(r["C"].coord)
            rsasa = float(r.sasa) / MAX_SASA[r.resname]
            sasa_list.append(min(rsasa, 1.5))
            aa_list.append(AA3_TO_1[r.resname])

        n_arr = np.array(n_list, dtype=np.float32)
        ca_arr = np.array(ca_list, dtype=np.float32)
        c_arr = np.array(c_list, dtype=np.float32)
        cb_arr = compute_cb_coordinates(n_arr, ca_arr, c_arr)
        L = len(ca_arr)

        # Pairwise Cb distances (|i - j| >= 2)
        diff = cb_arr[:, None, :] - cb_arr[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        idx = np.arange(L)
        sep_mask = np.abs(idx[:, None] - idx[None, :]) >= 2

        cb_10 = ((dist <= 10.0) & sep_mask).sum(axis=-1)
        cb_8 = ((dist <= 8.0) & sep_mask).sum(axis=-1)
        rsasa_arr = np.array(sasa_list, dtype=np.float32)

        # True rSASA burial layers (standard structural biology thresholds)
        # Core: rSASA < 0.10, Boundary: 0.10 <= rSASA < 0.25, Surface: rSASA >= 0.25
        layer_sasa = np.where(rsasa_arr < 0.10, "core", np.where(rsasa_arr < 0.25, "boundary", "surface"))

        base_stem = pdb_file.replace(".pdb", "")
        fold_class = estimate_secondary_structure_class(ca_arr, base_stem)
        is_natural = len(base_stem) == 4 and base_stem[0].isdigit()

        res_df = pd.DataFrame({
            "pos0": np.arange(L),
            "wt_aa": aa_list,
            "rsasa": rsasa_arr,
            "cb_neighbors_10A": cb_10,
            "cb_neighbors_8A": cb_8,
            "layer_sasa": layer_sasa,
        })
        per_res_tables[pdb_file] = res_df

        core_df = res_df[res_df["layer_sasa"] == "core"]
        scaffold_rows.append({
            "pdb_file": pdb_file,
            "base_stem": base_stem,
            "origin": "natural" if is_natural else "de_novo",
            "fold_class": fold_class,
            "length": L,
            "n_core_sasa": int((layer_sasa == "core").sum()),
            "n_boundary_sasa": int((layer_sasa == "boundary").sum()),
            "n_surface_sasa": int((layer_sasa == "surface").sum()),
            "frac_core_sasa": float((layer_sasa == "core").mean()),
            "wt_core_ala_frac": float((core_df["wt_aa"] == "A").mean()) if len(core_df) > 0 else np.nan,
            "wt_core_bulky_frac": float(core_df["wt_aa"].isin(HYDROPHOBIC_BULKY).mean()) if len(core_df) > 0 else np.nan,
            "mean_core_cb10": float(core_df["cb_neighbors_10A"].mean()) if len(core_df) > 0 else np.nan,
        })

    return pd.DataFrame(scaffold_rows), per_res_tables


def map_wt_to_pdb(wt_name: str, available_pdbs: set[str]) -> str | None:
    w2 = wt_name.replace("|", ":")
    if w2 in available_pdbs:
        return w2
    if w2 + ".pdb" in available_pdbs:
        return w2 + ".pdb"
    base = w2.split(".pdb")[0] + ".pdb"
    if base in available_pdbs:
        return base
    return None


def classify_mut_type(m: str) -> str:
    if not isinstance(m, str):
        return "unknown"
    if m == "wt" or m.startswith("wt"):
        return "wt"
    if "ins" in m:
        return "insertion"
    if "del" in m:
        return "deletion"
    if ":" in m:
        return "multi_sub"
    if re.match(r"^[A-Z]\d+[A-Z]$", m):
        return "single_sub"
    return "other"


def main() -> None:
    print("Loading Tsuboyama 2023 CSV...")
    usecols = [
        "name", "WT_name", "WT_cluster", "mut_type", "aa_seq",
        "dG_ML", "ddG_ML", "deltaG_t", "deltaG_c",
    ]
    df = pd.read_csv(CSV_PATH, usecols=usecols, low_memory=False)
    total_raw_rows = len(df)

    available_pdbs = set(os.listdir(PDB_DIR))
    unique_wts = sorted(df["WT_name"].dropna().unique())
    wt_to_pdb = {w: map_wt_to_pdb(w, available_pdbs) for w in unique_wts}
    unique_base_pdbs = sorted(set(v for v in wt_to_pdb.values() if v is not None))
    print(f"Analyzing {len(unique_base_pdbs)} unique base scaffold PDBs (covering {len(unique_wts)} WT_names)...")

    scaff_df, per_res = analyze_base_pdbs(unique_base_pdbs)
    scaff_df.to_csv(OUT_DIR / "scaffold_structural_summary.csv", index=False)

    # Concatenate all residue-level burial data to calibrate Cb neighbors vs rSASA!
    all_res_list = []
    for pdb_f, r_df in per_res.items():
        tmp = r_df.copy()
        tmp["pdb_file"] = pdb_f
        tmp["length"] = len(r_df)
        all_res_list.append(tmp)
    all_res_df = pd.concat(all_res_list, ignore_index=True)

    # Evaluate Cb_10A threshold accuracy against rSASA < 0.10 across thresholds 9..16
    thresh_stats = []
    true_core = all_res_df["rsasa"] < 0.10
    for k in range(8, 17):
        pred_core = all_res_df["cb_neighbors_10A"] >= k
        tp = int((true_core & pred_core).sum())
        fp = int((~true_core & pred_core).sum())
        fn = int((true_core & ~pred_core).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        thresh_stats.append({"cb10_threshold": k, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "pred_core_frac": round(float(pred_core.mean()), 3)})

    # Parse numeric columns in main df
    df["mut_category"] = df["mut_type"].map(classify_mut_type)
    for col in ["dG_ML", "ddG_ML", "deltaG_t", "deltaG_c"]:
        df[col + "_num"] = pd.to_numeric(df[col], errors="coerce")

    df["pdb_file"] = df["WT_name"].map(wt_to_pdb)
    df = df.merge(scaff_df[["pdb_file", "origin", "fold_class", "length"]], on="pdb_file", how="left")

    # 1. Overall mutation & reliability breakdown
    mut_counts = df["mut_category"].value_counts().to_dict()
    valid_dg = df["dG_ML_num"].dropna()
    ceiling_frac = float((valid_dg >= 4.8).mean())
    floor_frac = float((valid_dg <= 0.5).mean())

    # Cluster imbalance check
    cluster_counts = df["WT_cluster"].value_counts()
    top10_cluster_share = float(cluster_counts.head(10).sum() / len(df))

    # 2. Single-substitution deep dive (mapping exact mutated residue to Core/Boundary/Surface!)
    singles = df[(df["mut_category"] == "single_sub") & df["ddG_ML_num"].notna() & df["dG_ML_num"].notna()].copy()
    # Notice: exclude Dataset 3 double-mutant backgrounds where WT_name itself has a mutation suffix like '1A0N.pdb_V55A'
    singles_primary = singles[~singles["WT_name"].str.contains(r"\.pdb_[A-Z]\d+[A-Z]", regex=True, na=False)].copy()

    # Parse wt_aa, pos1 (1-indexed), mut_aa
    parsed = singles_primary["mut_type"].str.extract(r"^([A-Z])(\d+)([A-Z])$")
    singles_primary["from_aa"] = parsed[0]
    singles_primary["pos0"] = parsed[1].astype(int) - 1
    singles_primary["to_aa"] = parsed[2]

    # Join residue burial layer
    res_lookup = all_res_df[["pdb_file", "pos0", "rsasa", "cb_neighbors_10A", "layer_sasa"]]
    singles_primary = singles_primary.merge(res_lookup, on=["pdb_file", "pos0"], how="inner")
    singles_primary.to_csv(OUT_DIR / "single_mutants_with_burial.csv", index=False)

    # 3. Protease shortcut check: deltaG_t - deltaG_c by mutation target AA and burial layer!
    both_prot = singles_primary[singles_primary["deltaG_t_num"].notna() & singles_primary["deltaG_c_num"].notna()].copy()
    both_prot["t_minus_c"] = both_prot["deltaG_t_num"] - both_prot["deltaG_c_num"]
    both_prot["to_group"] = np.where(
        both_prot["to_aa"].isin(["K", "R"]), "to_KR_trypsin_site",
        np.where(both_prot["to_aa"].isin(["F", "Y", "W", "L"]), "to_FYWL_chymo_site", "to_other")
    )
    protease_bias = (
        both_prot.groupby(["layer_sasa", "to_group"])["t_minus_c"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    protease_bias.to_csv(OUT_DIR / "protease_bias_by_layer.csv", index=False)

    # 4. Core Alanine vs Hydrophobic Packing Thermodynamics!
    core_singles = singles_primary[singles_primary["layer_sasa"] == "core"].copy()
    bulky_core = core_singles[core_singles["from_aa"].isin(HYDROPHOBIC_BULKY)].copy()
    bulky_core["swap_type"] = np.where(
        bulky_core["to_aa"] == "A", "Bulky_to_Ala",
        np.where(bulky_core["to_aa"].isin(["L", "I", "V", "F", "M"]), "Bulky_to_LIVFM",
        np.where(bulky_core["to_aa"].isin(["G", "P"]), "Bulky_to_GlyPro",
        np.where(bulky_core["to_aa"].isin(["D", "E", "K", "R"]), "Bulky_to_Charged", "Bulky_to_Polar")))
    )
    core_swap_summary = (
        bulky_core.groupby(["fold_class", "swap_type"])
        .agg(
            n=("ddG_ML_num", "count"),
            mean_ddG=("ddG_ML_num", "mean"),
            median_ddG=("ddG_ML_num", "median"),
            frac_destab_gt_1kcal=("ddG_ML_num", lambda s: float((s <= -1.0).mean())),
            frac_collapse_dG_lt_1_5=("dG_ML_num", lambda s: float((s < 1.5).mean())),
        )
        .reset_index()
    )
    core_swap_summary.to_csv(OUT_DIR / "core_bulky_mutation_thermodynamics.csv", index=False)

    # 5. Double Core-to-Alanine mutations! (From multi_sub AND Dataset 3 Ala backgrounds!)
    # Check multi_sub on primary WTs where ALL mutations in `A12B:C34D` are Bulky->Ala in the core!
    multi_prim = df[
        (df["mut_category"] == "multi_sub")
        & df["dG_ML_num"].notna()
        & df["ddG_ML_num"].notna()
        & (~df["WT_name"].str.contains(r"\.pdb_[A-Z]\d+[A-Z]", regex=True, na=False))
    ].copy()

    core_pos_map = {
        pdb_f: set(r_df[r_df["layer_sasa"] == "core"]["pos0"].tolist())
        for pdb_f, r_df in per_res.items()
    }

    double_records = []
    for row in multi_prim[["pdb_file", "WT_name", "fold_class", "mut_type", "dG_ML_num", "ddG_ML_num"]].itertuples(index=False):
        parts = str(row.mut_type).split(":")
        if len(parts) != 2:
            continue
        m1 = re.match(r"^([A-Z])(\d+)([A-Z])$", parts[0])
        m2 = re.match(r"^([A-Z])(\d+)([A-Z])$", parts[1])
        if not (m1 and m2):
            continue
        p1, p2 = int(m1.group(2)) - 1, int(m2.group(2)) - 1
        cset = core_pos_map.get(row.pdb_file, set())
        if p1 in cset and p2 in cset and (m1.group(1) in HYDROPHOBIC_BULKY) and (m2.group(1) in HYDROPHOBIC_BULKY):
            if m1.group(3) == "A" and m2.group(3) == "A":
                cat = "Double_Core_Bulky_to_Ala"
            elif m1.group(3) in "LIVFM" and m2.group(3) in "LIVFM":
                cat = "Double_Core_Bulky_to_LIVFM"
            else:
                continue
            double_records.append({
                "pdb_file": row.pdb_file,
                "fold_class": row.fold_class,
                "cat": cat,
                "dG_ML": row.dG_ML_num,
                "ddG_ML": row.ddG_ML_num,
            })

    # Also check Dataset 3 background WTs that ARE single Core Bulky->Ala (e.g. `1A0N.pdb_V55A`) + 2nd Core Bulky->Ala!
    ds3_singles = singles[singles["WT_name"].str.contains(r"\.pdb_[A-Z]\d+A$", regex=True, na=False)].copy()
    wt_dgs = (
        df[(df["mut_type"] == "wt") & df["dG_ML_num"].notna()]
        .groupby("pdb_file")["dG_ML_num"]
        .median()
        .to_dict()
    )
    for row in ds3_singles[["pdb_file", "WT_name", "fold_class", "mut_type", "dG_ML_num"]].itertuples(index=False):
        bg_match = re.search(r"\.pdb_([A-Z])(\d+)A$", row.WT_name)
        m2 = re.match(r"^([A-Z])(\d+)([A-Z])$", str(row.mut_type))
        if not (bg_match and m2):
            continue
        p1, p2 = int(bg_match.group(2)) - 1, int(m2.group(2)) - 1
        cset = core_pos_map.get(row.pdb_file, set())
        if p1 in cset and p2 in cset and (bg_match.group(1) in HYDROPHOBIC_BULKY) and (m2.group(1) in HYDROPHOBIC_BULKY):
            if m2.group(3) == "A":
                wt_dg = wt_dgs.get(row.pdb_file, np.nan)
                double_records.append({
                    "pdb_file": row.pdb_file,
                    "fold_class": row.fold_class,
                    "cat": "Double_Core_Bulky_to_Ala",
                    "dG_ML": row.dG_ML_num,
                    "ddG_ML": row.dG_ML_num - wt_dg if not np.isnan(wt_dg) else np.nan,
                })

    double_df = pd.DataFrame(double_records)
    double_summary = []
    if not double_df.empty:
        double_summary = (
            double_df.groupby("cat")
            .agg(
                n=("dG_ML", "count"),
                mean_ddG=("ddG_ML", "mean"),
                median_ddG=("ddG_ML", "median"),
                mean_final_dG=("dG_ML", "mean"),
                frac_unfolded_or_molten_dG_lt_1_5=("dG_ML", lambda s: float((s < 1.5).mean())),
                frac_marginal_dG_lt_2_0=("dG_ML", lambda s: float((s < 2.0).mean())),
            )
            .reset_index()
            .to_dict(orient="records")
        )

    # 6. Check Amino Acid Enrichment in Experimentally Most-Stable vs Unstable Core Variants
    summary = {
        "total_rows": total_raw_rows,
        "valid_dG_ML_rows": int(valid_dg.count()),
        "unique_WT_names": len(unique_wts),
        "unique_base_backbones": len(unique_base_pdbs),
        "unique_WT_clusters": int(df["WT_cluster"].nunique()),
        "top10_WT_clusters_row_share": round(top10_cluster_share, 4),
        "mut_category_counts": mut_counts,
        "dG_ceiling_ge_4_8_frac": round(ceiling_frac, 4),
        "dG_floor_le_0_5_frac": round(floor_frac, 4),
        "scaffold_origin_counts": scaff_df["origin"].value_counts().to_dict(),
        "scaffold_fold_class_counts": scaff_df["fold_class"].value_counts().to_dict(),
        "length_quantiles": scaff_df["length"].quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict(),
        "mean_core_residues_sasa_lt_10pct": round(float(scaff_df["n_core_sasa"].mean()), 2),
        "median_core_residues_sasa_lt_10pct": float(scaff_df["n_core_sasa"].median()),
        "mean_frac_core_sasa": round(float(scaff_df["frac_core_sasa"].mean()), 4),
        "wt_core_ala_frac_by_fold": scaff_df.groupby("fold_class")["wt_core_ala_frac"].mean().round(4).to_dict(),
        "wt_core_bulky_frac_by_fold": scaff_df.groupby("fold_class")["wt_core_bulky_frac"].mean().round(4).to_dict(),
        "mean_core_cb10_by_length_bin": (
            all_res_df[all_res_df["rsasa"] < 0.10]
            .groupby(pd.cut(all_res_df[all_res_df["rsasa"] < 0.10]["length"], [30, 48, 60, 80]), observed=False)["cb_neighbors_10A"]
            .agg(["count", "mean", "median"])
            .reset_index()
            .astype(str)
            .to_dict(orient="records")
        ),
        "cb10_vs_rsasa10_calibration": thresh_stats,
        "double_core_mutation_summary": double_summary,
    }

    with (OUT_DIR / "step3_audit_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("=== STEP 3 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== PROTEASE BIAS (deltaG_trypsin - deltaG_chymotrypsin) ===")
    print(protease_bias.to_string(index=False))
    print("\n=== CORE BULKY -> X THERMODYNAMICS ===")
    print(core_swap_summary.to_string(index=False))


if __name__ == "__main__":
    main()
