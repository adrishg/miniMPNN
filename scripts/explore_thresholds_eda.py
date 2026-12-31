#!/usr/bin/env python3
"""
Exploratory Data Analysis (EDA) for MiniMPNN core-pairing datasets & thresholds.

Lets you inspect:
1. Dataset provenance (Natural PDB vs Rocklin Rosetta 2017 vs TrRosetta 2020 — all 0% MPNN).
2. Sensitivity to rSASA core burial threshold, |ddG| margin threshold, and winner dG folding threshold.
3. Cavity (Bulky > Ala) vs tight-groove clash (Ala > Bulky) balance inside the core.

Usage:
    python scripts/explore_thresholds_eda.py --rsasa 0.10 --ddg 1.0 --dg-win 2.0
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


BULKY = {"I", "V", "L", "F", "Y", "W", "M"}


def classify_origin(pdb_or_wt: str) -> str:
    s = str(pdb_or_wt).replace("|", ":")
    if any(s.startswith(p) for p in ("HHH_", "HEEH_", "EEHEE_", "EHEE_")):
        return "Rosetta_2017_Rocklin (0% MPNN)"
    if any(s.startswith(p) for p in ("EA:", "GG:", "XX:", "OB:", "TrROS")) or "TrROS" in s:
        return "TrRosetta_2020 (0% MPNN)"
    if s.startswith("v2_"):
        return "Rosetta_Redesign_v2 (0% MPNN)"
    return "Natural_PDB_Pfam (0% MPNN)"


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA of Tsuboyama core-only pairing thresholds.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/v0_2_original/single_mutants_with_burial.csv"),
        help="Path to single_mutants_with_burial.csv",
    )
    parser.add_argument("--rsasa", type=float, default=0.10, help="Max rSASA cutoff for core positions")
    parser.add_argument("--ddg", type=float, default=1.00, help="Min |ddG| (kcal/mol) for winner/loser pairs")
    parser.add_argument("--dg-win", type=float, default=2.00, help="Min absolute folding dG (kcal/mol) of winner")
    args = parser.parse_args()

    df = pd.read_csv(args.csv, low_memory=False)
    df = df.dropna(subset=["rsasa", "ddG_ML_num", "dG_ML_num", "from_aa", "to_aa"]).copy()
    df["origin_group"] = df["pdb_file"].fillna(df["WT_name"]).map(classify_origin)
    df["wt_dG_num"] = df["dG_ML_num"] - df["ddG_ML_num"]
    df["dG_winner"] = df[["dG_ML_num", "wt_dG_num"]].max(axis=1)

    core = df[df["rsasa"] < args.rsasa].copy()
    paired = core[(core["ddG_ML_num"].abs() >= args.ddg) & (core["dG_winner"] >= args.dg_win)].copy()

    print(f"=== EDA Summary (rSASA < {args.rsasa:.2f}, |ddG| >= {args.ddg:.2f}, dG_win >= {args.dg_win:.2f}) ===")
    print(f"Total single mutants w/ 3D SASA : {len(df):,}")
    print(f"Core mutants (rSASA cutoff)     : {len(core):,} ({100*len(core)/max(1,len(df)):.1f}%)")
    print(f"Clean folded core pairs         : {len(paired):,} ({100*len(paired)/max(1,len(core)):.1f}% of core)\n")

    rows = []
    for origin, g in core.groupby("origin_group"):
        gp = paired[paired["origin_group"] == origin]
        b2a = g[(g["from_aa"].isin(BULKY)) & (g["to_aa"] == "A")]["ddG_ML_num"]
        a2b = g[(g["from_aa"] == "A") & (g["to_aa"].isin(BULKY))]["ddG_ML_num"]
        cav = gp[
            ((gp["from_aa"] == "A") & (gp["to_aa"].isin(BULKY)) & (gp["ddG_ML_num"] >= args.ddg))
            | ((gp["from_aa"].isin(BULKY)) & (gp["to_aa"] == "A") & (gp["ddG_ML_num"] <= -args.ddg))
        ]
        grv = gp[
            ((gp["from_aa"] == "A") & (gp["to_aa"].isin(BULKY)) & (gp["ddG_ML_num"] <= -args.ddg))
            | ((gp["from_aa"].isin(BULKY)) & (gp["to_aa"] == "A") & (gp["ddG_ML_num"] >= args.ddg))
        ]
        rows.append(
            {
                "origin_group": origin,
                "n_scaffolds": g["WT_name"].nunique(),
                "core_muts": len(g),
                "clean_pairs": len(gp),
                "med_Bulky2Ala": round(float(b2a.median()), 2) if len(b2a) else float("nan"),
                "med_Ala2Bulky": round(float(a2b.median()), 2) if len(a2b) else float("nan"),
                "cavity_BulkyWins": len(cav),
                "groove_AlaWins": len(grv),
            }
        )
    summary_df = pd.DataFrame(rows).sort_values("core_muts", ascending=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
