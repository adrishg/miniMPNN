#!/usr/bin/env python3
"""Aggregate and statistically evaluate paired Wave 1 Hive pilot designs across all arms.

Reads `wave1_designs.json` outputs produced by `scripts/run_hive_wave1_pilot.py`, verifies
100% exterior sequence conservation against `Arm 1 (Pass-1 Base)`, computes core amino-acid
composition, volume metrics (`Ala%`, `Ile+Val%`, `Leu%`, `Arom%`, `Cys%`, mean core volume),
and per-arm sequence deduplication statistics, optionally merges Boltz-2 (`--boltz-csv`) and
FoldX (`--foldx-csv`: `foldx_total_energy`, `foldx_vdw_clash`, `foldx_interaction_dg`) tables,
and runs BOTH per-trajectory and backbone-averaged (`N_backbones`) paired Wilcoxon signed-rank
tests for head-to-head arm comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1,
    "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7,
    "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

DEFAULT_COMPARISONS = [
    ("arm8_minimpnn_v0_2", "arm2_base_2pass"),
    ("arm8_minimpnn_v0_2", "arm2b_heuristic_ala_pen"),
    ("arm8_minimpnn_v0_2", "arm8_ablation_v0_3"),
    ("arm10_bb_breathe_minimpnn_v0_2", "arm9_bb_breathe_base"),
    ("arm10_bb_breathe_minimpnn_v0_2", "arm8_minimpnn_v0_2"),
    ("arm9_bb_breathe_base", "arm2_base_2pass"),
]


def _extract_core_local_indices(
    seq_len: int,
    traj: dict[str, object],
    pdb_path: Path | None = None,
) -> list[int]:
    """Use saved `binder_core_local_indices` first; fall back to Bio.PDB residue alignment if absent."""
    saved = traj.get("binder_core_local_indices")
    if isinstance(saved, list) and saved:
        return [int(i) for i in saved if 0 <= int(i) < seq_len]

    safe_core_residues = list(traj.get("safe_core_residues", []))
    if pdb_path is not None and pdb_path.exists() and safe_core_residues:
        from Bio.PDB import PDBParser

        struct = PDBParser(QUIET=True).get_structure(pdb_path.stem, str(pdb_path))
        model = next(struct.get_models())
        chain_id = safe_core_residues[0][0]
        enc = [
            f"{chain_id}{r.id[1]}{r.id[2].strip()}"
            for r in model[chain_id].get_residues()
            if r.id[0] == " " and r.has_id("N") and r.has_id("CA") and r.has_id("C")
        ]
        if len(enc) == seq_len:
            enc_map = {e: idx for idx, e in enumerate(enc)}
            return [enc_map[r] for r in safe_core_residues if r in enc_map]

    out = []
    for res_id in safe_core_residues:
        digits = "".join(ch for ch in res_id[1:] if ch.isdigit())
        if digits:
            idx0 = int(digits) - 1
            if 0 <= idx0 < seq_len:
                out.append(idx0)
    return out


def _core_metrics(seq: str, core_idx: list[int], pass1_seq: str) -> dict[str, float]:
    if not core_idx:
        raise ValueError("Empty core_idx encountered during Wave 1 scoring")
    n_core = len(core_idx)
    core_aas = [seq[i] for i in core_idx]
    core_set = set(core_idx)
    ext_mismatches = sum(1 for i in range(len(seq)) if i not in core_set and seq[i] != pass1_seq[i])
    core_muts = sum(1 for i in core_idx if seq[i] != pass1_seq[i])
    return {
        "n_core": n_core,
        "exterior_mismatches": ext_mismatches,
        "core_mutations_vs_pass1": core_muts,
        "core_ala_pct": round(100.0 * sum(a == "A" for a in core_aas) / n_core, 2),
        "core_iv_pct": round(100.0 * sum(a in "IV" for a in core_aas) / n_core, 2),
        "core_leu_pct": round(100.0 * sum(a == "L" for a in core_aas) / n_core, 2),
        "core_arom_pct": round(100.0 * sum(a in "FYW" for a in core_aas) / n_core, 2),
        "core_cys_pct": round(100.0 * sum(a == "C" for a in core_aas) / n_core, 2),
        "core_mean_vol_A3": round(float(np.mean([AA_VOL.get(a, 130.0) for a in core_aas])), 2),
    }


def collect_wave1_rows(
    wave1_root: Path,
    backbone_root: Path | None = None,
    boltz_csv: Path | None = None,
    foldx_csv: Path | None = None,
    cohort_name: str | None = None,
) -> pd.DataFrame:
    design_files = sorted(wave1_root.rglob("wave1_designs.json"))
    if not design_files:
        raise FileNotFoundError(f"No wave1_designs.json files found under {wave1_root}")

    rows = []
    for df_path in design_files:
        data = json.loads(df_path.read_text())
        stem = data["backbone"]
        if cohort_name:
            cohort = cohort_name
        elif df_path.parent.parent != wave1_root:
            cohort = df_path.parent.parent.name
        else:
            cohort = wave1_root.name

        arms = data["arms"]
        p1_list = arms["arm1_base_1pass"]
        bb_pdb = None
        if backbone_root is not None:
            cand1 = backbone_root / cohort / f"{stem}.pdb"
            cand2 = backbone_root / f"{stem}.pdb"
            bb_pdb = cand1 if cand1.exists() else (cand2 if cand2.exists() else None)

        trajectories = data["trajectories"]
        symmetric_p1 = len(p1_list) == len(trajectories)
        for traj_pos, traj in enumerate(trajectories):
            s_idx = int(traj["trajectory"])
            p1_seq = p1_list[traj_pos] if symmetric_p1 else p1_list[s_idx]
            core_idx = _extract_core_local_indices(len(p1_seq), traj, pdb_path=bb_pdb)
            for arm_name, seqs in arms.items():
                seq = p1_seq if arm_name == "arm1_base_1pass" else seqs[traj_pos]
                m = _core_metrics(seq, core_idx, p1_seq)
                if m["exterior_mismatches"] != 0:
                    raise RuntimeError(
                        f"Exterior conservation violated for {cohort}/{stem} traj={s_idx} arm={arm_name}: {m['exterior_mismatches']} mismatches"
                    )
                rows.append(
                    {
                        "cohort": cohort,
                        "backbone": stem,
                        "trajectory": s_idx,
                        "design_id": f"{cohort}__{stem}__t{s_idx}__{arm_name}",
                        "arm": arm_name,
                        "binder_length": len(seq),
                        "sequence": seq,
                        **m,
                    }
                )

    df = pd.DataFrame(rows)
    if boltz_csv is not None:
        if not boltz_csv.exists():
            raise FileNotFoundError(f"--boltz-csv not found: {boltz_csv}")
        bdf = pd.read_csv(boltz_csv)
        key = ["design_id"] if "design_id" in bdf.columns else ["cohort", "backbone", "trajectory", "arm"]
        bdf = bdf.drop_duplicates(subset=key, keep="first")
        df = df.merge(bdf, on=key, how="left", suffixes=("", "_boltz"))

    if foldx_csv is not None:
        if not foldx_csv.exists():
            raise FileNotFoundError(f"--foldx-csv not found: {foldx_csv}")
        fdf = pd.read_csv(foldx_csv)
        key = ["design_id"] if "design_id" in fdf.columns else ["cohort", "backbone", "trajectory", "arm"]
        fdf = fdf.drop_duplicates(subset=key, keep="first")
        df = df.merge(fdf, on=key, how="left", suffixes=("", "_foldx"))

    return df


def _paired_wilcoxon_block(da: pd.DataFrame, db: pd.DataFrame, metric_cols: list[str]) -> dict[str, object]:
    common = da.index.intersection(db.index)
    out: dict[str, object] = {}
    for col in metric_cols:
        va = da.loc[common, col].astype(float)
        vb = db.loc[common, col].astype(float)
        valid = va.notna() & vb.notna()
        n_valid = int(valid.sum())
        if n_valid < 2:
            continue
        diffs = (va[valid] - vb[valid]).to_numpy()
        n_nonzero = int(np.sum(~np.isclose(diffs, 0.0)))
        if n_nonzero == 0:
            pval = 1.0
        else:
            pval = float(stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        out[col] = {
            "n_valid": n_valid,
            "n_nonzero": n_nonzero,
            "mean_a": round(float(va[valid].mean()), 4),
            "mean_b": round(float(vb[valid].mean()), 4),
            "mean_delta_a_minus_b": round(float(diffs.mean()), 4),
            "median_delta_a_minus_b": round(float(np.median(diffs)), 4),
            "wilcoxon_p": float(f"{pval:.3e}"),
        }
    return out


def summarize_paired_stats(df: pd.DataFrame) -> dict[str, object]:
    metric_cols = [
        c
        for c in (
            "core_ala_pct",
            "core_iv_pct",
            "core_leu_pct",
            "core_arom_pct",
            "core_cys_pct",
            "core_mean_vol_A3",
            "boltz_plddt",
            "boltz_ptm",
            "boltz_iptm",
            "boltz_scrmsd",
            "foldx_total_energy",
            "foldx_vdw_clash",
            "foldx_interaction_dg",
        )
        if c in df.columns
    ]

    arm_means = {}
    for arm, grp in df.groupby("arm"):
        n_uniq = int(grp["sequence"].nunique())
        arm_means[str(arm)] = {
            "n_designs": int(len(grp)),
            "n_unique_sequences": n_uniq,
            "unique_pct": round(100.0 * n_uniq / max(len(grp), 1), 2),
            **{c: round(float(grp[c].mean()), 4) for c in metric_cols if grp[c].notna().any()},
        }

    # Backbone-averaged table (avoids trajectory pseudoreplication)
    bb_df = df.groupby(["cohort", "backbone", "arm"], as_index=False)[metric_cols].mean(numeric_only=True)

    paired_tests = []
    available_arms = set(df["arm"].unique())
    for arm_a, arm_b in DEFAULT_COMPARISONS:
        if arm_a not in available_arms or arm_b not in available_arms:
            continue
        da_t = df[df["arm"] == arm_a].set_index(["cohort", "backbone", "trajectory"])
        db_t = df[df["arm"] == arm_b].set_index(["cohort", "backbone", "trajectory"])
        da_b = bb_df[bb_df["arm"] == arm_a].set_index(["cohort", "backbone"])
        db_b = bb_df[bb_df["arm"] == arm_b].set_index(["cohort", "backbone"])
        paired_tests.append(
            {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "n_paired_trajectories": int(len(da_t.index.intersection(db_t.index))),
                "n_paired_backbones": int(len(da_b.index.intersection(db_b.index))),
                "per_trajectory_metrics": _paired_wilcoxon_block(da_t, db_t, metric_cols),
                "backbone_averaged_metrics": _paired_wilcoxon_block(da_b, db_b, metric_cols),
            }
        )

    return {
        "n_total_rows": int(len(df)),
        "n_backbones": int(df[["cohort", "backbone"]].drop_duplicates().shape[0]),
        "cohorts": sorted(df["cohort"].unique().tolist()),
        "arm_means": arm_means,
        "paired_wilcoxon_comparisons": paired_tests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave1-root", type=Path, required=True, help="Root directory containing wave1_designs.json files")
    parser.add_argument("--cohort-name", type=str, default=None, help="Explicit cohort name when scoring a single-cohort directory")
    parser.add_argument("--backbone-root", type=Path, default=None, help="Optional root directory of input backbone PDBs")
    parser.add_argument("--boltz-csv", type=Path, default=None, help="Optional Boltz-2 metrics CSV keyed by design_id")
    parser.add_argument("--foldx-csv", type=Path, default=None, help="Optional FoldX metrics CSV keyed by design_id")
    parser.add_argument("--deduplicate-arms", action="store_true", help="Drop duplicate sequences within each (cohort, arm) before summarizing")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    df = collect_wave1_rows(args.wave1_root, args.backbone_root, args.boltz_csv, args.foldx_csv, cohort_name=args.cohort_name)
    if args.deduplicate_arms:
        before = len(df)
        df = df.drop_duplicates(subset=["cohort", "arm", "sequence"], keep="first").reset_index(drop=True)
        print(f"[DEDUP] Kept {len(df)} / {before} unique (cohort, arm, sequence) rows")

    summary = summarize_paired_stats(df)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "wave1_paired_designs.csv"
    json_out = args.out_dir / "wave1_summary_stats.json"
    df.to_csv(csv_out, index=False)
    json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[OK] Scored {len(df)} designs across {summary['n_backbones']} backbones -> {csv_out}")
    print(json.dumps(summary["arm_means"], indent=2))


if __name__ == "__main__":
    main()
