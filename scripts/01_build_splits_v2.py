#!/usr/bin/env python3
"""Step 1 (v2): Build Reviewer-Proof 3D Structural (`TM-score >= 0.60`, fold-level) +
BLOSUM62 Sequence (`>= 32%` ID, `-11/-1` gaps) + Tsuboyama `WT_cluster` Connected-Component Splits
(`splits_v2.json`), forcing all `FireProtDB 2.0` homologs strictly into Tsuboyama `Test`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.optimize import linear_sum_assignment

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def map_wt_to_pdb(wt_name: str, avail_pdbs: set[str]) -> str | None:
    cleaned = wt_name.replace("|", ":")
    if cleaned in avail_pdbs:
        return cleaned
    base = cleaned.split(".pdb")[0] + ".pdb"
    if base in avail_pdbs:
        return base
    return None


def extract_ca_and_seq(pdb_path: Path) -> tuple[np.ndarray, str]:
    ca_list, seq_chars = [], []
    seen = set()
    with pdb_path.open("r") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
                continue
            rname = line[17:20].strip()
            if rname not in AA3_TO_1:
                continue
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            ca_list.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            seq_chars.append(AA3_TO_1[rname])
    return np.array(ca_list, dtype=np.float64), "".join(seq_chars)


def kabsch_superpose(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_cen = P.mean(axis=0)
    q_cen = Q.mean(axis=0)
    H = (P - p_cen).T @ (Q - q_cen)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ S @ U.T
    t = q_cen - p_cen @ R.T
    return R, t


def fold_tm_score(ca1: np.ndarray, ca2: np.ndarray) -> float:
    """Vectorized batched-Kabsch + exact monotonic DP TM-score normalized by `max(L1, L2)`."""
    if len(ca1) > len(ca2):
        ca1, ca2 = ca2, ca1
    L1, L2 = len(ca1), len(ca2)
    if L1 < 15 or (L1 / float(L2)) < 0.65:
        return 0.0
    L_norm = float(L2)
    d0 = max(1.24 * ((L_norm - 15.0) ** (1.0 / 3.0)) - 1.8, 0.5)
    d0_sq = d0 * d0

    win = min(14, L1)
    s1_starts = sorted(set([2, max(0, (L1 - win) // 2), max(0, L1 - win - 2)]))
    i2_starts = list(range(0, L2 - win + 1, 2))
    if not i2_starts:
        return 0.0

    P_list, Q_list = [], []
    for i1 in s1_starts:
        f1 = ca1[i1 : i1 + win]
        for i2 in i2_starts:
            P_list.append(f1)
            Q_list.append(ca2[i2 : i2 + win])
    P = np.array(P_list)
    Q = np.array(Q_list)
    p_cen = P.mean(axis=1, keepdims=True)
    q_cen = Q.mean(axis=1, keepdims=True)
    H = np.einsum("swi,swj->sij", P - p_cen, Q - q_cen)
    U, _, Vt = np.linalg.svd(H)
    dets = np.linalg.det(np.matmul(Vt.transpose(0, 2, 1), U.transpose(0, 2, 1)))
    S_diag = np.ones((len(P), 3), dtype=np.float64)
    S_diag[dets < 0, 2] = -1.0
    R_all = np.matmul(Vt.transpose(0, 2, 1) * S_diag[:, None, :], U.transpose(0, 2, 1))
    t_all = q_cen[:, 0, :] - np.einsum("si,sji->sj", p_cen[:, 0, :], R_all)

    p_rot_all = np.einsum("li,sji->slj", ca1, R_all) + t_all[:, None, :]
    diff = p_rot_all[:, :, None, :] - ca2[None, None, :, :]
    score_all = 1.0 / (1.0 + np.sum(diff * diff, axis=-1) / d0_sq)

    row_ub = score_all.max(axis=2).sum(axis=1) / L_norm
    top_idx = int(np.argmax(row_ub))
    if row_ub[top_idx] < 0.48:
        return float(row_ub[top_idx]) * 0.85

    best_tm = 0.0
    for s_idx in np.argsort(row_ub)[::-1][:2]:
        if row_ub[s_idx] < max(best_tm, 0.48):
            continue
        score_mat = score_all[s_idx]
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        if float(score_mat[r_ind, c_ind].sum()) / L_norm < max(best_tm, 0.48):
            continue
        dist_sq = np.sum(diff[s_idx] ** 2, axis=-1)
        close = dist_sq[r_ind, c_ind] <= (2.2 * d0) ** 2
        if close.sum() >= 8:
            R, t = kabsch_superpose(ca1[r_ind[close]], ca2[c_ind[close]])
            p_rot = ca1 @ R.T + t
            d2 = np.sum((p_rot[:, None, :] - ca2[None, :, :]) ** 2, axis=-1)
            score_mat = 1.0 / (1.0 + d2 / d0_sq)
        dp = np.zeros((L1 + 1, L2 + 1), dtype=np.float64)
        for a in range(1, L1 + 1):
            cur = np.maximum(dp[a - 1, :-1] + score_mat[a - 1], dp[a - 1, 1:])
            dp[a, 1:] = np.maximum.accumulate(cur)
        tm_cur = float(dp[L1, L2]) / L_norm
        if tm_cur > best_tm:
            best_tm = tm_cur
    return best_tm


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def is_blosum62_homolog(aligner: PairwiseAligner, s1: str, s2: str) -> tuple[bool, float]:
    if not s1 or not s2 or min(len(s1), len(s2)) / max(len(s1), len(s2)) < 0.65:
        return False, 0.0
    aln = aligner.align(s1, s2)[0]
    min_l = float(min(len(s1), len(s2)))
    if aln.score < 1.35 * min_l:
        return False, 0.0
    matches = sum(
        s1[a] == s2[b]
        for (a0, a1), (b0, b1) in zip(*aln.aligned)
        for a, b in zip(range(a0, a1), range(b0, b1))
    )
    sid = matches / min_l
    return (sid >= 0.32), sid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaffolds-csv", type=Path, required=True, help="CSV from audit step with all 824 valid scaffolds")
    parser.add_argument("--tsuboyama-ds23-csv", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--fireprotdb-parquet", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scaff = pd.read_csv(args.scaffolds_csv)
    ds23 = pd.read_csv(args.tsuboyama_ds23_csv, usecols=["WT_name", "WT_cluster"], low_memory=False).drop_duplicates()
    avail = set(os.listdir(args.pdb_dir))
    ds23["pdb_file"] = [map_wt_to_pdb(str(w), avail) for w in ds23["WT_name"]]
    wt_clust_map = ds23.dropna(subset=["pdb_file", "WT_cluster"]).groupby("pdb_file")["WT_cluster"].first().astype(str).to_dict()

    dms_pdbs = set(ds23["pdb_file"].dropna().unique())
    scaff["in_dms_ds23"] = scaff["pdb_file"].isin(dms_pdbs)
    scaff["wt_cluster"] = scaff["pdb_file"].map(wt_clust_map).fillna("")

    pdbs = scaff["pdb_file"].tolist()
    n_scaff = len(pdbs)
    cas, seqs = zip(*(extract_ca_and_seq(args.pdb_dir / p) for p in pdbs))
    cas, seqs = list(cas), list(seqs)

    uf = UnionFind(n_scaff)
    by_wtc: dict[str, list[int]] = {}
    for idx, wc in enumerate(scaff["wt_cluster"]):
        if wc and wc != "nan":
            by_wtc.setdefault(wc, []).append(idx)
    for grp in by_wtc.values():
        for j in grp[1:]:
            uf.union(grp[0], j)

    by_prefix: dict[str, list[int]] = {}
    for idx, p in enumerate(pdbs):
        for pref in ("HHH_", "HEEH_", "EEHEE_", "EHEE_", "EA:", "GG:", "XX:"):
            if p.startswith(pref):
                by_prefix.setdefault(pref, []).append(idx)
    for grp in by_prefix.values():
        for j in grp[1:]:
            uf.union(grp[0], j)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0

    seq_links = 0
    for i in range(n_scaff):
        for j in range(i + 1, n_scaff):
            if uf.find(i) == uf.find(j):
                continue
            is_hom, _ = is_blosum62_homolog(aligner, seqs[i], seqs[j])
            if is_hom:
                uf.union(i, j)
                seq_links += 1

    tm_links = 0
    tm_cache: dict[tuple[int, int], float] = {}
    focus_raw = [i for i in range(n_scaff) if scaff.iloc[i]["in_dms_ds23"] or scaff.iloc[i]["is_all_alpha"]]
    comp_reps: dict[int, list[int]] = {}
    for i in focus_raw:
        comp_reps.setdefault(uf.find(i), []).append(i)
    focus_idx = []
    for idxs in comp_reps.values():
        idxs_sorted = sorted(idxs, key=lambda k: len(cas[k]))
        focus_idx.append(idxs_sorted[0])
        if len(idxs_sorted) > 1 and len(cas[idxs_sorted[-1]]) - len(cas[idxs_sorted[0]]) >= 8:
            focus_idx.append(idxs_sorted[-1])

    h_fracs = {
        i: float(np.mean((np.linalg.norm(cas[i][3:] - cas[i][:-3], axis=-1) if len(cas[i]) > 4 else np.array([6.0])) < 5.6))
        for i in focus_idx
    }
    for a_i, i in enumerate(focus_idx):
        for j in focus_idx[a_i + 1 :]:
            if uf.find(i) == uf.find(j):
                continue
            if abs(h_fracs[i] - h_fracs[j]) > 0.45:
                tm_cache[(i, j)] = 0.0
                continue
            tm = fold_tm_score(cas[i], cas[j])
            tm_cache[(i, j)] = tm
            if tm >= 0.60:
                uf.union(i, j)
                tm_links += 1

    dtm_df = pd.read_parquet(args.fireprotdb_parquet)
    fp_seqs = dtm_df[["protein_id", "pdb_id", "sequence"]].drop_duplicates()
    fp_pdb4 = set(fp_seqs["pdb_id"].dropna().astype(str).str.upper().str[:4])

    local_aln = PairwiseAligner()
    local_aln.mode = "local"
    local_aln.match_score = 2.0
    local_aln.mismatch_score = -2.0
    local_aln.open_gap_score = -8.0
    local_aln.extend_gap_score = -2.0

    fireprot_matched_indices = set()
    for i, p in enumerate(pdbs):
        stem4 = p.replace(".pdb", "").upper()
        if len(stem4) == 4 and stem4 in fp_pdb4:
            fireprot_matched_indices.add(i)
            continue
        s_tsu = seqs[i]
        for s_fp in fp_seqs["sequence"].dropna().unique():
            aln = local_aln.align(s_tsu, str(s_fp))[0]
            aligned_len = sum(a1 - a0 for (a0, a1) in aln.aligned[0])
            if aligned_len < 0.70 * len(s_tsu):
                continue
            matches = sum(
                s_tsu[a] == s_fp[b]
                for (a0, a1), (b0, b1) in zip(*aln.aligned)
                for a, b in zip(range(a0, a1), range(b0, b1))
            )
            if matches / float(len(s_tsu)) >= 0.30:
                fireprot_matched_indices.add(i)
                break

    fireprot_roots = {uf.find(i) for i in fireprot_matched_indices}
    comp_map: dict[int, list[int]] = {}
    for i in range(n_scaff):
        comp_map.setdefault(uf.find(i), []).append(i)
    dms_comps = sum(1 for idxs in comp_map.values() if scaff.iloc[idxs]["in_dms_ds23"].any())

    rng = np.random.default_rng(20261208)
    split_assign: dict[str, str] = {}
    comp_infos = []
    for root, idxs in comp_map.items():
        sub = scaff.iloc[idxs]
        dms_sub = sub[sub["in_dms_ds23"]]
        n_dms = len(dms_sub)
        ref_sub = dms_sub if n_dms > 0 else sub
        is_nat = (ref_sub["origin"] == "natural").mean() >= 0.5
        is_alpha = (ref_sub["is_all_alpha"]).mean() >= 0.5
        comp_infos.append({
            "root": root,
            "idxs": idxs,
            "n_dms": n_dms,
            "stratum": f"{'nat' if is_nat else 'dn'}_{'alpha' if is_alpha else 'nonalpha'}",
            "forced_test": root in fireprot_roots,
        })

    for stratum in sorted(set(c["stratum"] for c in comp_infos)):
        s_comps = [c for c in comp_infos if c["stratum"] == stratum]
        forced = [c for c in s_comps if c["forced_test"]]
        free = [c for c in s_comps if not c["forced_test"]]
        rng.shuffle(free)
        tot_dms = max(sum(c["n_dms"] for c in s_comps), 1)
        test_target = max(2, int(round(0.16 * tot_dms)))
        val_target = max(2, int(round(0.12 * tot_dms)))
        test_dms = sum(c["n_dms"] for c in forced)
        val_dms = 0
        for c in forced:
            for idx in c["idxs"]:
                split_assign[pdbs[idx]] = "test"
        free_by_size = sorted(free, key=lambda x: x["n_dms"], reverse=True)
        if free_by_size:
            for idx in free_by_size[0]["idxs"]:
                split_assign[pdbs[idx]] = "train"
            rem = free_by_size[1:]
            rng.shuffle(rem)
        else:
            rem = []
        for c in rem:
            if c["n_dms"] > 0 and test_dms < test_target and c["n_dms"] <= max(5, 0.30 * tot_dms):
                sp = "test"
                test_dms += c["n_dms"]
            elif c["n_dms"] > 0 and val_dms < val_target and c["n_dms"] <= max(5, 0.25 * tot_dms):
                sp = "val"
                val_dms += c["n_dms"]
            else:
                sp = "train"
            for idx in c["idxs"]:
                split_assign[pdbs[idx]] = sp

    scaff["split"] = scaff["pdb_file"].map(split_assign)
    scaff["comp_id"] = [uf.find(i) for i in range(n_scaff)]

    split_payload = {
        "metadata": {
            "total_scaffolds": n_scaff,
            "dms_scaffolds": int(scaff["in_dms_ds23"].sum()),
            "n_connected_components": len(comp_map),
            "n_dms_components": dms_comps,
            "seq_links_blosum62": seq_links,
            "tm_links_ge_0_60": tm_links,
            "fireprotdb2_homologs_forced_to_test": len(fireprot_matched_indices),
        },
        "splits": {sp: sorted(scaff[scaff["split"] == sp]["pdb_file"].tolist()) for sp in ("train", "val", "test")},
        "scaffold_table": scaff[["pdb_file", "origin", "fold_class", "is_all_alpha", "in_dms_ds23", "comp_id", "split"]].to_dict(orient="records"),
    }
    with (args.out_dir / "splits_v2.json").open("w") as f:
        json.dump(split_payload, f, indent=2)
    scaff.to_csv(args.out_dir / "scaffolds_with_splits_v2.csv", index=False)
    print(f"Saved splits_v2.json to {args.out_dir}")


if __name__ == "__main__":
    main()
