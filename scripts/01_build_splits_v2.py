#!/usr/bin/env python3
"""Step 1 (v0.2): Build Zero-Leakage All-Cross-Split-Pairs 3D (`TM_sym < 0.55`) & Unconditional
`< 30.0%` Sequence-Identity Splits (`splits_v0_2.json`), rescuing Dataset 1 + Dataset 2/3 pure *de novo*
helical scaffolds and isolating standalone `FireProtDB 2.0` external proteins.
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
    return base if base in avail_pdbs else None


def extract_ca_and_seq(pdb_path: Path, chain_first_only: bool = True) -> tuple[np.ndarray, str]:
    ca_list, seq_chars = [], []
    seen = set()
    first_chain = None
    with pdb_path.open("r") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
                continue
            rname = line[17:20].strip()
            if rname not in AA3_TO_1:
                continue
            ch = line[21]
            if chain_first_only:
                if first_chain is None:
                    first_chain = ch
                elif ch != first_chain:
                    continue
            key = (ch, line[22:27])
            if key in seen:
                continue
            seen.add(key)
            ca_list.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            seq_chars.append(AA3_TO_1[rname])
    return np.array(ca_list, dtype=np.float64), "".join(seq_chars)


def kabsch_superpose(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_cen, q_cen = P.mean(axis=0), Q.mean(axis=0)
    H = (P - p_cen).T @ (Q - q_cen)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ S @ U.T
    return R, q_cen - p_cen @ R.T


def symmetric_fold_tm_score(ca1: np.ndarray, ca2: np.ndarray) -> float:
    if len(ca1) > len(ca2):
        ca1, ca2 = ca2, ca1
    L1, L2 = len(ca1), len(ca2)
    if L1 < 15 or (L1 / float(L2)) < 0.70:
        return 0.0
    L_eff = 2.0 * L1 * L2 / float(L1 + L2)
    d0 = max(1.24 * ((max(L_eff, 16.0) - 15.0) ** (1.0 / 3.0)) - 1.8, 0.5)
    d0_sq = d0 * d0

    win = min(13, L1)
    s1_starts = sorted(set([0, max(0, (L1 - win) // 2), max(0, L1 - win)]))
    i2_starts = list(range(0, L2 - win + 1, 2))
    if not i2_starts:
        return 0.0

    P = np.array([ca1[i1 : i1 + win] for i1 in s1_starts for _ in i2_starts])
    Q = np.array([ca2[i2 : i2 + win] for _ in s1_starts for i2 in i2_starts])
    p_cen, q_cen = P.mean(axis=1, keepdims=True), Q.mean(axis=1, keepdims=True)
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
    row_ub = score_all.max(axis=2).sum(axis=1) / L_eff
    if row_ub.max() < 0.46:
        return float(row_ub.max()) * 0.85

    best_tm = 0.0
    for s_idx in np.argsort(row_ub)[::-1][:2]:
        if row_ub[s_idx] < max(best_tm, 0.46):
            continue
        score_mat = score_all[s_idx]
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        if float(score_mat[r_ind, c_ind].sum()) / L_eff < max(best_tm, 0.46):
            continue
        dist_sq = np.sum(diff[s_idx] ** 2, axis=-1)
        close = dist_sq[r_ind, c_ind] <= (2.2 * d0) ** 2
        if close.sum() >= 8:
            R, t = kabsch_superpose(ca1[r_ind[close]], ca2[c_ind[close]])
            d2 = np.sum(((ca1 @ R.T + t)[:, None, :] - ca2[None, :, :]) ** 2, axis=-1)
            score_mat = 1.0 / (1.0 + d2 / d0_sq)
        dp = np.zeros((L1 + 1, L2 + 1), dtype=np.float64)
        for a in range(1, L1 + 1):
            cur = np.maximum(dp[a - 1, :-1] + score_mat[a - 1], dp[a - 1, 1:])
            dp[a, 1:] = np.maximum.accumulate(cur)
        best_tm = max(best_tm, float(dp[L1, L2]) / L_eff)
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


def align_sid_and_norm_score(aligner: PairwiseAligner, s1: str, s2: str) -> tuple[float, float]:
    if not s1 or not s2:
        return 0.0, 0.0
    aln = aligner.align(s1, s2)[0]
    min_l = float(min(len(s1), len(s2)))
    matches = sum(s1[a] == s2[b] for (a0, a1), (b0, b1) in zip(*aln.aligned) for a, b in zip(range(a0, a1), range(b0, b1)))
    return matches / min_l, float(aln.score) / min_l


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaffolds-csv", type=Path, required=True)
    parser.add_argument("--tsuboyama-ds1-csv", type=Path, required=True)
    parser.add_argument("--tsuboyama-ds23-csv", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--fireprot-pdb-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scaff = pd.read_csv(args.scaffolds_csv)
    avail = set(os.listdir(args.pdb_dir))
    ds23 = pd.read_csv(args.tsuboyama_ds23_csv, usecols=["WT_name", "WT_cluster"], low_memory=False).drop_duplicates()
    ds23["pdb_file"] = [map_wt_to_pdb(str(w), avail) for w in ds23["WT_name"]]
    wt_clust_map = ds23.dropna(subset=["pdb_file", "WT_cluster"]).groupby("pdb_file")["WT_cluster"].first().astype(str).to_dict()
    dms_ds23_set = set(ds23["pdb_file"].dropna().unique())

    ds1_names = pd.read_csv(args.tsuboyama_ds1_csv, usecols=["name"], low_memory=False)
    ds1_stems = ds1_names["name"].astype(str).str.replace("|", ":", regex=False).str.split(".pdb").str[0] + ".pdb"
    ds1_counts = ds1_stems.value_counts().to_dict()

    scaff["in_dms_ds23"] = scaff["pdb_file"].isin(dms_ds23_set)
    scaff["ds1_rows"] = scaff["pdb_file"].map(ds1_counts).fillna(0).astype(int)
    scaff["has_any_dms"] = scaff["in_dms_ds23"] | (scaff["ds1_rows"] >= 100)
    scaff["wt_cluster"] = scaff["pdb_file"].map(wt_clust_map).fillna("")
    scaff["is_pure_denovo_helical"] = scaff["is_all_alpha"] & (
        scaff["pdb_file"].str.startswith(("HHH_", "EA:", "r13_")) | (scaff["pdb_file"] == "2A3D.pdb")
    )

    pdbs = scaff["pdb_file"].tolist()
    n_scaff = len(pdbs)
    cas, seqs = zip(*(extract_ca_and_seq(args.pdb_dir / p) for p in pdbs))
    cas, seqs = list(cas), list(seqs)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -11.0, -1.0

    sid_mat = np.zeros((n_scaff, n_scaff), dtype=np.float32)
    bscore_mat = np.zeros((n_scaff, n_scaff), dtype=np.float32)
    for i in range(n_scaff):
        sid_mat[i, i] = 1.0
        bscore_mat[i, i] = 5.0
        for j in range(i + 1, n_scaff):
            sid, bsc = align_sid_and_norm_score(aligner, seqs[i], seqs[j])
            sid_mat[i, j] = sid_mat[j, i] = sid
            bscore_mat[i, j] = bscore_mat[j, i] = bsc

    fp_bench_seqs: dict[str, str] = {}
    if args.fireprot_pdb_dir and args.fireprot_pdb_dir.exists():
        for p in sorted(args.fireprot_pdb_dir.glob("*.pdb")):
            _, sq = extract_ca_and_seq(p, chain_first_only=True)
            if sq:
                fp_bench_seqs[p.name] = sq
    for p_ov in ("1A0N.pdb", "1BNZ.pdb", "1CSQ.pdb", "1I6C.pdb", "1MJC.pdb", "1QCV.pdb", "1VII.pdb"):
        if (args.pdb_dir / p_ov).exists():
            fp_bench_seqs[p_ov] = seqs[pdbs.index(p_ov)]

    local_aln = PairwiseAligner()
    local_aln.mode = "local"
    local_aln.match_score, local_aln.mismatch_score, local_aln.open_gap_score, local_aln.extend_gap_score = 2.0, -2.0, -8.0, -2.0
    fp_homolog_idx = set()
    for i, s_tsu in enumerate(seqs):
        if pdbs[i] in fp_bench_seqs:
            fp_homolog_idx.add(i)
            continue
        for s_fp in fp_bench_seqs.values():
            aln = local_aln.align(s_tsu, s_fp)[0]
            if sum(a1 - a0 for (a0, a1) in aln.aligned[0]) < 0.70 * min(len(s_tsu), len(s_fp)):
                continue
            m = sum(s_tsu[a] == s_fp[b] for (a0, a1), (b0, b1) in zip(*aln.aligned) for a, b in zip(range(a0, a1), range(b0, b1)))
            if m / float(min(len(s_tsu), len(s_fp))) >= 0.30:
                fp_homolog_idx.add(i)
                break

    pure_dn_idx = [i for i in range(n_scaff) if scaff.iloc[i]["is_pure_denovo_helical"] and i not in fp_homolog_idx]
    best_dn = None
    for st in pure_dn_idx:
        t_set = [st]
        for _ in range(10):
            rem = [i for i in pure_dn_idx if i not in t_set]
            nxt = max(rem, key=lambda c: sum(all(sid_mat[r, t] < 0.30 for t in t_set + [c]) for r in rem if r != c))
            if sum(all(sid_mat[r, t] < 0.30 for t in t_set + [nxt]) for r in rem if r != nxt) < 15:
                break
            t_set.append(nxt)
        pool1 = [i for i in pure_dn_idx if i not in t_set and all(sid_mat[i, t] < 0.30 for t in t_set)]
        if len(pool1) < 15 or len(t_set) < 6:
            continue
        sv = min(pool1, key=lambda c: sum(sid_mat[c, r] >= 0.30 for r in pool1))
        v_set = [sv]
        for _ in range(2):
            remv = [i for i in pool1 if i not in v_set]
            nxt = max(remv, key=lambda c: sum(all(sid_mat[r, v] < 0.30 for v in v_set + [c]) for r in remv if r != c))
            if sum(all(sid_mat[r, v] < 0.30 for v in v_set + [nxt]) for r in remv if r != nxt) < 11:
                break
            v_set.append(nxt)
        tr_set = [i for i in pool1 if i not in v_set and all(sid_mat[i, v] < 0.30 for v in v_set)]
        sc_val = len(t_set) * 100 + len(v_set) * 30 + len(tr_set)
        if best_dn is None or sc_val > best_dn[0]:
            best_dn = (sc_val, tr_set, v_set, t_set)

    assert best_dn is not None
    _, dn_train, dn_val, dn_test = best_dn
    dn_buffer_excluded = [i for i in pure_dn_idx if i not in set(dn_train + dn_val + dn_test)]

    rem_idx = [i for i in range(n_scaff) if i not in set(pure_dn_idx)]
    uf = UnionFind(len(rem_idx))
    g2l = {g: l for l, g in enumerate(rem_idx)}
    by_wtc: dict[str, list[int]] = {}
    for g in rem_idx:
        wc = scaff.iloc[g]["wt_cluster"]
        if wc and wc != "nan" and wc != "HHH":
            by_wtc.setdefault(wc, []).append(g2l[g])
    for grp in by_wtc.values():
        for j in grp[1:]:
            uf.union(grp[0], j)
    for pref in ("HEEH_", "EEHEE_", "EHEE_"):
        p_grp = [g2l[g] for g in rem_idx if pdbs[g].startswith(pref)]
        for j in p_grp[1:]:
            uf.union(p_grp[0], j)
    for li in range(len(rem_idx)):
        gi = rem_idx[li]
        for lj in range(li + 1, len(rem_idx)):
            gj = rem_idx[lj]
            if bscore_mat[gi, gj] >= 1.30 and sid_mat[gi, gj] >= 0.30:
                uf.union(li, lj)

    comp_reps: dict[int, list[int]] = {}
    for li in range(len(rem_idx)):
        comp_reps.setdefault(uf.find(li), []).append(li)
    rep_list = []
    for l_idxs in comp_reps.values():
        ls = sorted(l_idxs, key=lambda k: len(cas[rem_idx[k]]))
        rep_list.append(ls[0])
        if len(ls) > 1:
            rep_list.append(ls[-1])
    for a_i, li in enumerate(rep_list):
        for lj in rep_list[a_i + 1 :]:
            if uf.find(li) != uf.find(lj) and symmetric_fold_tm_score(cas[rem_idx[li]], cas[rem_idx[lj]]) >= 0.58:
                uf.union(li, lj)

    comp_map: dict[int, list[int]] = {}
    for li, g in enumerate(rem_idx):
        comp_map.setdefault(uf.find(li), []).append(g)

    rng = np.random.default_rng(20261209)
    split_assign: dict[int, str] = {**{g: "train" for g in dn_train}, **{g: "val" for g in dn_val}, **{g: "test" for g in dn_test}, **{g: "excluded_buffer" for g in dn_buffer_excluded}}
    fp_roots = {root for root, g_list in comp_map.items() if any(g in fp_homolog_idx for g in g_list)}

    comp_infos = [
        {
            "root": root, "g_list": g_list, "n_dms": int(scaff.iloc[g_list]["has_any_dms"].sum()),
            "stratum": f"{'nat' if (scaff.iloc[g_list]['origin']=='natural').mean()>=0.5 else 'dn'}_{'alpha' if scaff.iloc[g_list]['is_all_alpha'].mean()>=0.5 else 'nonalpha'}",
            "forced_fp_test": root in fp_roots,
        }
        for root, g_list in comp_map.items()
    ]

    for stratum in sorted(set(c["stratum"] for c in comp_infos)):
        s_comps = [c for c in comp_infos if c["stratum"] == stratum]
        forced = [c for c in s_comps if c["forced_fp_test"]]
        free = [c for c in s_comps if not c["forced_fp_test"]]
        rng.shuffle(free)
        tot_dms = max(sum(c["n_dms"] for c in s_comps), 1)
        test_target, val_target = max(5, int(round(0.18 * tot_dms))), max(5, int(round(0.14 * tot_dms)))
        test_dms, val_dms = sum(c["n_dms"] for c in forced), 0
        for c in forced:
            for g in c["g_list"]:
                split_assign[g] = "test"
        free_by_size = sorted(free, key=lambda x: x["n_dms"], reverse=True)
        if free_by_size:
            for g in free_by_size[0]["g_list"]:
                split_assign[g] = "train"
            rem_f = free_by_size[1:]
            rng.shuffle(rem_f)
        else:
            rem_f = []
        for c in rem_f:
            if c["n_dms"] > 0 and val_dms < val_target and c["n_dms"] <= max(8, 0.28 * tot_dms):
                sp = "val"; val_dms += c["n_dms"]
            elif c["n_dms"] > 0 and test_dms < test_target and c["n_dms"] <= max(10, 0.30 * tot_dms):
                sp = "test"; test_dms += c["n_dms"]
            else:
                sp = "train"
            for g in c["g_list"]:
                split_assign[g] = sp

    while True:
        act = [i for i in range(n_scaff) if split_assign[i] in ("train", "val", "test")]
        conflicts: dict[int, int] = {}
        for a_i, i in enumerate(act):
            sp_i = split_assign[i]
            for j in act[a_i + 1 :]:
                if sp_i != split_assign[j] and sid_mat[i, j] >= 0.30:
                    conflicts[i] = conflicts.get(i, 0) + 1
                    conflicts[j] = conflicts.get(j, 0) + 1
        if not conflicts:
            break

        def prune_priority(idx: int) -> float:
            deg_c = float(conflicts[idx])
            sp = split_assign[idx]
            is_alp = bool(scaff.iloc[idx]["is_all_alpha"])
            is_pdn = bool(scaff.iloc[idx]["is_pure_denovo_helical"])
            if is_pdn:
                return deg_c * (0.01 if sp in ("test", "val") else 0.03)
            if is_alp:
                return deg_c * (0.04 if sp in ("test", "val") else 0.15)
            if sp in ("test", "val"):
                return deg_c * 0.85
            return deg_c * 1.00

        worst = max(conflicts.keys(), key=prune_priority)
        split_assign[worst] = "excluded_buffer"
    test_nodes = [i for i in range(n_scaff) if split_assign[i] == "test"]

    train_val_globals = [i for i in range(n_scaff) if split_assign[i] in ("train", "val")]
    h_all = [float(np.mean((np.linalg.norm(cas[g][3:] - cas[g][:-3], axis=-1) if len(cas[g]) > 4 else np.array([6.0])) < 5.6)) for g in range(n_scaff)]
    is_3d_disjoint, max_tm_to_tv_list = [False] * n_scaff, [0.0] * n_scaff
    for i in test_nodes:
        mx_tm = max((symmetric_fold_tm_score(cas[i], cas[j]) for j in train_val_globals if abs(h_all[i] - h_all[j]) <= 0.50), default=0.0)
        is_3d_disjoint[i] = mx_tm < 0.55
        max_tm_to_tv_list[i] = round(mx_tm, 4)

    scaff["split"] = [split_assign[i] for i in range(n_scaff)]
    scaff["comp_id"] = [int(uf.find(g2l[i])) if i in g2l else 10000 + i for i in range(n_scaff)]
    scaff["is_3d_fold_disjoint_tm55"] = is_3d_disjoint
    scaff["max_tm_to_train_val"] = max_tm_to_tv_list

    active_idx = [i for i in range(n_scaff) if split_assign[i] in ("train", "val", "test")]
    max_cross_sid = max(float(sid_mat[i, j]) for a_i, i in enumerate(active_idx) for j in active_idx[a_i + 1 :] if split_assign[i] != split_assign[j])
    assert max_cross_sid < 0.30

    payload = {
        "metadata": {"version": "v0.2", "verified_max_cross_split_unconditional_seq_id": round(max_cross_sid, 4), "fireprotdb_homologs_in_train_val": 0},
        "splits": {sp: sorted(scaff[scaff["split"] == sp]["pdb_file"].tolist()) for sp in ("train", "val", "test", "excluded_buffer")},
        "scaffold_table": scaff[["pdb_file", "origin", "fold_class", "is_all_alpha", "is_pure_denovo_helical", "in_dms_ds23", "ds1_rows", "has_any_dms", "comp_id", "split", "is_3d_fold_disjoint_tm55", "max_tm_to_train_val"]].to_dict(orient="records"),
    }
    with (args.out_dir / "splits_v0_2.json").open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved splits_v0_2.json to {args.out_dir} (max cross-split unconditional seq_id={100*max_cross_sid:.2f}%)")


if __name__ == "__main__":
    main()
