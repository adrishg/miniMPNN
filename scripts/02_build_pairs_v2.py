#!/usr/bin/env python3
"""Step 2 (v2): Build Bidirectional, Cys-Safe, Shrake-Rupley `rSASA < 10%` Core DPO Pairs
(Rescuing Dataset 3 Double-Mutant Core Epistasis + Frozen LigandMPNN Hard-Negative Scoring).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LIGANDMPNN_DIR = os.environ.get("LIGANDMPNN_DIR", "")
if LIGANDMPNN_DIR and Path(LIGANDMPNN_DIR).exists():
    sys.path.insert(0, LIGANDMPNN_DIR)
elif (REPO_ROOT / "LigandMPNN").exists():
    sys.path.insert(0, str(REPO_ROOT / "LigandMPNN"))

from data_utils import featurize, parse_PDB, restype_str_to_int  # noqa: E402
from model_utils import cat_neighbors_nodes  # noqa: E402
from minimpnn import build_interface_first_randn, compute_monomer_rsasa_core  # noqa: E402
from scripts.minimpnn_interface_first_design import load_checkpoint_model  # noqa: E402

BULKY_CORE = set("LIVFMWY")
DEHYDRATION_SET = set("DEKRNQSTHGP")
VALID_AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def map_wt_to_pdb(wt_name: str, avail_pdbs: set[str]) -> str | None:
    cleaned = wt_name.replace("|", ":")
    if cleaned in avail_pdbs:
        return cleaned
    base = cleaned.split(".pdb")[0] + ".pdb"
    if base in avail_pdbs:
        return base
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--tsuboyama-ds23-csv", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.splits_json.open() as f:
        splits_data = json.load(f)
    scaff_meta = {r["pdb_file"]: r for r in splits_data["scaffold_table"]}
    avail_pdbs = set(os.listdir(args.pdb_dir))

    df = pd.read_csv(args.tsuboyama_ds23_csv, usecols=["WT_name", "aa_seq", "dG_ML", "deltaG_95CI"], low_memory=False)
    df["dG_num"] = pd.to_numeric(df["dG_ML"], errors="coerce")
    df["ci_num"] = pd.to_numeric(df["deltaG_95CI"], errors="coerce").fillna(0.5)
    df = df.dropna(subset=["WT_name", "aa_seq", "dG_num"]).copy()
    df = df[df["ci_num"] <= 1.5].copy()
    df["pdb_file"] = [map_wt_to_pdb(str(w), avail_pdbs) for w in df["WT_name"]]
    df = df[df["pdb_file"].isin(scaff_meta)].copy()

    device = torch.device("cpu")
    ref_model, actx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)

    rng = np.random.default_rng(20261208)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261208)

    all_pairs_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    bucket_counts: dict[str, dict[str, int]] = {
        sp: {"cavity_bulky_over_ala": 0, "groove_ala_over_clash": 0, "dehydration_hydro_over_polar": 0, "double_mut_pairs": 0}
        for sp in ("train", "val", "test")
    }

    for pdb_file, group in df.groupby("pdb_file"):
        meta = scaff_meta[pdb_file]
        sp = meta["split"]
        pdb_path = args.pdb_dir / pdb_file

        sasa_info = compute_monomer_rsasa_core(pdb_path, core_rsasa_cutoff=0.10, min_plddt=85.0)
        base_seq = sasa_info["sequence"]
        L = len(base_seq)
        core_indices = sasa_info["core_indices"]
        if len(core_indices) < 4:
            continue
        core_set = set(core_indices)
        noncore_indices = [i for i in range(L) if i not in core_set]
        base_noncore_tuple = tuple(base_seq[i] for i in noncore_indices)

        sub_eq = group[group["aa_seq"].str.len() == L]
        seq_dgs: dict[str, tuple[float, list[int]]] = {}
        for row in sub_eq[["aa_seq", "dG_num"]].itertuples(index=False):
            s = str(row.aa_seq)
            if tuple(s[i] for i in noncore_indices) != base_noncore_tuple or not set(s).issubset(VALID_AA20):
                continue
            diffs_wt = [i for i in core_indices if s[i] != base_seq[i]]
            if len(diffs_wt) > 2:
                continue
            if s in seq_dgs:
                seq_dgs[s] = (0.5 * (seq_dgs[s][0] + float(row.dG_num)), diffs_wt)
            else:
                seq_dgs[s] = (float(row.dG_num), diffs_wt)

        if len(seq_dgs) < 4:
            continue

        sorted_vars = sorted(seq_dgs.items(), key=lambda kv: kv[1][0], reverse=True)
        folded_pool = [(s, dg, dfw) for s, (dg, dfw) in sorted_vars if dg >= 2.0]
        if not folded_pool:
            continue
        top_winners = folded_pool[:32]
        seen_w = {s for s, _, _ in top_winners}
        if base_seq in seq_dgs and seq_dgs[base_seq][0] >= 2.0 and base_seq not in seen_w:
            top_winners.append((base_seq, seq_dgs[base_seq][0], []))
            seen_w.add(base_seq)
        for s, dg, dfw in folded_pool[32:]:
            if len(top_winners) >= 48:
                break
            if any(s[i] == "A" for i in core_indices) and s not in seen_w:
                top_winners.append((s, dg, dfw))
                seen_w.add(s)

        losers_all = [(s, dg, dfw) for s, (dg, dfw) in sorted_vars]
        if len(losers_all) > 220:
            hydro_losers = [x for x in losers_all if all(x[0][i] in (BULKY_CORE | {"A"}) for i in x[2])]
            other_losers = [x for x in losers_all if not all(x[0][i] in (BULKY_CORE | {"A"}) for i in x[2])]
            if len(hydro_losers) > 160:
                hydro_losers = [hydro_losers[i] for i in rng.choice(len(hydro_losers), size=160, replace=False)]
            if len(other_losers) > 60:
                other_losers = [other_losers[i] for i in rng.choice(len(other_losers), size=60, replace=False)]
            loser_pool = hydro_losers + other_losers
        else:
            loser_pool = losers_all

        b_cavity, b_groove, b_dehyd = [], [], []
        needed_seqs: set[str] = set()

        for w_seq, w_dg, _ in top_winners:
            for l_seq, l_dg, _ in loser_pool:
                ddg = w_dg - l_dg
                if ddg < 1.0:
                    continue
                diffs = [i for i in core_indices if w_seq[i] != l_seq[i]]
                if not (1 <= len(diffs) <= 3) or any(w_seq[i] == "C" for i in diffs):
                    continue
                w_aas = [w_seq[i] for i in diffs]
                l_aas = [l_seq[i] for i in diffs]
                bucket = None
                if all(a in BULKY_CORE for a in w_aas) and (any(a == "A" for a in l_aas) or all(a == "L" for a in l_aas)):
                    bucket = "cavity_bulky_over_ala"
                elif any(a == "A" for a in w_aas) and all(a in (BULKY_CORE | {"A", "V"}) for a in w_aas) and any(a in BULKY_CORE for a in l_aas) and not any(a in DEHYDRATION_SET for a in l_aas):
                    bucket = "groove_ala_over_clash"
                elif all(a in (BULKY_CORE | {"A"}) for a in w_aas) and any(a in DEHYDRATION_SET for a in l_aas):
                    bucket = "dehydration_hydro_over_polar"
                if bucket is None:
                    continue
                rec = {
                    "pdb_file": pdb_file,
                    "origin": meta["origin"],
                    "fold_class": meta["fold_class"],
                    "is_all_alpha": bool(meta["is_all_alpha"]),
                    "comp_id": int(meta["comp_id"]),
                    "length": L,
                    "win_seq": w_seq,
                    "lose_seq": l_seq,
                    "win_dG": round(w_dg, 4),
                    "lose_dG": round(l_dg, 4),
                    "ddG": round(ddg, 4),
                    "n_mut": len(diffs),
                    "mutated_indices": diffs,
                    "core_indices": core_indices,
                    "bucket": bucket,
                }
                if bucket == "cavity_bulky_over_ala":
                    b_cavity.append(rec)
                    needed_seqs.update((w_seq, l_seq))
                elif bucket == "groove_ala_over_clash":
                    b_groove.append(rec)
                    needed_seqs.update((w_seq, l_seq))
                else:
                    b_dehyd.append(rec)

        if not (b_cavity or b_groove or b_dehyd):
            continue

        pdict, _, _, _, _ = parse_PDB(str(pdb_path), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
        if pdict["R_idx"].shape[0] != L:
            continue
        c_mask = torch.zeros((1, L), dtype=torch.float32, device=device)
        c_mask[0, core_indices] = 1.0
        pdict["chain_mask"] = c_mask[0].int()
        pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)
        fdict = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=actx, model_type="ligand_mpnn")
        randn_eval = build_interface_first_randn(c_mask, num_orders=2, generator=gen)

        ref_scores: dict[str, float] = {}
        if needed_seqs:
            needed_list = list(needed_seqs)
            n_sq = len(needed_list)
            with torch.no_grad():
                hV, hE, Eidx = ref_model.encode(fdict)
                chain_m = fdict["mask"] * c_mask
                dec_ord = torch.argsort((chain_m + 0.0001) * torch.abs(randn_eval[:1]), dim=-1)
                perm_rev = F.one_hot(dec_ord, num_classes=L).float()
                tril_s = 1.0 - torch.triu(torch.ones((L, L), device=device, dtype=torch.float32))
                ord_bw = torch.einsum("ij,biq,bjp->bqp", tril_s, perm_rev, perm_rev)
                m_att = torch.gather(ord_bw, 2, Eidx).unsqueeze(-1)
                m_1d = fdict["mask"].view(1, L, 1, 1)
                m_bw = (m_1d * m_att).expand(n_sq, -1, -1, -1)
                m_fw = (m_1d * (1.0 - m_att)).expand(n_sq, -1, -1, -1)

                S_batch = torch.tensor([[restype_str_to_int[a] for a in s] for s in needed_list], dtype=torch.long, device=device)
                Eidx_b = Eidx.expand(n_sq, -1, -1)
                mask_b = fdict["mask"].expand(n_sq, -1)
                hV_b = hV.expand(n_sq, -1, -1)
                hE_b = hE.expand(n_sq, -1, -1, -1)
                h_S = ref_model.W_s(S_batch)
                h_ES = cat_neighbors_nodes(h_S, hE_b, Eidx_b)
                h_EXV_fw = m_fw * cat_neighbors_nodes(hV_b, cat_neighbors_nodes(torch.zeros_like(h_S), hE_b, Eidx_b), Eidx_b)
                for layer in ref_model.decoder_layers:
                    h_ESV = m_bw * cat_neighbors_nodes(hV_b, h_ES, Eidx_b) + h_EXV_fw
                    hV_b = layer(hV_b, h_ESV, mask_b)
                lp_batch = F.log_softmax(ref_model.W_out(hV_b), dim=-1)
                tok_lp = torch.gather(lp_batch, -1, S_batch.unsqueeze(-1)).squeeze(-1)
                sc_vec = (tok_lp * c_mask.expand(n_sq, L)).sum(dim=-1).cpu().numpy()
                ref_scores = {s: float(val) for s, val in zip(needed_list, sc_vec)}

        for r in b_cavity + b_groove:
            r["ref_adv_lose"] = round(ref_scores[r["lose_seq"]] - ref_scores[r["win_seq"]], 4)
        for r in b_dehyd:
            r["ref_adv_lose"] = 0.0

        max_tot = 60 if meta["is_all_alpha"] else 36

        def select_bucket(cands: list[dict], k: int, hard_mine: bool = True) -> list[dict]:
            if not cands or k <= 0:
                return []
            if len(cands) <= k:
                return cands
            if hard_mine:
                cands_sorted = sorted(cands, key=lambda r: (0.4 * (r["n_mut"] > 1) + r["ref_adv_lose"]), reverse=True)
                trim = max(1, int(0.02 * len(cands_sorted))) if len(cands_sorted) > 30 else 0
                pool = cands_sorted[trim : trim + max(k * 2, k)]
                return [pool[i] for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
            return [cands[i] for i in rng.choice(len(cands), size=k, replace=False)]

        chosen_all = (
            select_bucket(b_cavity, int(round(0.50 * max_tot)), hard_mine=True)
            + select_bucket(b_groove, int(round(0.30 * max_tot)), hard_mine=True)
            + select_bucket(b_dehyd, int(round(0.20 * max_tot)), hard_mine=False)
        )
        for r in chosen_all:
            bucket_counts[sp][r["bucket"]] += 1
            if r["n_mut"] >= 2:
                bucket_counts[sp]["double_mut_pairs"] += 1
        all_pairs_by_split[sp].extend(chosen_all)

    for sp in ("train", "val", "test"):
        out_p = args.out_dir / f"dpo_pairs_v2_{sp}.jsonl"
        with out_p.open("w") as f:
            for r in all_pairs_by_split[sp]:
                f.write(json.dumps(r) + "\n")
        print(f"Split `{sp:5s}`: {len(all_pairs_by_split[sp]):5d} pairs | Buckets: {bucket_counts[sp]}")


if __name__ == "__main__":
    main()
