#!/usr/bin/env python3
"""Step 2 (v0.2): Build Unbiased `Val`/`Test` (`hard_mine=False`) & Balanced `40:40:20` Site-Wise
`Train` Core DPO Pairs + Comprehensive DS1+DS2/3 Single-Mutant Lookup Table.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1,
    "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7,
    "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}
BULKY_CORE = set("LIVFMWY")
RIGID_ANCHORS = set("IVFYWM")
DEHYDRATION_SET = set("DEKRNQSTHGP")
VALID_AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUT_TOKEN_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def map_wt_to_pdb(wt_name: str, avail_pdbs: set[str]) -> str | None:
    cleaned = wt_name.replace("|", ":")
    if cleaned in avail_pdbs:
        return cleaned
    base = cleaned.split(".pdb")[0] + ".pdb"
    return base if base in avail_pdbs else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--tsuboyama-ds1-csv", type=Path, required=True)
    parser.add_argument("--tsuboyama-ds23-csv", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.splits_json.open() as f:
        splits_data = json.load(f)
    scaff_meta = {r["pdb_file"]: r for r in splits_data["scaffold_table"] if r["split"] in ("train", "val", "test") and r["has_any_dms"]}
    avail_pdbs = set(os.listdir(args.pdb_dir))

    sasa_by_pdb, base_seqs = {}, {}
    for pdb_f in sorted(scaff_meta):
        sinfo = compute_monomer_rsasa_core(args.pdb_dir / pdb_f, core_rsasa_cutoff=0.10, min_plddt=85.0, fallback_cb_on_poly_ala=False)
        sasa_by_pdb[pdb_f] = sinfo
        base_seqs[pdb_f] = sinfo["sequence"]

    ds1 = pd.read_csv(args.tsuboyama_ds1_csv, usecols=["name", "deltaG", "deltaG_95CI"], low_memory=False)
    ds1["dg"] = pd.to_numeric(ds1["deltaG"], errors="coerce")
    ds1["ci"] = pd.to_numeric(ds1["deltaG_95CI"], errors="coerce").fillna(0.5)
    ds1 = ds1.dropna(subset=["name", "dg"])
    ds1 = ds1[ds1["ci"] <= 1.5]

    seq_map: dict[str, dict[str, list[float]]] = {p: {} for p in base_seqs}
    for row in ds1[["name", "dg"]].itertuples(index=False):
        nm = str(row.name).replace("|", ":")
        if ".pdb" not in nm:
            continue
        stem, rest = nm.split(".pdb", 1)
        pdb_f = stem + ".pdb"
        if pdb_f not in base_seqs:
            continue
        wt_seq = base_seqs[pdb_f]
        if rest in ("", "_wt", "_WT"):
            seq_map[pdb_f].setdefault(wt_seq, []).append(float(row.dg))
            continue
        if not rest.startswith("_"):
            continue
        toks = rest[1:].split(":") if ":" in rest[1:] else rest[1:].split("_")
        if len(toks) > 2:
            continue
        seq_list = list(wt_seq)
        ok = True
        for tk in toks:
            m = MUT_TOKEN_RE.match(tk)
            if not m or not (0 <= int(m.group(2)) - 1 < len(seq_list)) or seq_list[int(m.group(2)) - 1] != m.group(1):
                ok = False; break
            seq_list[int(m.group(2)) - 1] = m.group(3)
        if ok:
            seq_map[pdb_f].setdefault("".join(seq_list), []).append(float(row.dg))

    ds1_seq_dgs = {p: {s: float(np.median(v)) for s, v in sm.items()} for p, sm in seq_map.items() if sm}
    single_lookup_rows = []
    for pdb_f, md in ds1_seq_dgs.items():
        wt_seq = base_seqs[pdb_f]
        if wt_seq in md:
            for s, dgv in md.items():
                dfw = [i for i in range(len(wt_seq)) if s[i] != wt_seq[i]]
                if len(dfw) == 1:
                    single_lookup_rows.append({"pdb_file": pdb_f, "pos0": dfw[0], "from_aa": wt_seq[dfw[0]], "to_aa": s[dfw[0]], "ddG_exp": dgv - md[wt_seq]})

    df23 = pd.read_csv(args.tsuboyama_ds23_csv, usecols=["WT_name", "aa_seq", "dG_ML", "deltaG_95CI"], low_memory=False)
    df23["dG_num"] = pd.to_numeric(df23["dG_ML"], errors="coerce")
    df23["ci_num"] = pd.to_numeric(df23["deltaG_95CI"], errors="coerce").fillna(0.5)
    df23 = df23.dropna(subset=["WT_name", "aa_seq", "dG_num"])
    df23 = df23[df23["ci_num"] <= 1.5].copy()
    df23["pdb_file"] = [map_wt_to_pdb(str(w), avail_pdbs) for w in df23["WT_name"]]
    ds23_by_pdb = {p: grp for p, grp in df23[df23["pdb_file"].isin(scaff_meta)].groupby("pdb_file")}

    device = torch.device("cpu")
    ref_model, actx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    rng = np.random.default_rng(20261209)
    gen = torch.Generator(device=device).manual_seed(20261209)

    all_pairs_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for pdb_file, meta in sorted(scaff_meta.items()):
        sp = meta["split"]
        base_seq = sasa_by_pdb[pdb_file]["sequence"]
        L = len(base_seq)
        core_indices = sasa_by_pdb[pdb_file]["core_indices"]
        if len(core_indices) < 4:
            continue
        noncore_indices = [i for i in range(L) if i not in set(core_indices)]
        base_nc = tuple(base_seq[i] for i in noncore_indices)

        seq_dgs: dict[str, tuple[float, list[int]]] = {}
        for s, dgv in ds1_seq_dgs.get(pdb_file, {}).items():
            if len(s) == L and tuple(s[i] for i in noncore_indices) == base_nc and set(s).issubset(VALID_AA20):
                dfw = [i for i in core_indices if s[i] != base_seq[i]]
                if len(dfw) <= 2:
                    seq_dgs[s] = (dgv, dfw)

        if pdb_file in ds23_by_pdb:
            grp = ds23_by_pdb[pdb_file]
            tmp_v: dict[str, list[float]] = {}
            for row in grp[grp["aa_seq"].str.len() == L][["aa_seq", "dG_num"]].itertuples(index=False):
                s = str(row.aa_seq)
                if tuple(s[i] for i in noncore_indices) == base_nc and set(s).issubset(VALID_AA20):
                    if sum(s[i] != base_seq[i] for i in core_indices) <= 2:
                        tmp_v.setdefault(s, []).append(float(row.dG_num))
            for s, vl in tmp_v.items():
                seq_dgs[s] = (float(np.median(vl)), [i for i in core_indices if s[i] != base_seq[i]])
            if base_seq in seq_dgs:
                wtd = seq_dgs[base_seq][0]
                for s, (dgv, dfw) in seq_dgs.items():
                    if len(dfw) == 1:
                        single_lookup_rows.append({"pdb_file": pdb_file, "pos0": dfw[0], "from_aa": base_seq[dfw[0]], "to_aa": s[dfw[0]], "ddG_exp": dgv - wtd})

        sorted_vars = sorted(seq_dgs.items(), key=lambda kv: kv[1][0], reverse=True)
        folded_pool = [(s, dg, dfw) for s, (dg, dfw) in sorted_vars if dg >= 2.0]
        if len(seq_dgs) < 4 or not folded_pool:
            continue
        top_winners = list(folded_pool[:36])
        seen_w = {s for s, _, _ in top_winners}
        for s, dg, dfw in folded_pool[36:]:
            if len(top_winners) >= 56:
                break
            if any(s[i] in ("A", "V") for i in core_indices) and s not in seen_w:
                top_winners.append((s, dg, dfw)); seen_w.add(s)

        loser_pool = [(s, dg, dfw) for s, (dg, dfw) in sorted_vars][:240]
        b_cavity, b_groove, b_dehyd, needed_seqs = [], [], [], set()

        for w_seq, w_dg, _ in top_winners:
            for l_seq, l_dg, _ in loser_pool:
                ddg = w_dg - l_dg
                if ddg < 1.0:
                    continue
                diffs = [i for i in core_indices if w_seq[i] != l_seq[i]]
                if not (1 <= len(diffs) <= 2) or any(w_seq[i] == "C" for i in diffs):
                    continue
                w_aas, l_aas = [w_seq[i] for i in diffs], [l_seq[i] for i in diffs]
                naw, nal = sum(a == "A" for a in w_aas), sum(a == "A" for a in l_aas)
                is_b1 = all((wa in BULKY_CORE and la == "A") or (wa in RIGID_ANCHORS and la == "L") for wa, la in zip(w_aas, l_aas))
                is_b2 = all(wa in ("A", "V") and la in BULKY_CORE and (AA_VOL[la] - AA_VOL[wa] >= 20.0) for wa, la in zip(w_aas, l_aas)) and (naw > nal or (naw == nal == 0))
                is_b3 = all(wa in (BULKY_CORE | {"A"}) for wa in w_aas) and any(la in DEHYDRATION_SET for la in l_aas) and not any(wa in DEHYDRATION_SET for wa in w_aas)
                bucket = "cavity_bulky_over_ala" if is_b1 else ("groove_ala_over_clash" if is_b2 else ("dehydration_hydro_over_polar" if is_b3 else None))
                if bucket is None:
                    continue
                rec = {
                    "pdb_file": pdb_file, "origin": meta["origin"], "fold_class": meta["fold_class"],
                    "is_all_alpha": bool(meta["is_all_alpha"]), "is_pure_denovo_helical": bool(meta["is_pure_denovo_helical"]),
                    "is_3d_fold_disjoint_tm55": bool(meta["is_3d_fold_disjoint_tm55"]), "comp_id": int(meta["comp_id"]),
                    "length": L, "win_seq": w_seq, "lose_seq": l_seq, "win_dG": round(w_dg, 4), "lose_dG": round(l_dg, 4),
                    "ddG": round(ddg, 4), "n_mut": len(diffs), "mutated_indices": diffs, "core_indices": core_indices, "bucket": bucket,
                }
                if bucket == "cavity_bulky_over_ala":
                    b_cavity.append(rec)
                    if sp == "train": needed_seqs.update((w_seq, l_seq))
                elif bucket == "groove_ala_over_clash":
                    b_groove.append(rec)
                    if sp == "train": needed_seqs.update((w_seq, l_seq))
                else:
                    b_dehyd.append(rec)

        ref_scores: dict[str, float] = {}
        if sp == "train" and needed_seqs:
            pdict, _, _, _, _ = parse_PDB(str(args.pdb_dir / pdb_file), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
            if pdict["R_idx"].shape[0] != L:
                continue
            c_mask = torch.zeros((1, L), dtype=torch.float32, device=device)
            c_mask[0, core_indices] = 1.0
            pdict["chain_mask"] = c_mask[0].int()
            pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)
            fdict = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=actx, model_type="ligand_mpnn")
            randn_eval = build_interface_first_randn(c_mask, num_orders=2, generator=gen)
            needed_list = list(needed_seqs)
            n_sq = len(needed_list)
            with torch.no_grad():
                hV, hE, Eidx = ref_model.encode(fdict)
                dec_ord = torch.argsort((fdict["mask"] * c_mask + 0.0001) * torch.abs(randn_eval[:1]), dim=-1)
                perm_rev = F.one_hot(dec_ord, num_classes=L).float()
                tril_s = 1.0 - torch.triu(torch.ones((L, L), device=device, dtype=torch.float32))
                m_att = torch.gather(torch.einsum("ij,biq,bjp->bqp", tril_s, perm_rev, perm_rev), 2, Eidx).unsqueeze(-1)
                m_1d = fdict["mask"].view(1, L, 1, 1)
                m_bw, m_fw = (m_1d * m_att).expand(n_sq, -1, -1, -1), (m_1d * (1.0 - m_att)).expand(n_sq, -1, -1, -1)
                S_batch = torch.tensor([[restype_str_to_int[a] for a in s] for s in needed_list], dtype=torch.long, device=device)
                Eidx_b, mask_b, hV_b, hE_b = Eidx.expand(n_sq, -1, -1), fdict["mask"].expand(n_sq, -1), hV.expand(n_sq, -1, -1), hE.expand(n_sq, -1, -1, -1)
                h_S = ref_model.W_s(S_batch)
                h_ES = cat_neighbors_nodes(h_S, hE_b, Eidx_b)
                h_EXV_fw = m_fw * cat_neighbors_nodes(hV_b, cat_neighbors_nodes(torch.zeros_like(h_S), hE_b, Eidx_b), Eidx_b)
                for layer in ref_model.decoder_layers:
                    hV_b = layer(hV_b, m_bw * cat_neighbors_nodes(hV_b, h_ES, Eidx_b) + h_EXV_fw, mask_b)
                lp_batch = F.log_softmax(ref_model.W_out(hV_b)[:, :, :20], dim=-1)
                sc_vec = (torch.gather(lp_batch, -1, S_batch.unsqueeze(-1)).squeeze(-1) * c_mask.expand(n_sq, L)).sum(dim=-1).cpu().numpy()
                ref_scores = {s: float(val) for s, val in zip(needed_list, sc_vec)}

        for r in b_cavity + b_groove:
            r["ref_adv_lose"] = round(ref_scores[r["lose_seq"]] - ref_scores[r["win_seq"]], 4) if sp == "train" else 0.0
        for r in b_dehyd:
            r["ref_adv_lose"] = 0.0

        is_train = sp == "train"
        max_tot = 40 if meta["is_all_alpha"] else 25

        def sel(cands: list[dict], k: int, hm: bool) -> list[dict]:
            if len(cands) <= k:
                return cands
            if hm:
                cs = sorted(cands, key=lambda r: r["ref_adv_lose"], reverse=True)
                pool = cs[: max(k * 3, k)]
                return [pool[i] for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
            return [cands[i] for i in rng.choice(len(cands), size=k, replace=False)]

        sel_grv = sel(b_groove, int(round(0.40 * max_tot)), is_train)
        k_cav = min(int(round(0.40 * max_tot)), max(len(sel_grv) + 3, int(round(1.20 * len(sel_grv))))) if (is_train and sel_grv) else int(round(0.40 * max_tot))
        all_pairs_by_split[sp].extend(sel(b_cavity, k_cav, is_train) + sel_grv + sel(b_dehyd, int(round(0.20 * max_tot)), False))

    pd.DataFrame(single_lookup_rows).groupby(["pdb_file", "pos0", "from_aa", "to_aa"], as_index=False)["ddG_exp"].median().to_csv(args.out_dir / "single_mutant_ddg_lookup_v0_2.csv", index=False)
    for sp in ("train", "val", "test"):
        with (args.out_dir / f"dpo_pairs_v0_2_{sp}.jsonl").open("w") as f:
            for r in all_pairs_by_split[sp]:
                f.write(json.dumps(r) + "\n")
        print(f"Split `{sp:5s}` (hard_mine={sp=='train'}): {len(all_pairs_by_split[sp]):5d} pairs")


if __name__ == "__main__":
    main()
