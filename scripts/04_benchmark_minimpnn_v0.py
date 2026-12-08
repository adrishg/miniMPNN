#!/usr/bin/env python3
"""Step 4 (v2): Rigorous 3-Gate Held-Out Benchmark of Merged Drop-In `minimpnn_v0.pt`:
  - Gate 1A: Held-out 3D-disjoint Test DPO pairs (overall, all-alpha, double-mutants, Bucket 1 cavity vs Bucket 2 tight-groove clash)
  - Gate 1B: Full-core multi-residue autoregressive sampling (`Interface/Surface-First`, T=0.1) on held-out Test scaffolds
  - Gate 2:  Orthogonal protease-free thermal melting shifts (`FireProtDB 2.0` direct dTm in °C via exact >=90% ID domain-to-UniProt alignment)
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
from Bio.Align import PairwiseAligner
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LIGANDMPNN_DIR = os.environ.get("LIGANDMPNN_DIR", "")
if LIGANDMPNN_DIR and Path(LIGANDMPNN_DIR).exists():
    sys.path.insert(0, LIGANDMPNN_DIR)
elif (REPO_ROOT / "LigandMPNN").exists():
    sys.path.insert(0, str(REPO_ROOT / "LigandMPNN"))

from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int  # noqa: E402
from minimpnn import build_interface_first_randn, compute_monomer_rsasa_core, decode_with_shared_encoder  # noqa: E402
from scripts.minimpnn_interface_first_design import load_checkpoint_model  # noqa: E402

AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1,
    "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7,
    "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}


def seq_to_tensor(seq: str, device: torch.device) -> torch.Tensor:
    return torch.tensor([[restype_str_to_int[a] for a in seq]], dtype=torch.long, device=device)


@torch.no_grad()
def sample_core_only_interface_first(
    model: torch.nn.Module,
    model_type: str,
    actx: int,
    pdb_path: Path,
    core_indices: list[int],
    device: torch.device,
    batch_size: int = 8,
    temperature: float = 0.1,
    ala_core_bias: float = 0.0,
    seed: int = 42,
) -> list[str]:
    torch.manual_seed(seed)
    pdict, _, _, _, _ = parse_PDB(str(pdb_path), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
    L = pdict["R_idx"].shape[0]
    c_mask_1d = torch.zeros(L, dtype=torch.int32, device=device)
    c_mask_1d[core_indices] = 1
    pdict["chain_mask"] = c_mask_1d
    pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)

    fdict = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=actx, model_type=model_type)
    fdict["batch_size"] = batch_size
    fdict["temperature"] = temperature
    bias = torch.zeros((1, L, 21), dtype=torch.float32, device=device)
    if ala_core_bias != 0.0:
        bias[0, core_indices, alphabet.index("A")] = ala_core_bias
    fdict["bias"] = bias
    fdict["symmetry_residues"] = [[]]
    fdict["symmetry_weights"] = [[]]
    fdict["randn"] = build_interface_first_randn(c_mask_1d.float(), num_orders=batch_size, generator=torch.Generator(device=device).manual_seed(seed))

    out = model.sample(fdict)
    return ["".join(restype_int_to_str[int(x)] for x in row) for row in out["S"].cpu().numpy()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--checkpoint-soluble", type=Path, required=True)
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0.pt")
    parser.add_argument("--fireprotdb-parquet", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    base_model, lig_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    sol_model, sol_ctx = load_checkpoint_model("soluble_mpnn", args.checkpoint_soluble, device)
    mini_model, mini_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_minimpnn, device)

    with args.test_jsonl.open() as f:
        test_pairs = [json.loads(line) for line in f if line.strip()]
    gen = torch.Generator(device=device).manual_seed(999)

    enc_cache_lig, enc_cache_sol, enc_cache_mini, fdict_cache = {}, {}, {}, {}
    pair_eval_rows = []
    for rec in test_pairs:
        pdb_f = rec["pdb_file"]
        if pdb_f not in fdict_cache:
            pdict, _, _, _, _ = parse_PDB(str(args.pdb_dir / pdb_f), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
            L = pdict["R_idx"].shape[0]
            pdict["chain_mask"] = torch.ones(L, dtype=torch.int32, device=device)
            pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)
            fd_lig = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=lig_ctx, model_type="ligand_mpnn")
            fd_sol = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=sol_ctx, model_type="soluble_mpnn")
            fdict_cache[pdb_f] = (fd_lig, fd_sol)
            with torch.no_grad():
                enc_cache_lig[pdb_f] = base_model.encode(fd_lig)
                enc_cache_mini[pdb_f] = mini_model.encode(fd_lig)
                enc_cache_sol[pdb_f] = sol_model.encode(fd_sol)

        fd_lig, fd_sol = fdict_cache[pdb_f]
        L = fd_lig["mask"].shape[1]
        c_mask = torch.zeros((1, L), dtype=torch.float32, device=device)
        c_mask[0, rec["core_indices"]] = 1.0
        randn = build_interface_first_randn(c_mask, num_orders=4, generator=gen)
        randn_both = torch.cat([randn, randn], dim=0)
        S_w = seq_to_tensor(rec["win_seq"], device)
        S_l = seq_to_tensor(rec["lose_seq"], device)
        S_both = torch.cat([S_w, S_l], dim=0).repeat_interleave(4, dim=0)
        cm = c_mask.expand(4, -1)

        with torch.no_grad():
            scores = {}
            for name, mod, enc, fd in [
                ("base_ligandmpnn", base_model, enc_cache_lig[pdb_f], fd_lig),
                ("soluble_mpnn", sol_model, enc_cache_sol[pdb_f], fd_sol),
                ("minimpnn_v0", mini_model, enc_cache_mini[pdb_f], fd_lig),
            ]:
                lp_both = decode_with_shared_encoder(mod, *enc, S_both, fd["mask"], c_mask, randn_both)
                lp_w, lp_l = lp_both[:4], lp_both[4:]
                sw = (torch.gather(lp_w, -1, S_w.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                sl = (torch.gather(lp_l, -1, S_l.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                scores[name] = sw - sl
            n_ala_w = sum(rec["win_seq"][i] == "A" for i in rec["core_indices"])
            n_ala_l = sum(rec["lose_seq"][i] == "A" for i in rec["core_indices"])
            scores["heuristic_ala_pen"] = scores["base_ligandmpnn"] - 1.2 * (n_ala_w - n_ala_l)
        pair_eval_rows.append({**{k: rec[k] for k in ("pdb_file", "origin", "fold_class", "is_all_alpha", "bucket", "n_mut", "ddG")}, **scores})

    pe_df = pd.DataFrame(pair_eval_rows)
    pe_df.to_csv(args.out_dir / "benchmark_gate1a_test_pairs.csv", index=False)

    with args.splits_json.open() as f:
        splits_v2 = json.load(f)
    test_scaff_pdbs = set(splits_v2["splits"]["test"])
    scaff_table = pd.DataFrame(splits_v2["scaffold_table"])
    test_dms_scaffs = scaff_table[(scaff_table["split"] == "test") & (scaff_table["in_dms_ds23"])].copy()

    gen_rows = []
    for row in test_dms_scaffs.itertuples(index=False):
        pdb_f = row.pdb_file
        sasa_info = compute_monomer_rsasa_core(args.pdb_dir / pdb_f, core_rsasa_cutoff=0.10, min_plddt=85.0)
        wt_seq = sasa_info["sequence"]
        c_idx = sasa_info["core_indices"]
        if len(c_idx) < 4:
            continue
        wt_vol = sum(AA_VOL[wt_seq[i]] for i in c_idx)
        for mname, mod, mtype, ctx, abias in [
            ("base_ligandmpnn", base_model, "ligand_mpnn", lig_ctx, 0.0),
            ("soluble_mpnn", sol_model, "soluble_mpnn", sol_ctx, 0.0),
            ("heuristic_ala_pen", base_model, "ligand_mpnn", lig_ctx, -1.2),
            ("minimpnn_v0", mini_model, "ligand_mpnn", mini_ctx, 0.0),
        ]:
            seqs = sample_core_only_interface_first(mod, mtype, ctx, args.pdb_dir / pdb_f, c_idx, device, batch_size=8, temperature=0.1, ala_core_bias=abias)
            nc = len(c_idx)
            vol_ratios = [sum(AA_VOL[s[i]] for i in c_idx) / max(wt_vol, 1.0) for s in seqs]
            gen_rows.append({
                "pdb_file": pdb_f,
                "is_all_alpha": row.is_all_alpha,
                "model": mname,
                "core_ala_pct": float(np.mean([100.0 * sum(s[i] == "A" for i in c_idx) / nc for s in seqs])),
                "core_iv_pct": float(np.mean([100.0 * sum(s[i] in "IV" for i in c_idx) / nc for s in seqs])),
                "core_leu_pct": float(np.mean([100.0 * sum(s[i] == "L" for i in c_idx) / nc for s in seqs])),
                "core_arom_pct": float(np.mean([100.0 * sum(s[i] in "FYW" for i in c_idx) / nc for s in seqs])),
                "core_cys_pct": float(np.mean([100.0 * sum(s[i] == "C" for i in c_idx) / nc for s in seqs])),
                "vol_ratio_vs_wt": float(np.mean(vol_ratios)),
                "overstuffed_gt_1_12": float(np.mean([vr > 1.12 for vr in vol_ratios])),
            })
    pd.DataFrame(gen_rows).to_csv(args.out_dir / "benchmark_gate1b_full_core_generation.csv", index=False)

    dtm = pd.read_parquet(args.fireprotdb_parquet)
    dtm["dtm_num"] = pd.to_numeric(dtm["dtm"], errors="coerce")
    dtm = dtm.dropna(subset=["dtm_num", "wt_residue", "mut_residue", "position", "sequence"]).copy()
    aln = PairwiseAligner()
    aln.mode = "local"
    aln.match_score, aln.mismatch_score, aln.open_gap_score, aln.extend_gap_score = 2.0, -3.0, -10.0, -2.0

    test_sasa_cache = {
        pf: sinfo
        for pf in sorted(test_scaff_pdbs)
        if len((sinfo := compute_monomer_rsasa_core(args.pdb_dir / pf, core_rsasa_cutoff=0.15))["core_indices"]) >= 3
    }

    dtm_eval = []
    for u_seq, grp in dtm.groupby("sequence"):
        u_str = str(u_seq)
        best_pf, best_map = None, None
        for pf, sinfo in test_sasa_cache.items():
            w_str = sinfo["sequence"]
            a = aln.align(w_str, u_str)[0]
            if sum(x1 - x0 for x0, x1 in a.aligned[0]) < 0.85 * len(w_str):
                continue
            m_map = {ib: ia for (a0, a1), (b0, b1) in zip(*a.aligned) for ia, ib in zip(range(a0, a1), range(b0, b1)) if w_str[ia] == u_str[ib]}
            if len(m_map) / float(len(w_str)) >= 0.90:
                best_pf, best_map = pf, m_map
                break
        if best_pf is None:
            continue
        sasa_info = test_sasa_cache[best_pf]
        wt_seq = sasa_info["sequence"]
        L = len(wt_seq)
        core_set = set(sasa_info["core_indices"])
        pdict, _, _, _, _ = parse_PDB(str(args.pdb_dir / best_pf), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
        if pdict["R_idx"].shape[0] != L:
            continue
        c_mask = torch.zeros((1, L), dtype=torch.float32, device=device)
        c_mask[0, list(core_set)] = 1.0
        pdict["chain_mask"] = c_mask[0].int()
        pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)
        fd = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=lig_ctx, model_type="ligand_mpnn")
        randn = build_interface_first_randn(c_mask, num_orders=4, generator=gen)
        with torch.no_grad():
            hV_b, hE_b, Eidx_b = base_model.encode(fd)
            hV_m, hE_m, Eidx_m = mini_model.encode(fd)
            S_wt = seq_to_tensor(wt_seq, device)
            cm = c_mask.expand(4, -1)
            s_b_wt = (torch.gather(decode_with_shared_encoder(base_model, hV_b, hE_b, Eidx_b, S_wt, fd["mask"], c_mask, randn), -1, S_wt.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
            s_m_wt = (torch.gather(decode_with_shared_encoder(mini_model, hV_m, hE_m, Eidx_m, S_wt, fd["mask"], c_mask, randn), -1, S_wt.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
            for row in grp.itertuples(index=False):
                pos0 = best_map.get(int(row.position) - 1, None)
                if pos0 is None or pos0 not in core_set or wt_seq[pos0] != row.wt_residue or row.mut_residue not in restype_str_to_int:
                    continue
                S_mut = seq_to_tensor(wt_seq[:pos0] + str(row.mut_residue) + wt_seq[pos0 + 1 :], device)
                s_b_mut = (torch.gather(decode_with_shared_encoder(base_model, hV_b, hE_b, Eidx_b, S_mut, fd["mask"], c_mask, randn), -1, S_mut.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                s_m_mut = (torch.gather(decode_with_shared_encoder(mini_model, hV_m, hE_m, Eidx_m, S_mut, fd["mask"], c_mask, randn), -1, S_mut.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                dtm_eval.append({"pdb_file": best_pf, "pos0": pos0, "wt_aa": row.wt_residue, "mut_aa": row.mut_residue, "dtm_C": float(row.dtm_num), "base_ll_diff": s_b_mut - s_b_wt, "mini_ll_diff": s_m_mut - s_m_wt})

    dtm_eval_df = pd.DataFrame(dtm_eval)
    dtm_eval_df.to_csv(args.out_dir / "benchmark_gate2_fireprotdb_dtm.csv", index=False)
    if len(dtm_eval_df) >= 5:
        rb = stats.spearmanr(dtm_eval_df["base_ll_diff"], dtm_eval_df["dtm_C"]).statistic
        rm = stats.spearmanr(dtm_eval_df["mini_ll_diff"], dtm_eval_df["dtm_C"]).statistic
        print(f"Gate 2 FireProtDB dTm (n={len(dtm_eval_df)}): Base r={rb:.3f} -> MiniMPNN r={rm:.3f}")


if __name__ == "__main__":
    main()
