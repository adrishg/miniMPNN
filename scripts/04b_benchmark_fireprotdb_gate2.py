#!/usr/bin/env python3
"""Step 4b (Gate 2): Reproducible Deduplicated `FireProtDB 2.0` Direct Thermal dTm (°C) Benchmark.

Scores every unique strictly-buried (`rSASA < 0.10`) core single mutation across the 14 monomeric
`FireProtDB 2.0` crystal structures using synchronized CPU-seeded interface-first decoding orders
(`num_orders = 4`, 20-AA log-likelihood difference `log P(mut) - log P(wt)`) for Base LigandMPNN
and MiniMPNN v0.2 (plus optional v0.3 ablation), guaranteeing device-invariant Spearman correlations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minimpnn import (  # noqa: E402
    build_interface_first_randn,
    compute_monomer_rsasa_core,
    decode_with_shared_encoder,
    load_checkpoint_model,
    resolve_device,
)
from minimpnn.design import _ensure_ligandmpnn_importable  # noqa: E402


@torch.no_grad()
def evaluate_fireprotdb_gate2(
    mutations_csv: Path,
    fireprot_pdb_dir: Path,
    tsuboyama_pdb_dir: Path | None,
    checkpoint_base: Path,
    checkpoint_minimpnn: Path,
    checkpoint_v03: Path | None,
    out_dir: Path,
    device_str: str = "cpu",
    num_orders: int = 4,
    seed: int = 2026,
) -> dict[str, object]:
    _, featurize, parse_PDB, _, restype_str_to_int, _, _ = _ensure_ligandmpnn_importable()
    device = resolve_device(device_str)
    base_m, base_ctx = load_checkpoint_model("ligand_mpnn", checkpoint_base, device)
    mini_m, _ = load_checkpoint_model("ligand_mpnn", checkpoint_minimpnn, device)
    v3_m, _ = load_checkpoint_model("ligand_mpnn", checkpoint_v03, device) if checkpoint_v03 else (None, 0)

    df = pd.read_csv(mutations_csv)
    req_cols = {"pdb_file", "pos0", "wt_aa", "mut_aa", "dtm_C"}
    if not req_cols.issubset(df.columns):
        raise ValueError(f"Input CSV missing required columns {req_cols - set(df.columns)}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    pdb_cache = {}
    out_rows = []

    for pdb_f, grp in df.groupby("pdb_file", sort=True):
        pdb_path = fireprot_pdb_dir / str(pdb_f)
        if not pdb_path.exists() and tsuboyama_pdb_dir is not None:
            pdb_path = tsuboyama_pdb_dir / str(pdb_f)
        if not pdb_path.exists():
            raise FileNotFoundError(f"Missing FireProtDB monomer PDB {pdb_f} in {fireprot_pdb_dir} or {tsuboyama_pdb_dir}")
        if pdb_f not in pdb_cache:
            sasa_info = compute_monomer_rsasa_core(pdb_path, core_rsasa_cutoff=0.10, min_plddt=0.0, fallback_cb_on_poly_ala=False)
            pdict, _, _, _, _ = parse_PDB(str(pdb_path), device=device, chains=[], parse_all_atoms=False, parse_atoms_with_zero_occupancy=False)
            L = pdict["R_idx"].shape[0]
            pdict["chain_mask"] = torch.ones(L, dtype=torch.int32, device=device)
            pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=device)
            fd = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=base_ctx, model_type="ligand_mpnn")
            c_mask = torch.zeros((1, L), dtype=torch.float32, device=device)
            c_mask[0, sasa_info["core_indices"]] = 1.0
            c_mask = c_mask * fd["mask"].float()
            enc_base = base_m.encode(fd)
            enc_mini = mini_m.encode(fd)
            enc_v3 = v3_m.encode(fd) if v3_m is not None else None
            pdb_cache[pdb_f] = (sasa_info["sequence"], fd, c_mask, enc_base, enc_mini, enc_v3)

        wt_seq, fd, c_mask, enc_base, enc_mini, enc_v3 = pdb_cache[pdb_f]
        S_wt = torch.tensor([[restype_str_to_int[a] for a in wt_seq]], dtype=torch.long, device=device)

        for row in grp.itertuples(index=False):
            pos0 = int(row.pos0)
            mut_seq = wt_seq[:pos0] + str(row.mut_aa) + wt_seq[pos0 + 1 :]
            S_mut = torch.tensor([[restype_str_to_int[a] for a in mut_seq]], dtype=torch.long, device=device)
            S_both = torch.cat([S_mut, S_wt], dim=0).repeat_interleave(num_orders, dim=0)
            randn = build_interface_first_randn(c_mask.cpu(), num_orders=num_orders, generator=gen).to(device)
            randn_both = torch.cat([randn, randn], dim=0)
            cm = c_mask.expand(num_orders, -1)

            def _score(mod, enc):
                lp = decode_with_shared_encoder(mod, *enc, S_both, fd["mask"], c_mask, randn_both)
                sm = (torch.gather(lp[:num_orders], -1, S_mut.expand(num_orders, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                sw = (torch.gather(lp[num_orders:], -1, S_wt.expand(num_orders, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
                return round(float(sm - sw), 6)

            rec = {
                "pdb_file": str(pdb_f),
                "pos0": pos0,
                "wt_aa": str(row.wt_aa),
                "mut_aa": str(row.mut_aa),
                "dtm_C": float(row.dtm_C),
                "base_ll_diff": _score(base_m, enc_base),
                "v0_2_ll_diff": _score(mini_m, enc_mini),
            }
            if v3_m is not None and enc_v3 is not None:
                rec["v0_3_ll_diff"] = _score(v3_m, enc_v3)
            out_rows.append(rec)

    res_df = pd.DataFrame(out_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_dir / "gate2_fireprotdb_repro.csv", index=False)

    summary = {}
    for col in [c for c in ("base_ll_diff", "v0_2_ll_diff", "v0_3_ll_diff") if c in res_df.columns]:
        s_all = stats.spearmanr(res_df[col], res_df["dtm_C"])
        df_ex = res_df[res_df["pdb_file"] != "1A0N.pdb"]
        s_ex = stats.spearmanr(df_ex[col], df_ex["dtm_C"])
        df_1l = res_df[res_df["pdb_file"] == "1L63.pdb"]
        s_1l = stats.spearmanr(df_1l[col], df_1l["dtm_C"])
        summary[col] = {
            "pooled_all_14": {"n": len(res_df), "spearman_r": round(float(s_all.statistic), 4), "p_val": float(f"{s_all.pvalue:.2e}")},
            "excl_1A0N_13": {"n": len(df_ex), "spearman_r": round(float(s_ex.statistic), 4), "p_val": float(f"{s_ex.pvalue:.2e}")},
            "1L63_T4_lysozyme": {"n": len(df_1l), "spearman_r": round(float(s_1l.statistic), 4), "p_val": float(f"{s_1l.pvalue:.2e}")},
        }
    (out_dir / "gate2_fireprotdb_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutations-csv", type=Path, default=REPO_ROOT / "benchmarks/results/benchmark_v0_2_gate2_fireprotdb_dtm.csv")
    parser.add_argument("--fireprot-pdb-dir", type=Path, default=REPO_ROOT / "data/raw/fireprot_monomer_pdbs")
    parser.add_argument("--tsuboyama-pdb-dir", type=Path, default=REPO_ROOT / "data/raw/tsuboyama_pdbs")
    parser.add_argument("--checkpoint-base", type=Path, default=REPO_ROOT / "data/raw/base_weights/ligandmpnn_v_32_010_25.pt")
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights/minimpnn_v0_2.pt")
    parser.add_argument("--checkpoint-v03", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    evaluate_fireprotdb_gate2(
        mutations_csv=args.mutations_csv,
        fireprot_pdb_dir=args.fireprot_pdb_dir,
        tsuboyama_pdb_dir=args.tsuboyama_pdb_dir,
        checkpoint_base=args.checkpoint_base,
        checkpoint_minimpnn=args.checkpoint_minimpnn,
        checkpoint_v03=args.checkpoint_v03,
        out_dir=args.out_dir,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
