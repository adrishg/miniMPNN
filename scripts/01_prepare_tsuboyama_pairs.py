#!/usr/bin/env python3
"""Prepare same-backbone preference pairs (y_win, y_lose) from Tsuboyama et al. (Nature 2023).

Key controls built in:
1. Length filter (default 40-100 aa) targeting miniproteins & small single domains.
2. Optional `--core-only` filter: uses virtual C-beta neighbor burial from the scaffold PDB
   so preference pairs differ ONLY at buried core/boundary positions (eliminating surface
   protease-site or solubility shortcuts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimpnn.burial import classify_burial_layers, compute_cb_coordinates


def extract_backbone_coords_from_pdb(pdb_path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lightweight PDB backbone parser returning (N, CA, C) tensors of shape (L, 3)."""
    residues: dict[tuple[str, int, str], dict[str, list[float]]] = {}
    with pdb_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in {"N", "CA", "C"}:
                continue
            altloc = line[16]
            if altloc not in {" ", "A"}:
                continue
            chain_id = line[21]
            res_seq = int(line[22:26])
            icode = line[26]
            key = (chain_id, res_seq, icode)
            coords = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            residues.setdefault(key, {})[atom_name] = coords

    complete = [v for v in residues.values() if {"N", "CA", "C"}.issubset(v.keys())]
    if not complete:
        raise ValueError(f"No complete backbone residues found in {pdb_path}")

    n = torch.tensor([r["N"] for r in complete], dtype=torch.float32)
    ca = torch.tensor([r["CA"] for r in complete], dtype=torch.float32)
    c = torch.tensor([r["C"] for r in complete], dtype=torch.float32)
    return n, ca, c


def find_mutated_positions(seq_a: str, seq_b: str) -> list[int]:
    """Return 0-indexed positions where two equal-length sequences differ."""
    if len(seq_a) != len(seq_b):
        return []
    return [i for i, (a, b) in enumerate(zip(seq_a, seq_b)) if a != b]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Tsuboyama 2023 processed stability CSV")
    parser.add_argument("--pdb-dir", type=Path, required=True, help="Folder of scaffold PDB files")
    parser.add_argument("--out-jsonl", type=Path, required=True, help="Output JSONL of DPO pairs")
    parser.add_argument("--min-len", type=int, default=40)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--min-ddg", type=float, default=1.5, help="Minimum dG gap (kcal/mol) between win & lose")
    parser.add_argument("--min-win-dg", type=float, default=2.5, help="Minimum absolute folding dG for winning sequence")
    parser.add_argument("--max-pairs-per-backbone", type=int, default=64)
    parser.add_argument("--core-only", action="store_true", help="Restrict mutated sites to buried core/boundary")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.csv, low_memory=False)

    # Standard column names in Tsuboyama2023 processed tables
    seq_col = "aa_seq" if "aa_seq" in df.columns else "seq"
    dg_col = "dG_ML" if "dG_ML" in df.columns else "deltaG"
    wt_col = "WT_name" if "WT_name" in df.columns else "scaffold"

    df = df.dropna(subset=[seq_col, dg_col, wt_col]).copy()
    df[dg_col] = pd.to_numeric(df[dg_col], errors="coerce")
    df = df.dropna(subset=[dg_col])
    df["seq_len"] = df[seq_col].str.len()
    df = df[(df["seq_len"] >= args.min_len) & (df["seq_len"] <= args.max_len)]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_pairs = 0
    n_scaffolds = 0

    with args.out_jsonl.open("w", encoding="utf-8") as out_f:
        for wt_name, group in df.groupby(wt_col):
            # Exclude Dataset-3 single-mutant backgrounds (e.g. '1A0N.pdb_V55A') as primary WT
            if ".pdb_" in str(wt_name):
                continue
            pdb_stem = str(wt_name).replace("|", ":").replace(".pdb", "")
            pdb_path = args.pdb_dir / f"{pdb_stem}.pdb"
            if not pdb_path.exists():
                continue

            n, ca, c = extract_backbone_coords_from_pdb(pdb_path)
            L_pdb = n.shape[0]
            group = group[group["seq_len"] == L_pdb]
            if len(group) < 2:
                continue

            cb = compute_cb_coordinates(n, ca, c)
            layers = classify_burial_layers(cb)
            buried_set = set(
                torch.where(layers["core"] | layers["boundary"])[0].tolist()
            )
            core_indices = torch.where(layers["core"])[0].tolist()

            # Locate WT row if present so we can filter single/double core mutants cleanly
            wt_rows = group[group["mut_type"] == "wt"] if "mut_type" in group.columns else pd.DataFrame()
            wt_seq = wt_rows.iloc[0][seq_col] if not wt_rows.empty else None

            if args.core_only and wt_seq is not None:
                keep_mask = []
                for s in group[seq_col]:
                    diffs = find_mutated_positions(wt_seq, s)
                    keep_mask.append(all(pos in buried_set for pos in diffs))
                group = group[keep_mask]

            winners = group[group[dg_col] >= args.min_win_dg]
            if winners.empty:
                continue

            scaffold_pairs = []
            seqs = group[seq_col].tolist()
            dgs = group[dg_col].tolist()
            win_seqs = winners[seq_col].tolist()
            win_dgs = winners[dg_col].tolist()

            for w_seq, w_dg in zip(win_seqs, win_dgs):
                for l_seq, l_dg in zip(seqs, dgs):
                    if w_dg - l_dg < args.min_ddg:
                        continue
                    diffs = find_mutated_positions(w_seq, l_seq)
                    if not diffs or len(diffs) > 4:
                        continue
                    if args.core_only and not all(pos in buried_set for pos in diffs):
                        continue
                    scaffold_pairs.append((w_seq, l_seq, float(w_dg), float(l_dg), diffs))

            if not scaffold_pairs:
                continue

            if len(scaffold_pairs) > args.max_pairs_per_backbone:
                chosen_idx = rng.choice(len(scaffold_pairs), size=args.max_pairs_per_backbone, replace=False)
                scaffold_pairs = [scaffold_pairs[i] for i in chosen_idx]

            n_scaffolds += 1
            for w_seq, l_seq, w_dg, l_dg, diffs in scaffold_pairs:
                record = {
                    "wt_name": str(wt_name),
                    "pdb_path": str(pdb_path),
                    "length": L_pdb,
                    "win_seq": w_seq,
                    "lose_seq": l_seq,
                    "win_dG": round(w_dg, 4),
                    "lose_dG": round(l_dg, 4),
                    "ddG": round(w_dg - l_dg, 4),
                    "mutated_indices": diffs,
                    "core_indices": core_indices,
                }
                out_f.write(json.dumps(record) + "\n")
                n_pairs += 1

    print(f"Wrote {n_pairs} preference pairs across {n_scaffolds} miniprotein backbones -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
