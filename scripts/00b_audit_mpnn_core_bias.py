#!/usr/bin/env python3
"""Step 4 Standalone Baseline MPNN Core Bias Audit (NO training):
Runs official ProteinMPNN, SolubleMPNN, and LigandMPNN across Tsuboyama scaffolds
and compares:
1. Buried Core (rSASA < 10%) amino-acid composition (% Ala, % Bulky LIVFMWY, side-chain volume)
   against experimentally folded stable sequences (dG_ML >= 2.5 kcal/mol) on the EXACT same backbones,
   stratified by fold class (all-alpha de novo, all-alpha natural, alpha/beta, all-beta).
2. Exact experimental wet-lab ddG lookup: because Tsuboyama performed DMS across these exact backbones,
   we look up the actual experimental ddG_ML of every single core substitution proposed by MPNN
   (especially Core Bulky -> Alanine choices made by MPNN!).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LIGANDMPNN_DIR = os.environ.get("LIGANDMPNN_DIR", "")
if LIGANDMPNN_DIR and Path(LIGANDMPNN_DIR).exists():
    sys.path.insert(0, LIGANDMPNN_DIR)
elif (REPO_ROOT / "LigandMPNN").exists():
    sys.path.insert(0, str(REPO_ROOT / "LigandMPNN"))

from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str  # noqa: E402
from model_utils import ProteinMPNN  # noqa: E402

SCRATCH = Path(os.environ.get("MINIMPNN_SCRATCH_DIR", str(REPO_ROOT / "data")))
PDB_DIR = SCRATCH / "raw" / "tsuboyama_pdbs"
OUT_DIR = Path(os.environ.get("MINIMPNN_OUT_DIR", str(REPO_ROOT / "outputs" / "audit")))
WEIGHTS_DIR = SCRATCH / "raw" / "base_weights"

# Zamyatnin (1972) amino acid side-chain / residue volumes in A^3
AA_VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}
BULKY_HYDRO = set("LIVFMWY")


def load_mpnn_model(model_type: str, ckpt_path: Path, device: torch.device) -> tuple[ProteinMPNN, int]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    atom_context_num = ckpt["atom_context_num"] if model_type == "ligand_mpnn" else 1
    k_neighbors = ckpt["num_edges"]
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=k_neighbors,
        device=device,
        atom_context_num=atom_context_num,
        model_type=model_type,
        ligand_mpnn_use_side_chain_context=0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, atom_context_num


def design_sequences_on_pdb(
    model: ProteinMPNN,
    model_type: str,
    atom_context_num: int,
    pdb_path: Path,
    device: torch.device,
    batch_size: int = 8,
    temperature: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Sample `batch_size` sequences at T=0.1 and return sequences + mean marginal probs (L, 21)."""
    torch.manual_seed(seed)
    protein_dict, _, _, _, _ = parse_PDB(
        str(pdb_path),
        device=device,
        chains=[],
        parse_all_atoms=False,
        parse_atoms_with_zero_occupancy=False,
    )
    L = protein_dict["R_idx"].shape[0]
    protein_dict["chain_mask"] = torch.ones(L, device=device, dtype=torch.int32)
    protein_dict["membrane_per_residue_labels"] = torch.zeros(L, device=device, dtype=torch.int32)

    feature_dict = featurize(
        protein_dict,
        cutoff_for_score=8.0,
        use_atom_context=1,
        number_of_ligand_atoms=atom_context_num,
        model_type=model_type,
    )
    feature_dict["batch_size"] = batch_size
    feature_dict["temperature"] = temperature
    feature_dict["bias"] = torch.zeros((1, L, 21), device=device, dtype=torch.float32)
    feature_dict["symmetry_residues"] = [[]]
    feature_dict["symmetry_weights"] = [[]]
    feature_dict["randn"] = torch.randn((batch_size, L), device=device)

    with torch.no_grad():
        out = model.sample(feature_dict)
        S = out["S"].cpu().numpy()  # (B, L)
        probs = out["sampling_probs"].mean(dim=0).cpu().numpy()  # (L, 21)

    seqs = ["".join(restype_int_to_str[int(x)] for x in row) for row in S]
    return seqs, probs


def seq_core_stats(seq: str, core_indices: list[int]) -> tuple[float, float, float]:
    if not core_indices:
        return np.nan, np.nan, np.nan
    aas = [seq[i] for i in core_indices]
    ala_frac = sum(a == "A" for a in aas) / len(aas)
    bulky_frac = sum(a in BULKY_HYDRO for a in aas) / len(aas)
    vol = float(np.mean([AA_VOLUME.get(a, 130.0) for a in aas]))
    return ala_frac, bulky_frac, vol


def main() -> None:
    device = torch.device("cpu")  # Fast & deterministic across 408 tiny 40-72 aa graphs
    scaff_df = pd.read_csv(OUT_DIR / "scaffold_structural_summary.csv")
    singles_df = pd.read_csv(OUT_DIR / "single_mutants_with_burial.csv")

    # Build lookup of core positions (rSASA < 0.10) and WT residue per scaffold from Bio.PDB / singles
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley
    from audit_step3_dataset_and_burial import AA3_TO_1, MAX_SASA

    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()

    core_map: dict[str, list[int]] = {}
    surf_map: dict[str, list[int]] = {}
    wt_seq_map: dict[str, str] = {}

    for pdb_f in scaff_df["pdb_file"]:
        struct = parser.get_structure(pdb_f, str(PDB_DIR / pdb_f))
        m = next(struct.get_models())
        sr.compute(m, level="R")
        residues = [r for r in m.get_residues() if r.id[0] == " " and r.resname in MAX_SASA]
        c_idx, s_idx, w_aas = [], [], []
        for idx, r in enumerate(residues):
            if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
                continue
            rsasa = float(r.sasa) / MAX_SASA[r.resname]
            aa = AA3_TO_1[r.resname]
            i_cur = len(w_aas)
            w_aas.append(aa)
            if rsasa < 0.10:
                c_idx.append(i_cur)
            elif rsasa >= 0.25:
                s_idx.append(i_cur)
        core_map[pdb_f] = c_idx
        surf_map[pdb_f] = s_idx
        wt_seq_map[pdb_f] = "".join(w_aas)

    # Filter to scaffolds that have a folded WT (dG_ML >= 2.0 kcal/mol) and >= 4 core residues
    csv_wt = pd.read_csv(
        SCRATCH / "data" / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv",
        usecols=["WT_name", "mut_type", "dG_ML"],
        low_memory=False,
    )
    csv_wt["dG_num"] = pd.to_numeric(csv_wt["dG_ML"], errors="coerce")
    csv_wt_only = csv_wt[
        (csv_wt["mut_type"] == "wt")
        & (~csv_wt["WT_name"].str.contains(r"\.pdb_[A-Z]\d+[A-Z]", regex=True, na=False))
    ].copy()
    csv_wt_only["pdb_file"] = csv_wt_only["WT_name"].str.replace("|", ":", regex=False)
    csv_wt_only["pdb_file"] = np.where(
        csv_wt_only["pdb_file"].str.endswith(".pdb"),
        csv_wt_only["pdb_file"],
        csv_wt_only["pdb_file"] + ".pdb",
    )
    wt_dg_by_pdb = csv_wt_only.groupby("pdb_file")["dG_num"].median().to_dict()

    scaff_df["wt_dG"] = scaff_df["pdb_file"].map(wt_dg_by_pdb)
    eval_scaffs = scaff_df[(scaff_df["wt_dG"] >= 2.0) & (scaff_df["n_core_sasa"] >= 4)].copy()
    print(f"Evaluating baseline MPNN models on {len(eval_scaffs)} well-folded miniprotein backbones (WT dG >= 2.0, >=4 core sites)...")

    # Experimental single-mutant ddG lookup: (pdb_file, pos0, to_aa) -> ddG_ML_num
    ddg_lookup = (
        singles_df.groupby(["pdb_file", "pos0", "to_aa"])["ddG_ML_num"]
        .median()
        .to_dict()
    )

    models_cfg = {
        "protein_mpnn": ("protein_mpnn", WEIGHTS_DIR / "proteinmpnn_v_48_020.pt"),
        "soluble_mpnn": ("soluble_mpnn", WEIGHTS_DIR / "solublempnn_v_48_020.pt"),
        "ligand_mpnn": ("ligand_mpnn", WEIGHTS_DIR / "ligandmpnn_v_32_010_25.pt"),
    }
    loaded_models = {
        name: load_mpnn_model(mtype, ckpt, device)
        for name, (mtype, ckpt) in models_cfg.items()
    }

    ala_idx = alphabet.index("A")
    records = []
    mpnn_core_mut_ddgs: dict[str, list[dict]] = {k: [] for k in models_cfg}

    for row in eval_scaffs.itertuples(index=False):
        pdb_f = row.pdb_file
        wt_seq = wt_seq_map[pdb_f]
        c_idx = core_map[pdb_f]
        s_idx = surf_map[pdb_f]

        wt_ala, wt_bulky, wt_vol = seq_core_stats(wt_seq, c_idx)
        wt_surf_ala = sum(wt_seq[i] == "A" for i in s_idx) / max(len(s_idx), 1)

        rec = {
            "pdb_file": pdb_f,
            "origin": row.origin,
            "fold_class": row.fold_class,
            "length": row.length,
            "n_core": len(c_idx),
            "wt_dG": row.wt_dG,
            "wt_core_ala": wt_ala,
            "wt_core_bulky": wt_bulky,
            "wt_core_vol": wt_vol,
            "wt_surf_ala": wt_surf_ala,
        }

        for mname, (mtype, _) in models_cfg.items():
            model, atom_ctx = loaded_models[mname]
            seqs, probs = design_sequences_on_pdb(
                model, mtype, atom_ctx, PDB_DIR / pdb_f, device, batch_size=8, temperature=0.1
            )
            if len(seqs[0]) != len(wt_seq):
                continue

            stats_batch = [seq_core_stats(s, c_idx) for s in seqs]
            rec[f"{mname}_core_ala"] = float(np.mean([x[0] for x in stats_batch]))
            rec[f"{mname}_core_bulky"] = float(np.mean([x[1] for x in stats_batch]))
            rec[f"{mname}_core_vol"] = float(np.mean([x[2] for x in stats_batch]))
            rec[f"{mname}_core_ala_prob"] = float(probs[c_idx, ala_idx].mean())
            rec[f"{mname}_surf_ala"] = float(
                np.mean([sum(s[i] == "A" for i in s_idx) / max(len(s_idx), 1) for s in seqs])
            )

            # Check experimental single-mutant ddG of MPNN's top/sampled core substitutions!
            for s in seqs:
                for pos in c_idx:
                    wt_aa = wt_seq[pos]
                    des_aa = s[pos]
                    if des_aa == wt_aa:
                        continue
                    exp_ddg = ddg_lookup.get((pdb_f, pos, des_aa), None)
                    if exp_ddg is not None:
                        mpnn_core_mut_ddgs[mname].append({
                            "pdb_file": pdb_f,
                            "fold_class": row.fold_class,
                            "pos0": pos,
                            "wt_aa": wt_aa,
                            "des_aa": des_aa,
                            "is_bulky_to_ala": (wt_aa in BULKY_HYDRO) and (des_aa == "A"),
                            "is_to_ala": des_aa == "A",
                            "exp_ddG": float(exp_ddg),
                        })

        records.append(rec)

    res_df = pd.DataFrame(records)
    res_df.to_csv(OUT_DIR / "mpnn_baseline_core_audit.csv", index=False)

    # Summarize paired comparisons (MPNN vs WT across all backbones and by fold_class!)
    fold_summary = (
        res_df.groupby("fold_class")[
            [
                "n_core", "wt_core_ala", "protein_mpnn_core_ala", "soluble_mpnn_core_ala", "ligand_mpnn_core_ala",
                "wt_core_bulky", "protein_mpnn_core_bulky", "soluble_mpnn_core_bulky", "ligand_mpnn_core_bulky",
                "wt_core_vol", "soluble_mpnn_core_vol", "ligand_mpnn_core_vol",
            ]
        ]
        .agg(["count", "mean"])
    )

    overall = {}
    for mname in models_cfg:
        diff_ala = res_df[f"{mname}_core_ala"] - res_df["wt_core_ala"]
        pval_all = float(stats.wilcoxon(res_df[f"{mname}_core_ala"], res_df["wt_core_ala"]).pvalue)
        helical = res_df[res_df["fold_class"].str.contains("all_alpha")]
        pval_hel = float(stats.wilcoxon(helical[f"{mname}_core_ala"], helical["wt_core_ala"]).pvalue) if len(helical) > 5 else np.nan

        mut_df = pd.DataFrame(mpnn_core_mut_ddgs[mname])
        b2a = mut_df[mut_df["is_bulky_to_ala"]]
        non_ala = mut_df[(mut_df["wt_aa"].isin(BULKY_HYDRO)) & (~mut_df["is_to_ala"])]

        overall[mname] = {
            "n_scaffolds": len(res_df),
            "wt_mean_core_ala_pct": round(100 * float(res_df["wt_core_ala"].mean()), 2),
            "mpnn_mean_core_ala_pct": round(100 * float(res_df[f"{mname}_core_ala"].mean()), 2),
            "wilcoxon_p_all": pval_all,
            "all_alpha_n": len(helical),
            "all_alpha_wt_core_ala_pct": round(100 * float(helical["wt_core_ala"].mean()), 2),
            "all_alpha_mpnn_core_ala_pct": round(100 * float(helical[f"{mname}_core_ala"].mean()), 2),
            "all_alpha_frac_scaffolds_ge_25pct_core_ala_wt": round(100 * float((helical["wt_core_ala"] >= 0.25).mean()), 2),
            "all_alpha_frac_scaffolds_ge_25pct_core_ala_mpnn": round(100 * float((helical[f"{mname}_core_ala"] >= 0.25).mean()), 2),
            "wilcoxon_p_all_alpha": pval_hel,
            "wt_mean_core_vol_A3": round(float(res_df["wt_core_vol"].mean()), 2),
            "mpnn_mean_core_vol_A3": round(float(res_df[f"{mname}_core_vol"].mean()), 2),
            "mpnn_chosen_bulky_to_ala_mean_exp_ddG": round(float(b2a["exp_ddG"].mean()), 3) if len(b2a) else None,
            "mpnn_chosen_bulky_to_ala_frac_destab_lt_minus1": round(100 * float((b2a["exp_ddG"] <= -1.0).mean()), 2) if len(b2a) else None,
            "mpnn_chosen_bulky_to_other_mean_exp_ddG": round(float(non_ala["exp_ddG"].mean()), 3) if len(non_ala) else None,
        }
        mut_df.to_csv(OUT_DIR / f"{mname}_core_substitutions_exp_ddg.csv", index=False)

    by_fold_records = (
        res_df.groupby("fold_class")
        .agg(
            n=("pdb_file", "count"),
            mean_len=("length", "mean"),
            mean_n_core=("n_core", "mean"),
            wt_core_ala=("wt_core_ala", lambda s: round(100 * float(s.mean()), 2)),
            pmpnn_core_ala=("protein_mpnn_core_ala", lambda s: round(100 * float(s.mean()), 2)),
            solmpnn_core_ala=("soluble_mpnn_core_ala", lambda s: round(100 * float(s.mean()), 2)),
            ligmpnn_core_ala=("ligand_mpnn_core_ala", lambda s: round(100 * float(s.mean()), 2)),
            wt_core_bulky=("wt_core_bulky", lambda s: round(100 * float(s.mean()), 2)),
            solmpnn_core_bulky=("soluble_mpnn_core_bulky", lambda s: round(100 * float(s.mean()), 2)),
            ligmpnn_core_bulky=("ligand_mpnn_core_bulky", lambda s: round(100 * float(s.mean()), 2)),
            wt_core_vol=("wt_core_vol", lambda s: round(float(s.mean()), 1)),
            solmpnn_core_vol=("soluble_mpnn_core_vol", lambda s: round(float(s.mean()), 1)),
            ligmpnn_core_vol=("ligand_mpnn_core_vol", lambda s: round(float(s.mean()), 1)),
        )
        .reset_index()
    )
    by_fold_records.to_csv(OUT_DIR / "mpnn_core_bias_by_fold.csv", index=False)

    with (OUT_DIR / "step4_mpnn_audit_summary.json").open("w") as f:
        json.dump(overall, f, indent=2)

    print("=== STEP 4 BASELINE MPNN CORE BIAS SUMMARY ===")
    print(json.dumps(overall, indent=2))
    print("\n=== BY FOLD CLASS ===")
    print(by_fold_records.to_string(index=False))


if __name__ == "__main__":
    main()
