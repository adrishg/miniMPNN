#!/usr/bin/env python3
"""Production CLI for `Interface-First -> MiniMPNN Core-Second` Sequence Design & Core Retrofitting.

Modes:
  1. `interface_first` (for new RFdiffusion / BindCraft backbones):
     - Pass 1: Standard `LigandMPNN` designs the binder in complex with the fixed target chain,
       locking in target-interface contacts and soluble surface/boundary residues.
     - Pass 2: Freezes 100% of target + binder interface (< 8.0 A to target) + boundary/surface,
       and runs `MiniMPNN` (`minimpnn_v0.pt`) ONLY on the safe internal core (`rSASA_monomer < 10%`
       and `>= 8.0 A` from target).
  2. `core_retrofit` (for existing binders with good affinity but low Tm / molten core):
     - Keeps 100% of the existing binder's interface, boundary, and surface untouched, and repacks
       ONLY the safe internal core with `MiniMPNN`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LIGANDMPNN_DIR = os.environ.get("LIGANDMPNN_DIR", "")
if LIGANDMPNN_DIR and Path(LIGANDMPNN_DIR).exists():
    sys.path.insert(0, LIGANDMPNN_DIR)
elif (REPO_ROOT / "LigandMPNN").exists():
    sys.path.insert(0, str(REPO_ROOT / "LigandMPNN"))

from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str  # noqa: E402
from model_utils import ProteinMPNN  # noqa: E402
from minimpnn.burial import classify_binder_core_and_interface, compute_monomer_rsasa_core  # noqa: E402
from minimpnn.dpo_loss import build_interface_first_randn  # noqa: E402


def load_checkpoint_model(model_type: str, ckpt_path: Path, device: torch.device) -> tuple[ProteinMPNN, int]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    actx = ckpt["atom_context_num"] if model_type == "ligand_mpnn" else 1
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=ckpt["num_edges"],
        device=device,
        atom_context_num=actx,
        model_type=model_type,
        ligand_mpnn_use_side_chain_context=0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, actx


@torch.no_grad()
def run_interface_first_pipeline(
    pdb_path: Path,
    base_model: ProteinMPNN,
    base_actx: int,
    mini_model: ProteinMPNN,
    mini_actx: int,
    binder_chain: str | None = None,
    mode: str = "interface_first",
    interface_cutoff: float = 8.0,
    num_designs: int = 8,
    temperature: float = 0.1,
    ban_core_cys: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    device = next(mini_model.parameters()).device
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    pdict, _, _, icodes, _ = parse_PDB(
        str(pdb_path),
        device=device,
        chains=[],
        parse_all_atoms=False,
        parse_atoms_with_zero_occupancy=False,
    )
    r_idx_list = list(pdict["R_idx"].cpu().numpy())
    chain_letters = [str(c).strip() for c in pdict["chain_letters"]]
    encoded_residues = [f"{c}{int(r)}{str(ic).strip()}" for c, r, ic in zip(chain_letters, r_idx_list, icodes)]
    L_tot = len(encoded_residues)

    unique_chains = sorted(set(chain_letters))
    if binder_chain is None:
        binder_chain = unique_chains[0]

    if len(unique_chains) > 1:
        part = classify_binder_core_and_interface(
            complex_path=pdb_path,
            binder_chain=binder_chain,
            interface_cutoff_angstrom=interface_cutoff,
            core_rsasa_cutoff=0.10,
        )
        safe_core_res_set = set(part["safe_core_resnames"])
        iface_count = len(part["interface_indices"])
    else:
        mono = compute_monomer_rsasa_core(pdb_path, core_rsasa_cutoff=0.10)
        safe_core_res_set = {mono["encoded_residues"][i] for i in mono["core_indices"]}
        iface_count = 0

    binder_pos = [i for i, c in enumerate(chain_letters) if c == binder_chain]
    safe_core_pos = [i for i in binder_pos if encoded_residues[i] in safe_core_res_set]
    safe_core_set = set(safe_core_pos)
    binder_noncore_pos = [i for i in binder_pos if i not in safe_core_set]

    pdict["membrane_per_residue_labels"] = torch.zeros(L_tot, dtype=torch.int32, device=device)

    if mode == "interface_first":
        cm_pass1 = torch.tensor([1 if c == binder_chain else 0 for c in chain_letters], dtype=torch.int32, device=device)
        pdict["chain_mask"] = cm_pass1
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=base_actx, model_type="ligand_mpnn")
        fd1["batch_size"] = num_designs
        fd1["temperature"] = temperature
        fd1["bias"] = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
        fd1["symmetry_residues"] = [[]]
        fd1["symmetry_weights"] = [[]]
        fd1["randn"] = torch.randn((num_designs, L_tot), generator=gen, device=device)
        out1 = base_model.sample(fd1)
        pass1_S = out1["S"]
    elif mode == "core_retrofit":
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=base_actx, model_type="ligand_mpnn")
        pass1_S = fd1["S"].repeat(num_designs, 1)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    cm_core = torch.tensor([1 if i in safe_core_set else 0 for i in range(L_tot)], dtype=torch.int32, device=device)
    pdict["chain_mask"] = cm_core
    fd2 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=mini_actx, model_type="ligand_mpnn")

    final_binder_seqs = []
    pass1_binder_seqs = []
    bias_core = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
    if ban_core_cys and safe_core_pos:
        bias_core[0, safe_core_pos, alphabet.index("C")] = -1e6

    for b_idx in range(num_designs):
        fd_b = dict(fd2)
        fd_b["S"] = pass1_S[b_idx : b_idx + 1].clone()
        fd_b["batch_size"] = 1
        fd_b["temperature"] = temperature
        fd_b["bias"] = bias_core
        fd_b["symmetry_residues"] = [[]]
        fd_b["symmetry_weights"] = [[]]
        fd_b["randn"] = build_interface_first_randn(cm_core.float(), num_orders=1, generator=gen)

        out2 = mini_model.sample(fd_b)
        s1_full = pass1_S[b_idx].cpu().numpy()
        s2_full = out2["S"][0].cpu().numpy()

        for pos in binder_noncore_pos:
            assert int(s1_full[pos]) == int(s2_full[pos]), "Interface/surface safety invariant violated!"

        p1_bseq = "".join(restype_int_to_str[int(s1_full[i])] for i in binder_pos)
        p2_bseq = "".join(restype_int_to_str[int(s2_full[i])] for i in binder_pos)
        pass1_binder_seqs.append(p1_bseq)
        final_binder_seqs.append(p2_bseq)

    binder_core_local_idx = [binder_pos.index(i) for i in safe_core_pos]
    return {
        "pdb_path": str(pdb_path),
        "binder_chain": binder_chain,
        "mode": mode,
        "binder_length": len(binder_pos),
        "n_interface_frozen": iface_count,
        "n_safe_core_repacked": len(safe_core_pos),
        "safe_core_residues": [encoded_residues[i] for i in safe_core_pos],
        "binder_core_local_indices": binder_core_local_idx,
        "pass1_base_sequences": pass1_binder_seqs,
        "pass2_minimpnn_sequences": final_binder_seqs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--binder-chain", type=str, default=None)
    parser.add_argument("--mode", choices=["interface_first", "core_retrofit"], default="interface_first")
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0.pt")
    parser.add_argument("--interface-cutoff", type=float, default=8.0)
    parser.add_argument("--num-designs", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--ban-core-cys", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    mini_m, mini_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_minimpnn, device)

    res = run_interface_first_pipeline(
        pdb_path=args.pdb,
        base_model=base_m,
        base_actx=base_ctx,
        mini_model=mini_m,
        mini_actx=mini_ctx,
        binder_chain=args.binder_chain,
        mode=args.mode,
        interface_cutoff=args.interface_cutoff,
        num_designs=args.num_designs,
        temperature=args.temperature,
        ban_core_cys=args.ban_core_cys,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
