#!/usr/bin/env python3
"""Production CLI for `Interface-First -> MiniMPNN Core-Second` Sequence Design & Core Retrofitting (v0.2).

Upgrades resolving Reviewer #3 [P0-5], [P1-4], [P2-2]:
  1. Protects ALL target-chain heavy atoms AND all non-water `HETATM` small-molecule ligands/ions/cofactors
     within `interface_cutoff` (default 8.0 A).
  2. Automatically handles sequence-free (`poly-Gly` / `poly-Ala`) raw `RFdiffusion` backbones via
     calibrated intra-chain virtual-Cb burial classification (`fallback_cb_on_poly_ala=True`).
  3. Supports `--repack-shell {strict_core,core_plus_inner_boundary}` (`rSASA < 0.10` vs `rSASA < 0.16`,
     both strictly `>= 8.0 A` from target/ligand) to relieve core-boundary steric frustration on
     Alanine-heavy `RFdiffusion` bundles.
  4. Defaults `ban_core_cys=True` (`--allow-core-cys` opt-in) and shares a single `mini_model.encode()`
     pass across all `num_designs` in Pass 2.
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

from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int  # noqa: E402
from model_utils import ProteinMPNN  # noqa: E402
from minimpnn.burial import classify_binder_core_and_interface  # noqa: E402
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
    repack_shell: str = "core_plus_inner_boundary",
    core_rsasa_cutoff: float | None = None,
    interface_cutoff: float = 8.0,
    num_designs: int = 8,
    temperature: float = 0.1,
    ban_core_cys: bool = True,
    seed: int = 42,
    pass2_model_type: str = "ligand_mpnn",
    core_ala_bias: float = 0.0,
    locked_core_resnames: list[str] | None = None,
    locked_randn: torch.Tensor | None = None,
    locked_pass1_binder_seqs: list[str] | None = None,
    use_outer_floodfill: bool = False,
) -> dict[str, object]:
    device = next(mini_model.parameters()).device
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gen_pass2 = torch.Generator(device=device)
    gen_pass2.manual_seed(seed + 10007)

    if core_rsasa_cutoff is None:
        core_rsasa_cutoff = 0.16 if repack_shell == "core_plus_inner_boundary" else 0.10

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

    part = classify_binder_core_and_interface(
        complex_path=pdb_path,
        binder_chain=binder_chain,
        interface_cutoff_angstrom=interface_cutoff,
        core_rsasa_cutoff=core_rsasa_cutoff,
        fallback_cb_on_poly_ala=True,
        use_outer_floodfill=(use_outer_floodfill and locked_core_resnames is None),
        pass1_sequence=(locked_pass1_binder_seqs[0] if locked_pass1_binder_seqs else None),
    )
    safe_core_res_set = set(locked_core_resnames) if locked_core_resnames is not None else set(part["safe_core_resnames"])
    iface_count = len(part["interface_indices"])

    binder_pos = [i for i, c in enumerate(chain_letters) if c == binder_chain]
    safe_core_pos = [i for i in binder_pos if encoded_residues[i] in safe_core_res_set]
    safe_core_set = set(safe_core_pos)
    binder_noncore_pos = [i for i in binder_pos if i not in safe_core_set]

    pdict["membrane_per_residue_labels"] = torch.zeros(L_tot, dtype=torch.int32, device=device)
    pdict["chain_mask"] = torch.tensor([1 if c == binder_chain else 0 for c in chain_letters], dtype=torch.int32, device=device)

    if locked_pass1_binder_seqs is not None:
        if len(locked_pass1_binder_seqs) != num_designs:
            raise ValueError(
                f"locked_pass1_binder_seqs count ({len(locked_pass1_binder_seqs)}) != num_designs ({num_designs})"
            )
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=base_actx, model_type="ligand_mpnn")
        pass1_S = fd1["S"].repeat(num_designs, 1).clone()
        for b_idx, bseq in enumerate(locked_pass1_binder_seqs):
            if len(bseq) != len(binder_pos):
                raise ValueError(f"locked Pass-1 sequence length ({len(bseq)}) != binder length ({len(binder_pos)})")
            for local_i, global_pos in enumerate(binder_pos):
                pass1_S[b_idx, global_pos] = restype_str_to_int[bseq[local_i]]
    elif mode == "interface_first":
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
    fd2 = featurize(
        pdict,
        cutoff_for_score=8.0,
        use_atom_context=1 if pass2_model_type == "ligand_mpnn" else 0,
        number_of_ligand_atoms=mini_actx,
        model_type=pass2_model_type,
    )

    bias_core = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
    if ban_core_cys and safe_core_pos:
        bias_core[0, safe_core_pos, alphabet.index("C")] = -1e6
    if core_ala_bias != 0.0 and safe_core_pos:
        bias_core[0, safe_core_pos, alphabet.index("A")] = float(core_ala_bias)

    h_V_enc, h_E_enc, E_idx = mini_model.encode(fd2)

    final_binder_seqs = []
    pass1_binder_seqs = []
    if locked_randn is not None:
        randn_all = locked_randn.to(device)
        if randn_all.ndim != 2 or randn_all.shape[0] < num_designs or randn_all.shape[1] != L_tot:
            raise ValueError(
                f"locked_randn shape {tuple(randn_all.shape)} incompatible with (num_designs={num_designs}, L_tot={L_tot})"
            )
    else:
        randn_all = build_interface_first_randn(cm_core.float(), num_orders=num_designs, generator=gen_pass2)

    for b_idx in range(num_designs):
        fd_b = {
            "h_V": h_V_enc,
            "h_E": h_E_enc,
            "E_idx": E_idx,
            "X": fd2["X"],
            "mask": fd2["mask"],
            "chain_mask": fd2["chain_mask"],
            "S": pass1_S[b_idx : b_idx + 1].clone(),
            "batch_size": 1,
            "temperature": temperature,
            "bias": bias_core,
            "symmetry_residues": [[]],
            "symmetry_weights": [[]],
            "randn": randn_all[b_idx : b_idx + 1],
        }
        out2 = _sample_from_preencoded(mini_model, fd_b)
        s1_full = pass1_S[b_idx].cpu().numpy()
        s2_full = out2[0].cpu().numpy()

        for pos in binder_noncore_pos:
            assert int(s1_full[pos]) == int(s2_full[pos]), "Interface/surface safety invariant violated!"

        pass1_binder_seqs.append("".join(restype_int_to_str[int(s1_full[i])] for i in binder_pos))
        final_binder_seqs.append("".join(restype_int_to_str[int(s2_full[i])] for i in binder_pos))

    binder_core_local_idx = [binder_pos.index(i) for i in safe_core_pos]
    return {
        "pdb_path": str(pdb_path),
        "binder_chain": binder_chain,
        "mode": mode,
        "repack_shell": repack_shell,
        "core_rsasa_cutoff": core_rsasa_cutoff,
        "used_cb_fallback": bool(part["used_cb_fallback"]),
        "binder_length": len(binder_pos),
        "n_interface_frozen": iface_count,
        "n_safe_core_repacked": len(safe_core_pos),
        "safe_core_residues": [encoded_residues[i] for i in safe_core_pos],
        "binder_core_local_indices": binder_core_local_idx,
        "pass1_base_sequences": pass1_binder_seqs,
        "pass2_minimpnn_sequences": final_binder_seqs,
    }


def _sample_from_preencoded(model: ProteinMPNN, fd: dict[str, object]) -> torch.Tensor:
    import torch.nn.functional as F
    from model_utils import cat_neighbors_nodes

    B = int(fd["batch_size"])
    h_V = fd["h_V"].expand(B, -1, -1).clone()
    h_E = fd["h_E"].expand(B, -1, -1, -1)
    E_idx = fd["E_idx"].expand(B, -1, -1)
    mask = fd["mask"].expand(B, -1)
    S_true = fd["S"].expand(B, -1)
    chain_mask = (fd["mask"] * fd["chain_mask"]).expand(B, -1)
    bias = fd["bias"].expand(B, -1, -1)
    randn = fd["randn"]
    temperature = float(fd["temperature"])

    L = h_V.shape[1]
    device = h_V.device
    decoding_order = torch.argsort((chain_mask + 0.0001) * torch.abs(randn), dim=-1)

    perm_rev = F.one_hot(decoding_order, num_classes=L).float()
    tril_s = 1.0 - torch.triu(torch.ones((L, L), device=device, dtype=torch.float32))
    ord_bw = torch.einsum("ij,biq,bjp->bqp", tril_s, perm_rev, perm_rev)
    m_att = torch.gather(ord_bw, 2, E_idx).unsqueeze(-1)
    m_1d = mask.view(B, L, 1, 1)
    mask_bw = m_1d * m_att
    mask_fw = m_1d * (1.0 - m_att)

    S = torch.zeros((B, L), dtype=torch.long, device=device)
    h_S = torch.zeros_like(h_V)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]
    h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc = cat_neighbors_nodes(h_V, h_EX_enc, E_idx)
    h_EXV_enc_fw = mask_fw * h_EXV_enc

    for t_ in range(L):
        t = decoding_order[:, t_]
        chain_mask_t = torch.gather(chain_mask, 1, t[:, None])[:, 0]
        mask_t = torch.gather(mask, 1, t[:, None])[:, 0]
        bias_t = torch.gather(bias, 1, t[:, None, None].repeat(1, 1, 21))[:, 0, :]

        E_idx_t = torch.gather(E_idx, 1, t[:, None, None].repeat(1, 1, E_idx.shape[-1]))
        h_E_t = torch.gather(h_E, 1, t[:, None, None, None].repeat(1, 1, h_E.shape[-2], h_E.shape[-1]))
        h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
        h_EXV_enc_t = torch.gather(h_EXV_enc_fw, 1, t[:, None, None, None].repeat(1, 1, h_EXV_enc_fw.shape[-2], h_EXV_enc_fw.shape[-1]))
        mask_bw_t = torch.gather(mask_bw, 1, t[:, None, None, None].repeat(1, 1, mask_bw.shape[-2], mask_bw.shape[-1]))

        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
            h_V_t = torch.gather(h_V_stack[l_idx], 1, t[:, None, None].repeat(1, 1, h_V.shape[-1]))
            h_ESV_t = mask_bw_t * h_ESV_t + h_EXV_enc_t
            h_V_stack[l_idx + 1].scatter_(1, t[:, None, None].repeat(1, 1, h_V.shape[-1]), layer(h_V_t, h_ESV_t, mask_V=mask_t[:, None]))

        h_V_out_t = torch.gather(h_V_stack[-1], 1, t[:, None, None].repeat(1, 1, h_V.shape[-1]))[:, 0]
        logits = (model.W_out(h_V_out_t) + bias_t) / temperature
        probs = F.softmax(logits[:, :20], dim=-1)
        S_sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        S_true_t = torch.gather(S_true, 1, t[:, None])[:, 0]
        S_t = (S_sampled * chain_mask_t + S_true_t * (1.0 - chain_mask_t)).long()
        h_S.scatter_(1, t[:, None, None].repeat(1, 1, h_S.shape[-1]), model.W_s(S_t)[:, None, :])
        S.scatter_(1, t[:, None], S_t[:, None])

    return S


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--binder-chain", type=str, default=None)
    parser.add_argument("--mode", choices=["interface_first", "core_retrofit"], default="interface_first")
    parser.add_argument("--repack-shell", choices=["strict_core", "core_plus_inner_boundary"], default="core_plus_inner_boundary")
    parser.add_argument("--core-rsasa-cutoff", type=float, default=None)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0_2.pt")
    parser.add_argument("--pass2-model-type", choices=["ligand_mpnn", "protein_mpnn"], default="ligand_mpnn")
    parser.add_argument("--core-ala-bias", type=float, default=0.0, help="Optional logit bias on Ala in safe core (e.g. -1.2 for Arm 2b)")
    parser.add_argument("--locked-core-json", type=Path, default=None, help="JSON list of locked safe_core_resnames for paired arms")
    parser.add_argument("--locked-randn-pt", type=Path, default=None, help="Torch .pt tensor of locked Pass-2 randn orders for paired arms")
    parser.add_argument("--locked-pass1-json", type=Path, default=None, help="JSON list of locked Pass-1 binder sequences for paired arms")
    parser.add_argument("--use-outer-floodfill", action="store_true", help="Use 0.50 A 3D bulk-solvent flood-fill + modal Leu occlusion mask")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interface-cutoff", type=float, default=8.0)
    parser.add_argument("--num-designs", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--allow-core-cys", action="store_true", help="Opt-in to allow free Cys in repacked core (banned by default)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    mini_m, mini_ctx = load_checkpoint_model(args.pass2_model_type, args.checkpoint_minimpnn, device)

    locked_core = None
    if args.locked_core_json is not None:
        if not args.locked_core_json.exists():
            raise FileNotFoundError(f"--locked-core-json not found: {args.locked_core_json}")
        locked_core = json.loads(args.locked_core_json.read_text())

    locked_randn = None
    if args.locked_randn_pt is not None:
        if not args.locked_randn_pt.exists():
            raise FileNotFoundError(f"--locked-randn-pt not found: {args.locked_randn_pt}")
        locked_randn = torch.load(str(args.locked_randn_pt), map_location=device)

    locked_pass1 = None
    if args.locked_pass1_json is not None:
        if not args.locked_pass1_json.exists():
            raise FileNotFoundError(f"--locked-pass1-json not found: {args.locked_pass1_json}")
        locked_pass1 = json.loads(args.locked_pass1_json.read_text())

    res = run_interface_first_pipeline(
        pdb_path=args.pdb,
        base_model=base_m,
        base_actx=base_ctx,
        mini_model=mini_m,
        mini_actx=mini_ctx,
        binder_chain=args.binder_chain,
        mode=args.mode,
        repack_shell=args.repack_shell,
        core_rsasa_cutoff=args.core_rsasa_cutoff,
        interface_cutoff=args.interface_cutoff,
        num_designs=args.num_designs,
        temperature=args.temperature,
        ban_core_cys=not args.allow_core_cys,
        seed=args.seed,
        pass2_model_type=args.pass2_model_type,
        core_ala_bias=args.core_ala_bias,
        locked_core_resnames=locked_core,
        locked_randn=locked_randn,
        locked_pass1_binder_seqs=locked_pass1,
        use_outer_floodfill=args.use_outer_floodfill,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
