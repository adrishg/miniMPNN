"""Production `Interface-First -> MiniMPNN Core-Second` Sequence Design & Core Retrofitting API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .burial import classify_binder_core_and_interface
from .dpo_loss import build_interface_first_randn


def _ensure_ligandmpnn_importable():
    """Import upstream LigandMPNN modules with a clear, actionable ImportError if unavailable."""
    try:
        from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int
        from model_utils import ProteinMPNN, cat_neighbors_nodes

        return alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int, ProteinMPNN, cat_neighbors_nodes
    except ImportError:
        repo_root = Path(__file__).resolve().parents[1]
        candidates = [
            Path(os.environ["LIGANDMPNN_DIR"]) if os.environ.get("LIGANDMPNN_DIR") else None,
            repo_root / "LigandMPNN",
            Path.cwd() / "LigandMPNN",
        ]
        for cand in candidates:
            if cand is not None and cand.exists() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        try:
            from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int
            from model_utils import ProteinMPNN, cat_neighbors_nodes

            return alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int, ProteinMPNN, cat_neighbors_nodes
        except ImportError as exc:
            raise ImportError(
                "Could not import upstream LigandMPNN (`data_utils` / `model_utils`, which also requires `ProDy`).\n"
                "Please clone https://github.com/dauparas/LigandMPNN, install its dependencies "
                "(`pip install -r LigandMPNN/requirements.txt`), and set `export LIGANDMPNN_DIR=/path/to/LigandMPNN`."
            ) from exc


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def _safe_torch_load(path: Path, map_location) -> object:
    """Load checkpoint cleanly across PyTorch 2.1–2.15+ (tries weights_only=True first)."""
    try:
        return torch.load(str(path), map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location=map_location)
    except Exception:
        return torch.load(str(path), map_location=map_location, weights_only=False)


def load_checkpoint_model(model_type: str, ckpt_path: Path, device: torch.device):
    """Load a LigandMPNN / ProteinMPNN / MiniMPNN checkpoint onto `device` in eval mode."""
    _, _, _, _, _, ProteinMPNN, _ = _ensure_ligandmpnn_importable()
    ckpt = _safe_torch_load(Path(ckpt_path), map_location=device)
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


def _sample_from_preencoded(
    model: torch.nn.Module,
    fd: dict[str, object],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Autoregressive MPNN decoder from pre-encoded `(h_V, h_E, E_idx)` with exact `mask_V[:, None]` broadcast."""
    _, _, _, _, _, _, cat_neighbors_nodes = _ensure_ligandmpnn_importable()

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
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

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
            h_V_stack[l_idx + 1].scatter_(
                1, t[:, None, None].repeat(1, 1, h_V.shape[-1]), layer(h_V_t, h_ESV_t, mask_V=mask_t[:, None])
            )

        h_V_out_t = torch.gather(h_V_stack[-1], 1, t[:, None, None].repeat(1, 1, h_V.shape[-1]))[:, 0]
        logits = (model.W_out(h_V_out_t) + bias_t) / temperature
        probs = F.softmax(logits[:, :20], dim=-1)
        S_sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        S_true_t = torch.gather(S_true, 1, t[:, None])[:, 0]
        S_t = (S_sampled * chain_mask_t + S_true_t * (1.0 - chain_mask_t)).long()
        h_S.scatter_(1, t[:, None, None].repeat(1, 1, h_S.shape[-1]), model.W_s(S_t)[:, None, :])
        S.scatter_(1, t[:, None], S_t[:, None])

    return S


@torch.no_grad()
def run_interface_first_pipeline(
    pdb_path: Path,
    base_model: torch.nn.Module | None,
    base_actx: int,
    mini_model: torch.nn.Module,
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
    """Run two-pass `Interface-First -> MiniMPNN Core-Second` sequence design or core retrofitting."""
    alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int, _, _ = _ensure_ligandmpnn_importable()

    if pdb_path.suffix.lower() in (".cif", ".mmcif"):
        raise ValueError(
            f"Upstream LigandMPNN parse_PDB requires a .pdb file (got {pdb_path.name}). "
            "Convert mmCIF to PDB first (e.g., via Bio.PDB.PDBIO)."
        )
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

    device = next(mini_model.parameters()).device
    torch.manual_seed(seed)
    gen_pass1 = torch.Generator(device=device).manual_seed(seed)
    gen_pass2 = torch.Generator(device=device).manual_seed(seed + 10007)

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
    elif binder_chain not in unique_chains:
        raise ValueError(f"Binder chain '{binder_chain}' not found in {pdb_path.name}; available chains: {unique_chains}")

    binder_pos = [i for i, c in enumerate(chain_letters) if c == binder_chain]
    pdict["membrane_per_residue_labels"] = torch.zeros(L_tot, dtype=torch.int32, device=device)
    pdict["chain_mask"] = torch.tensor([1 if c == binder_chain else 0 for c in chain_letters], dtype=torch.int32, device=device)

    eff_base_actx = base_actx if base_actx > 0 else mini_actx
    if locked_pass1_binder_seqs is not None:
        if len(locked_pass1_binder_seqs) != num_designs:
            raise ValueError(
                f"locked_pass1_binder_seqs count ({len(locked_pass1_binder_seqs)}) != num_designs ({num_designs})"
            )
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=eff_base_actx, model_type="ligand_mpnn")
        pass1_S = fd1["S"].repeat(num_designs, 1).clone()
        for b_idx, bseq in enumerate(locked_pass1_binder_seqs):
            if len(bseq) != len(binder_pos):
                raise ValueError(f"locked Pass-1 sequence length ({len(bseq)}) != binder length ({len(binder_pos)})")
            for local_i, global_pos in enumerate(binder_pos):
                pass1_S[b_idx, global_pos] = restype_str_to_int[bseq[local_i]]
    elif mode == "interface_first":
        if base_model is None:
            raise ValueError("--checkpoint-base is required in mode='interface_first' when locked_pass1_binder_seqs is not set")
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=eff_base_actx, model_type="ligand_mpnn")
        fd1["batch_size"] = num_designs
        fd1["temperature"] = temperature
        fd1["bias"] = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
        fd1["symmetry_residues"] = [[]]
        fd1["symmetry_weights"] = [[]]
        fd1["randn"] = torch.randn((num_designs, L_tot), generator=gen_pass1, device=device)
        h_V1, h_E1, E_idx1 = base_model.encode(fd1)
        fd1["h_V"], fd1["h_E"], fd1["E_idx"] = h_V1, h_E1, E_idx1
        pass1_S = _sample_from_preencoded(base_model, fd1, generator=gen_pass1)
    elif mode == "core_retrofit":
        fd1 = featurize(pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=eff_base_actx, model_type="ligand_mpnn")
        pass1_S = fd1["S"].repeat(num_designs, 1)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pass1_binder_seqs_list = [
        "".join(restype_int_to_str[int(pass1_S[b_i, pos].item())] for pos in binder_pos)
        for b_i in range(num_designs)
    ]

    # Classify safe core AFTER Pass 1 so `--use-outer-floodfill` works seamlessly on raw poly-Gly RFdiffusion PDBs
    part = classify_binder_core_and_interface(
        complex_path=pdb_path,
        binder_chain=binder_chain,
        interface_cutoff_angstrom=interface_cutoff,
        core_rsasa_cutoff=core_rsasa_cutoff,
        fallback_cb_on_poly_ala=True,
        use_outer_floodfill=(use_outer_floodfill and locked_core_resnames is None),
        pass1_sequence=(pass1_binder_seqs_list[0] if (use_outer_floodfill and locked_core_resnames is None) else None),
    )
    safe_core_res_set = set(locked_core_resnames) if locked_core_resnames is not None else set(part["safe_core_resnames"])
    iface_count = len(part["interface_indices"])

    safe_core_pos = [i for i in binder_pos if encoded_residues[i] in safe_core_res_set]
    safe_core_set = set(safe_core_pos)
    binder_noncore_pos = [i for i in binder_pos if i not in safe_core_set]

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

    if locked_randn is not None:
        randn_all = locked_randn.to(device)
        if randn_all.ndim != 2 or randn_all.shape[0] < num_designs or randn_all.shape[1] != L_tot:
            raise ValueError(
                f"locked_randn shape {tuple(randn_all.shape)} incompatible with (num_designs={num_designs}, L_tot={L_tot})"
            )
    else:
        randn_all = build_interface_first_randn(cm_core.float(), num_orders=num_designs, generator=gen_pass2)

    final_binder_seqs = []
    pass1_binder_seqs = []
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
        out2 = _sample_from_preencoded(mini_model, fd_b, generator=gen_pass2)
        s1_full = pass1_S[b_idx].cpu().numpy()
        s2_full = out2[0].cpu().numpy()

        for pos in binder_noncore_pos:
            if int(s1_full[pos]) != int(s2_full[pos]):
                raise RuntimeError(f"Interface/surface safety invariant violated at residue {encoded_residues[pos]}!")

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


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--binder-chain", type=str, default=None)
    parser.add_argument("--mode", choices=["interface_first", "core_retrofit"], default="interface_first")
    parser.add_argument("--repack-shell", choices=["strict_core", "core_plus_inner_boundary"], default="core_plus_inner_boundary")
    parser.add_argument("--core-rsasa-cutoff", type=float, default=None)
    parser.add_argument("--checkpoint-base", type=Path, default=None, help="Required for mode=interface_first unless --locked-pass1-json is provided")
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=repo_root / "weights" / "minimpnn_v0_2.pt")
    parser.add_argument("--pass2-model-type", choices=["ligand_mpnn", "protein_mpnn"], default="ligand_mpnn")
    parser.add_argument("--core-ala-bias", type=float, default=0.0, help="Optional logit bias on Ala in safe core (e.g. -1.2)")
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
    parser.add_argument("--out-fasta", type=Path, default=None, help="Optional FASTA file for Pass-2 designed sequences")
    parser.add_argument("--quiet", action="store_true", help="Suppress full JSON stdout dump when --out-json is set")
    args = parser.parse_args()

    device = resolve_device(args.device)

    locked_core = None
    if args.locked_core_json is not None:
        if not args.locked_core_json.exists():
            raise FileNotFoundError(f"--locked-core-json not found: {args.locked_core_json}")
        locked_core = json.loads(args.locked_core_json.read_text())

    locked_randn = None
    if args.locked_randn_pt is not None:
        if not args.locked_randn_pt.exists():
            raise FileNotFoundError(f"--locked-randn-pt not found: {args.locked_randn_pt}")
        locked_randn = torch.load(str(args.locked_randn_pt), map_location=device, weights_only=True)

    locked_pass1 = None
    if args.locked_pass1_json is not None:
        if not args.locked_pass1_json.exists():
            raise FileNotFoundError(f"--locked-pass1-json not found: {args.locked_pass1_json}")
        locked_pass1 = json.loads(args.locked_pass1_json.read_text())

    mini_m, mini_ctx = load_checkpoint_model(args.pass2_model_type, args.checkpoint_minimpnn, device)
    base_m, base_ctx = (None, mini_ctx)
    if args.mode == "interface_first" and locked_pass1 is None:
        if args.checkpoint_base is None:
            raise ValueError("--checkpoint-base is required when --mode interface_first and --locked-pass1-json is omitted")
        base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    elif args.checkpoint_base is not None:
        base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)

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
    if not args.quiet:
        print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    if args.out_fasta:
        args.out_fasta.parent.mkdir(parents=True, exist_ok=True)
        stem = args.pdb.stem
        fa_lines = []
        for idx, seq in enumerate(res["pass2_minimpnn_sequences"]):
            fa_lines.append(f">{stem}_minimpnn_d{idx} chain={res['binder_chain']} mode={res['mode']} n_core={res['n_safe_core_repacked']}")
            fa_lines.append(seq)
        args.out_fasta.write_text("\n".join(fa_lines) + "\n")


if __name__ == "__main__":
    main()
