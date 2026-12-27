#!/usr/bin/env python3
"""Turnkey Hive GPU Orchestrator for Wave 1 Pilot (`Arms 2, 2b, 8, 9, 10` + optional `v0.3` ablation).

Given a directory of raw `poly-Gly` `RFdiffusion` backbones (monomers or complexes), for each
backbone:
  1. Runs `Arm 1` (`Pass-1 Base LigandMPNN`) once to generate `num_exteriors` (default 2)
     independent exterior sequences (`pass1_sequences.json`).
  2. For each Pass-1 exterior trajectory `s`, computes and locks the exact external-envelope core
     mask (`rSASA_occ < 0.10` and, on all-atom PDBs, `rSASA_outer < 0.12`, strictly `>= 8.0 A` from
     `Target U HETATM`) -> `locked_safe_core_{s}.json` and `locked_pass2_randn_{s}.pt`.
  3. Runs paired fixed-backbone arms on 100% identical locked Pass-1 exterior, locked core mask,
     and locked Pass-2 decoding permutation:
     - `Arm 2`:  `Base LigandMPNN` 2-Pass control
     - `Arm 2b`: `Base + Heuristic Ala-Pen (-1.2)`
     - `Arm 8`:  `MiniMPNN v0.2` (primary checkpoint)
     - `Arm 8_v03` (optional `--checkpoint-v03`): `MiniMPNN v0.3` ablation
  4. Optionally (`--run-bb-breathe`) threads each Pass-1 exterior onto the backbone, runs
     Rigid-Cylinder `BB-Breathe` (`bb_breathe_relax.py`), restores original Pass-1 core labels,
     and executes `Arm 9 (BB-Breathe + Base)` and `Arm 10 (BB-Breathe + MiniMPNN v0.2)` on
     100% identical opened coordinates, exterior sequence, core mask, and decoding permutation.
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

from data_utils import featurize, parse_PDB, restype_int_to_str  # noqa: E402
from minimpnn.burial import classify_binder_core_and_interface  # noqa: E402
from minimpnn.dpo_loss import build_interface_first_randn  # noqa: E402
from scripts.minimpnn_interface_first_design import load_checkpoint_model, run_interface_first_pipeline  # noqa: E402


@torch.no_grad()
def _generate_pass1_exteriors(
    pdb_path: Path,
    base_model: torch.nn.Module,
    base_actx: int,
    binder_chain: str,
    num_exteriors: int,
    temperature: float,
    seed: int,
    device: torch.device,
) -> tuple[list[str], list[str], list[int], int]:
    """Run Pass-1 Base LigandMPNN once and return binder sequences, encoded residues, binder indices, and L_tot."""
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
    binder_pos = [i for i, c in enumerate(chain_letters) if c == binder_chain]

    pdict["membrane_per_residue_labels"] = torch.zeros(L_tot, dtype=torch.int32, device=device)
    pdict["chain_mask"] = torch.tensor([1 if c == binder_chain else 0 for c in chain_letters], dtype=torch.int32, device=device)

    fd1 = featurize(
        pdict,
        cutoff_for_score=8.0,
        use_atom_context=1,
        number_of_ligand_atoms=base_actx,
        model_type="ligand_mpnn",
    )
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    fd1["batch_size"] = num_exteriors
    fd1["temperature"] = temperature
    fd1["bias"] = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
    fd1["symmetry_residues"] = [[]]
    fd1["symmetry_weights"] = [[]]
    fd1["randn"] = torch.randn((num_exteriors, L_tot), generator=gen, device=device)

    out1 = base_model.sample(fd1)
    pass1_S = out1["S"].cpu().numpy()
    pass1_binder_seqs = [
        "".join(restype_int_to_str[int(pass1_S[b_i, pos])] for pos in binder_pos)
        for b_i in range(num_exteriors)
    ]
    return pass1_binder_seqs, encoded_residues, binder_pos, L_tot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-dir", type=Path, required=True, help="Directory of raw poly-Gly RFdiffusion PDBs")
    parser.add_argument("--binder-chain", type=str, default="A")
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0_2.pt")
    parser.add_argument("--checkpoint-v03", type=Path, default=None, help="Optional v0.3 ablation checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-exteriors", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--interface-cutoff", type=float, default=8.0)
    parser.add_argument("--use-outer-floodfill", action="store_true")
    parser.add_argument("--run-bb-breathe", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    v2_m, v2_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_minimpnn, device)
    v3_m, v3_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_v03, device) if args.checkpoint_v03 else (None, 0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pdbs = sorted(args.backbone_dir.glob("*.pdb"))
    manifest = []

    arm_specs = [
        ("arm2_base_2pass", base_m, base_ctx, 0.0),
        ("arm2b_heuristic_ala_pen", base_m, base_ctx, -1.2),
        ("arm8_minimpnn_v0_2", v2_m, v2_ctx, 0.0),
    ]
    if v3_m is not None:
        arm_specs.append(("arm8_ablation_v0_3", v3_m, v3_ctx, 0.0))

    for b_idx, pdb_path in enumerate(pdbs):
        stem = pdb_path.stem
        b_dir = args.out_dir / stem
        b_dir.mkdir(parents=True, exist_ok=True)

        # 1. Run Arm 1 (Pass-1 Base LigandMPNN) once per backbone
        pass1_seqs, encoded_residues, binder_pos, L_tot = _generate_pass1_exteriors(
            pdb_path=pdb_path,
            base_model=base_m,
            base_actx=base_ctx,
            binder_chain=args.binder_chain,
            num_exteriors=args.num_exteriors,
            temperature=args.temperature,
            seed=args.seed + b_idx,
            device=device,
        )
        (b_dir / "pass1_sequences.json").write_text(json.dumps(pass1_seqs, indent=2))

        bb_results: dict[str, object] = {
            "backbone": stem,
            "binder_chain": args.binder_chain,
            "use_outer_floodfill": bool(args.use_outer_floodfill),
            "trajectories": [],
            "arms": {"arm1_base_1pass": list(pass1_seqs)},
        }
        for arm_name, _, _, _ in arm_specs:
            bb_results["arms"][arm_name] = []
        if args.run_bb_breathe:
            bb_results["arms"]["arm9_bb_breathe_base"] = []
            bb_results["arms"]["arm10_bb_breathe_minimpnn_v0_2"] = []

        valid_trajs = 0
        for s_idx, p1_seq in enumerate(pass1_seqs):
            traj_seed = args.seed + b_idx * 100 + s_idx

            # 2. Compute & lock exact per-trajectory safe-core mask and Pass-2 decoding order
            part = classify_binder_core_and_interface(
                complex_path=pdb_path,
                binder_chain=args.binder_chain,
                interface_cutoff_angstrom=args.interface_cutoff,
                core_rsasa_cutoff=0.10,
                fallback_cb_on_poly_ala=True,
                use_outer_floodfill=args.use_outer_floodfill,
                pass1_sequence=p1_seq,
            )
            locked_core = list(part["safe_core_resnames"])
            if len(locked_core) < 4:
                print(f"[SKIP traj {s_idx}] {stem}: only {len(locked_core)} safe core sites (< 4)", flush=True)
                continue

            core_json = b_dir / f"locked_safe_core_{s_idx}.json"
            core_json.write_text(json.dumps(locked_core, indent=2))

            locked_core_set = set(locked_core)
            safe_core_pos = {i for i in binder_pos if encoded_residues[i] in locked_core_set}
            cm_core = torch.tensor([1 if i in safe_core_pos else 0 for i in range(L_tot)], dtype=torch.float32, device=device)
            gen_p2 = torch.Generator(device=device).manual_seed(traj_seed + 10007)
            locked_randn = build_interface_first_randn(cm_core, num_orders=1, generator=gen_p2)
            randn_pt = b_dir / f"locked_pass2_randn_{s_idx}.pt"
            torch.save(locked_randn.cpu(), str(randn_pt))

            traj_meta: dict[str, object] = {
                "trajectory": s_idx,
                "seed": traj_seed,
                "n_safe_core": len(locked_core),
                "locked_safe_core_json": str(core_json),
                "locked_pass2_randn_pt": str(randn_pt),
                "safe_core_residues": locked_core,
            }

            # 3. Run paired fixed-backbone arms sharing exact Pass-1 exterior, core mask, and decoding order
            for arm_name, mod, ctx, abias in arm_specs:
                res = run_interface_first_pipeline(
                    pdb_path=pdb_path,
                    base_model=base_m,
                    base_actx=base_ctx,
                    mini_model=mod,
                    mini_actx=ctx,
                    binder_chain=args.binder_chain,
                    mode="interface_first",
                    repack_shell="strict_core",
                    interface_cutoff=args.interface_cutoff,
                    num_designs=1,
                    temperature=args.temperature,
                    ban_core_cys=True,
                    seed=traj_seed,
                    core_ala_bias=abias,
                    locked_core_resnames=locked_core,
                    locked_randn=locked_randn,
                    locked_pass1_binder_seqs=[p1_seq],
                    use_outer_floodfill=False,
                )
                bb_results["arms"][arm_name].append(res["pass2_minimpnn_sequences"][0])

            # 4. Optional Rigid-Cylinder BB-Breathe on Pass-1 threaded coordinates
            if args.run_bb_breathe:
                from scripts.bb_breathe_relax import run_bb_breathe

                opened_pdb = b_dir / f"{stem}_traj{s_idx}_bb_breathe.pdb"
                breathe_meta = run_bb_breathe(
                    pdb_in=pdb_path,
                    pdb_out=opened_pdb,
                    binder_chain=args.binder_chain,
                    safe_core_resnames=locked_core,
                    interface_cutoff=args.interface_cutoff,
                    pass1_sequence=p1_seq,
                    seed=traj_seed,
                )
                traj_meta["bb_breathe"] = breathe_meta
                for arm_name, mod, ctx in [
                    ("arm9_bb_breathe_base", base_m, base_ctx),
                    ("arm10_bb_breathe_minimpnn_v0_2", v2_m, v2_ctx),
                ]:
                    res_b = run_interface_first_pipeline(
                        pdb_path=opened_pdb,
                        base_model=base_m,
                        base_actx=base_ctx,
                        mini_model=mod,
                        mini_actx=ctx,
                        binder_chain=args.binder_chain,
                        mode="core_retrofit",
                        repack_shell="strict_core",
                        interface_cutoff=args.interface_cutoff,
                        num_designs=1,
                        temperature=args.temperature,
                        ban_core_cys=True,
                        seed=traj_seed,
                        locked_core_resnames=locked_core,
                        locked_randn=locked_randn,
                        locked_pass1_binder_seqs=[p1_seq],
                        use_outer_floodfill=False,
                    )
                    bb_results["arms"][arm_name].append(res_b["pass2_minimpnn_sequences"][0])

            bb_results["trajectories"].append(traj_meta)
            valid_trajs += 1

        if valid_trajs == 0:
            print(f"[SKIP] {stem}: 0 valid trajectories with >= 4 safe core sites", flush=True)
            continue

        bb_results["n_safe_core_mean"] = round(
            sum(t["n_safe_core"] for t in bb_results["trajectories"]) / float(valid_trajs), 2
        )
        (b_dir / "wave1_designs.json").write_text(json.dumps(bb_results, indent=2))
        manifest.append(
            {
                "backbone": stem,
                "n_trajectories": valid_trajs,
                "n_safe_core_mean": bb_results["n_safe_core_mean"],
                "out": str(b_dir / "wave1_designs.json"),
            }
        )
        print(
            f"[DONE] {stem} (trajs={valid_trajs}, mean_safe_core={bb_results['n_safe_core_mean']}, arms={len(bb_results['arms'])})",
            flush=True,
        )

    (args.out_dir / "wave1_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wave 1 complete: {len(manifest)} / {len(pdbs)} backbones processed -> {args.out_dir / 'wave1_manifest.json'}")


if __name__ == "__main__":
    main()
