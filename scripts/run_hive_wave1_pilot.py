#!/usr/bin/env python3
"""Turnkey Hive GPU Orchestrator for Wave 1 2x2 Factorial & Large-Scale Unique-Sequence Benchmarks.

Supports both the fast Wave 1 pilot and large-scale 2x2 factorial benchmarking (e.g., 10,000
deduplicated unique sequences per arm across all 4 combinations):
  - Fixed Backbone + Base LigandMPNN       (`arm2_base_2pass`)
  - Fixed Backbone + MiniMPNN v0.2         (`arm8_minimpnn_v0_2`)
  - BB-Breathe     + Base LigandMPNN       (`arm9_bb_breathe_base`, with `--run-bb-breathe`)
  - BB-Breathe     + MiniMPNN v0.2         (`arm10_bb_breathe_minimpnn_v0_2`, with `--run-bb-breathe`)
  - Optional controls: `--include-ala-pen` (`arm2b_heuristic_ala_pen`) and `--checkpoint-v03` (`arm8_ablation_v0_3`)

Key safety & scaling guarantees:
  1. Auto-detects `binder_chain` (`--binder-chain auto`) so pre- and post-PR #348 RFdiffusion outputs
     never misidentify binder vs. target chains.
  2. Runs Pass-1 Base LigandMPNN first, computes & locks per-trajectory outer-floodfill masks
     (`locked_safe_core_{s}.json`), `binder_core_local_indices`, and Pass-2 decoding permutations
     (`locked_pass2_randn_{s}.pt`), ensuring 100% symmetric trajectory indexing across all arms.
  3. Supports `--num-exteriors`, `--num-core-samples`, `--temperature-pass1`, `--temperature`, and
     global per-arm sequence deduplication (`dedup_report.json` + `unique_<arm>.fasta`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minimpnn.burial import classify_binder_core_and_interface  # noqa: E402
from minimpnn.design import (  # noqa: E402
    _ensure_ligandmpnn_importable,
    _sample_from_preencoded,
    load_checkpoint_model,
    resolve_device,
    run_interface_first_pipeline,
)
from minimpnn.dpo_loss import build_interface_first_randn  # noqa: E402
from scripts.prepare_wave1_targets import detect_diffused_chains  # noqa: E402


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
    """Run Pass-1 Base LigandMPNN once using the fixed `_sample_from_preencoded` decoder."""
    _, featurize, parse_PDB, restype_int_to_str, _, _, _ = _ensure_ligandmpnn_importable()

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
    if not binder_pos:
        raise ValueError(f"No residues found for binder chain '{binder_chain}' in {pdb_path.name}")

    pdict["membrane_per_residue_labels"] = torch.zeros(L_tot, dtype=torch.int32, device=device)
    pdict["chain_mask"] = torch.tensor([1 if c == binder_chain else 0 for c in chain_letters], dtype=torch.int32, device=device)

    fd1 = featurize(
        pdict,
        cutoff_for_score=8.0,
        use_atom_context=1,
        number_of_ligand_atoms=base_actx,
        model_type="ligand_mpnn",
    )
    gen = torch.Generator(device=device).manual_seed(seed)
    h_V1, h_E1, E_idx1 = base_model.encode(fd1)
    fd1["h_V"], fd1["h_E"], fd1["E_idx"] = h_V1, h_E1, E_idx1
    fd1["batch_size"] = num_exteriors
    fd1["temperature"] = temperature
    fd1["bias"] = torch.zeros((1, L_tot, 21), dtype=torch.float32, device=device)
    fd1["symmetry_residues"] = [[]]
    fd1["symmetry_weights"] = [[]]
    fd1["randn"] = torch.randn((num_exteriors, L_tot), generator=gen, device=device)

    pass1_S = _sample_from_preencoded(base_model, fd1, generator=gen).cpu().numpy()
    pass1_binder_seqs = [
        "".join(restype_int_to_str[int(pass1_S[b_i, pos])] for pos in binder_pos)
        for b_i in range(num_exteriors)
    ]
    return pass1_binder_seqs, encoded_residues, binder_pos, L_tot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-dir", type=Path, required=True, help="Directory of raw poly-Gly RFdiffusion PDBs")
    parser.add_argument("--binder-chain", type=str, default="auto", help="Binder chain ID or 'auto' to auto-detect")
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--checkpoint-minimpnn", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0_2.pt")
    parser.add_argument("--checkpoint-v03", type=Path, default=None, help="Optional v0.3 ablation checkpoint")
    parser.add_argument("--include-ala-pen", action="store_true", help="Include heuristic Ala-Pen (-1.2) control arm")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-exteriors", type=int, default=2, help="Number of Pass-1 exteriors per backbone")
    parser.add_argument("--num-core-samples", type=int, default=1, help="Number of Pass-2 core samples per exterior")
    parser.add_argument("--temperature-pass1", type=float, default=None, help="Pass-1 sampling temperature (defaults to --temperature)")
    parser.add_argument("--temperature", type=float, default=0.1, help="Pass-2 sampling temperature")
    parser.add_argument("--interface-cutoff", type=float, default=8.0)
    parser.add_argument("--use-outer-floodfill", action="store_true")
    parser.add_argument("--run-bb-breathe", action="store_true")
    parser.add_argument("--dedup-sequences", action="store_true", help="Write global deduplicated unique FASTAs & dedup_report.json per arm")
    parser.add_argument("--max-unique-per-arm", type=int, default=None, help="Optional cap on unique sequences exported per arm (e.g., 10000)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pdbs = sorted(args.backbone_dir.glob("*.pdb"))
    if not pdbs:
        raise FileNotFoundError(f"No *.pdb files found in --backbone-dir: {args.backbone_dir}")

    t_pass1 = args.temperature_pass1 if args.temperature_pass1 is not None else args.temperature
    device = resolve_device(args.device)
    base_m, base_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    v2_m, v2_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_minimpnn, device)
    v3_m, v3_ctx = load_checkpoint_model("ligand_mpnn", args.checkpoint_v03, device) if args.checkpoint_v03 else (None, 0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    arm_specs = [
        ("arm2_base_2pass", base_m, base_ctx, 0.0),
        ("arm8_minimpnn_v0_2", v2_m, v2_ctx, 0.0),
    ]
    if args.include_ala_pen:
        arm_specs.insert(1, ("arm2b_heuristic_ala_pen", base_m, base_ctx, -1.2))
    if v3_m is not None:
        arm_specs.append(("arm8_ablation_v0_3", v3_m, v3_ctx, 0.0))

    # Global per-arm deduplication trackers across all backbones
    all_arm_names = ["arm1_base_1pass"] + [a[0] for a in arm_specs]
    if args.run_bb_breathe:
        all_arm_names += ["arm9_bb_breathe_base", "arm10_bb_breathe_minimpnn_v0_2"]
    global_generated: dict[str, int] = {a: 0 for a in all_arm_names}
    global_unique: dict[str, dict[str, str]] = {a: {} for a in all_arm_names}

    for b_idx, pdb_path in enumerate(pdbs):
        stem = pdb_path.stem
        b_dir = args.out_dir / stem
        b_dir.mkdir(parents=True, exist_ok=True)

        if args.binder_chain == "auto":
            binder_chain, _ = detect_diffused_chains(pdb_path)
        else:
            binder_chain = args.binder_chain

        # 1. Run Arm 1 (Pass-1 Base LigandMPNN) once per backbone
        pass1_seqs, encoded_residues, binder_pos, L_tot = _generate_pass1_exteriors(
            pdb_path=pdb_path,
            base_model=base_m,
            base_actx=base_ctx,
            binder_chain=binder_chain,
            num_exteriors=args.num_exteriors,
            temperature=t_pass1,
            seed=args.seed + b_idx,
            device=device,
        )
        (b_dir / "pass1_sequences.json").write_text(json.dumps(pass1_seqs, indent=2) + "\n")

        bb_results: dict[str, object] = {
            "backbone": stem,
            "binder_chain": binder_chain,
            "use_outer_floodfill": bool(args.use_outer_floodfill),
            "trajectories": [],
            "arms": {a: [] for a in all_arm_names},
        }

        valid_trajs = 0
        for s_idx, p1_seq in enumerate(pass1_seqs):
            traj_seed = args.seed + b_idx * 1000 + s_idx * 17

            # 2. Compute & lock exact per-trajectory safe-core mask and Pass-2 decoding orders
            part = classify_binder_core_and_interface(
                complex_path=pdb_path,
                binder_chain=binder_chain,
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
            core_json.write_text(json.dumps(locked_core, indent=2) + "\n")

            locked_core_set = set(locked_core)
            safe_core_pos = [i for i in binder_pos if encoded_residues[i] in locked_core_set]
            binder_core_local_idx = [binder_pos.index(i) for i in safe_core_pos]
            safe_core_pos_set = set(safe_core_pos)
            cm_core = torch.tensor([1 if i in safe_core_pos_set else 0 for i in range(L_tot)], dtype=torch.float32, device=device)

            n_samples = max(1, int(args.num_core_samples))
            gen_p2 = torch.Generator(device=device).manual_seed(traj_seed + 10007)
            locked_randn = build_interface_first_randn(cm_core, num_orders=n_samples, generator=gen_p2)
            randn_pt = b_dir / f"locked_pass2_randn_{s_idx}.pt"
            torch.save(locked_randn.cpu(), str(randn_pt))

            # Optional Rigid-Cylinder BB-Breathe once per exterior trajectory
            opened_pdb = None
            breathe_meta = None
            if args.run_bb_breathe:
                from scripts.bb_breathe_relax import run_bb_breathe

                opened_pdb = b_dir / f"{stem}_traj{s_idx}_bb_breathe.pdb"
                breathe_meta = run_bb_breathe(
                    pdb_in=pdb_path,
                    pdb_out=opened_pdb,
                    binder_chain=binder_chain,
                    safe_core_resnames=locked_core,
                    interface_cutoff=args.interface_cutoff,
                    pass1_sequence=p1_seq,
                    seed=traj_seed,
                )

            p1_batch = [p1_seq] * n_samples
            arm_outputs_this_ext: dict[str, list[str]] = {"arm1_base_1pass": list(p1_batch)}

            # 3. Run paired fixed-backbone arms sharing exact Pass-1 exterior, core mask, and decoding orders
            for arm_name, mod, ctx, abias in arm_specs:
                res = run_interface_first_pipeline(
                    pdb_path=pdb_path,
                    base_model=None,
                    base_actx=base_ctx,
                    mini_model=mod,
                    mini_actx=ctx,
                    binder_chain=binder_chain,
                    mode="interface_first",
                    repack_shell="strict_core",
                    interface_cutoff=args.interface_cutoff,
                    num_designs=n_samples,
                    temperature=args.temperature,
                    ban_core_cys=True,
                    seed=traj_seed,
                    core_ala_bias=abias,
                    locked_core_resnames=locked_core,
                    locked_randn=locked_randn,
                    locked_pass1_binder_seqs=p1_batch,
                    use_outer_floodfill=False,
                )
                arm_outputs_this_ext[arm_name] = list(res["pass2_minimpnn_sequences"])

            # 4. Run paired BB-Breathe arms on identical opened coordinates, exterior, core mask, and orders
            if args.run_bb_breathe and opened_pdb is not None:
                for arm_name, mod, ctx in [
                    ("arm9_bb_breathe_base", base_m, base_ctx),
                    ("arm10_bb_breathe_minimpnn_v0_2", v2_m, v2_ctx),
                ]:
                    res_b = run_interface_first_pipeline(
                        pdb_path=opened_pdb,
                        base_model=None,
                        base_actx=base_ctx,
                        mini_model=mod,
                        mini_actx=ctx,
                        binder_chain=binder_chain,
                        mode="interface_first",
                        repack_shell="strict_core",
                        interface_cutoff=args.interface_cutoff,
                        num_designs=n_samples,
                        temperature=args.temperature,
                        ban_core_cys=True,
                        seed=traj_seed,
                        locked_core_resnames=locked_core,
                        locked_randn=locked_randn,
                        locked_pass1_binder_seqs=p1_batch,
                        use_outer_floodfill=False,
                    )
                    arm_outputs_this_ext[arm_name] = list(res_b["pass2_minimpnn_sequences"])

            # Store 100% symmetric entries across trajectories & arms
            for c_idx in range(n_samples):
                t_id = s_idx * n_samples + c_idx
                traj_meta: dict[str, object] = {
                    "trajectory": t_id,
                    "exterior_idx": s_idx,
                    "core_sample_idx": c_idx,
                    "seed": traj_seed,
                    "n_safe_core": len(locked_core),
                    "locked_safe_core_json": str(core_json),
                    "locked_pass2_randn_pt": str(randn_pt),
                    "safe_core_residues": locked_core,
                    "binder_core_local_indices": binder_core_local_idx,
                }
                if breathe_meta is not None:
                    traj_meta["bb_breathe"] = breathe_meta
                bb_results["trajectories"].append(traj_meta)
                for arm_name in all_arm_names:
                    seq = arm_outputs_this_ext[arm_name][c_idx]
                    bb_results["arms"][arm_name].append(seq)
                    global_generated[arm_name] += 1
                    if seq not in global_unique[arm_name]:
                        if args.max_unique_per_arm is None or len(global_unique[arm_name]) < args.max_unique_per_arm:
                            global_unique[arm_name][seq] = f"{stem}__t{t_id}__{arm_name}"
                valid_trajs += 1

        if valid_trajs == 0:
            print(f"[SKIP] {stem}: 0 valid trajectories with >= 4 safe core sites", flush=True)
            continue

        bb_results["n_safe_core_mean"] = round(
            sum(t["n_safe_core"] for t in bb_results["trajectories"]) / float(valid_trajs), 2
        )
        (b_dir / "wave1_designs.json").write_text(json.dumps(bb_results, indent=2) + "\n")
        manifest.append(
            {
                "backbone": stem,
                "binder_chain": binder_chain,
                "n_trajectories": valid_trajs,
                "n_safe_core_mean": bb_results["n_safe_core_mean"],
                "out": str(b_dir / "wave1_designs.json"),
            }
        )
        print(
            f"[DONE] {stem} (chain={binder_chain}, trajs={valid_trajs}, mean_safe_core={bb_results['n_safe_core_mean']}, arms={len(all_arm_names)})",
            flush=True,
        )

    (args.out_dir / "wave1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    dedup_report = {}
    for arm_name in all_arm_names:
        n_gen = global_generated[arm_name]
        n_uniq = len(global_unique[arm_name])
        dedup_report[arm_name] = {
            "n_generated": n_gen,
            "n_unique": n_uniq,
            "unique_pct": round(100.0 * n_uniq / max(n_gen, 1), 2),
        }
        if args.dedup_sequences:
            fa_lines = []
            for seq, header in global_unique[arm_name].items():
                fa_lines.append(f">{header}")
                fa_lines.append(seq)
            (args.out_dir / f"unique_{arm_name}.fasta").write_text("\n".join(fa_lines) + ("\n" if fa_lines else ""))

    (args.out_dir / "dedup_report.json").write_text(json.dumps(dedup_report, indent=2) + "\n")
    print(f"Wave 1 complete: {len(manifest)} / {len(pdbs)} backbones processed -> {args.out_dir / 'wave1_manifest.json'}")
    print("Deduplication summary:", json.dumps(dedup_report, indent=2))


if __name__ == "__main__":
    main()
