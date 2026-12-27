#!/usr/bin/env python3
"""Rigid-Cylinder Backbone-Breathing (`BB-Breathe`) Pre-Opening Utility (v4.1 Section 3.2).

Clamps all target atoms, non-water `HETATM` atoms, and `< 8.0 A` binder interface residues
(`sigma = 0.32 A`, `k = 10 kcal/(mol*A^2)`), preserves intra-SSE secondary structure as rigid
cylinders (backbone H-bond `AtomPairConstraint` `sigma = 0.15 A` + `DihedralConstraint`
`sigma = 8 deg`, loop/hinge torsions unrestrained), applies a `0.00 REU` flat-bottom (`BOUNDED`)
`1.2 A` `CA` drift envelope on non-interface residues, and runs 1 cycle of `ref2015_cart`
`FastRelax` after temporarily populating `safe_core_pos` with `Val` (at `< 4.4 A` opposing-SSE
`CB-CB` crossings) or `Leu` (at `>= 4.4 A` sites). Finally restores the original `Pass-1`
residue labels on `safe_core_pos` so `Arm 9 (Base)` and `Arm 10 (MiniMPNN)` decode on 100%
identical sequence-neutral opened coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _min_opposing_cb_distance(pose, res_idx: int, binder_indices: list[int], min_seq_sep: int = 5) -> float:
    r = pose.residue(res_idx)
    cb1 = r.xyz("CB") if r.has("CB") else r.xyz("CA")
    p1 = np.array([cb1.x, cb1.y, cb1.z], dtype=np.float64)
    dmin = 999.0
    for j in binder_indices:
        if abs(j - res_idx) < min_seq_sep:
            continue
        rj = pose.residue(j)
        cb2 = rj.xyz("CB") if rj.has("CB") else rj.xyz("CA")
        p2 = np.array([cb2.x, cb2.y, cb2.z], dtype=np.float64)
        d = float(np.linalg.norm(p1 - p2))
        if d < dmin:
            dmin = d
    return dmin


def run_bb_breathe(
    pdb_in: Path,
    pdb_out: Path,
    binder_chain: str,
    safe_core_resnames: list[str],
    interface_cutoff: float = 8.0,
    tight_cb_cutoff: float = 4.4,
    flat_bottom_angstrom: float = 1.2,
    pass1_sequence: str | None = None,
    seed: int = 42,
) -> dict[str, object]:
    import pyrosetta
    from pyrosetta.rosetta.core.id import AtomID
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.scoring.constraints import (
        AtomPairConstraint,
        CoordinateConstraint,
        DihedralConstraint,
    )
    from pyrosetta.rosetta.core.scoring.dssp import Dssp
    from pyrosetta.rosetta.core.scoring.func import BoundFunc, CircularHarmonicFunc, HarmonicFunc
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

    pyrosetta.init(f"-mute all -constant_seed -jran {seed} -ex1 -ex2 -use_input_sc")
    pose = pyrosetta.pose_from_pdb(str(pdb_in))
    pdb_info = pose.pdb_info()

    # Map PDB encoded resnames (e.g., "A15") -> 1-based Rosetta pose indices
    binder_pose_idx = []
    target_coords = []
    enc_to_pose = {}
    for i in range(1, pose.total_residue() + 1):
        ch = pdb_info.chain(i).strip()
        num = pdb_info.number(i)
        ic = pdb_info.icode(i).strip()
        enc = f"{ch}{num}{ic}"
        enc_to_pose[enc] = i
        res = pose.residue(i)
        if ch == binder_chain and res.is_protein():
            binder_pose_idx.append(i)
        elif not res.is_water():
            for a_i in range(1, res.natoms() + 1):
                if not res.atom_is_hydrogen(a_i):
                    xyz = res.xyz(a_i)
                    target_coords.append([xyz.x, xyz.y, xyz.z])

    target_arr = np.asarray(target_coords, dtype=np.float64) if target_coords else np.zeros((0, 3), dtype=np.float64)
    interface_pose_set = set()
    for i in binder_pose_idx:
        if len(target_arr) == 0:
            continue
        res = pose.residue(i)
        b_pts = np.array(
            [[res.xyz(a).x, res.xyz(a).y, res.xyz(a).z] for a in range(1, res.natoms() + 1) if not res.atom_is_hydrogen(a)],
            dtype=np.float64,
        )
        if len(b_pts) > 0 and float(np.linalg.norm(b_pts[:, None, :] - target_arr[None, :, :], axis=-1).min()) < interface_cutoff:
            interface_pose_set.add(i)

    safe_core_pose = [enc_to_pose[r] for r in safe_core_resnames if r in enc_to_pose and enc_to_pose[r] not in interface_pose_set]
    n_orig_res = pose.total_residue()

    # Optional Pass-1 threading so raw poly-Gly RFdiffusion backbones breathe with realistic Pass-1 exterior/interface sidechains
    if pass1_sequence is not None:
        if len(pass1_sequence) != len(binder_pose_idx):
            raise ValueError(
                f"pass1_sequence length ({len(pass1_sequence)}) != binder residue count ({len(binder_pose_idx)})"
            )
        for pose_i, aa1 in zip(binder_pose_idx, pass1_sequence):
            if aa1 in AA1_TO_3 and pose.residue(pose_i).name3() != AA1_TO_3[aa1]:
                MutateResidue(pose_i, AA1_TO_3[aa1]).apply(pose)

    orig_aa_map = {i: pose.residue(i).name3() for i in safe_core_pose}

    # 1. Populate sequence-neutral steric wedges (`VAL` at < 4.4 A opposing-SSE crossings, `LEU` at >= 4.4 A)
    wedge_assignments = {}
    for i in safe_core_pose:
        d_cb = _min_opposing_cb_distance(pose, i, binder_pose_idx)
        target_aa = "VAL" if d_cb < tight_cb_cutoff else "LEU"
        MutateResidue(i, target_aa).apply(pose)
        wedge_assignments[i] = {"orig": orig_aa_map[i], "wedge": target_aa, "init_min_cb": round(d_cb, 3)}

    # 2. Add Rigid-Cylinder Restraint Hamiltonian
    # Anchor CoordinateConstraints to a strictly clamped residue (target/HETATM/interface) or a virtual root
    # so the global reference frame never drifts with a mobile binder N-terminus.
    clamped_candidates = [
        i
        for i in range(1, n_orig_res + 1)
        if (i not in binder_pose_idx or i in interface_pose_set) and not pose.residue(i).is_water()
    ]
    added_virtual_root = False
    if clamped_candidates:
        anc_res = clamped_candidates[0]
        anc_atom_idx = pose.residue(anc_res).atom_index("CA") if pose.residue(anc_res).has("CA") else 1
        anchor_atom = AtomID(anc_atom_idx, anc_res)
    else:
        pyrosetta.rosetta.core.pose.addVirtualResAsRoot(pose)
        added_virtual_root = True
        anchor_atom = AtomID(1, pose.total_residue())

    dssp = Dssp(pose)
    ss_str = dssp.get_dssp_secstruct()

    # 2a. Target, HETATM & < 8.0 A interface heavy-atom clamp (sigma = 0.32 A)
    for i in range(1, n_orig_res + 1):
        res = pose.residue(i)
        if i not in binder_pose_idx or i in interface_pose_set:
            if res.is_water():
                continue
            for a_i in range(1, res.natoms() + 1):
                if not res.atom_is_hydrogen(a_i):
                    pose.add_constraint(
                        CoordinateConstraint(AtomID(a_i, i), anchor_atom, res.xyz(a_i), HarmonicFunc(0.0, 0.32))
                    )
        else:
            # 2c. Flat-bottom 1.2 A CA drift envelope on non-interface binder residues
            if res.has("CA"):
                ca_id = AtomID(res.atom_index("CA"), i)
                pose.add_constraint(
                    CoordinateConstraint(ca_id, anchor_atom, res.xyz("CA"), BoundFunc(0.0, flat_bottom_angstrom, 0.5, "bb_env"))
                )

    # 2b. Intra-SSE Rigid-Cylinder Integrity (H-bonds sigma=0.15 A + phi/psi sigma=8 deg)
    sigma_rad = math.radians(8.0)
    for i in binder_pose_idx:
        if i in interface_pose_set:
            continue
        ss = ss_str[i - 1]
        if ss in ("H", "E"):
            if i > 1 and i < n_orig_res and pose.residue(i - 1).is_protein() and pose.residue(i + 1).is_protein():
                phi_rad = math.radians(pose.phi(i))
                psi_rad = math.radians(pose.psi(i))
                pose.add_constraint(
                    DihedralConstraint(
                        AtomID(pose.residue(i - 1).atom_index("C"), i - 1),
                        AtomID(pose.residue(i).atom_index("N"), i),
                        AtomID(pose.residue(i).atom_index("CA"), i),
                        AtomID(pose.residue(i).atom_index("C"), i),
                        CircularHarmonicFunc(phi_rad, sigma_rad),
                    )
                )
                pose.add_constraint(
                    DihedralConstraint(
                        AtomID(pose.residue(i).atom_index("N"), i),
                        AtomID(pose.residue(i).atom_index("CA"), i),
                        AtomID(pose.residue(i).atom_index("C"), i),
                        AtomID(pose.residue(i + 1).atom_index("N"), i + 1),
                        CircularHarmonicFunc(psi_rad, sigma_rad),
                    )
                )
        if ss == "H" and (i + 4) in binder_pose_idx and ss_str[i + 3] == "H":
            if pose.residue(i).has("O") and pose.residue(i + 4).has("N"):
                d_hb = pose.residue(i).xyz("O").distance(pose.residue(i + 4).xyz("N"))
                if d_hb <= 3.5:
                    pose.add_constraint(
                        AtomPairConstraint(
                            AtomID(pose.residue(i).atom_index("O"), i),
                            AtomID(pose.residue(i + 4).atom_index("N"), i + 4),
                            HarmonicFunc(d_hb, 0.15),
                        )
                    )

    # 3. Single-cycle ref2015_cart FastRelax
    sfxn = pyrosetta.create_score_function("ref2015_cart")
    sfxn.set_weight(pyrosetta.rosetta.core.scoring.coordinate_constraint, 1.0)
    sfxn.set_weight(pyrosetta.rosetta.core.scoring.atom_pair_constraint, 1.0)
    sfxn.set_weight(pyrosetta.rosetta.core.scoring.dihedral_constraint, 1.0)

    mm = MoveMap()
    mm.set_bb(False)
    mm.set_chi(False)
    for i in binder_pose_idx:
        mm.set_chi(i, True)
        if i not in interface_pose_set:
            mm.set_bb(i, True)

    relax = FastRelax(sfxn, 1)
    relax.cartesian(True)
    relax.set_movemap(mm)
    relax.apply(pose)

    # 4. Restore original Pass-1 residue labels on safe_core_pos (sequence-neutral opened coordinates)
    post_cb = {}
    for i in safe_core_pose:
        post_cb[i] = round(_min_opposing_cb_distance(pose, i, binder_pose_idx), 3)
        MutateResidue(i, orig_aa_map[i]).apply(pose)

    if added_virtual_root:
        pose.delete_residue_slow(pose.total_residue())

    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    pose.dump_pdb(str(pdb_out))

    return {
        "pdb_in": str(pdb_in),
        "pdb_out": str(pdb_out),
        "binder_chain": binder_chain,
        "n_interface_clamped": len(interface_pose_set),
        "n_safe_core_wedged": len(safe_core_pose),
        "wedge_summary": {
            str(k): {**v, "post_min_cb": post_cb[k]} for k, v in wedge_assignments.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-in", type=Path, required=True)
    parser.add_argument("--pdb-out", type=Path, required=True)
    parser.add_argument("--binder-chain", type=str, default="A")
    parser.add_argument("--locked-core-json", type=Path, required=True)
    parser.add_argument("--pass1-sequence", type=str, default=None, help="Optional Pass-1 binder sequence to thread before relaxing raw poly-Gly PDBs")
    parser.add_argument("--interface-cutoff", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    safe_core = json.loads(args.locked_core_json.read_text())
    res = run_bb_breathe(
        pdb_in=args.pdb_in,
        pdb_out=args.pdb_out,
        binder_chain=args.binder_chain,
        safe_core_resnames=safe_core,
        interface_cutoff=args.interface_cutoff,
        pass1_sequence=args.pass1_sequence,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
