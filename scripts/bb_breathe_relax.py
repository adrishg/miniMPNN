#!/usr/bin/env python3
"""Rigid-Cylinder Backbone-Breathing (`BB-Breathe`) Pre-Opening Utility (v4.1 Section 3.2).

Clamps all target atoms, non-water `HETATM` atoms, and `< 8.0 A` binder interface residues
(`sigma = 0.32 A`, `k ≈ 10 REU/A^2`), preserves intra-SSE secondary structure as rigid
cylinders (backbone H-bond `AtomPairConstraint` `sigma = 0.15 A` + intra-chain `DihedralConstraint`
`sigma = 8 deg`, loop/hinge torsions unrestrained), applies a `0.00 REU` flat-bottom (`BoundFunc`)
`1.2 A` `CA` drift envelope on non-interface residues, and runs 1 cycle of `ref2015_cart`
`FastRelax` after temporarily populating `safe_core_pos` with `Val` (at `< 4.4 A` opposing-SSE
`CB-CB` crossings) or `Leu` (at `>= 4.4 A` sites). Finally restores original `Pass-1` residue
labels on `safe_core_pos` and preserves any external `HETATM` ligands (`STE`, `NAG`, etc.) in
the exact target frame so `Arm 9 (Base)` and `Arm 10 (MiniMPNN)` decode on 100% identical
sequence-neutral opened coordinates.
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
WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O", "SOL"}
_PYROSETTA_INITIALIZED = False


def _extract_nonwater_hetatms(pdb_path: Path) -> tuple[list[str], np.ndarray]:
    """Extract raw non-water, non-H HETATM lines and heavy-atom coordinates prior to PyRosetta loading."""
    het_lines: list[str] = []
    het_coords: list[list[float]] = []
    for ln in pdb_path.read_text().splitlines():
        if not ln.startswith("HETATM"):
            continue
        resname = ln[17:20].strip().upper()
        if resname in WATER_RESNAMES:
            continue
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        aname = ln[12:16].strip().upper()
        is_h = (elem in ("H", "D")) if elem else (aname.startswith(("H", "D")) or (len(aname) >= 2 and aname[0].isdigit() and aname[1] in ("H", "D")))
        if is_h:
            continue
        het_lines.append(ln)
        het_coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    coords_arr = np.asarray(het_coords, dtype=np.float64) if het_coords else np.zeros((0, 3), dtype=np.float64)
    return het_lines, coords_arr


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
    global _PYROSETTA_INITIALIZED
    import pyrosetta
    from pyrosetta.rosetta.core.id import AtomID
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.pose import addVirtualResAsRoot, remove_virtual_residues
    from pyrosetta.rosetta.core.scoring.constraints import (
        AtomPairConstraint,
        BoundFunc,
        CoordinateConstraint,
        DihedralConstraint,
    )
    from pyrosetta.rosetta.core.scoring.dssp import Dssp
    from pyrosetta.rosetta.core.scoring.func import CircularHarmonicFunc, HarmonicFunc
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

    if not isinstance(safe_core_resnames, list):
        raise ValueError(f"safe_core_resnames must be a list[str], got {type(safe_core_resnames).__name__}")

    # Extract external HETATM heavy atoms (e.g., STE fatty acids, NAG glycans) BEFORE PyRosetta loads the PDB
    # so unrecognized ligands never crash pose_from_pdb, still enforce <8.0 A interface clamping, and are
    # deterministically preserved in pdb_out for Arms 9 & 10.
    ext_het_lines, ext_het_coords = _extract_nonwater_hetatms(pdb_in)

    if not _PYROSETTA_INITIALIZED:
        pyrosetta.init(f"-mute all -constant_seed -jran {seed} -ex1 -ex2 -use_input_sc -ignore_unrecognized_res -include_sugars")
        _PYROSETTA_INITIALIZED = True
    else:
        pyrosetta.rosetta.numeric.random.rg().set_seed("mt19937", int(seed))

    pose = pyrosetta.pose_from_pdb(str(pdb_in))
    pdb_info = pose.pdb_info()

    # Map PDB encoded protein resnames (e.g., "A15") -> 1-based Rosetta pose indices
    binder_pose_idx = []
    target_coords = list(ext_het_coords)
    enc_to_pose = {}
    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        ch = pdb_info.chain(i).strip()
        num = pdb_info.number(i)
        ic = pdb_info.icode(i).strip()
        if ch == binder_chain and res.is_protein():
            enc = f"{ch}{num}{ic}"
            enc_to_pose[enc] = i
            binder_pose_idx.append(i)
        elif not res.is_water():
            for a_i in range(1, res.natoms() + 1):
                if not res.atom_is_hydrogen(a_i):
                    xyz = res.xyz(a_i)
                    target_coords.append([xyz.x, xyz.y, xyz.z])

    target_arr = np.asarray(target_coords, dtype=np.float64) if target_coords else np.zeros((0, 3), dtype=np.float64)
    n_orig_res = pose.total_residue()

    # Optional Pass-1 threading BEFORE interface distance & wedging so raw poly-Gly RFdiffusion backbones
    # breathe with realistic Pass-1 exterior/interface sidechains and accurate <8.0 A sidechain contact detection.
    threaded_pass1 = False
    if pass1_sequence is not None:
        if len(pass1_sequence) != len(binder_pose_idx):
            raise ValueError(
                f"pass1_sequence length ({len(pass1_sequence)}) != binder residue count ({len(binder_pose_idx)})"
            )
        for pose_i, aa1 in zip(binder_pose_idx, pass1_sequence):
            if aa1 in AA1_TO_3 and pose.residue(pose_i).name3() != AA1_TO_3[aa1]:
                MutateResidue(pose_i, AA1_TO_3[aa1]).apply(pose)
        threaded_pass1 = True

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
    orig_aa_map = {i: pose.residue(i).name3() for i in safe_core_pose}

    # 1. Compute all initial CB-CB distances BEFORE mutating (order-independent), then apply VAL/LEU wedges
    init_cb_map = {i: _min_opposing_cb_distance(pose, i, binder_pose_idx) for i in safe_core_pose}
    wedge_assignments = {}
    for i in safe_core_pose:
        d_cb = init_cb_map[i]
        target_aa = "VAL" if d_cb < tight_cb_cutoff else "LEU"
        MutateResidue(i, target_aa).apply(pose)
        wedge_assignments[i] = {"orig": orig_aa_map[i], "wedge": target_aa, "init_min_cb": round(d_cb, 3)}

    # 2. Add Rigid-Cylinder Restraint Hamiltonian anchored uniformly to a fixed FoldTree virtual root
    addVirtualResAsRoot(pose)
    anchor_atom = AtomID(1, pose.total_residue())

    dssp = Dssp(pose)
    ss_str = dssp.get_dssp_secstruct()

    # 2a. Target, HETATM & < 8.0 A interface clamp (sigma = 0.32 A)
    # Note: when pass1_sequence was freshly threaded via MutateResidue, clamp only backbone heavy atoms
    # (N, CA, C, O) on interface residues so unrelaxed default rotamers can repack freely without clash fighting.
    bb_clamp_names = {"N", "CA", "C", "O"}
    for i in range(1, n_orig_res + 1):
        res = pose.residue(i)
        if i not in binder_pose_idx:
            if res.is_water():
                continue
            for a_i in range(1, res.natoms() + 1):
                if not res.atom_is_hydrogen(a_i):
                    pose.add_constraint(
                        CoordinateConstraint(AtomID(a_i, i), anchor_atom, res.xyz(a_i), HarmonicFunc(0.0, 0.32))
                    )
        elif i in interface_pose_set:
            for a_i in range(1, res.natoms() + 1):
                if res.atom_is_hydrogen(a_i):
                    continue
                if threaded_pass1 and res.atom_name(a_i).strip() not in bb_clamp_names:
                    continue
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

    # 2b. Intra-SSE Rigid-Cylinder Integrity (same-chain non-terminus phi/psi sigma=8 deg + helix H-bonds sigma=0.15 A)
    sigma_rad = math.radians(8.0)
    for i in binder_pose_idx:
        if i in interface_pose_set:
            continue
        ss = ss_str[i - 1]
        res_i = pose.residue(i)
        ch_i = pose.chain(i)
        if ss in ("H", "E"):
            if (
                i > 1
                and not res_i.is_lower_terminus()
                and pose.chain(i - 1) == ch_i
                and pose.residue(i - 1).is_protein()
            ):
                phi_rad = math.radians(pose.phi(i))
                pose.add_constraint(
                    DihedralConstraint(
                        AtomID(pose.residue(i - 1).atom_index("C"), i - 1),
                        AtomID(res_i.atom_index("N"), i),
                        AtomID(res_i.atom_index("CA"), i),
                        AtomID(res_i.atom_index("C"), i),
                        CircularHarmonicFunc(phi_rad, sigma_rad),
                    )
                )
            if (
                i < n_orig_res
                and not res_i.is_upper_terminus()
                and pose.chain(i + 1) == ch_i
                and pose.residue(i + 1).is_protein()
            ):
                psi_rad = math.radians(pose.psi(i))
                pose.add_constraint(
                    DihedralConstraint(
                        AtomID(res_i.atom_index("N"), i),
                        AtomID(res_i.atom_index("CA"), i),
                        AtomID(res_i.atom_index("C"), i),
                        AtomID(pose.residue(i + 1).atom_index("N"), i + 1),
                        CircularHarmonicFunc(psi_rad, sigma_rad),
                    )
                )
        if (
            ss == "H"
            and (i + 4) in binder_pose_idx
            and pose.chain(i + 4) == ch_i
            and ss_str[i + 3] == "H"
        ):
            if res_i.has("O") and pose.residue(i + 4).has("N"):
                d_hb = res_i.xyz("O").distance(pose.residue(i + 4).xyz("N"))
                if d_hb <= 3.5:
                    pose.add_constraint(
                        AtomPairConstraint(
                            AtomID(res_i.atom_index("O"), i),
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
        if i not in interface_pose_set:
            mm.set_bb(i, True)
            mm.set_chi(i, True)
        elif threaded_pass1:
            mm.set_chi(i, True)

    relax = FastRelax(sfxn, 1)
    relax.cartesian(True)
    relax.set_movemap(mm)
    relax.apply(pose)

    # 4. Measure post-breathe CB-CB distances BEFORE restoring Pass-1 labels (order-independent)
    post_cb = {i: round(_min_opposing_cb_distance(pose, i, binder_pose_idx), 3) for i in safe_core_pose}
    for i in safe_core_pose:
        MutateResidue(i, orig_aa_map[i]).apply(pose)

    # Safely remove all constraints before stripping the FoldTree virtual root
    pose.remove_constraints()
    remove_virtual_residues(pose)

    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    pose.dump_pdb(str(pdb_out))

    # Re-append any external HETATM ligands (e.g., STE fatty acids) that Rosetta ignored during loading
    if ext_het_lines:
        dumped_lines = [ln for ln in pdb_out.read_text().splitlines() if not ln.startswith(("END", "HETATM"))]
        max_serial = 0
        for ln in dumped_lines:
            if ln.startswith("ATOM  "):
                try:
                    max_serial = max(max_serial, int(ln[6:11]))
                except ValueError:
                    pass
        renum_hets = []
        for offset, hln in enumerate(ext_het_lines, start=1):
            renum_hets.append(f"HETATM{max_serial + offset:5d}{hln[11:]}")
        if dumped_lines and not dumped_lines[-1].startswith("TER"):
            dumped_lines.append("TER")
        pdb_out.write_text("\n".join(dumped_lines + renum_hets + ["END"]) + "\n")

    return {
        "pdb_in": str(pdb_in),
        "pdb_out": str(pdb_out),
        "binder_chain": binder_chain,
        "n_interface_clamped": len(interface_pose_set),
        "n_safe_core_wedged": len(safe_core_pose),
        "n_hetatm_preserved": len(ext_het_lines),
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
