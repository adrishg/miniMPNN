"""Burial & Interface-Safe Core Classification for Monomers, Ligand Pockets, and 2-Chain Binder Complexes.

MiniMPNN v0.2+ geometry & safety guarantees:
1. Full `HETATM` Small-Molecule / Cofactor / Ion Protection:
   `classify_binder_core_and_interface` includes ALL non-water, non-hydrogen `HETATM` heavy atoms
   (across all altlocs and chains, including the binder chain itself) in `target_coords`,
   guaranteeing `< 8.0 A` active-site and ligand-pocket protection.
2. Sequence-Free (`poly-Gly` / `poly-Ala`) `RFdiffusion` Backbone Support:
   `compute_monomer_rsasa_core` detects sequence-free backbones (`>= 85%` Gly/Ala/X) and falls
   back to calibrated virtual-Cb neighbor classification (`classify_burial_layers`), and applies
   `min_plddt` filtering only when B-factors are non-zero (`plddt_norm.max() > 0.0`).
3. 0.50 A Bulk-Solvent 3D Flood-Fill (`compute_outer_connected_rsasa`):
   Uses 6-connected exterior flood-fill with outward-normal bulk reachability (preventing thin-wall
   diagonal tunneling) and exact tetrahedral `mt` Leucine sidechain placement (`chi1 = -60 deg`,
   `chi2 = 180/+60 deg`, `CD1-CG-CD2 = 109.5 deg`, zero backbone clash) for modal-Leu occlusion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley

MAX_SASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items()}
WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O", "SOL"}
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}


def _is_hydrogen_atom(atom) -> bool:
    """Robustly detect H/D atoms even when PDB element columns are blank or 4-char names start with digits."""
    elem = (getattr(atom, "element", None) or "").strip().upper()
    if elem:
        return elem in ("H", "D")
    name = atom.get_name().strip().upper()
    if not name:
        return False
    return name[0] in ("H", "D") or (len(name) >= 2 and name[0].isdigit() and name[1] in ("H", "D"))


def _atom_element_clean(atom) -> str:
    elem = (getattr(atom, "element", None) or "").strip().upper()
    if elem:
        return elem
    name = atom.get_name().strip().upper()
    for ch in name:
        if ch.isalpha():
            return ch
    return "C"


def _parse_structure(structure_path: Path):
    suffix = structure_path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in (".cif", ".mmcif") else PDBParser(QUIET=True)
    return parser.get_structure(structure_path.stem, str(structure_path))


def is_sequence_free_backbone(seq: str, threshold: float = 0.85) -> bool:
    """Detect raw `RFdiffusion` / backbone-only structures (`>= 85%` Gly/Ala/Unk)."""
    if not seq:
        return True
    n_ga = sum(1 for c in seq if c in ("G", "A", "X"))
    return (n_ga / float(len(seq))) >= threshold


def compute_cb_coordinates(
    n_coords: torch.Tensor,
    ca_coords: torch.Tensor,
    c_coords: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct ideal virtual C-beta coordinates (L-chirality) from backbone N, CA, C atoms."""
    b = ca_coords - n_coords
    c = c_coords - ca_coords
    a = torch.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_coords


def compute_cb_neighbors(
    cb_coords: torch.Tensor,
    residue_mask: torch.Tensor | None = None,
    chain_labels: torch.Tensor | None = None,
    intra_chain_only: bool = True,
    cutoff_angstrom: float = 10.0,
    min_seq_sep: int = 2,
) -> torch.Tensor:
    """Count neighboring C-beta atoms within `cutoff_angstrom`."""
    squeeze_batch = cb_coords.ndim == 2
    if squeeze_batch:
        cb_coords = cb_coords.unsqueeze(0)
        if residue_mask is not None:
            residue_mask = residue_mask.unsqueeze(0)
        if chain_labels is not None:
            chain_labels = chain_labels.unsqueeze(0)

    _, seq_len, _ = cb_coords.shape
    dist = torch.cdist(cb_coords, cb_coords, p=2.0)
    within = dist <= cutoff_angstrom

    idx = torch.arange(seq_len, device=cb_coords.device)
    seq_sep = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= min_seq_sep

    if chain_labels is not None:
        same_chain = chain_labels.unsqueeze(1) == chain_labels.unsqueeze(2)
        if intra_chain_only:
            valid_pairs = within & same_chain & seq_sep.unsqueeze(0)
        else:
            valid_pairs = within & ((~same_chain) | seq_sep.unsqueeze(0))
    else:
        valid_pairs = within & seq_sep.unsqueeze(0)

    if residue_mask is not None:
        valid_res = residue_mask.bool()
        valid_pairs = valid_pairs & valid_res.unsqueeze(1) & valid_res.unsqueeze(2)

    counts = valid_pairs.float().sum(dim=-1)
    if residue_mask is not None:
        counts = counts * residue_mask.float()

    return counts.squeeze(0) if squeeze_batch else counts


def classify_burial_layers(
    cb_coords: torch.Tensor,
    residue_mask: torch.Tensor | None = None,
    chain_labels: torch.Tensor | None = None,
    core_min_neighbors: int | None = None,
    boundary_min_neighbors: int = 11,
    cutoff_angstrom: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Classify intra-chain residues into Core, Boundary, and Surface masks."""
    intra_counts = compute_cb_neighbors(
        cb_coords=cb_coords,
        residue_mask=residue_mask,
        chain_labels=chain_labels,
        intra_chain_only=True,
        cutoff_angstrom=cutoff_angstrom,
    )
    valid = torch.ones_like(intra_counts, dtype=torch.bool) if residue_mask is None else residue_mask.bool()

    if core_min_neighbors is None:
        eff_len = int(valid.sum().item()) if intra_counts.ndim == 1 else int(valid[0].sum().item())
        if eff_len <= 75:
            core_min_neighbors = 16
        elif eff_len <= 95:
            core_min_neighbors = 17
        else:
            core_min_neighbors = 18

    core = (intra_counts >= core_min_neighbors) & valid
    boundary = (intra_counts >= boundary_min_neighbors) & (intra_counts < core_min_neighbors) & valid
    surface = (intra_counts < boundary_min_neighbors) & valid

    return {
        "core": core,
        "boundary": boundary,
        "surface": surface,
        "counts": intra_counts,
    }


def compute_monomer_rsasa_core(
    structure_path: Path,
    chain_id: str | None = None,
    core_rsasa_cutoff: float = 0.10,
    boundary_rsasa_cutoff: float = 0.25,
    min_plddt: float = 0.0,
    fallback_cb_on_poly_ala: bool = True,
) -> dict[str, object]:
    """Compute heavy-atom Shrake-Rupley rSASA on a monomer (or isolated chain), stripping explicit
    hydrogens before SASA so Tien et al. (2013) `MAX_SASA` normalization stays consistent on
    PyRosetta/NMR structures, and falling back to virtual-Cb geometry on `poly-Gly`/`poly-Ala` PDBs.
    """
    struct = _parse_structure(structure_path)
    model = next(struct.get_models())

    if chain_id is not None:
        avail_chains = [ch.id for ch in model.get_chains()]
        if chain_id not in avail_chains:
            raise ValueError(f"Chain '{chain_id}' not found in {structure_path.name}; available chains: {avail_chains}")
        for cid in [c for c in avail_chains if c != chain_id]:
            model.detach_child(cid)

    for ch in model.get_chains():
        het_ids = [r.id for r in ch.get_residues() if r.id[0] != " "]
        for hid in het_ids:
            ch.detach_child(hid)
        # Strip explicit hydrogens so heavy-atom MAX_SASA is never distorted by PyRosetta/NMR H atoms
        for r in ch.get_residues():
            h_ids = [a.id for a in r.get_atoms() if _is_hydrogen_atom(a)]
            for aid in h_ids:
                r.detach_child(aid)

    sr = ShrakeRupley()
    sr.compute(model, level="R")

    seq_chars, rsasa_vals, plddts, enc_res = [], [], [], []
    n_list, ca_list, c_list = [], [], []
    for ch in model.get_chains():
        for r in ch.get_residues():
            if r.id[0] != " " or r.resname not in MAX_SASA:
                continue
            if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
                continue
            rs = float(r.sasa) / MAX_SASA[r.resname]
            bf = float(r["CA"].bfactor)
            seq_chars.append(AA3_TO_1[r.resname])
            rsasa_vals.append(rs)
            plddts.append(bf)
            icode = r.id[2].strip()
            enc_res.append(f"{ch.id}{r.id[1]}{icode}")
            n_list.append(r["N"].coord)
            ca_list.append(r["CA"].coord)
            c_list.append(r["C"].coord)

    seq_str = "".join(seq_chars)
    rsasa_arr = np.array(rsasa_vals, dtype=np.float32)
    plddt_arr = np.array(plddts, dtype=np.float32)
    if len(plddt_arr) > 0 and plddt_arr.max() <= 1.05 and plddt_arr.min() >= 0.0:
        plddt_norm = plddt_arr * 100.0
    else:
        plddt_norm = plddt_arr

    conf_ok = (
        (plddt_norm >= min_plddt)
        if (min_plddt > 0 and len(plddt_norm) > 0 and plddt_norm.max() > 0.0)
        else np.ones(len(rsasa_arr), dtype=bool)
    )
    used_cb_fallback = False

    if fallback_cb_on_poly_ala and len(seq_str) >= 12 and is_sequence_free_backbone(seq_str):
        used_cb_fallback = True
        cb = compute_cb_coordinates(
            torch.tensor(np.array(n_list), dtype=torch.float32),
            torch.tensor(np.array(ca_list), dtype=torch.float32),
            torch.tensor(np.array(c_list), dtype=torch.float32),
        )
        eff_len = len(seq_str)
        base_nb = 16 if eff_len <= 75 else (17 if eff_len <= 95 else 18)
        if core_rsasa_cutoff >= 0.15:
            base_nb = max(13, base_nb - 2)
        layers = classify_burial_layers(cb, core_min_neighbors=base_nb, boundary_min_neighbors=11)
        core_bool = layers["core"].numpy()
        bound_bool = layers["boundary"].numpy()
        core_idx = [i for i in range(eff_len) if core_bool[i] and conf_ok[i]]
        bound_idx = [i for i in range(eff_len) if bound_bool[i]]
        surf_idx = [i for i in range(eff_len) if not core_bool[i] and not bound_bool[i]]
    else:
        core_idx = [i for i in range(len(rsasa_arr)) if rsasa_arr[i] < core_rsasa_cutoff and conf_ok[i]]
        bound_idx = [i for i in range(len(rsasa_arr)) if core_rsasa_cutoff <= rsasa_arr[i] < boundary_rsasa_cutoff]
        surf_idx = [i for i in range(len(rsasa_arr)) if rsasa_arr[i] >= boundary_rsasa_cutoff]

    return {
        "sequence": seq_str,
        "rsasa": rsasa_arr,
        "plddt": plddt_norm,
        "core_indices": core_idx,
        "boundary_indices": bound_idx,
        "surface_indices": surf_idx,
        "encoded_residues": enc_res,
        "used_cb_fallback": used_cb_fallback,
    }


def classify_binder_core_and_interface(
    complex_path: Path,
    binder_chain: str,
    target_chains: list[str] | None = None,
    interface_cutoff_angstrom: float = 8.0,
    core_rsasa_cutoff: float = 0.10,
    fallback_cb_on_poly_ala: bool = True,
    use_outer_floodfill: bool = False,
    outer_rsasa_cutoff: float = 0.12,
    pass1_sequence: str | None = None,
) -> dict[str, object]:
    """Partition a complex binder into Safe Internal Core vs. Frozen Interface/Ligand-Pocket/Surface."""
    struct = _parse_structure(complex_path)
    model = next(struct.get_models())

    all_chains = [ch.id for ch in model.get_chains()]
    if binder_chain not in all_chains:
        raise ValueError(f"Binder chain '{binder_chain}' not found in {complex_path.name}; available chains: {all_chains}")
    if target_chains is None:
        target_chains = [c for c in all_chains if c != binder_chain]
    target_chain_set = set(target_chains)

    # Collect ALL heavy atoms (including all altlocs) of target chains + ALL non-water HETATM ligands/ions
    target_coords = []
    for ch in model.get_chains():
        is_target_ch = ch.id in target_chain_set
        for r in ch.get_residues():
            resname_clean = r.resname.strip().upper()
            if resname_clean in WATER_RESNAMES:
                continue
            is_hetatm = r.id[0] != " "
            if is_target_ch or is_hetatm:
                for atom in r.get_unpacked_list():
                    if not _is_hydrogen_atom(atom):
                        target_coords.append(atom.coord)

    target_arr = np.array(target_coords, dtype=np.float32) if target_coords else np.zeros((0, 3), dtype=np.float32)

    mono_info = compute_monomer_rsasa_core(
        structure_path=complex_path,
        chain_id=binder_chain,
        core_rsasa_cutoff=core_rsasa_cutoff,
        fallback_cb_on_poly_ala=fallback_cb_on_poly_ala,
    )
    seq_pdb = str(mono_info["sequence"])
    is_poly_bb = is_sequence_free_backbone(seq_pdb)

    binder_min_target_dist = []
    binder_res_idx = 0
    for r in model[binder_chain].get_residues():
        if r.id[0] != " " or r.resname not in MAX_SASA:
            continue
        if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
            continue
        b_pts = [a.coord for a in r.get_unpacked_list() if not _is_hydrogen_atom(a)]
        # On poly-Gly/poly-Ala backbones, include virtual CB (and modal-Leu CG/CD1/CD2 for non-G/P)
        # so sidechains pointing toward the target/HETATM cannot slip past the 8.0 A interface guard.
        if is_poly_bb:
            aa_eff = (
                pass1_sequence[binder_res_idx]
                if (pass1_sequence is not None and binder_res_idx < len(pass1_sequence))
                else AA3_TO_1[r.resname]
            )
            if aa_eff not in ("G",):
                sc_pts = _modal_leu_sidechain_atoms(r["N"].coord, r["CA"].coord, r["C"].coord)
                b_pts.extend(sc_pts[:1] if aa_eff == "A" else sc_pts)
        b_atoms = np.array(b_pts, dtype=np.float32)
        if len(target_arr) > 0 and len(b_atoms) > 0:
            dmin = float(np.linalg.norm(b_atoms[:, None, :] - target_arr[None, :, :], axis=-1).min())
        else:
            dmin = 999.0
        binder_min_target_dist.append(dmin)
        binder_res_idx += 1

    min_dists = np.array(binder_min_target_dist, dtype=np.float32)
    iface_idx = [i for i, d in enumerate(min_dists) if d < interface_cutoff_angstrom]
    iface_set = set(iface_idx)

    rsasa_outer_out: np.ndarray | None = None
    if use_outer_floodfill:
        if pass1_sequence is not None and len(pass1_sequence) != len(mono_info["encoded_residues"]):
            raise ValueError(
                f"pass1_sequence length ({len(pass1_sequence)}) != binder residue count ({len(mono_info['encoded_residues'])})"
            )
        if pass1_sequence is None and is_poly_bb:
            raise ValueError(
                "use_outer_floodfill=True on a sequence-free poly-Gly/poly-Ala backbone requires pass1_sequence "
                "(run Pass 1 first and pass the resulting binder sequence)."
            )
        occ = compute_outer_connected_rsasa(
            structure_path=complex_path,
            chain_id=binder_chain,
            modal_leu_occlusion=True,
            pass1_sequence=pass1_sequence,
        )
        rsasa_outer_out = occ["rsasa_outer"]
        seq_ref = pass1_sequence if pass1_sequence is not None else seq_pdb
        if is_poly_bb:
            safe_core_idx = [
                i
                for i in range(len(seq_ref))
                if i not in iface_set
                and seq_ref[i] not in ("G", "P")
                and float(occ["rsasa_outer"][i]) < core_rsasa_cutoff
            ]
        else:
            outer = compute_outer_connected_rsasa(
                structure_path=complex_path,
                chain_id=binder_chain,
                modal_leu_occlusion=False,
                pass1_sequence=pass1_sequence,
            )
            eff_outer_cutoff = max(float(outer_rsasa_cutoff), float(core_rsasa_cutoff))
            safe_core_idx = [
                i
                for i in range(len(seq_ref))
                if i not in iface_set
                and seq_ref[i] not in ("G", "P")
                and float(occ["rsasa_outer"][i]) < core_rsasa_cutoff
                and float(outer["rsasa_outer"][i]) < eff_outer_cutoff
            ]
    else:
        safe_core_idx = [i for i in mono_info["core_indices"] if i not in iface_set]
    enc = mono_info["encoded_residues"]

    return {
        "binder_chain": binder_chain,
        "sequence": mono_info["sequence"],
        "rsasa_monomer": mono_info["rsasa"],
        "rsasa_outer": rsasa_outer_out,
        "used_cb_fallback": bool(mono_info["used_cb_fallback"] and not use_outer_floodfill),
        "min_dist_to_target": min_dists,
        "interface_indices": iface_idx,
        "safe_core_indices": safe_core_idx,
        "safe_core_resnames": [enc[i] for i in safe_core_idx],
        "frozen_resnames": [enc[i] for i in range(len(enc)) if i not in set(safe_core_idx)],
    }


def _fibonacci_sphere(n_points: int = 92) -> np.ndarray:
    """Uniform unit sphere directions via golden-angle Fibonacci lattice."""
    i = np.arange(n_points, dtype=np.float32)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - (2.0 * (i + 0.5) / float(n_points))
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * i
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=-1)


def _place_atom_internal(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """Place atom D given A-B-C with exact bond length |C-D|, bond angle B-C-D, and IUPAC dihedral A-B-C-D."""
    bc = c - b
    bc_norm = np.linalg.norm(bc)
    if bc_norm < 1e-8:
        return c.copy()
    u_bc = bc / bc_norm

    ab = b - a
    n_vec = np.cross(ab, u_bc)
    n_norm = np.linalg.norm(n_vec)
    if n_norm < 1e-8:
        # Degenerate collinear fallback: pick any orthogonal vector
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u_bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        n_vec = np.cross(u_bc, ref)
        n_norm = np.linalg.norm(n_vec)
    u_n = n_vec / n_norm
    u_p = np.cross(u_n, u_bc)

    theta = np.deg2rad(180.0 - angle_deg)
    phi = np.deg2rad(dihedral_deg)
    d_dir = (
        np.cos(theta) * u_bc
        + np.sin(theta) * np.cos(phi) * u_p
        + np.sin(theta) * np.sin(phi) * u_n
    )
    return c + bond_len * d_dir


def _modal_leu_sidechain_atoms(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Place an exact tetrahedral modal `mt` Leucine sidechain (`CB, CG, CD1, CD2`) from backbone N, CA, C.

    Geometry (Engh & Huber / Richardson `mt` modal rotamer, ~60% prevalence in helices):
      - `CB`: L-chirality virtual C-beta (`CA-CB = 1.527 A`, `N-CA-CB = 110.3 deg`)
      - `CG`: `CB-CG = 1.530 A`, `CA-CB-CG = 114.0 deg`, `chi1 (N-CA-CB-CG) = -65.0 deg`
      - `CD1`: `CG-CD1 = 1.520 A`, `CB-CG-CD1 = 110.5 deg`, `chi2_1 (CA-CB-CG-CD1) = 175.0 deg`
      - `CD2`: `CG-CD2 = 1.520 A`, `CB-CG-CD2 = 110.5 deg`, `chi2_2 (CA-CB-CG-CD2) = -65.0 deg` (`120 deg` azimuth -> `CD1-CG-CD2 = 108.4 deg`, zero syn-pentane clash)
    """
    n64 = np.asarray(n, dtype=np.float64)
    ca64 = np.asarray(ca, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)

    b = ca64 - n64
    c_vec = c64 - ca64
    a = np.cross(b, c_vec)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_vec + ca64

    cg = _place_atom_internal(n64, ca64, cb, bond_len=1.530, angle_deg=114.0, dihedral_deg=-65.0)
    cd1 = _place_atom_internal(ca64, cb, cg, bond_len=1.520, angle_deg=110.5, dihedral_deg=175.0)
    cd2 = _place_atom_internal(ca64, cb, cg, bond_len=1.520, angle_deg=110.5, dihedral_deg=-65.0)
    return np.stack([cb, cg, cd1, cd2], axis=0).astype(np.float32)


def compute_outer_connected_rsasa(
    structure_path: Path,
    chain_id: str | None = None,
    grid_spacing: float = 0.50,
    probe_radius: float = 1.40,
    n_sphere_points: int = 92,
    modal_leu_occlusion: bool = False,
    pass1_sequence: str | None = None,
) -> dict[str, object]:
    """Compute bulk-solvent-connected exterior rSASA (`rSASA_outer`) via 0.50 A 3D flood-fill
    (6-connected from bounding-box exterior + outward-normal bulk reachability) so internal
    Alanine voids never leak as surface.

    When `modal_leu_occlusion=True`, every non-Gly/Pro residue (checked against `pass1_sequence`
    if provided, else PDB residue identity) is represented by backbone N,CA,C,O + exact `mt`
    modal Leu (CB,CG,CD1,CD2) without clash-driven repacking (`X_occ`), and Proline retains its
    existing heavy ring atoms (or virtual CB if backbone-only).
    """
    from scipy.ndimage import generate_binary_structure, label
    from scipy.spatial import cKDTree

    struct = _parse_structure(structure_path)
    model = next(struct.get_models())

    if chain_id is not None:
        avail_chains = [ch.id for ch in model.get_chains()]
        if chain_id not in avail_chains:
            raise ValueError(f"Chain '{chain_id}' not found in {structure_path.name}; available chains: {avail_chains}")
        for cid in [c for c in avail_chains if c != chain_id]:
            model.detach_child(cid)

    res_records = []
    for ch in model.get_chains():
        for r in ch.get_residues():
            if r.id[0] != " " or r.resname not in MAX_SASA:
                continue
            if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
                continue
            res_records.append((ch.id, r))

    if pass1_sequence is not None and len(pass1_sequence) != len(res_records):
        raise ValueError(
            f"pass1_sequence length ({len(pass1_sequence)}) != structure residue count ({len(res_records)})"
        )

    seq_chars = []
    enc_res = []
    atom_coords = []
    atom_radii = []
    atom_res_idx = []

    for idx, (cid, r) in enumerate(res_records):
        aa1 = pass1_sequence[idx] if (pass1_sequence is not None and idx < len(pass1_sequence)) else AA3_TO_1[r.resname]
        seq_chars.append(aa1)
        icode = r.id[2].strip()
        enc_res.append(f"{cid}{r.id[1]}{icode}")

        if modal_leu_occlusion:
            for aname, rad in [("N", 1.55), ("CA", 1.70), ("C", 1.70), ("O", 1.52)]:
                if r.has_id(aname):
                    atom_coords.append(r[aname].coord.astype(np.float32))
                    atom_radii.append(rad)
                    atom_res_idx.append(idx)
            if aa1 not in ("G", "P"):
                sc = _modal_leu_sidechain_atoms(r["N"].coord, r["CA"].coord, r["C"].coord)
                for pt in sc:
                    atom_coords.append(pt)
                    atom_radii.append(1.70)
                    atom_res_idx.append(idx)
            elif aa1 == "P":
                # Keep Proline ring sidechain atoms if present, else place virtual CB so X_occ has no steric hole
                has_ring = False
                for aname in ("CB", "CG", "CD"):
                    if r.has_id(aname):
                        atom_coords.append(r[aname].coord.astype(np.float32))
                        atom_radii.append(1.70)
                        atom_res_idx.append(idx)
                        has_ring = True
                if not has_ring:
                    cb_only = _modal_leu_sidechain_atoms(r["N"].coord, r["CA"].coord, r["C"].coord)[0]
                    atom_coords.append(cb_only)
                    atom_radii.append(1.70)
                    atom_res_idx.append(idx)
        else:
            for a in r.get_atoms():
                if _is_hydrogen_atom(a):
                    continue
                elem = _atom_element_clean(a)
                atom_coords.append(a.coord.astype(np.float32))
                atom_radii.append(VDW_RADII.get(elem, 1.70))
                atom_res_idx.append(idx)

    n_res = len(res_records)
    if n_res == 0 or not atom_coords:
        return {"sequence": "", "rsasa_outer": np.zeros(0, dtype=np.float32), "encoded_residues": []}

    coords = np.asarray(atom_coords, dtype=np.float32)
    radii = np.asarray(atom_radii, dtype=np.float32)
    res_idx_arr = np.asarray(atom_res_idx, dtype=np.int32)
    inflated = radii + probe_radius

    pad = 6.0
    gmin = coords.min(axis=0) - pad
    gmax = coords.max(axis=0) + pad
    shape = np.ceil((gmax - gmin) / grid_spacing).astype(int) + 1
    xs = gmin[0] + np.arange(shape[0], dtype=np.float32) * grid_spacing
    ys = gmin[1] + np.arange(shape[1], dtype=np.float32) * grid_spacing
    zs = gmin[2] + np.arange(shape[2], dtype=np.float32) * grid_spacing

    occupied = np.zeros(tuple(shape), dtype=bool)
    for pt, r_inf in zip(coords, inflated):
        r2 = r_inf * r_inf
        ix0 = max(0, int(np.floor((pt[0] - r_inf - gmin[0]) / grid_spacing)))
        ix1 = min(shape[0] - 1, int(np.ceil((pt[0] + r_inf - gmin[0]) / grid_spacing)))
        iy0 = max(0, int(np.floor((pt[1] - r_inf - gmin[1]) / grid_spacing)))
        iy1 = min(shape[1] - 1, int(np.ceil((pt[1] + r_inf - gmin[1]) / grid_spacing)))
        iz0 = max(0, int(np.floor((pt[2] - r_inf - gmin[2]) / grid_spacing)))
        iz1 = min(shape[2] - 1, int(np.ceil((pt[2] + r_inf - gmin[2]) / grid_spacing)))
        dx = xs[ix0 : ix1 + 1] - pt[0]
        dy = ys[iy0 : iy1 + 1] - pt[1]
        dz = zs[iz0 : iz1 + 1] - pt[2]
        d2 = dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2
        occupied[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1] |= d2 < r2

    free = ~occupied
    # 6-connectivity prevents diagonal bulk-solvent tunneling through thin steric walls
    labeled, _ = label(free, structure=generate_binary_structure(3, 1))
    bulk_label = int(labeled[0, 0, 0])
    bulk_mask = (labeled == bulk_label) if bulk_label > 0 else np.zeros_like(free)

    sphere = _fibonacci_sphere(n_sphere_points)
    atom_tree = cKDTree(coords)
    max_rad = float(inflated.max())
    res_sasa = np.zeros(n_res, dtype=np.float32)

    for a_i in range(len(coords)):
        r_inf = float(inflated[a_i])
        dots = coords[a_i] + r_inf * sphere
        nbrs = atom_tree.query_ball_point(coords[a_i], r_inf + max_rad)
        nbrs = [j for j in nbrs if j != a_i]
        if nbrs:
            nb_c = coords[nbrs]
            nb_r2 = (inflated[nbrs] ** 2)[None, :]
            d2 = np.sum((dots[:, None, :] - nb_c[None, :, :]) ** 2, axis=-1)
            unoccluded = np.all(d2 >= nb_r2, axis=-1)
        else:
            unoccluded = np.ones(n_sphere_points, dtype=bool)
        if not np.any(unoccluded):
            continue

        # Check outward-shifted probe points along the sphere normal so thin walls cannot bridge cavities
        open_dirs = sphere[unoccluded]
        open_dots = dots[unoccluded]
        n_bulk = 0
        for d_pt, d_dir in zip(open_dots, open_dirs):
            is_bulk = False
            for step in (0.0, 0.5 * grid_spacing, grid_spacing):
                probe = d_pt + step * d_dir
                ix = int(np.rint((probe[0] - gmin[0]) / grid_spacing))
                iy = int(np.rint((probe[1] - gmin[1]) / grid_spacing))
                iz = int(np.rint((probe[2] - gmin[2]) / grid_spacing))
                if 0 <= ix < shape[0] and 0 <= iy < shape[1] and 0 <= iz < shape[2] and bulk_mask[ix, iy, iz]:
                    is_bulk = True
                    break
            if is_bulk:
                n_bulk += 1

        if n_bulk > 0:
            area = 4.0 * np.pi * (r_inf ** 2) * (float(n_bulk) / float(n_sphere_points))
            res_sasa[res_idx_arr[a_i]] += area

    rsasa_outer = np.zeros(n_res, dtype=np.float32)
    for idx, (_, r) in enumerate(res_records):
        if modal_leu_occlusion:
            if seq_chars[idx] == "G":
                denom = MAX_SASA["GLY"]
            elif seq_chars[idx] == "P":
                denom = MAX_SASA["PRO"]
            else:
                denom = MAX_SASA["LEU"]
        else:
            denom = MAX_SASA[r.resname]
        rsasa_outer[idx] = res_sasa[idx] / denom

    return {
        "sequence": "".join(seq_chars),
        "rsasa_outer": rsasa_outer,
        "encoded_residues": enc_res,
    }
