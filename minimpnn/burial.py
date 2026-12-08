"""Burial & Interface-Safe Core Classification for Monomers and 2-Chain Binder Complexes.

Implements:
1. All-atom Shrake-Rupley relative SASA (`rSASA < 0.10`) for exact core identification.
2. Chain-aware 2-chain complex partitioning (`Interface-First -> Core-Second`):
   Any binder residue within `interface_cutoff_angstrom` (default 8.0 A) of any target-chain
   heavy atom is strictly marked `interface` and EXCLUDED from `core_mask`, guaranteeing 0%
   modification of binding interface contacts.
3. Empirically calibrated virtual-Cb fallback (`core >= 16` neighbors within 10 A) for
   sequence-free backbones, with length-adaptive scaling for >75 aa scaffolds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley

# Tien et al. (2013) empirical maximum SASA per residue (A^2)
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


def compute_cb_coordinates(
    n_coords: torch.Tensor,
    ca_coords: torch.Tensor,
    c_coords: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct ideal virtual C-beta coordinates from backbone N, CA, C atoms."""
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
    """Count neighboring C-beta atoms within `cutoff_angstrom`.

    When `chain_labels` is provided and `intra_chain_only=True`, only counts neighbors
    within the SAME chain so protein-protein interfaces are never mistaken for monomer core.
    """
    squeeze_batch = cb_coords.ndim == 2
    if squeeze_batch:
        cb_coords = cb_coords.unsqueeze(0)
        if residue_mask is not None:
            residue_mask = residue_mask.unsqueeze(0)
        if chain_labels is not None:
            chain_labels = chain_labels.unsqueeze(0)

    bsz, seq_len, _ = cb_coords.shape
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
    """Classify intra-chain residues into Core, Boundary, and Surface masks.

    Default `core_min_neighbors` adapts mildly for scaffolds >75 aa (16 for <=75 aa,
    17 for 76-95 aa, 18 for >95 aa) to counter finite-size neighbor growth.
    """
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
) -> dict[str, object]:
    """Compute exact all-atom Shrake-Rupley rSASA on a monomer (or isolated chain)."""
    parser = MMCIFParser(QUIET=True) if str(structure_path).endswith(".cif") else PDBParser(QUIET=True)
    struct = parser.get_structure(structure_path.stem, str(structure_path))
    model = next(struct.get_models())

    if chain_id is not None:
        to_detach = [ch.id for ch in model.get_chains() if ch.id != chain_id]
        for cid in to_detach:
            model.detach_child(cid)

    sr = ShrakeRupley()
    sr.compute(model, level="R")

    seq_chars, rsasa_vals, plddts, enc_res = [], [], [], []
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

    rsasa_arr = np.array(rsasa_vals, dtype=np.float32)
    plddt_arr = np.array(plddts, dtype=np.float32)
    if len(plddt_arr) > 0 and plddt_arr.max() <= 1.05 and plddt_arr.min() >= 0.0:
        plddt_norm = plddt_arr * 100.0
    else:
        plddt_norm = plddt_arr

    conf_ok = plddt_norm >= min_plddt if min_plddt > 0 else np.ones(len(rsasa_arr), dtype=bool)
    core_idx = [i for i in range(len(rsasa_arr)) if rsasa_arr[i] < core_rsasa_cutoff and conf_ok[i]]
    bound_idx = [i for i in range(len(rsasa_arr)) if core_rsasa_cutoff <= rsasa_arr[i] < boundary_rsasa_cutoff]
    surf_idx = [i for i in range(len(rsasa_arr)) if rsasa_arr[i] >= boundary_rsasa_cutoff]

    return {
        "sequence": "".join(seq_chars),
        "rsasa": rsasa_arr,
        "plddt": plddt_norm,
        "core_indices": core_idx,
        "boundary_indices": bound_idx,
        "surface_indices": surf_idx,
        "encoded_residues": enc_res,
    }


def classify_binder_core_and_interface(
    complex_path: Path,
    binder_chain: str,
    target_chains: list[str] | None = None,
    interface_cutoff_angstrom: float = 8.0,
    core_rsasa_cutoff: float = 0.10,
) -> dict[str, object]:
    """Partition a 2-chain complex binder into Safe Internal Core vs. Frozen Interface/Surface.

    Guarantees `safe_core_indices` has ZERO overlap with any binder residue whose heavy atoms
    come within `interface_cutoff_angstrom` (default 8.0 A) of any target heavy atom.
    """
    parser = MMCIFParser(QUIET=True) if str(complex_path).endswith(".cif") else PDBParser(QUIET=True)
    struct = parser.get_structure(complex_path.stem, str(complex_path))
    model = next(struct.get_models())

    all_chains = [ch.id for ch in model.get_chains()]
    if target_chains is None:
        target_chains = [c for c in all_chains if c != binder_chain]

    target_coords = []
    for cid in target_chains:
        if cid not in model:
            continue
        for r in model[cid].get_residues():
            if r.id[0] != " ":
                continue
            for atom in r.get_atoms():
                if atom.element != "H":
                    target_coords.append(atom.coord)

    target_arr = np.array(target_coords, dtype=np.float32) if target_coords else np.zeros((0, 3), dtype=np.float32)

    binder_min_target_dist = []
    for r in model[binder_chain].get_residues():
        if r.id[0] != " " or r.resname not in MAX_SASA:
            continue
        if not (r.has_id("N") and r.has_id("CA") and r.has_id("C")):
            continue
        b_atoms = np.array([a.coord for a in r.get_atoms() if a.element != "H"], dtype=np.float32)
        if len(target_arr) > 0 and len(b_atoms) > 0:
            dmin = float(np.linalg.norm(b_atoms[:, None, :] - target_arr[None, :, :], axis=-1).min())
        else:
            dmin = 999.0
        binder_min_target_dist.append(dmin)

    mono_info = compute_monomer_rsasa_core(
        structure_path=complex_path,
        chain_id=binder_chain,
        core_rsasa_cutoff=core_rsasa_cutoff,
    )
    min_dists = np.array(binder_min_target_dist, dtype=np.float32)
    iface_idx = [i for i, d in enumerate(min_dists) if d < interface_cutoff_angstrom]
    iface_set = set(iface_idx)

    safe_core_idx = [i for i in mono_info["core_indices"] if i not in iface_set]
    enc = mono_info["encoded_residues"]

    return {
        "binder_chain": binder_chain,
        "sequence": mono_info["sequence"],
        "rsasa_monomer": mono_info["rsasa"],
        "min_dist_to_target": min_dists,
        "interface_indices": iface_idx,
        "safe_core_indices": safe_core_idx,
        "safe_core_resnames": [enc[i] for i in safe_core_idx],
        "frozen_resnames": [enc[i] for i in range(len(enc)) if i not in set(safe_core_idx)],
    }
