"""Unit tests for MiniMPNN v0.2: HETATM pocket protection, poly-Gly virtual-Cb fallback,
Decoder-LoRA algebraic merge with explicit `lora_scale`, and 20-AA unbiased per-order conditional DPO.
"""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from minimpnn.burial import (
    classify_binder_core_and_interface,
    classify_burial_layers,
    compute_cb_coordinates,
    compute_cb_neighbors,
    compute_monomer_rsasa_core,
    compute_outer_connected_rsasa,
    is_sequence_free_backbone,
)
from minimpnn.dpo_loss import build_interface_first_randn, exact_conditional_core_dpo_loss
from minimpnn.lora import LoRALinear, count_trainable_parameters, inject_decoder_lora, lora_l2_penalty


def test_cb_reconstruction_and_chain_aware_burial_layers():
    torch.manual_seed(0)
    L = 64
    ca = torch.randn(L, 3) * 4.2
    n = ca + torch.tensor([-0.9, -0.5, 0.0])
    c = ca + torch.tensor([0.9, -0.5, 0.0])

    cb = compute_cb_coordinates(n, ca, c)
    assert cb.shape == (L, 3)

    chain_labels = torch.cat([torch.zeros(32, dtype=torch.long), torch.ones(32, dtype=torch.long)])
    counts_intra = compute_cb_neighbors(cb, chain_labels=chain_labels, intra_chain_only=True, cutoff_angstrom=10.0)
    counts_all = compute_cb_neighbors(cb, chain_labels=chain_labels, intra_chain_only=False, cutoff_angstrom=10.0)
    assert torch.all(counts_all >= counts_intra)

    layers = classify_burial_layers(cb, chain_labels=chain_labels)
    total_assigned = layers["core"].int() + layers["boundary"].int() + layers["surface"].int()
    assert torch.all(total_assigned == 1), "Every valid residue must belong to exactly one burial layer"


def test_interface_first_randn_strict_ordering():
    core_mask = torch.zeros((1, 40), dtype=torch.float32)
    core_mask[0, [5, 12, 19, 28, 33]] = 1.0
    gen = torch.Generator().manual_seed(7)
    randn = build_interface_first_randn(core_mask, num_orders=8, generator=gen)
    assert randn.shape == (8, 40)

    decoding_order = torch.argsort((core_mask.expand(8, -1) + 0.0001) * torch.abs(randn), dim=-1)
    n_noncore = int((core_mask[0] == 0).sum().item())
    core_set = {5, 12, 19, 28, 33}
    for row in decoding_order.tolist():
        assert set(row[:n_noncore]).isdisjoint(core_set), "Non-core must decode strictly before core!"
        assert set(row[n_noncore:]) == core_set


def test_exact_20aa_per_order_conditional_dpo_gradients_and_core_kl():
    torch.manual_seed(42)
    M, L, V = 4, 50, 20

    logits_win = torch.randn(M, L, V, requires_grad=True)
    logits_lose = torch.randn(M, L, V, requires_grad=True)
    ref_win = torch.log_softmax(torch.randn(M, L, V), dim=-1)
    ref_lose = torch.log_softmax(torch.randn(M, L, V), dim=-1)

    base_seq = torch.randint(0, 20, (1, L))
    win_seq = base_seq.clone()
    lose_seq = base_seq.clone()
    win_seq[0, 10] = 7   # Ile
    lose_seq[0, 10] = 0  # Ala

    core_mask = torch.zeros((1, L), dtype=torch.float32)
    core_mask[0, 8:16] = 1.0
    noncore_mask = 1.0 - core_mask

    out = exact_conditional_core_dpo_loss(
        policy_win_log_probs=torch.log_softmax(logits_win, dim=-1),
        policy_lose_log_probs=torch.log_softmax(logits_lose, dim=-1),
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_seq=win_seq,
        lose_seq=lose_seq,
        core_mask=core_mask,
        noncore_mask=noncore_mask,
        beta=0.55,
        hamming_power=0.0,
        core_kl_weight=0.14,
        surface_kl_weight=0.0,
        cys_token_idx=1,
        free_cys_penalty_weight=0.25,
    )
    out["loss"].backward()
    # Check BOTH prefix `0:8` and suffix `16:` non-core slices (`[P2-1]` fix!)
    assert torch.allclose(logits_win.grad[:, :8, :], torch.zeros_like(logits_win.grad[:, :8, :]))
    assert torch.allclose(logits_win.grad[:, 16:, :], torch.zeros_like(logits_win.grad[:, 16:, :]))
    assert logits_win.grad[:, 8:16, :].abs().sum() > 0


def test_decoder_lora_injection_and_scaled_algebraic_merge():
    class DummyDense(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.W_in = nn.Linear(d, d)
            self.W_out = nn.Linear(d, d)

    class DummyDecLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.W1 = nn.Linear(d, d)
            self.W2 = nn.Linear(d, d)
            self.W3 = nn.Linear(d, d)
            self.dense = DummyDense(d)

    class DummyMPNN(nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.encoder = nn.Linear(d, d)
            self.decoder_layers = nn.ModuleList([DummyDecLayer(d), DummyDecLayer(d)])
            self.W_out = nn.Linear(d, 21)

    m = DummyMPNN(32)
    inject_decoder_lora(m, rank=4, alpha=8.0, dropout=0.0, include_w_out=True)
    assert not m.encoder.weight.requires_grad
    assert isinstance(m.W_out, LoRALinear)

    tr, tot = count_trainable_parameters(m)
    assert 0 < tr < tot

    with torch.no_grad():
        m.W_out.lora_B.normal_(0.0, 0.1)
    assert lora_l2_penalty(m).item() > 0.0

    x = torch.randn(5, 32)
    m.eval()
    y_live = m.W_out(x)
    y_merged = m.W_out.merged_linear(lora_scale=1.0)(x)
    assert torch.allclose(y_live, y_merged, atol=1e-6)


def test_poly_gly_cb_fallback_and_hetatm_ligand_pocket_protection():
    assert is_sequence_free_backbone("GGGGAAAAGGGG") is True
    assert is_sequence_free_backbone("MKLIVFYWEDKR") is False

    rng = np.random.default_rng(0)
    # Residue 1 sits at origin next to HETATM ligand; residues 2..24 form a compact core cluster 20 A away!
    pts = rng.normal(20.0, 2.2, size=(24, 3))
    pts[0] = [0.0, 0.0, 0.0]
    pdb_lines = []
    atom_id = 1
    for idx, (cx, cy, cz) in enumerate(pts, start=1):
        for aname, dx, dy in [("N", -0.5, 0.2), ("CA", 0.0, 0.0), ("C", 0.5, 0.2), ("O", 0.6, 1.2)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} GLY A{idx:4d}    {cx+dx:8.3f}{cy+dy:8.3f}{cz:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1
    # Bound HETATM ligand on SAME chain A at 3.0 A from residue A1!
    pdb_lines.append(f"HETATM{atom_id:5d}  C1  LIG A 999    {0.0:8.3f}{3.0:8.3f}{0.0:8.3f}  1.00 90.00           C")

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        mono = compute_monomer_rsasa_core(tmp_path, chain_id="A", core_rsasa_cutoff=0.10, fallback_cb_on_poly_ala=True)
        assert mono["used_cb_fallback"] is True
        part = classify_binder_core_and_interface(tmp_path, binder_chain="A", interface_cutoff_angstrom=8.0, core_rsasa_cutoff=0.10)
        assert 0 in part["interface_indices"], "HETATM ligand contact residue must be frozen as interface!"
        assert 0 not in part["safe_core_indices"], "HETATM ligand contact residue must never enter safe_core!"
        assert len(part["safe_core_indices"]) >= 1
    finally:
        tmp_path.unlink(missing_ok=True)


def test_zero_bfactor_rosetta_pdb_retains_rsasa_core():
    """Regression test for v0.3: Rosetta PDBs with B-factor == 0.0 must not have their rSASA core zeroed by min_plddt."""
    # Dense 25-residue hydrophobic cluster (ILE/VAL/LEU) with B-factor == 0.00 everywhere
    # Central residue at origin surrounded by 24 tightly packed neighbors on 3.5–4.5 A shells
    coords = [[0.0, 0.0, 0.0]]
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(24):
        y = 1.0 - (k / 23.0) * 2.0
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi_golden * k
        rad = 3.8
        coords.append([rad * np.cos(theta) * r, rad * y, rad * np.sin(theta) * r])

    resnames = ["ILE", "VAL", "LEU", "PHE"]
    pdb_lines = []
    atom_id = 1
    for idx, (cx, cy, cz) in enumerate(coords, start=1):
        rn = resnames[idx % len(resnames)]
        for aname, dx, dy, dz in [
            ("N", -0.8, 0.0, 0.0),
            ("CA", 0.0, 0.0, 0.0),
            ("C", 0.8, 0.0, 0.0),
            ("O", 1.2, 0.9, 0.0),
            ("CB", 0.0, -0.9, 0.5),
            ("CG1", 0.0, -1.7, 1.2),
        ]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} {rn} A{idx:4d}    {cx+dx:8.3f}{cy+dy:8.3f}{cz+dz:8.3f}  1.00  0.00           {aname[0]}"
            )
            atom_id += 1

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        mono_zero = compute_monomer_rsasa_core(
            tmp_path, chain_id="A", core_rsasa_cutoff=0.10, min_plddt=85.0, fallback_cb_on_poly_ala=False
        )
        assert mono_zero["used_cb_fallback"] is False
        assert 0 in mono_zero["core_indices"], "Buried central residue in B-factor==0.0 PDB must stay in core_indices!"
        assert len(mono_zero["core_indices"]) >= 1
    finally:
        tmp_path.unlink(missing_ok=True)


def test_outer_floodfill_and_modal_leu_occlusion_seals_internal_cavity():
    """Verify 0.50 A 3D bulk-solvent flood-fill + modal Leu occlusion identifies buried core."""
    coords = [[0.0, 0.0, 0.0]]
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(28):
        y = 1.0 - (k / 27.0) * 2.0
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi_golden * k
        rad = 5.5
        coords.append([rad * np.cos(theta) * r, rad * y, rad * np.sin(theta) * r])

    pdb_lines = []
    atom_id = 1
    for idx, (cx, cy, cz) in enumerate(coords, start=1):
        rn = "ALA"
        for aname, dx, dy, dz in [
            ("N", -0.8, 0.0, 0.0),
            ("CA", 0.0, 0.0, 0.0),
            ("C", 0.8, 0.0, 0.0),
            ("O", 1.2, 0.9, 0.0),
            ("CB", 0.0, -0.9, 0.5),
        ]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} {rn} A{idx:4d}    {cx+dx:8.3f}{cy+dy:8.3f}{cz+dz:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        outer = compute_outer_connected_rsasa(tmp_path, chain_id="A", modal_leu_occlusion=False)
        occ = compute_outer_connected_rsasa(tmp_path, chain_id="A", modal_leu_occlusion=True)
        assert float(outer["rsasa_outer"][0]) < 0.05, f"Buried central Ala leaked outer rSASA={outer['rsasa_outer'][0]}"
        assert float(occ["rsasa_outer"][0]) < 0.05, f"Buried central Ala leaked occluded rSASA={occ['rsasa_outer'][0]}"
        assert float(np.mean(outer["rsasa_outer"][1:])) > 0.25, "Shell residues must remain solvent-exposed!"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_poly_gly_outer_floodfill_requires_pass1_and_finds_core():
    """Verify use_outer_floodfill on raw poly-Gly PDB raises without pass1_sequence and finds buried core with it."""
    coords = [[0.0, 0.0, 0.0]]
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(28):
        y = 1.0 - (k / 27.0) * 2.0
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi_golden * k
        rad = 5.5
        coords.append([rad * np.cos(theta) * r, rad * y, rad * np.sin(theta) * r])

    pdb_lines = []
    atom_id = 1
    for idx, (cx, cy, cz) in enumerate(coords, start=1):
        for aname, dx, dy, dz in [
            ("N", -0.8, 0.0, 0.0),
            ("CA", 0.0, 0.0, 0.0),
            ("C", 0.8, 0.0, 0.0),
            ("O", 1.2, 0.9, 0.0),
        ]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} GLY A{idx:4d}    {cx+dx:8.3f}{cy+dy:8.3f}{cz+dz:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        raised = False
        try:
            classify_binder_core_and_interface(
                tmp_path, binder_chain="A", core_rsasa_cutoff=0.10, use_outer_floodfill=True, pass1_sequence=None
            )
        except ValueError:
            raised = True
        assert raised, "use_outer_floodfill=True without pass1_sequence on raw poly-Gly must raise ValueError!"

        pass1_seq = "I" + "E" * 28
        part = classify_binder_core_and_interface(
            tmp_path, binder_chain="A", core_rsasa_cutoff=0.10, use_outer_floodfill=True, pass1_sequence=pass1_seq
        )
        assert 0 in part["safe_core_indices"], "Buried central site on poly-Gly backbone must be detected with pass1_sequence!"
        assert part["safe_core_resnames"][0] == "A1"
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    test_cb_reconstruction_and_chain_aware_burial_layers()
    test_interface_first_randn_strict_ordering()
    test_exact_20aa_per_order_conditional_dpo_gradients_and_core_kl()
    test_decoder_lora_injection_and_scaled_algebraic_merge()
    test_poly_gly_cb_fallback_and_hetatm_ligand_pocket_protection()
    test_zero_bfactor_rosetta_pdb_retains_rsasa_core()
    test_outer_floodfill_and_modal_leu_occlusion_seals_internal_cavity()
    test_poly_gly_outer_floodfill_requires_pass1_and_finds_core()
    print("All MiniMPNN unit tests passed (8/8)!")
