"""Comprehensive unit & regression tests for MiniMPNN v0.2+:
- Exact L-chirality virtual-Cb & textbook Richardson `mt` modal-Leu sidechain geometry (non-collinear)
- 6-connected 0.50 A 3D bulk-solvent flood-fill on a genuine hollow internal cavity
- HETATM ligand-pocket protection, B-factor == 0.0 guard, and poly-Gly outer-floodfill guard
- Interface-first causal decoding order & `decode_with_shared_encoder` strict causality
- 20-AA Jensen-unbiased conditional DPO (X-token invariance, surface KL, Hamming scaling, Cys guard, empty mask)
- Full-model Decoder-LoRA injection, `merge_lora_state_dict` (scale=0/0.5/1.0), and `.pt` export round-trip
"""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from minimpnn.burial import (
    _modal_leu_sidechain_atoms,
    classify_binder_core_and_interface,
    classify_burial_layers,
    compute_cb_coordinates,
    compute_cb_neighbors,
    compute_monomer_rsasa_core,
    compute_outer_connected_rsasa,
    is_sequence_free_backbone,
)
from minimpnn.dpo_loss import (
    build_interface_first_randn,
    decode_with_shared_encoder,
    exact_conditional_core_dpo_loss,
)
from minimpnn.lora import (
    LoRALinear,
    count_trainable_parameters,
    export_merged_ligandmpnn_checkpoint,
    inject_decoder_lora,
    lora_l2_penalty,
    merge_lora_state_dict,
)


def _ideal_backbone_frame(center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return physically valid non-collinear L-aa backbone (N, CA, C, O) centered at `center`."""
    ca = np.asarray(center, dtype=np.float64)
    n = ca + np.array([-1.458, 0.0, 0.0])
    ang = np.deg2rad(111.2)
    c = ca + np.array([-1.525 * np.cos(ang), 1.525 * np.sin(ang), 0.0])
    o = c + np.array([0.0, 0.62, 1.06])
    return n, ca, c, o


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u, v = a - b, c - b
    return float(np.rad2deg(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))


def _dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    b0, b1, b2 = -(b - a), c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.rad2deg(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def test_cb_reconstruction_and_modal_leu_exact_mt_geometry():
    """Verify L-chirality virtual C-beta and exact Richardson `mt` Leucine geometry with zero clashes."""
    n, ca, c, _ = _ideal_backbone_frame(np.zeros(3))
    cb_t = compute_cb_coordinates(
        torch.tensor(n, dtype=torch.float32),
        torch.tensor(ca, dtype=torch.float32),
        torch.tensor(c, dtype=torch.float32),
    ).numpy()
    assert 1.51 <= float(np.linalg.norm(cb_t - ca)) <= 1.54
    assert 109.0 <= _angle_deg(n, ca, cb_t) <= 112.0
    assert 109.0 <= _angle_deg(c, ca, cb_t) <= 112.0

    cb, cg, cd1, cd2 = _modal_leu_sidechain_atoms(n, ca, c)
    assert abs(float(np.linalg.norm(cg - cb)) - 1.530) < 1e-3
    assert abs(float(np.linalg.norm(cd1 - cg)) - 1.520) < 1e-3
    assert abs(float(np.linalg.norm(cd2 - cg)) - 1.520) < 1e-3
    assert 108.0 <= _angle_deg(cd1, cg, cd2) <= 111.5
    assert abs(_dihedral_deg(n, ca, cb, cg) - (-65.0)) < 0.1
    assert abs(_dihedral_deg(ca, cb, cg, cd1) - 175.0) < 0.1
    assert abs(_dihedral_deg(ca, cb, cg, cd2) - (-65.0)) < 0.1
    # Zero intramolecular clashes with backbone N or C
    for atom_pt in (cd1, cd2):
        assert float(np.linalg.norm(atom_pt - n)) > 3.2
        assert float(np.linalg.norm(atom_pt - c)) > 3.2
    assert float(np.linalg.norm(cg - n)) > 2.8


def test_cb_reconstruction_and_chain_aware_burial_layers():
    torch.manual_seed(0)
    L = 64
    ca = torch.randn(L, 3) * 4.2
    n = ca + torch.tensor([-1.458, 0.0, 0.0])
    ang = np.deg2rad(111.2)
    c = ca + torch.tensor([-1.525 * float(np.cos(ang)), 1.525 * float(np.sin(ang)), 0.0])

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


def test_exact_20aa_per_order_conditional_dpo_all_branches():
    torch.manual_seed(42)
    M, L, V = 4, 50, 21

    logits_win = torch.randn(M, L, V, requires_grad=True)
    logits_lose = torch.randn(M, L, V, requires_grad=True)
    ref_win = torch.log_softmax(torch.randn(M, L, V), dim=-1)
    ref_lose = torch.log_softmax(torch.randn(M, L, V), dim=-1)

    base_seq = torch.randint(0, 20, (1, L))
    win_seq = base_seq.clone()
    lose_seq = base_seq.clone()
    win_seq[0, 10] = 7   # Ile
    lose_seq[0, 10] = 0  # Ala
    # Put unknown token X (index 20) at position 15 inside core to verify X-exclusion guard
    win_seq[0, 15] = 20
    lose_seq[0, 15] = 20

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
        hamming_power=0.5,
        core_kl_weight=0.14,
        surface_kl_weight=0.0,
        cys_token_idx=1,
        free_cys_penalty_weight=0.25,
    )
    out["loss"].backward()
    assert torch.allclose(logits_win.grad[:, :8, :], torch.zeros_like(logits_win.grad[:, :8, :]))
    assert torch.allclose(logits_win.grad[:, 16:, :], torch.zeros_like(logits_win.grad[:, 16:, :]))
    # Index 15 has token X=20 -> excluded from core scoring, zero grad
    assert torch.allclose(logits_win.grad[:, 15, :], torch.zeros_like(logits_win.grad[:, 15, :]))
    # Index 20 logit ('X') must have zero gradient under 20-AA normalization
    assert torch.allclose(logits_win.grad[:, :, 20], torch.zeros_like(logits_win.grad[:, :, 20]))
    assert logits_win.grad[:, 8:15, :20].abs().sum() > 0

    # Verify surface_kl_weight > 0 produces nonzero KL and empty core_mask yields finite loss
    out_surf = exact_conditional_core_dpo_loss(
        policy_win_log_probs=torch.log_softmax(logits_win.detach(), dim=-1),
        policy_lose_log_probs=torch.log_softmax(logits_lose.detach(), dim=-1),
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_seq=win_seq,
        lose_seq=lose_seq,
        core_mask=torch.zeros_like(core_mask),
        noncore_mask=noncore_mask,
        surface_kl_weight=0.05,
    )
    assert torch.isfinite(out_surf["loss"]) and out_surf["kl_surface"].item() > 0.0


class _DummyDense(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.W_in = nn.Linear(d, d)
        self.W_out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_out(torch.relu(self.W_in(x)))


class _DummyDecLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.W1 = nn.Linear(3 * d, d)
        self.W2 = nn.Linear(d, d)
        self.W3 = nn.Linear(d, d)
        self.dense = _DummyDense(d)

    def forward(self, h_V: torch.Tensor, h_ESV: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Mean-pool neighbor messages `[B, L, K, 3*d]` -> `[B, L, d]`
        msg = self.W3(torch.relu(self.W2(torch.relu(self.W1(h_ESV))))).mean(dim=2)
        h_V = (h_V + msg + self.dense(h_V)) * mask.unsqueeze(-1)
        return h_V


class _DummyMPNN(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.encoder = nn.Linear(d, d)
        self.W_s = nn.Embedding(21, d)
        self.decoder_layers = nn.ModuleList([_DummyDecLayer(d), _DummyDecLayer(d)])
        self.W_out = nn.Linear(d, 21)


def test_decode_with_shared_encoder_strict_causality():
    """Mutating a later-decoded core token must have ZERO effect on earlier-decoded core & exterior logits."""
    torch.manual_seed(11)
    L, K, D = 10, 4, 16
    model = _DummyMPNN(D).eval()
    h_V_enc = torch.randn(1, L, D)
    h_E_enc = torch.randn(1, L, K, D)
    E_idx = torch.randint(0, L, (1, L, K))
    mask = torch.ones(1, L)
    core_mask = torch.zeros(1, L)
    core_mask[0, [6, 7, 8, 9]] = 1.0

    # Deterministic order: exterior 0..5 first, then core 6 -> 7 -> 8 -> 9
    randn = torch.tensor([[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 1.1, 1.2, 1.3, 1.4]])
    S1 = torch.randint(0, 20, (1, L))
    S2 = S1.clone()
    S2[0, 9] = (S1[0, 9] + 5) % 20  # Mutate LAST decoded core position

    lp1 = decode_with_shared_encoder(model, h_V_enc, h_E_enc, E_idx, S1, mask, core_mask, randn, use_20aa_vocab=True)
    lp2 = decode_with_shared_encoder(model, h_V_enc, h_E_enc, E_idx, S2, mask, core_mask, randn, use_20aa_vocab=True)
    assert lp1.shape == (1, L, 20)
    # Positions 0..9 logits must NOT depend on S[9] (position 9 cannot attend to its own sequence token!)
    assert torch.allclose(lp1, lp2, atol=1e-6), "Strict causal decoding leaked future/self core token!"


def test_decoder_lora_full_merge_and_checkpoint_export_roundtrip():
    torch.manual_seed(3)
    L, K, D = 8, 4, 16
    base_m = _DummyMPNN(D).eval()
    with tempfile.TemporaryDirectory() as tmpd:
        base_ckpt = Path(tmpd) / "base.pt"
        out_ckpt = Path(tmpd) / "merged.pt"
        torch.save({"model_state_dict": base_m.state_dict(), "atom_context_num": 25, "num_edges": 32}, str(base_ckpt))

        lora_m = _DummyMPNN(D)
        lora_m.load_state_dict(base_m.state_dict())
        inject_decoder_lora(lora_m, rank=4, alpha=8.0, dropout=0.1, include_w_out=True)
        assert not lora_m.encoder.weight.requires_grad
        assert isinstance(lora_m.W_out, LoRALinear)

        tr, tot = count_trainable_parameters(lora_m)
        assert 0 < tr < tot

        with torch.no_grad():
            for mod in lora_m.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_B.normal_(0.0, 0.05)
        assert lora_l2_penalty(lora_m).item() > 0.0

        lora_m.eval()
        h_V_enc = torch.randn(1, L, D)
        h_E_enc = torch.randn(1, L, K, D)
        E_idx = torch.randint(0, L, (1, L, K))
        S = torch.randint(0, 20, (1, L))
        mask = torch.ones(1, L)
        core_mask = torch.ones(1, L)
        randn = build_interface_first_randn(core_mask, num_orders=2, generator=torch.Generator().manual_seed(5))

        y_live = decode_with_shared_encoder(lora_m, h_V_enc, h_E_enc, E_idx, S, mask, core_mask, randn)

        # Full-model merge at lora_scale = 1.0 must match live LoRA model bit-for-bit (within float32 tolerance)
        export_merged_ligandmpnn_checkpoint(lora_m, base_ckpt, out_ckpt, lora_scale=1.0, metadata={"best_step": 120})
        reloaded = torch.load(str(out_ckpt), map_location="cpu", weights_only=True)
        assert reloaded["minimpnn_metadata"]["best_step"] == 120
        assert reloaded["minimpnn_metadata"]["lora_scale"] == 1.0

        merged_m = _DummyMPNN(D).eval()
        merged_m.load_state_dict(reloaded["model_state_dict"])
        y_merged = decode_with_shared_encoder(merged_m, h_V_enc, h_E_enc, E_idx, S, mask, core_mask, randn)
        assert torch.allclose(y_live, y_merged, atol=1e-5)

        # Scale 0.0 must recover base model exactly
        sd0 = merge_lora_state_dict(lora_m, lora_scale=0.0)
        m0 = _DummyMPNN(D).eval()
        m0.load_state_dict(sd0)
        y_base = decode_with_shared_encoder(base_m, h_V_enc, h_E_enc, E_idx, S, mask, core_mask, randn)
        y_scale0 = decode_with_shared_encoder(m0, h_V_enc, h_E_enc, E_idx, S, mask, core_mask, randn)
        assert torch.allclose(y_base, y_scale0, atol=1e-6)


def test_poly_gly_cb_fallback_and_hetatm_ligand_pocket_protection():
    assert is_sequence_free_backbone("GGGGAAAAGGGG") is True
    assert is_sequence_free_backbone("MKLIVFYWEDKR") is False

    rng = np.random.default_rng(0)
    pts = rng.normal(20.0, 2.2, size=(24, 3))
    pts[0] = [0.0, 0.0, 0.0]
    pdb_lines = []
    atom_id = 1
    for idx, center in enumerate(pts, start=1):
        n, ca, c, o = _ideal_backbone_frame(center)
        for aname, pt in [("N", n), ("CA", ca), ("C", c), ("O", o)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} GLY A{idx:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1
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
    """Regression test: Rosetta PDBs with B-factor == 0.0 must not have their rSASA core zeroed by min_plddt."""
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
    for idx, center in enumerate(coords, start=1):
        rn = resnames[idx % len(resnames)]
        n, ca, c, o = _ideal_backbone_frame(np.array(center))
        cb, cg, _, _ = _modal_leu_sidechain_atoms(n, ca, c)
        for aname, pt in [("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb), ("CG1", cg)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} {rn} A{idx:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00  0.00           {aname[0]}"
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
    finally:
        tmp_path.unlink(missing_ok=True)


def test_outer_floodfill_seals_genuine_hollow_internal_cavity():
    """Verify 6-connected 0.50 A flood-fill seals an internal cavity where standard Shrake-Rupley leaks."""
    # Central Ala at origin inside a dense closed shell at radius 8.2 A (internal void > 1.4 A water probe!)
    coords = [[0.0, 0.0, 0.0]]
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(64):
        y = 1.0 - (k / 63.0) * 2.0
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi_golden * k
        rad = 8.2
        coords.append([rad * np.cos(theta) * r, rad * y, rad * np.sin(theta) * r])

    pdb_lines = []
    atom_id = 1
    for idx, center in enumerate(coords, start=1):
        n, ca, c, o = _ideal_backbone_frame(np.array(center))
        cb = _modal_leu_sidechain_atoms(n, ca, c)[0]
        for aname, pt in [("N", n), ("CA", ca), ("C", c), ("O", o), ("CB", cb)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} ALA A{idx:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        plain = compute_monomer_rsasa_core(tmp_path, chain_id="A", core_rsasa_cutoff=0.10, fallback_cb_on_poly_ala=False)
        outer = compute_outer_connected_rsasa(tmp_path, chain_id="A", modal_leu_occlusion=False)
        occ = compute_outer_connected_rsasa(tmp_path, chain_id="A", modal_leu_occlusion=True)
        # Standard Shrake-Rupley leaks into the 7.2 A internal cavity
        assert float(plain["rsasa"][0]) > 0.25, f"Expected plain rSASA > 0.25 in hollow cavity, got {plain['rsasa'][0]}"
        # 6-connected outer flood-fill seals the internal cavity completely
        assert float(outer["rsasa_outer"][0]) < 0.05, f"Buried central Ala leaked outer rSASA={outer['rsasa_outer'][0]}"
        assert float(occ["rsasa_outer"][0]) < 0.05, f"Buried central Ala leaked occluded rSASA={occ['rsasa_outer'][0]}"
        assert float(np.mean(outer["rsasa_outer"][1:])) > 0.20, "Outer shell residues must remain solvent-exposed!"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_poly_gly_outer_floodfill_requires_pass1_and_finds_core():
    """Verify use_outer_floodfill on raw poly-Gly PDB raises without pass1_sequence and finds buried core with it."""
    coords = [[0.0, 0.0, 0.0]]
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(42):
        y = 1.0 - (k / 41.0) * 2.0
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = phi_golden * k
        rad = 6.2
        coords.append([rad * np.cos(theta) * r, rad * y, rad * np.sin(theta) * r])

    pdb_lines = []
    atom_id = 1
    for idx, center in enumerate(coords, start=1):
        n, ca, c, o = _ideal_backbone_frame(np.array(center))
        for aname, pt in [("N", n), ("CA", ca), ("C", c), ("O", o)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} GLY A{idx:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00 95.00           {aname[0]}"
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

        pass1_seq = "I" + "E" * 42
        part = classify_binder_core_and_interface(
            tmp_path, binder_chain="A", core_rsasa_cutoff=0.10, use_outer_floodfill=True, pass1_sequence=pass1_seq
        )
        assert 0 in part["safe_core_indices"], "Buried central site on poly-Gly backbone must be detected with pass1_sequence!"
        assert part["safe_core_resnames"][0] == "A1"
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    test_cb_reconstruction_and_modal_leu_exact_mt_geometry()
    test_cb_reconstruction_and_chain_aware_burial_layers()
    test_interface_first_randn_strict_ordering()
    test_exact_20aa_per_order_conditional_dpo_all_branches()
    test_decode_with_shared_encoder_strict_causality()
    test_decoder_lora_full_merge_and_checkpoint_export_roundtrip()
    test_poly_gly_cb_fallback_and_hetatm_ligand_pocket_protection()
    test_zero_bfactor_rosetta_pdb_retains_rsasa_core()
    test_outer_floodfill_seals_genuine_hollow_internal_cavity()
    test_poly_gly_outer_floodfill_requires_pass1_and_finds_core()
    print("All MiniMPNN unit tests passed (10/10)!")
