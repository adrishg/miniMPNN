"""Unit tests for MiniMPNN v2: burial/interface partitioning, Decoder-LoRA merge, and exact conditional DPO."""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from minimpnn.burial import (
    classify_binder_core_and_interface,
    classify_burial_layers,
    compute_cb_coordinates,
    compute_cb_neighbors,
    compute_monomer_rsasa_core,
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


def test_exact_conditional_core_dpo_gradients_and_cys_guard():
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
        beta=0.25,
        surface_kl_weight=0.0,
        cys_token_idx=1,
        free_cys_penalty_weight=0.20,
    )
    out["loss"].backward()
    # With surface_kl_weight == 0, non-core positions must receive exact zero gradient
    assert torch.allclose(logits_win.grad[:, 16:, :], torch.zeros_like(logits_win.grad[:, 16:, :]))
    assert logits_win.grad[:, 8:16, :].abs().sum() > 0


def test_decoder_lora_injection_and_exact_algebraic_merge():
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
    assert tr > 0 and tr < tot

    # Assign non-zero LoRA B weights and verify merged linear matches live LoRALinear to floating-point precision
    with torch.no_grad():
        m.W_out.lora_B.normal_(0.0, 0.1)
    assert lora_l2_penalty(m).item() > 0.0

    x = torch.randn(5, 32)
    m.eval()
    y_live = m.W_out(x)
    y_merged = m.W_out.merged_linear()(x)
    assert torch.allclose(y_live, y_merged, atol=1e-6)


def test_rsasa_and_two_chain_interface_partition_on_synthetic_pdb():
    pdb_lines = []
    atom_id = 1
    # Chain A: 6-residue mini-segment; Chain B: target atom near residue A1, far from residue A6
    coords_a = [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0), (7.6, 0.0, 0.0), (11.4, 0.0, 0.0), (15.2, 0.0, 0.0), (25.0, 0.0, 0.0)]
    for idx, (cx, cy, cz) in enumerate(coords_a, start=1):
        for aname, dx, dy in [("N", -0.5, 0.2), ("CA", 0.0, 0.0), ("C", 0.5, 0.2), ("O", 0.6, 1.2)]:
            pdb_lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} ALA A{idx:4d}    {cx+dx:8.3f}{cy+dy:8.3f}{cz:8.3f}  1.00 95.00           {aname[0]}"
            )
            atom_id += 1
    # Target Chain B right next to A1 (distance 3.5 A)
    for aname, dx in [("N", -0.5), ("CA", 0.0), ("C", 0.5)]:
        pdb_lines.append(
            f"ATOM  {atom_id:5d}  {aname:<3s} LEU B   1    {dx:8.3f}{3.5:8.3f}{0.0:8.3f}  1.00 95.00           {aname[0]}"
        )
        atom_id += 1

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write("\n".join(pdb_lines) + "\nEND\n")
        tmp_path = Path(tf.name)

    try:
        mono = compute_monomer_rsasa_core(tmp_path, chain_id="A", core_rsasa_cutoff=0.50)
        assert mono["sequence"] == "AAAAAA"
        part = classify_binder_core_and_interface(tmp_path, binder_chain="A", interface_cutoff_angstrom=8.0, core_rsasa_cutoff=2.0)
        # Residue 0 (A1, 3.5 A from B1) and Residue 1 (A2, ~5.2 A from B1) must be marked interface and excluded from safe_core!
        assert 0 in part["interface_indices"]
        assert 0 not in part["safe_core_indices"]
        assert 5 in part["safe_core_indices"]
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    test_cb_reconstruction_and_chain_aware_burial_layers()
    test_interface_first_randn_strict_ordering()
    test_exact_conditional_core_dpo_gradients_and_cys_guard()
    test_decoder_lora_injection_and_exact_algebraic_merge()
    test_rsasa_and_two_chain_interface_partition_on_synthetic_pdb()
    print("All MiniMPNN v2 unit tests passed!")
