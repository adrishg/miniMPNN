"""Unit tests for MiniMPNN burial layer masking and SFT/DPO loss functions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from minimpnn.burial import classify_burial_layers, compute_cb_coordinates, compute_cb_neighbors
from minimpnn.dpo_loss import masked_dpo_loss, masked_sft_loss


def test_cb_reconstruction_and_burial_layers():
    torch.manual_seed(0)
    # Synthetic compact 64-residue coordinate cloud (~radius 8 A -> dense interior + exterior shell)
    L = 64
    ca = torch.randn(L, 3) * 4.5
    n = ca + torch.tensor([-0.9, -0.5, 0.0])
    c = ca + torch.tensor([0.9, -0.5, 0.0])

    cb = compute_cb_coordinates(n, ca, c)
    assert cb.shape == (L, 3)

    counts = compute_cb_neighbors(cb, cutoff_angstrom=10.0)
    assert counts.shape == (L,)
    assert (counts >= 0).all()

    layers = classify_burial_layers(cb, core_min_neighbors=13, boundary_min_neighbors=9)
    total_assigned = (
        layers["core"].int() + layers["boundary"].int() + layers["surface"].int()
    )
    assert torch.all(total_assigned == 1), "Every valid residue must belong to exactly one burial layer"


def test_masked_dpo_gradients_respect_core_and_surface():
    torch.manual_seed(42)
    B, L, V = 4, 60, 20

    logits_win = torch.randn(B, L, V, requires_grad=True)
    logits_lose = torch.randn(B, L, V, requires_grad=True)
    ref_win = torch.log_softmax(torch.randn(B, L, V), dim=-1)
    ref_lose = torch.log_softmax(torch.randn(B, L, V), dim=-1)

    win_seq = torch.randint(0, V, (B, L))
    lose_seq = torch.randint(0, V, (B, L))

    core_mask = torch.zeros(B, L, dtype=torch.bool)
    core_mask[:, 10:25] = True  # Only 15 core residues participate in DPO
    surface_mask = ~core_mask

    out = masked_dpo_loss(
        policy_win_log_probs=torch.log_softmax(logits_win, dim=-1),
        policy_lose_log_probs=torch.log_softmax(logits_lose, dim=-1),
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_seq=win_seq,
        lose_seq=lose_seq,
        loss_mask=core_mask,
        beta=0.1,
        surface_mask=None,
        surface_kl_weight=0.0,
    )

    out["loss"].backward()
    # When surface_kl_weight == 0, surface positions must receive ZERO gradient
    assert torch.allclose(logits_win.grad[:, 25:, :], torch.zeros_like(logits_win.grad[:, 25:, :]))
    assert logits_win.grad[:, 10:25, :].abs().sum() > 0


def test_masked_sft_loss_runs():
    B, L, V = 2, 50, 20
    logits = torch.randn(B, L, V, requires_grad=True)
    ref_logp = torch.log_softmax(torch.randn(B, L, V), dim=-1)
    target = torch.randint(0, V, (B, L))
    core_mask = torch.zeros(B, L, dtype=torch.bool)
    core_mask[:, :12] = True
    surface_mask = ~core_mask

    res = masked_sft_loss(
        policy_log_probs=torch.log_softmax(logits, dim=-1),
        target_seq=target,
        core_mask=core_mask,
        ref_log_probs=ref_logp,
        surface_mask=surface_mask,
        surface_kl_weight=0.1,
    )
    res["loss"].backward()
    assert res["loss"].item() > 0


if __name__ == "__main__":
    test_cb_reconstruction_and_burial_layers()
    test_masked_dpo_gradients_respect_core_and_surface()
    test_masked_sft_loss_runs()
    print("All MiniMPNN burial and SFT/DPO tests passed.")

