"""Residue-masked Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO)
losses for ProteinMPNN / LigandMPNN inverse folding models.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_masked_log_prob(
    log_probs: torch.Tensor,
    target_seq: torch.Tensor,
    loss_mask: torch.Tensor,
    normalize_by_length: bool = False,
) -> torch.Tensor:
    """Gather per-residue log P(y_i | y_<i, X) and sum/average over `loss_mask`.

    Args:
        log_probs: (B, L, 21) or (B, L, 20) log-probabilities from MPNN decoder.
        target_seq: (B, L) integer amino-acid indices.
        loss_mask: (B, L) float/bool mask (e.g., buried core + boundary positions).
        normalize_by_length: If True, divide by number of masked residues (useful for SFT);
            for DPO on same-backbone pairs, False (sum) preserves exact log-likelihood ratios.

    Returns:
        seq_logp: (B,) masked log-probability for each sequence in the batch.
    """
    token_logp = torch.gather(log_probs, dim=-1, index=target_seq.unsqueeze(-1)).squeeze(-1)
    mask_f = loss_mask.float()
    summed = (token_logp * mask_f).sum(dim=-1)
    if normalize_by_length:
        denom = mask_f.sum(dim=-1).clamp(min=1.0)
        return summed / denom
    return summed


def masked_sft_loss(
    policy_log_probs: torch.Tensor,
    target_seq: torch.Tensor,
    core_mask: torch.Tensor,
    ref_log_probs: torch.Tensor | None = None,
    surface_mask: torch.Tensor | None = None,
    surface_kl_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Core-masked Supervised Fine-Tuning loss with optional surface KL anchor.

    Updates the model to maximize likelihood of stable miniprotein cores while
    optionally anchoring surface token distributions to the frozen base LigandMPNN.
    """
    nll_core = -sequence_masked_log_prob(
        log_probs=policy_log_probs,
        target_seq=target_seq,
        loss_mask=core_mask,
        normalize_by_length=True,
    ).mean()

    kl_surface = torch.tensor(0.0, device=policy_log_probs.device)
    if ref_log_probs is not None and surface_mask is not None and surface_kl_weight > 0.0:
        # Token-level KL(pi_ref || pi_theta) on surface positions
        ref_probs = ref_log_probs.exp()
        token_kl = (ref_probs * (ref_log_probs - policy_log_probs)).sum(dim=-1)  # (B, L)
        surf_f = surface_mask.float()
        kl_surface = ((token_kl * surf_f).sum(dim=-1) / surf_f.sum(dim=-1).clamp(min=1.0)).mean()

    total = nll_core + surface_kl_weight * kl_surface
    return {
        "loss": total,
        "nll_core": nll_core.detach(),
        "kl_surface": kl_surface.detach(),
    }


def masked_dpo_loss(
    policy_win_log_probs: torch.Tensor,
    policy_lose_log_probs: torch.Tensor,
    ref_win_log_probs: torch.Tensor,
    ref_lose_log_probs: torch.Tensor,
    win_seq: torch.Tensor,
    lose_seq: torch.Tensor,
    loss_mask: torch.Tensor,
    beta: float = 0.1,
    surface_mask: torch.Tensor | None = None,
    surface_kl_weight: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Direct Preference Optimization (DPO) loss restricted to `loss_mask` residues.

    For same-backbone pairs (y_w = cooperative stable core, y_l = unstable / molten core):
        L_DPO = -E[ log sigma( beta * ( (log pi(y_w)/pi_ref(y_w)) - (log pi(y_l)/pi_ref(y_l)) ) ) ]

    Args:
        policy_win_log_probs: (B, L, V) trainable MPNN log-probs under winning sequence teacher-forcing.
        policy_lose_log_probs: (B, L, V) trainable MPNN log-probs under losing sequence teacher-forcing.
        ref_win_log_probs: (B, L, V) frozen reference MPNN log-probs for winning sequence.
        ref_lose_log_probs: (B, L, V) frozen reference MPNN log-probs for losing sequence.
        win_seq: (B, L) winning sequence indices.
        lose_seq: (B, L) losing sequence indices.
        loss_mask: (B, L) mask of positions included in the preference objective (e.g. buried core).
        beta: KL temperature parameter controlling deviation from frozen base LigandMPNN.
        surface_mask: Optional (B, L) mask of non-core positions for explicit distribution preservation.
        surface_kl_weight: Weight on optional surface KL anchor.

    Returns:
        Dictionary with `loss`, `dpo_loss`, `reward_margin`, `accuracy`, and `kl_surface`.
    """
    pi_win = sequence_masked_log_prob(policy_win_log_probs, win_seq, loss_mask, normalize_by_length=False)
    pi_lose = sequence_masked_log_prob(policy_lose_log_probs, lose_seq, loss_mask, normalize_by_length=False)

    with torch.no_grad():
        ref_win = sequence_masked_log_prob(ref_win_log_probs, win_seq, loss_mask, normalize_by_length=False)
        ref_lose = sequence_masked_log_prob(ref_lose_log_probs, lose_seq, loss_mask, normalize_by_length=False)

    win_logratios = pi_win - ref_win
    lose_logratios = pi_lose - ref_lose
    logits = beta * (win_logratios - lose_logratios)

    dpo = -F.logsigmoid(logits).mean()
    reward_margin = (beta * (win_logratios - lose_logratios)).detach().mean()
    accuracy = (logits > 0).float().detach().mean()

    kl_surface = torch.tensor(0.0, device=policy_win_log_probs.device)
    if surface_mask is not None and surface_kl_weight > 0.0:
        ref_probs = ref_win_log_probs.detach().exp()
        token_kl = (ref_probs * (ref_win_log_probs.detach() - policy_win_log_probs)).sum(dim=-1)
        surf_f = surface_mask.float()
        kl_surface = ((token_kl * surf_f).sum(dim=-1) / surf_f.sum(dim=-1).clamp(min=1.0)).mean()

    total = dpo + surface_kl_weight * kl_surface
    return {
        "loss": total,
        "dpo_loss": dpo.detach(),
        "reward_margin": reward_margin,
        "accuracy": accuracy,
        "kl_surface": kl_surface.detach(),
    }
