"""Mathematically Exact 20-AA Per-Order Interface/Surface-First Conditional Core DPO Loss (v0.2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _cat_neighbors_nodes(h_nodes: torch.Tensor, h_neighbors: torch.Tensor, E_idx: torch.Tensor) -> torch.Tensor:
    """Standalone equivalent of LigandMPNN's `cat_neighbors_nodes` (gather node embeddings along E_idx and cat)."""
    idx_flat = E_idx.reshape(E_idx.shape[0], -1).unsqueeze(-1).expand(-1, -1, h_nodes.shape[-1])
    gathered = torch.gather(h_nodes, 1, idx_flat).reshape(E_idx.shape[0], E_idx.shape[1], E_idx.shape[2], h_nodes.shape[-1])
    return torch.cat([h_neighbors, gathered], dim=-1)


def build_interface_first_randn(
    core_mask: torch.Tensor,
    num_orders: int = 4,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Construct `(num_orders, L)` decoding keys guaranteeing `~core_mask` decodes strictly before `core_mask`."""
    if core_mask.ndim == 2:
        if core_mask.shape[0] != 1:
            raise ValueError(f"build_interface_first_randn expects 1D or (1, L) core_mask, got {tuple(core_mask.shape)}")
        core_mask_1d = core_mask[0].bool()
    elif core_mask.ndim == 1:
        core_mask_1d = core_mask.bool()
    else:
        raise ValueError(f"Unsupported core_mask ndim={core_mask.ndim}")
    seq_len = core_mask_1d.shape[0]
    device = core_mask_1d.device

    u = torch.rand((num_orders, seq_len), generator=generator, device=device, dtype=torch.float32)
    noncore_vals = 0.01 + 0.49 * u
    core_vals = 1.01 + 0.99 * u
    return torch.where(core_mask_1d.unsqueeze(0), core_vals, noncore_vals)


def decode_with_shared_encoder(
    model: torch.nn.Module,
    h_V_enc: torch.Tensor,
    h_E_enc: torch.Tensor,
    E_idx: torch.Tensor,
    S_true: torch.Tensor,
    mask: torch.Tensor,
    core_mask: torch.Tensor,
    randn: torch.Tensor,
    use_20aa_vocab: bool = True,
) -> torch.Tensor:
    """Run MPNN's autoregressive Decoder across `M = randn.shape[0]` orders sharing `(h_V_enc, h_E_enc, E_idx)`."""
    m_orders, seq_len = randn.shape
    device = S_true.device

    chain_m = (mask * core_mask.float()).expand(m_orders, seq_len)
    decoding_order = torch.argsort((chain_m + 0.0001) * torch.abs(randn), dim=-1)

    E_idx_m = E_idx.expand(m_orders, -1, -1)
    perm_rev = F.one_hot(decoding_order, num_classes=seq_len).float()
    tril_strict = 1.0 - torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.float32))
    order_mask_bw = torch.einsum("ij,biq,bjp->bqp", tril_strict, perm_rev, perm_rev)
    mask_attend = torch.gather(order_mask_bw, 2, E_idx_m).unsqueeze(-1)

    mask_m = mask.expand(m_orders, -1)
    mask_1d = mask_m.view(m_orders, seq_len, 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)

    S_m = S_true.expand(m_orders, -1)
    h_V = h_V_enc.expand(m_orders, -1, -1)
    h_E = h_E_enc.expand(m_orders, -1, -1, -1)

    h_S = model.W_s(S_m)
    h_ES = _cat_neighbors_nodes(h_S, h_E, E_idx_m)

    h_EX_enc = _cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx_m)
    h_EXV_enc = _cat_neighbors_nodes(h_V, h_EX_enc, E_idx_m)
    h_EXV_enc_fw = mask_fw * h_EXV_enc

    for layer in model.decoder_layers:
        h_ESV = _cat_neighbors_nodes(h_V, h_ES, E_idx_m)
        h_ESV = mask_bw * h_ESV + h_EXV_enc_fw
        h_V = layer(h_V, h_ESV, mask_m)

    logits = model.W_out(h_V)
    if use_20aa_vocab:
        return F.log_softmax(logits[:, :, :20], dim=-1)
    return F.log_softmax(logits, dim=-1)


def exact_conditional_core_dpo_loss(
    policy_win_log_probs: torch.Tensor,
    policy_lose_log_probs: torch.Tensor,
    ref_win_log_probs: torch.Tensor,
    ref_lose_log_probs: torch.Tensor,
    win_seq: torch.Tensor,
    lose_seq: torch.Tensor,
    core_mask: torch.Tensor,
    noncore_mask: torch.Tensor | None = None,
    beta: float = 0.55,
    hamming_power: float = 0.0,
    core_kl_weight: float = 0.12,
    surface_kl_weight: float = 0.05,
    cys_token_idx: int = 1,
    free_cys_penalty_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Compute unbiased per-order conditional DPO loss + token-level Core KL + Free-Cys guard."""
    p_w20 = F.log_softmax(policy_win_log_probs[:, :, :20], dim=-1) if policy_win_log_probs.shape[-1] > 20 else policy_win_log_probs
    p_l20 = F.log_softmax(policy_lose_log_probs[:, :, :20], dim=-1) if policy_lose_log_probs.shape[-1] > 20 else policy_lose_log_probs
    r_w20 = (F.log_softmax(ref_win_log_probs[:, :, :20], dim=-1) if ref_win_log_probs.shape[-1] > 20 else ref_win_log_probs).detach()
    r_l20 = (F.log_softmax(ref_lose_log_probs[:, :, :20], dim=-1) if ref_lose_log_probs.shape[-1] > 20 else ref_lose_log_probs).detach()

    m_batch, seq_len, _ = p_w20.shape
    win_raw = win_seq.expand(m_batch, seq_len)
    lose_raw = lose_seq.expand(m_batch, seq_len)
    # Exclude unknown token index >= 20 ('X') from core scoring so 'X' never maps to index 19 ('Y')
    c_mask = core_mask.float().expand(m_batch, seq_len) * (win_raw < 20).float() * (lose_raw < 20).float()
    win_s = win_raw.clamp(min=0, max=19)
    lose_s = lose_raw.clamp(min=0, max=19)

    pi_win_m = (torch.gather(p_w20, -1, win_s.unsqueeze(-1)).squeeze(-1) * c_mask).sum(dim=-1)
    pi_lose_m = (torch.gather(p_l20, -1, lose_s.unsqueeze(-1)).squeeze(-1) * c_mask).sum(dim=-1)
    ref_win_m = (torch.gather(r_w20, -1, win_s.unsqueeze(-1)).squeeze(-1) * c_mask).sum(dim=-1)
    ref_lose_m = (torch.gather(r_l20, -1, lose_s.unsqueeze(-1)).squeeze(-1) * c_mask).sum(dim=-1)

    if hamming_power != 0.0:
        n_diffs = ((win_s != lose_s) & (c_mask > 0.5)).float().sum(dim=-1).clamp(min=1.0)
        scale = n_diffs.pow(-float(hamming_power))
    else:
        scale = 1.0

    logits_m = beta * scale * ((pi_win_m - ref_win_m) - (pi_lose_m - ref_lose_m))
    dpo = -F.logsigmoid(logits_m).mean()
    mean_logit = logits_m.mean()

    c_denom = c_mask.sum(dim=-1).clamp(min=1.0)
    kl_core = torch.tensor(0.0, device=p_w20.device)
    if core_kl_weight > 0.0:
        kl_cw = (F.kl_div(p_w20, r_w20, log_target=True, reduction="none").sum(dim=-1) * c_mask).sum(dim=-1) / c_denom
        kl_cl = (F.kl_div(p_l20, r_l20, log_target=True, reduction="none").sum(dim=-1) * c_mask).sum(dim=-1) / c_denom
        kl_core = 0.5 * (kl_cw.mean() + kl_cl.mean())

    kl_surf = torch.tensor(0.0, device=p_w20.device)
    if noncore_mask is not None and surface_kl_weight > 0.0:
        nc_mask = noncore_mask.float().expand(m_batch, seq_len)
        nc_denom = nc_mask.sum(dim=-1).clamp(min=1.0)
        kl_sw = (F.kl_div(p_w20, r_w20, log_target=True, reduction="none").sum(dim=-1) * nc_mask).sum(dim=-1) / nc_denom
        kl_sl = (F.kl_div(p_l20, r_l20, log_target=True, reduction="none").sum(dim=-1) * nc_mask).sum(dim=-1) / nc_denom
        kl_surf = 0.5 * (kl_sw.mean() + kl_sl.mean())

    cys_pen = torch.tensor(0.0, device=p_w20.device)
    if free_cys_penalty_weight > 0.0:
        cys_excess_w = F.relu(p_w20[:, :, cys_token_idx] - r_w20[:, :, cys_token_idx])
        cys_excess_l = F.relu(p_l20[:, :, cys_token_idx] - r_l20[:, :, cys_token_idx])
        cys_pen = 0.5 * (
            ((cys_excess_w.pow(2) * c_mask).sum(dim=-1) / c_denom).mean()
            + ((cys_excess_l.pow(2) * c_mask).sum(dim=-1) / c_denom).mean()
        )

    total = dpo + core_kl_weight * kl_core + surface_kl_weight * kl_surf + free_cys_penalty_weight * cys_pen
    return {
        "loss": total,
        "dpo_loss": dpo.detach(),
        "reward_margin": mean_logit.detach(),
        "accuracy": (mean_logit.detach() > 0.0).float(),
        "kl_core": kl_core.detach(),
        "kl_surface": kl_surf.detach(),
        "cys_penalty": cys_pen.detach(),
    }
