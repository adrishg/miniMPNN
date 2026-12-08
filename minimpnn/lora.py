"""Decoder-Only Low-Rank Adaptation (LoRA) for ProteinMPNN / LigandMPNN.

Freezes 100% of geometric/ligand/inter-chain feature extractors (`features`, `W_e`, `W_v`,
`W_s`, `encoder_layers`, `context_encoder_layers`, `y_context_encoder_layers`) and injects
low-rank adapters ONLY into `decoder_layers` (`W1, W2, W3, dense.W_in, dense.W_out`) and
`W_out` (~59.5k trainable parameters out of 2.68M = 2.22%).

At export time, `export_merged_ligandmpnn_checkpoint` merges `W_base + (alpha/r) * B @ A`
algebraically back into a standard `LigandMPNN` `.pt` checkpoint file with zero runtime
overhead or code changes required in downstream pipelines.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in low-rank wrapper around a frozen `nn.Linear` layer."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)

        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty((rank, self.in_features), device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, rank), device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def merged_linear(self) -> nn.Linear:
        """Return a standard `nn.Linear` with `W = W_base + scaling * (B @ A)`."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            merged.weight.copy_(self.base.weight + delta_w)
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def inject_decoder_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    include_w_out: bool = True,
) -> nn.Module:
    """Freeze all base MPNN weights and inject LoRA adapters into `decoder_layers` (+ `W_out`)."""
    for param in model.parameters():
        param.requires_grad_(False)

    for dec_layer in model.decoder_layers:
        for attr in ("W1", "W2", "W3"):
            setattr(dec_layer, attr, LoRALinear(getattr(dec_layer, attr), rank=rank, alpha=alpha, dropout=dropout))
        for dense_attr in ("W_in", "W_out"):
            setattr(
                dec_layer.dense,
                dense_attr,
                LoRALinear(getattr(dec_layer.dense, dense_attr), rank=rank, alpha=alpha, dropout=dropout),
            )

    if include_w_out and isinstance(model.W_out, nn.Linear):
        model.W_out = LoRALinear(model.W_out, rank=rank, alpha=alpha, dropout=dropout)

    return model


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(trainable_params, total_params)`."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def lora_l2_penalty(model: nn.Module) -> torch.Tensor:
    """Compute explicit L2-SP norm `sum ||delta_W||_F^2` across all LoRALinear adapters."""
    reg = torch.tensor(0.0, device=next(model.parameters()).device)
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            delta_w = (mod.lora_B @ mod.lora_A) * mod.scaling
            reg = reg + delta_w.pow(2).sum()
    return reg


def merge_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Build a standard `ProteinMPNN` `model_state_dict` with all LoRA adapters merged."""
    cloned = copy.deepcopy(model)
    for dec_layer in cloned.decoder_layers:
        for attr in ("W1", "W2", "W3"):
            mod = getattr(dec_layer, attr)
            if isinstance(mod, LoRALinear):
                setattr(dec_layer, attr, mod.merged_linear())
        for dense_attr in ("W_in", "W_out"):
            mod = getattr(dec_layer.dense, dense_attr)
            if isinstance(mod, LoRALinear):
                setattr(dec_layer.dense, dense_attr, mod.merged_linear())
    if isinstance(cloned.W_out, LoRALinear):
        cloned.W_out = cloned.W_out.merged_linear()
    return cloned.state_dict()


def export_merged_ligandmpnn_checkpoint(
    lora_model: nn.Module,
    base_checkpoint_path: Path,
    output_checkpoint_path: Path,
    metadata: dict[str, object] | None = None,
) -> None:
    """Save a 100% drop-in compatible `LigandMPNN` `.pt` checkpoint file."""
    ckpt = torch.load(str(base_checkpoint_path), map_location="cpu")
    ckpt["model_state_dict"] = {k: v.cpu() for k, v in merge_lora_state_dict(lora_model).items()}
    if metadata is not None:
        ckpt["minimpnn_metadata"] = metadata
    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(output_checkpoint_path))
