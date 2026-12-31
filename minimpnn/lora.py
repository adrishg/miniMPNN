"""Decoder-Only Low-Rank Adaptation (LoRA) for ProteinMPNN / LigandMPNN (v0.2)."""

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
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"LoRALinear requires an nn.Linear base layer, got {type(base_linear).__name__}")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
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

    def merged_linear(self, lora_scale: float = 1.0) -> nn.Linear:
        """Return a standard `nn.Linear` with `W = W_base + (lora_scale * scaling) * (B @ A)`."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * (self.scaling * float(lora_scale))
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
    if rank <= 0:
        raise ValueError(f"LoRA rank must be > 0, got {rank}")
    for param in model.parameters():
        param.requires_grad_(False)

    for dec_layer in model.decoder_layers:
        for attr in ("W1", "W2", "W3"):
            mod = getattr(dec_layer, attr)
            if isinstance(mod, LoRALinear):
                raise RuntimeError(f"LoRA already injected into decoder layer attribute `{attr}`")
            if isinstance(mod, nn.Linear):
                setattr(dec_layer, attr, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
        for dense_attr in ("W_in", "W_out"):
            mod = getattr(dec_layer.dense, dense_attr)
            if isinstance(mod, LoRALinear):
                raise RuntimeError(f"LoRA already injected into decoder dense attribute `{dense_attr}`")
            if isinstance(mod, nn.Linear):
                setattr(dec_layer.dense, dense_attr, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))

    if include_w_out:
        if isinstance(model.W_out, LoRALinear):
            raise RuntimeError("LoRA already injected into `W_out`")
        if isinstance(model.W_out, nn.Linear):
            model.W_out = LoRALinear(model.W_out, rank=rank, alpha=alpha, dropout=dropout)

    return model


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def lora_l2_penalty(model: nn.Module) -> torch.Tensor:
    reg = torch.tensor(0.0, device=next(model.parameters()).device)
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            delta_w = (mod.lora_B @ mod.lora_A) * mod.scaling
            reg = reg + delta_w.pow(2).sum()
    return reg


def merge_lora_state_dict(model: nn.Module, lora_scale: float = 1.0) -> dict[str, torch.Tensor]:
    cloned = copy.deepcopy(model)
    for dec_layer in cloned.decoder_layers:
        for attr in ("W1", "W2", "W3"):
            mod = getattr(dec_layer, attr)
            if isinstance(mod, LoRALinear):
                setattr(dec_layer, attr, mod.merged_linear(lora_scale=lora_scale))
        for dense_attr in ("W_in", "W_out"):
            mod = getattr(dec_layer.dense, dense_attr)
            if isinstance(mod, LoRALinear):
                setattr(dec_layer.dense, dense_attr, mod.merged_linear(lora_scale=lora_scale))
    if isinstance(cloned.W_out, LoRALinear):
        cloned.W_out = cloned.W_out.merged_linear(lora_scale=lora_scale)
    return cloned.state_dict()


def export_merged_ligandmpnn_checkpoint(
    lora_model: nn.Module,
    base_checkpoint_path: Path,
    output_checkpoint_path: Path,
    lora_scale: float = 1.0,
    metadata: dict[str, object] | None = None,
) -> None:
    if base_checkpoint_path.resolve() == output_checkpoint_path.resolve():
        raise ValueError("output_checkpoint_path must not overwrite base_checkpoint_path")
    try:
        ckpt = torch.load(str(base_checkpoint_path), map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(str(base_checkpoint_path), map_location="cpu")
    except Exception:
        ckpt = torch.load(str(base_checkpoint_path), map_location="cpu", weights_only=False)

    ckpt["model_state_dict"] = {
        k: v.cpu() for k, v in merge_lora_state_dict(lora_model, lora_scale=lora_scale).items()
    }
    meta = dict(metadata or {})
    meta["lora_scale"] = float(lora_scale)
    ckpt["minimpnn_metadata"] = meta
    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(output_checkpoint_path))
