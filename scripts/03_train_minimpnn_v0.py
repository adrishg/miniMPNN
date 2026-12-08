#!/usr/bin/env python3
"""Step 3 (v2): Train MiniMPNN v0 (`Interface-First -> Core-Second` Specialist) via Decoder-Only LoRA
and Exact Conditional DPO, then export merged drop-in `minimpnn_v0.pt`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LIGANDMPNN_DIR = os.environ.get("LIGANDMPNN_DIR", "")
if LIGANDMPNN_DIR and Path(LIGANDMPNN_DIR).exists():
    sys.path.insert(0, LIGANDMPNN_DIR)
elif (REPO_ROOT / "LigandMPNN").exists():
    sys.path.insert(0, str(REPO_ROOT / "LigandMPNN"))

from data_utils import alphabet, featurize, parse_PDB, restype_str_to_int  # noqa: E402
from minimpnn import (  # noqa: E402
    build_interface_first_randn,
    count_trainable_parameters,
    decode_with_shared_encoder,
    exact_conditional_core_dpo_loss,
    export_merged_ligandmpnn_checkpoint,
    inject_decoder_lora,
    lora_l2_penalty,
)
from scripts.minimpnn_interface_first_design import load_checkpoint_model  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def seq_to_tensor(seq: str, device: torch.device) -> torch.Tensor:
    return torch.tensor([[restype_str_to_int[a] for a in seq]], dtype=torch.long, device=device)


class BackboneFeatureCache:
    def __init__(self, pdb_dir: Path, atom_context_num: int, device: torch.device) -> None:
        self.pdb_dir = pdb_dir
        self.actx = atom_context_num
        self.device = device
        self.cache: dict[str, dict] = {}

    def get(self, pdb_file: str, core_indices: list[int]) -> tuple[dict, torch.Tensor, torch.Tensor]:
        if pdb_file not in self.cache:
            pdict, _, _, _, _ = parse_PDB(
                str(self.pdb_dir / pdb_file),
                device=self.device,
                chains=[],
                parse_all_atoms=False,
                parse_atoms_with_zero_occupancy=False,
            )
            L = pdict["R_idx"].shape[0]
            pdict["chain_mask"] = torch.ones(L, dtype=torch.int32, device=self.device)
            pdict["membrane_per_residue_labels"] = torch.zeros(L, dtype=torch.int32, device=self.device)
            self.cache[pdb_file] = featurize(
                pdict, cutoff_for_score=8.0, use_atom_context=1, number_of_ligand_atoms=self.actx, model_type="ligand_mpnn"
            )
        fdict = self.cache[pdb_file]
        L = fdict["mask"].shape[1]
        c_mask = torch.zeros((1, L), dtype=torch.float32, device=self.device)
        c_mask[0, core_indices] = 1.0
        nc_mask = fdict["mask"] * (1.0 - c_mask)
        return fdict, c_mask, nc_mask


@torch.no_grad()
def evaluate_pairs(
    policy_model: torch.nn.Module,
    ref_model: torch.nn.Module,
    pairs: list[dict],
    bb_cache: BackboneFeatureCache,
    cys_idx: int,
    beta: float = 0.25,
    ref_eval_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, float]:
    policy_model.eval()
    gen = torch.Generator(device=torch.device("cpu"))
    gen.manual_seed(12345)

    losses, accs_pol, accs_ref, kl_surfs = [], [], [], []
    ddgs, pol_diffs, ref_diffs = [], [], []
    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for idx, rec in enumerate(pairs):
        pdb_f = rec["pdb_file"]
        fdict, c_mask, nc_mask = bb_cache.get(pdb_f, rec["core_indices"])
        if pdb_f not in enc_cache:
            enc_cache[pdb_f] = ref_model.encode(fdict)
        hV, hE, Eidx = enc_cache[pdb_f]

        S_w = seq_to_tensor(rec["win_seq"], fdict["mask"].device)
        S_l = seq_to_tensor(rec["lose_seq"], fdict["mask"].device)
        S_both = torch.cat([S_w, S_l], dim=0).repeat_interleave(4, dim=0)

        if ref_eval_cache is not None and idx in ref_eval_cache:
            randn, lp_rw, lp_rl = ref_eval_cache[idx]
        else:
            randn = build_interface_first_randn(c_mask, num_orders=4, generator=gen)
            randn_both = torch.cat([randn, randn], dim=0)
            lp_r_both = decode_with_shared_encoder(ref_model, hV, hE, Eidx, S_both, fdict["mask"], c_mask, randn_both)
            lp_rw, lp_rl = lp_r_both[:4], lp_r_both[4:]
            if ref_eval_cache is not None:
                ref_eval_cache[idx] = (randn, lp_rw, lp_rl)

        randn_both = torch.cat([randn, randn], dim=0)
        lp_p_both = decode_with_shared_encoder(policy_model, hV, hE, Eidx, S_both, fdict["mask"], c_mask, randn_both)
        lp_pw, lp_pl = lp_p_both[:4], lp_p_both[4:]

        out = exact_conditional_core_dpo_loss(
            lp_pw, lp_pl, lp_rw, lp_rl, S_w, S_l, c_mask, nc_mask,
            beta=beta, surface_kl_weight=0.25, cys_token_idx=cys_idx, free_cys_penalty_weight=0.20,
        )
        cm = c_mask.expand(4, -1)
        pw_s = (torch.gather(lp_pw, -1, S_w.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        pl_s = (torch.gather(lp_pl, -1, S_l.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        rw_s = (torch.gather(lp_rw, -1, S_w.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        rl_s = (torch.gather(lp_rl, -1, S_l.expand(4, -1).unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()

        losses.append(float(out["dpo_loss"].item()))
        accs_pol.append(float(pw_s > pl_s))
        accs_ref.append(float(rw_s > rl_s))
        kl_surfs.append(float(out["kl_surface"].item()))
        ddgs.append(float(rec["ddG"]))
        pol_diffs.append(pw_s - pl_s)
        ref_diffs.append(rw_s - rl_s)

    r_pol = float(stats.spearmanr(pol_diffs, ddgs).statistic) if len(ddgs) > 5 else 0.0
    r_ref = float(stats.spearmanr(ref_diffs, ddgs).statistic) if len(ddgs) > 5 else 0.0
    return {
        "n_pairs": len(pairs),
        "dpo_loss": round(float(np.mean(losses)), 4),
        "pair_acc_policy": round(100.0 * float(np.mean(accs_pol)), 2),
        "pair_acc_base_ref": round(100.0 * float(np.mean(accs_ref)), 2),
        "spearman_ddg_policy": round(r_pol, 4),
        "spearman_ddg_base_ref": round(r_ref, 4),
        "mean_kl_surface": round(float(np.mean(kl_surfs)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--out-checkpoint", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0.pt")
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-pairs", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.25)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cpu")
    train_pairs = load_jsonl(args.train_jsonl)
    val_pairs = load_jsonl(args.val_jsonl)

    alpha_by_comp: dict[int, list[dict]] = {}
    nonalpha_by_comp: dict[int, list[dict]] = {}
    for r in train_pairs:
        (alpha_by_comp if r["is_all_alpha"] else nonalpha_by_comp).setdefault(int(r["comp_id"]), []).append(r)
    alpha_comps = sorted(alpha_by_comp.keys())
    nonalpha_comps = sorted(nonalpha_by_comp.keys())

    ref_model, actx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    policy_model, _ = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    inject_decoder_lora(policy_model, rank=8, alpha=16.0, dropout=0.05, include_w_out=True)
    tr_params, tot_params = count_trainable_parameters(policy_model)
    print(f"Decoder-LoRA initialized: {tr_params:,} / {tot_params:,} ({100*tr_params/tot_params:.2f}%)")

    bb_cache = BackboneFeatureCache(args.pdb_dir, actx, device)
    cys_idx = alphabet.index("C")
    ref_eval_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    val_init = evaluate_pairs(policy_model, ref_model, val_pairs, bb_cache, cys_idx, beta=args.beta, ref_eval_cache=ref_eval_cache)
    print("Initial Val (step 0):", json.dumps(val_init))

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    peak_lr, warmup_steps, augment_eps = 4e-4, 30, 0.15
    optimizer = torch.optim.AdamW(trainable_params, lr=peak_lr, weight_decay=0.0)
    rng = np.random.default_rng(20261208)
    gen = torch.Generator(device=device).manual_seed(20261208)

    best_score_combined = val_init["pair_acc_policy"] + 10.0 * val_init["spearman_ddg_policy"]
    best_state = copy.deepcopy(policy_model.state_dict())
    best_step = 0
    history = [{"step": 0, "val": val_init}]
    running_loss, running_acc, running_kl = [], [], []

    for step in range(1, args.steps + 1):
        lr = peak_lr * (step / float(warmup_steps)) if step <= warmup_steps else peak_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / float(max(args.steps - warmup_steps, 1))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        policy_model.train()
        optimizer.zero_grad()
        step_loss_val = step_acc_val = step_kl_val = 0.0

        for _ in range(args.batch_pairs):
            use_alpha = (rng.random() < 0.38 and len(alpha_comps) > 0) or (len(nonalpha_comps) == 0)
            pool = alpha_by_comp[alpha_comps[int(rng.integers(len(alpha_comps)))]] if use_alpha else nonalpha_by_comp[nonalpha_comps[int(rng.integers(len(nonalpha_comps)))]]
            rec = pool[int(rng.integers(len(pool)))]

            fdict_clean, c_mask, nc_mask = bb_cache.get(rec["pdb_file"], rec["core_indices"])
            fdict_noisy = dict(fdict_clean)
            fdict_noisy["X"] = fdict_clean["X"] + torch.randn(fdict_clean["X"].shape, generator=gen, device=device, dtype=fdict_clean["X"].dtype) * augment_eps

            with torch.no_grad():
                hV, hE, Eidx = ref_model.encode(fdict_noisy)
            randn = build_interface_first_randn(c_mask, num_orders=4, generator=gen)
            randn_both = torch.cat([randn, randn], dim=0)
            S_w = seq_to_tensor(rec["win_seq"], device)
            S_l = seq_to_tensor(rec["lose_seq"], device)
            S_both = torch.cat([S_w, S_l], dim=0).repeat_interleave(4, dim=0)

            with torch.no_grad():
                lp_r_both = decode_with_shared_encoder(ref_model, hV, hE, Eidx, S_both, fdict_noisy["mask"], c_mask, randn_both)
                lp_rw, lp_rl = lp_r_both[:4], lp_r_both[4:]

            lp_p_both = decode_with_shared_encoder(policy_model, hV, hE, Eidx, S_both, fdict_noisy["mask"], c_mask, randn_both)
            lp_pw, lp_pl = lp_p_both[:4], lp_p_both[4:]

            out = exact_conditional_core_dpo_loss(
                lp_pw, lp_pl, lp_rw, lp_rl, S_w, S_l, c_mask, nc_mask,
                beta=args.beta, surface_kl_weight=0.25, cys_token_idx=cys_idx, free_cys_penalty_weight=0.20,
            )
            pair_loss = (out["loss"] + 1e-4 * lora_l2_penalty(policy_model)) / float(args.batch_pairs)
            pair_loss.backward()

            step_loss_val += float(out["dpo_loss"].item()) / args.batch_pairs
            step_acc_val += float(out["accuracy"].item()) / args.batch_pairs
            step_kl_val += float(out["kl_surface"].item()) / args.batch_pairs

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        running_loss.append(step_loss_val)
        running_acc.append(100.0 * step_acc_val)
        running_kl.append(step_kl_val)

        if step % 40 == 0 or step == args.steps:
            val_metrics = evaluate_pairs(policy_model, ref_model, val_pairs, bb_cache, cys_idx, beta=args.beta, ref_eval_cache=ref_eval_cache)
            print(
                f"Step {step:3d}/{args.steps} ({time.time() - t0:5.1f}s) | lr={lr:.1e} | "
                f"train_dpo={np.mean(running_loss[-40:]):.4f} kl={np.mean(running_kl[-40:]):.4f} | "
                f"VAL pair_acc: {val_metrics['pair_acc_base_ref']:.1f}% -> {val_metrics['pair_acc_policy']:.1f}% "
                f"(r={val_metrics['spearman_ddg_base_ref']:.3f} -> {val_metrics['spearman_ddg_policy']:.3f})",
                flush=True,
            )
            history.append({"step": step, "train_dpo": round(float(np.mean(running_loss[-40:])), 4), "val": val_metrics})
            score_cur = val_metrics["pair_acc_policy"] + 10.0 * val_metrics["spearman_ddg_policy"]
            if score_cur > best_score_combined:
                best_score_combined = score_cur
                best_state = copy.deepcopy(policy_model.state_dict())
                best_step = step

    policy_model.load_state_dict(best_state)
    export_merged_ligandmpnn_checkpoint(
        policy_model,
        args.checkpoint_base,
        args.out_checkpoint,
        metadata={"version": "minimpnn_v0_interface_first_core_lora", "best_step": best_step, "lora_rank": 8, "lora_alpha": 16.0, "beta": args.beta, "training_history": history},
    )
    print(f"Exported merged drop-in LigandMPNN checkpoint (best Val at step {best_step}) -> {args.out_checkpoint}")


if __name__ == "__main__":
    main()
