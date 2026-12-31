#!/usr/bin/env python3
"""Step 3 (v0.2): Train Self-Calibrated MiniMPNN v0.2 (`lora_scale = 1.0`, Zero Post-Hoc Weight Soup)
via Unbiased 20-AA Per-Order Conditional DPO + Token-Level Core KL + Balanced 40:40:20 Buckets.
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

from data_utils import alphabet, featurize, parse_PDB, restype_int_to_str, restype_str_to_int  # noqa: E402
from minimpnn import (  # noqa: E402
    build_interface_first_randn,
    compute_monomer_rsasa_core,
    count_trainable_parameters,
    decode_with_shared_encoder,
    exact_conditional_core_dpo_loss,
    export_merged_ligandmpnn_checkpoint,
    inject_decoder_lora,
    load_checkpoint_model,
    lora_l2_penalty,
    resolve_device,
)

AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1,
    "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7,
    "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}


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
        c_mask = c_mask * fdict["mask"].float()
        nc_mask = fdict["mask"].float() * (1.0 - c_mask)
        return fdict, c_mask, nc_mask


@torch.no_grad()
def evaluate_val_pairs_and_sterics(
    policy_model: torch.nn.Module,
    ref_model: torch.nn.Module,
    pairs: list[dict],
    val_scaffs: list[tuple[str, list[int], str]],
    bb_cache: BackboneFeatureCache,
    cys_idx: int,
    beta: float = 0.55,
    core_kl_weight: float = 0.14,
    ref_eval_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, float]:
    policy_model.eval()
    device = next(policy_model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(12345)

    losses, accs_pol, accs_ref, kl_cores, b1_accs, b2_accs = [], [], [], [], [], []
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
            beta=beta, hamming_power=0.0, core_kl_weight=core_kl_weight, surface_kl_weight=0.05,
            cys_token_idx=cys_idx, free_cys_penalty_weight=0.25,
        )
        cm = c_mask.expand(4, -1) * (S_w < 20).float().expand(4, -1) * (S_l < 20).float().expand(4, -1)
        sw_c = S_w.clamp(min=0, max=19).expand(4, -1)
        sl_c = S_l.clamp(min=0, max=19).expand(4, -1)
        pw_s = (torch.gather(lp_pw, -1, sw_c.unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        pl_s = (torch.gather(lp_pl, -1, sl_c.unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        rw_s = (torch.gather(lp_rw, -1, sw_c.unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()
        rl_s = (torch.gather(lp_rl, -1, sl_c.unsqueeze(-1)).squeeze(-1) * cm).sum(-1).mean().item()

        win_ok = float(pw_s > pl_s)
        losses.append(float(out["dpo_loss"].item()))
        accs_pol.append(win_ok)
        accs_ref.append(float(rw_s > rl_s))
        if rec["bucket"] == "cavity_bulky_over_ala":
            b1_accs.append(win_ok)
        elif rec["bucket"] == "groove_ala_over_clash":
            b2_accs.append(win_ok)
        kl_cores.append(float(out["kl_core"].item()))
        ddgs.append(float(rec["ddG"]))
        pol_diffs.append(pw_s - pl_s)
        ref_diffs.append(rw_s - rl_s)

    vol_ratios, overstuffed = [], []
    gen_s = torch.Generator(device=device).manual_seed(777)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(777)
        for pdb_f, c_idx, wt_seq in val_scaffs:
            fdict_base, c_mask, _ = bb_cache.get(pdb_f, c_idx)
            fd_s = dict(fdict_base)
            L = fd_s["mask"].shape[1]
            fd_s["chain_mask"] = c_mask
            fd_s["batch_size"] = 4
            fd_s["temperature"] = 0.1
            fd_s["bias"] = torch.zeros((1, L, 21), dtype=torch.float32, device=device)
            fd_s["symmetry_residues"] = [[]]
            fd_s["symmetry_weights"] = [[]]
            fd_s["randn"] = build_interface_first_randn(c_mask, num_orders=4, generator=gen_s)
            out_s = policy_model.sample(fd_s)
            seqs = ["".join(restype_int_to_str[int(x)] for x in row) for row in out_s["S"].cpu().numpy()]
            wt_v = max(sum(AA_VOL[wt_seq[i]] for i in c_idx), 1.0)
            for s in seqs:
                vr = sum(AA_VOL[s[i]] for i in c_idx) / wt_v
                vol_ratios.append(vr)
                overstuffed.append(float(vr > 1.12))

    r_pol_raw = float(stats.spearmanr(pol_diffs, ddgs).statistic) if len(ddgs) > 5 else 0.0
    r_ref_raw = float(stats.spearmanr(ref_diffs, ddgs).statistic) if len(ddgs) > 5 else 0.0
    r_pol = 0.0 if np.isnan(r_pol_raw) else r_pol_raw
    r_ref = 0.0 if np.isnan(r_ref_raw) else r_ref_raw
    return {
        "n_pairs": len(pairs),
        "dpo_loss": round(float(np.mean(losses)), 4),
        "pair_acc_policy": round(100.0 * float(np.mean(accs_pol)), 2),
        "pair_acc_base_ref": round(100.0 * float(np.mean(accs_ref)), 2),
        "b1_cavity_acc": round(100.0 * float(np.mean(b1_accs)), 2) if b1_accs else 0.0,
        "b2_groove_acc": round(100.0 * float(np.mean(b2_accs)), 2) if b2_accs else 0.0,
        "spearman_ddg_policy": round(r_pol, 4),
        "spearman_ddg_base_ref": round(r_ref, 4),
        "mean_kl_core": round(float(np.mean(kl_cores)), 5),
        "val_vol_ratio_lam1": round(float(np.mean(vol_ratios)), 4) if vol_ratios else 1.0,
        "val_overstuffed_pct_lam1": round(100.0 * float(np.mean(overstuffed)), 2) if overstuffed else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--out-checkpoint", type=Path, default=REPO_ROOT / "weights" / "minimpnn_v0_2.pt")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch-pairs", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.55)
    parser.add_argument("--core-kl-weight", type=float, default=0.14)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cpu")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    print(f"Training device: {device} (seed={args.seed}, batch_pairs={args.batch_pairs})", flush=True)
    train_pairs = load_jsonl(args.train_jsonl)
    val_pairs = load_jsonl(args.val_jsonl)

    buckets_alpha: dict[str, list[dict]] = {"cavity_bulky_over_ala": [], "groove_ala_over_clash": [], "dehydration_hydro_over_polar": []}
    buckets_nonalpha: dict[str, list[dict]] = {"cavity_bulky_over_ala": [], "groove_ala_over_clash": [], "dehydration_hydro_over_polar": []}
    for r in train_pairs:
        (buckets_alpha if r["is_all_alpha"] else buckets_nonalpha)[r["bucket"]].append(r)

    val_scaffs = []
    for pf in sorted({r["pdb_file"] for r in val_pairs})[:24]:
        sinfo = compute_monomer_rsasa_core(args.pdb_dir / pf, core_rsasa_cutoff=0.10, min_plddt=85.0, fallback_cb_on_poly_ala=False)
        if len(sinfo["core_indices"]) >= 4:
            val_scaffs.append((pf, sinfo["core_indices"], sinfo["sequence"]))

    ref_model, actx = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    policy_model, _ = load_checkpoint_model("ligand_mpnn", args.checkpoint_base, device)
    inject_decoder_lora(policy_model, rank=8, alpha=16.0, dropout=0.05, include_w_out=True)
    tr_params, tot_params = count_trainable_parameters(policy_model)
    print(f"Decoder-LoRA initialized: {tr_params:,} / {tot_params:,} ({100*tr_params/tot_params:.2f}%)")

    bb_cache = BackboneFeatureCache(args.pdb_dir, actx, device)
    cys_idx = alphabet.index("C")
    ref_eval_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    val_init = evaluate_val_pairs_and_sterics(
        policy_model, ref_model, val_pairs, val_scaffs, bb_cache, cys_idx, beta=args.beta, core_kl_weight=args.core_kl_weight, ref_eval_cache=ref_eval_cache
    )
    print("Initial Unbiased Val (step 0):", json.dumps(val_init))

    def val_selection_score(vm: dict[str, float]) -> float:
        over_pen = max(0.0, vm["val_overstuffed_pct_lam1"] - 5.0) * 1.5
        return 0.5 * vm["pair_acc_policy"] + 0.25 * vm["b1_cavity_acc"] + 0.25 * vm["b2_groove_acc"] + 12.0 * vm["spearman_ddg_policy"] - over_pen

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    peak_lr, warmup_steps, augment_eps = 3.0e-4, 24, 0.15
    optimizer = torch.optim.AdamW(trainable_params, lr=peak_lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    best_score = val_selection_score(val_init)
    best_state = copy.deepcopy(policy_model.state_dict())
    best_step = 0
    history = [{"step": 0, "val": val_init}]
    running_loss = []
    n_bp = max(3, int(args.batch_pairs))
    n_b1 = max(1, int(round(n_bp * (7.0 / 16.0))))
    n_b2 = max(1, int(round(n_bp * (6.0 / 16.0))))
    n_b3 = max(1, n_bp - n_b1 - n_b2)
    bucket_schedule = ["cavity_bulky_over_ala"] * n_b1 + ["groove_ala_over_clash"] * n_b2 + ["dehydration_hydro_over_polar"] * n_b3

    for step in range(1, args.steps + 1):
        lr = peak_lr * (step / float(warmup_steps)) if step <= warmup_steps else peak_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / float(max(args.steps - warmup_steps, 1))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        policy_model.train()
        optimizer.zero_grad()
        step_loss_val = 0.0

        for bname in bucket_schedule:
            use_alpha = rng.random() < 0.45
            pool = buckets_alpha[bname] if (use_alpha and buckets_alpha[bname]) else (buckets_nonalpha[bname] or buckets_alpha[bname])
            rec = pool[int(rng.integers(len(pool)))]

            fdict_clean, c_mask, nc_mask = bb_cache.get(rec["pdb_file"], rec["core_indices"])
            fdict_noisy = dict(fdict_clean)
            fdict_noisy["X"] = fdict_clean["X"] + torch.randn(fdict_clean["X"].shape, generator=gen, device=device, dtype=fdict_clean["X"].dtype) * augment_eps

            with torch.no_grad():
                hV, hE, Eidx = ref_model.encode(fdict_noisy)
            randn = build_interface_first_randn(c_mask, num_orders=2, generator=gen)
            randn_both = torch.cat([randn, randn], dim=0)
            S_w = seq_to_tensor(rec["win_seq"], device)
            S_l = seq_to_tensor(rec["lose_seq"], device)
            S_both = torch.cat([S_w, S_l], dim=0).repeat_interleave(2, dim=0)

            with torch.no_grad():
                lp_r_both = decode_with_shared_encoder(ref_model, hV, hE, Eidx, S_both, fdict_noisy["mask"], c_mask, randn_both)
                lp_rw, lp_rl = lp_r_both[:2], lp_r_both[2:]

            lp_p_both = decode_with_shared_encoder(policy_model, hV, hE, Eidx, S_both, fdict_noisy["mask"], c_mask, randn_both)
            lp_pw, lp_pl = lp_p_both[:2], lp_p_both[2:]

            out = exact_conditional_core_dpo_loss(
                lp_pw, lp_pl, lp_rw, lp_rl, S_w, S_l, c_mask, nc_mask,
                beta=args.beta, hamming_power=0.0, core_kl_weight=args.core_kl_weight, surface_kl_weight=0.05,
                cys_token_idx=cys_idx, free_cys_penalty_weight=0.25,
            )
            pair_loss = (out["loss"] + 2e-4 * lora_l2_penalty(policy_model)) / float(len(bucket_schedule))
            pair_loss.backward()
            step_loss_val += float(out["dpo_loss"].item()) / len(bucket_schedule)

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        running_loss.append(step_loss_val)

        if step % 40 == 0 or step == args.steps:
            vm = evaluate_val_pairs_and_sterics(
                policy_model, ref_model, val_pairs, val_scaffs, bb_cache, cys_idx, beta=args.beta, core_kl_weight=args.core_kl_weight, ref_eval_cache=ref_eval_cache
            )
            print(
                f"Step {step:3d}/{args.steps} ({time.time()-t0:5.1f}s) | VAL acc: {vm['pair_acc_base_ref']:.1f}%->{vm['pair_acc_policy']:.1f}% "
                f"(B1={vm['b1_cavity_acc']:.1f}%, B2={vm['b2_groove_acc']:.1f}%) | lam1_overstuff={vm['val_overstuffed_pct_lam1']:.1f}%",
                flush=True,
            )
            history.append({"step": step, "train_dpo": round(float(np.mean(running_loss[-40:])), 4), "val": vm})
            sc_cur = val_selection_score(vm)
            if sc_cur > best_score:
                best_score = sc_cur
                best_state = copy.deepcopy(policy_model.state_dict())
                best_step = step

    policy_model.load_state_dict(best_state)
    export_merged_ligandmpnn_checkpoint(
        policy_model,
        args.checkpoint_base,
        args.out_checkpoint,
        lora_scale=args.lora_scale,
        metadata={"version": "minimpnn_v0_2_self_calibrated", "best_step": best_step, "lora_scale": args.lora_scale, "beta": args.beta, "core_kl_weight": args.core_kl_weight, "training_history": history},
    )
    print(f"Exported checkpoint (best step {best_step}, lora_scale={args.lora_scale}) -> {args.out_checkpoint}")


if __name__ == "__main__":
    main()
