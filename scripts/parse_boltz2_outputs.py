#!/usr/bin/env python3
"""Parse Boltz-2 prediction outputs (`confidence_*.json` + predicted `.cif`/`.pdb`) into `boltz_metrics.csv`.

Extracts `boltz_plddt`, `boltz_ptm`, `boltz_iptm`, `boltz_confidence_score`, and computes exact
Kabsch self-consistency backbone RMSD (`boltz_scrmsd`, binder CA vs. designed RFdiffusion backbone)
keyed by `design_id` for direct ingestion by `scripts/score_wave1_results.py --boltz-csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_wave1_targets import _kabsch, detect_diffused_chains  # noqa: E402


def _extract_ca_coords(path: Path, chain_id: str | None = None) -> np.ndarray:
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in (".cif", ".mmcif") else PDBParser(QUIET=True)
    struct = parser.get_structure(path.stem, str(path))
    model = next(struct.get_models())
    if chain_id is None:
        chain_id = next(ch.id for ch in model.get_chains() if any(r.id[0] == " " for r in ch.get_residues()))
    return np.array(
        [r["CA"].coord for r in model[chain_id].get_residues() if r.id[0] == " " and r.has_id("CA")],
        dtype=np.float64,
    )


def _compute_scrmsd(pred_path: Path, bb_pdb: Path | None) -> float:
    if bb_pdb is None or not bb_pdb.exists() or not pred_path.exists():
        return float("nan")
    try:
        bb_binder_chain, _ = detect_diffused_chains(bb_pdb)
        ca_bb = _extract_ca_coords(bb_pdb, chain_id=bb_binder_chain)
        # In Boltz-2 YAMLs emitted by Stage 3, binder is always chain A
        ca_pred = _extract_ca_coords(pred_path, chain_id="A")
        if len(ca_bb) != len(ca_pred) or len(ca_bb) < 5:
            return float("nan")
        R, t = _kabsch(ca_pred, ca_bb)
        return round(float(np.sqrt(np.mean(np.sum((ca_pred @ R.T + t - ca_bb) ** 2, axis=-1)))), 4)
    except Exception:
        return float("nan")


def parse_boltz_predictions(boltz_out_dir: Path, backbone_root: Path | None = None) -> pd.DataFrame:
    conf_files = sorted(boltz_out_dir.rglob("confidence_*_model_0.json"))
    if not conf_files:
        conf_files = sorted(boltz_out_dir.rglob("confidence_*.json"))

    rows = []
    seen_ids = set()
    for cf in conf_files:
        stem = cf.stem
        # Boltz-2 naming: confidence_<design_id>_model_0.json
        did = stem[len("confidence_") :] if stem.startswith("confidence_") else stem
        if did.endswith("_model_0"):
            did = did[: -len("_model_0")]
        if did in seen_ids:
            continue
        seen_ids.add(did)

        data = json.loads(cf.read_text())
        plddt = data.get("complex_plddt", data.get("plddt", np.nan))
        if isinstance(plddt, list):
            plddt = float(np.mean(plddt))
        ptm = data.get("ptm", np.nan)
        iptm = data.get("iptm", data.get("protein_iptm", np.nan))
        conf_score = data.get("confidence_score", np.nan)

        # Locate predicted structure (.cif or .pdb) alongside confidence JSON
        pred_cif = cf.parent / f"{did}_model_0.cif"
        pred_pdb = cf.parent / f"{did}_model_0.pdb"
        pred_path = pred_cif if pred_cif.exists() else (pred_pdb if pred_pdb.exists() else None)

        bb_pdb = None
        if backbone_root is not None:
            parts = did.split("__")
            if len(parts) >= 2:
                cohort_name, bb_stem = parts[0], parts[1]
                cand1 = backbone_root / cohort_name / f"{bb_stem}.pdb"
                cand2 = backbone_root / f"{bb_stem}.pdb"
                bb_pdb = cand1 if cand1.exists() else (cand2 if cand2.exists() else None)

        scrmsd = _compute_scrmsd(pred_path, bb_pdb) if pred_path is not None else float("nan")
        rows.append(
            {
                "design_id": did,
                "boltz_plddt": round(float(plddt), 4) if pd.notna(plddt) else np.nan,
                "boltz_ptm": round(float(ptm), 4) if pd.notna(ptm) else np.nan,
                "boltz_iptm": round(float(iptm), 4) if pd.notna(iptm) else np.nan,
                "boltz_confidence": round(float(conf_score), 4) if pd.notna(conf_score) else np.nan,
                "boltz_scrmsd": scrmsd,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boltz-out-dir", type=Path, required=True, help="Root output directory from `boltz predict`")
    parser.add_argument("--backbone-root", type=Path, default=None, help="Root directory of input RFdiffusion backbone PDBs")
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    df = parse_boltz_predictions(args.boltz_out_dir, args.backbone_root)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] Parsed {len(df)} Boltz-2 predictions -> {args.out_csv}")


if __name__ == "__main__":
    main()
