#!/usr/bin/env python3
"""Prepare, clean, crop, and structurally verify Wave 1 target PDBs from `benchmarks/wave1_targets.json`.

Capabilities:
  1. `prepare` mode (default): Loads raw RCSB PDB/PDB.GZ structures from `--raw-dir`, extracts
     the specified target chain and residue range, strips water/hydrogens, resolves alternate
     conformations cleanly (resetting `altloc=' '` and `occupancy=1.00`), retains non-water
     `HETATM` ligands/glycans within `hetatm_max_dist_angstrom` of the cropped target domain,
     verifies 100% of hotspots exist with complete backbone atoms (N, CA, C, O) and computes
     Shrake-Rupley SASA, and writes cleaned PDBs plus `targets_prepared_manifest.json`.
  2. `--reattach-hetatm` mode: Idempotently Kabsch-superposes the clean target CA trace onto a
     diffused RFdiffusion complex PDB (auto-detecting the target chain across pre- and post-PR #348
     RFdiffusion chain-ID conventions!), strips any prior HETATM lines, renumbers atom serials
     cleanly after `TER`, writes atomically, and reports minimum binder-to-HETATM clash distance.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from Bio.PDB import PDBIO, PDBParser, Select
from Bio.PDB.SASA import ShrakeRupley

WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O", "SOL"}


def _is_hydrogen(atom) -> bool:
    elem = (getattr(atom, "element", None) or "").strip().upper()
    if elem:
        return elem in ("H", "D")
    name = atom.get_name().strip().upper()
    return bool(name) and (name[0] in ("H", "D") or (len(name) >= 2 and name[0].isdigit() and name[1] in ("H", "D")))


def _load_structure(path: Path, name: str):
    parser = PDBParser(QUIET=True)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return parser.get_structure(name, fh)
    return parser.get_structure(name, str(path))


def _find_raw_pdb(raw_dir: Path, pdb_id: str) -> Path:
    pid_l = pdb_id.lower()
    pid_u = pdb_id.upper()
    candidates = [
        raw_dir / f"pdb_0000{pid_l}.pdb.gz",
        raw_dir / f"pdb_0000{pid_l}.pdb",
        raw_dir / f"{pid_u}.pdb",
        raw_dir / f"{pid_l}.pdb",
        raw_dir / f"{pid_u}.pdb.gz",
        raw_dir / f"{pid_l}.pdb.gz",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find raw PDB for {pdb_id} in {raw_dir} (checked {[c.name for c in candidates]})")


class _TargetCropSelect(Select):
    def __init__(self, target_chain: str, res_start: int, res_end: int, kept_het_keys: set[tuple[str, tuple]]):
        self.target_chain = target_chain
        self.res_start = res_start
        self.res_end = res_end
        self.kept_het_keys = kept_het_keys

    def accept_model(self, model) -> int:
        return 1 if model.id == 0 else 0

    def accept_chain(self, chain) -> int:
        if chain.id == self.target_chain:
            return 1
        return 1 if any(cid == chain.id for cid, _ in self.kept_het_keys) else 0

    def accept_residue(self, residue) -> int:
        cid = residue.get_parent().id
        if residue.id[0] == " ":
            return 1 if (cid == self.target_chain and self.res_start <= residue.id[1] <= self.res_end) else 0
        return 1 if (cid, residue.id) in self.kept_het_keys else 0

    def accept_atom(self, atom) -> int:
        if _is_hydrogen(atom):
            return 0
        return 1


def _normalize_altlocs_and_occupancy(model) -> None:
    """Collapse disordered atoms to a single non-disordered Atom (preferring altloc ' '/'A') with altloc=' ', occ=1.0."""
    for ch in model.get_chains():
        for res in ch.get_residues():
            for idx, atom in enumerate(list(res.child_list)):
                if atom.is_disordered():
                    alts = list(atom.disordered_get_list())
                    alts.sort(key=lambda a: (a.get_altloc() in (" ", "A", "1"), float(a.get_occupancy() or 0.0)), reverse=True)
                    chosen = alts[0]
                    chosen.disordered_flag = 0
                    chosen.set_altloc(" ")
                    chosen.set_occupancy(1.0)
                    chosen.parent = res
                    res.child_list[idx] = chosen
                    res.child_dict[atom.id] = chosen
                else:
                    if atom.get_altloc() != " ":
                        atom.set_altloc(" ")
                    if atom.get_occupancy() is None or float(atom.get_occupancy()) < 1.0:
                        atom.set_occupancy(1.0)


def prepare_targets(targets_json: Path, raw_dir: Path, out_dir: Path) -> dict[str, object]:
    cfg = json.loads(targets_json.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_targets = []

    for t in cfg["targets"]:
        name = t["name"]
        pdb_id = t["pdb_id"]
        chain_id = t["chain"]
        res_start, res_end = int(t["residue_range"][0]), int(t["residue_range"][1])
        keep_hetatm = bool(t.get("keep_hetatm", False))
        het_dist_cut = float(t.get("hetatm_max_dist_angstrom", 5.0))

        raw_path = _find_raw_pdb(raw_dir, pdb_id)
        struct = _load_structure(raw_path, pdb_id)
        model = next(struct.get_models())
        if chain_id not in model:
            raise ValueError(f"{name} ({pdb_id}): chain '{chain_id}' not found in {raw_path.name}")

        _normalize_altlocs_and_occupancy(model)

        tch = model[chain_id]
        cropped_res = [
            r for r in tch.get_residues() if r.id[0] == " " and res_start <= r.id[1] <= res_end
        ]
        if not cropped_res:
            raise ValueError(f"{name} ({pdb_id}): no protein residues in {chain_id}:{res_start}-{res_end}")

        res_nums = [r.id[1] for r in cropped_res]
        gaps = [(res_nums[i], res_nums[i + 1]) for i in range(len(res_nums) - 1) if res_nums[i + 1] - res_nums[i] > 1]
        if gaps:
            raise ValueError(f"{name} ({pdb_id}): unexpected chain breaks in {chain_id}:{res_start}-{res_end}: {gaps}")

        kept_het_keys: set[tuple[str, tuple]] = set()
        kept_het_summary = []
        if keep_hetatm:
            prot_pts = np.array(
                [a.coord for r in cropped_res for a in r.get_atoms() if not _is_hydrogen(a)],
                dtype=np.float64,
            )
            for ch in model.get_chains():
                for r in ch.get_residues():
                    if r.id[0] == " " or r.resname.strip().upper() in WATER_RESNAMES:
                        continue
                    lpts = np.array([a.coord for a in r.get_atoms() if not _is_hydrogen(a)], dtype=np.float64)
                    if len(lpts) == 0:
                        continue
                    dmin = float(np.linalg.norm(lpts[:, None, :] - prot_pts[None, :, :], axis=-1).min())
                    if dmin <= het_dist_cut:
                        kept_het_keys.add((ch.id, r.id))
                        kept_het_summary.append(
                            {
                                "chain": ch.id,
                                "resname": r.resname.strip(),
                                "resseq": int(r.id[1]),
                                "n_heavy_atoms": int(len(lpts)),
                                "min_dist_to_target_A": round(dmin, 2),
                            }
                        )

        clean_pdb = out_dir / f"{name}_{pdb_id}_chain{chain_id}.pdb"
        io = PDBIO()
        io.set_structure(struct)
        io.save(str(clean_pdb), _TargetCropSelect(chain_id, res_start, res_end, kept_het_keys))

        # Reload clean PDB and verify hotspots, backbone completeness, and SASA
        clean_struct = _load_structure(clean_pdb, name)
        clean_model = next(clean_struct.get_models())
        clean_ch = clean_model[chain_id]
        ShrakeRupley().compute(clean_ch, level="R")
        clean_prot = {f"{chain_id}{r.id[1]}{r.id[2].strip()}": r for r in clean_ch.get_residues() if r.id[0] == " "}

        hotspot_report = []
        for hs in t["hotspots"]:
            if hs not in clean_prot:
                raise ValueError(f"{name} ({pdb_id}): hotspot {hs} missing from cleaned PDB {clean_pdb.name}!")
            r = clean_prot[hs]
            missing_bb = [a for a in ("N", "CA", "C", "O") if not r.has_id(a)]
            if missing_bb:
                raise ValueError(f"{name} ({pdb_id}): hotspot {hs} missing backbone atoms {missing_bb}!")
            hotspot_report.append({"id": hs, "resname": r.resname.strip(), "sasa_A2": round(float(r.sasa), 1)})

        b_lo, b_hi = t.get("binder_length_range", [60, 85])
        rfdiff_contig = f"[{chain_id}{res_start}-{res_end}/0 {b_lo}-{b_hi}]"
        manifest_targets.append(
            {
                "name": name,
                "pdb_id": pdb_id,
                "chain": chain_id,
                "clean_pdb": str(clean_pdb),
                "residue_range": [res_start, res_end],
                "n_residues": len(clean_prot),
                "n_gaps": len(gaps),
                "keep_hetatm": keep_hetatm,
                "kept_hetatms": kept_het_summary,
                "hotspots": hotspot_report,
                "rfdiffusion_contig": rfdiff_contig,
                "rfdiffusion_hotspots": f"[{','.join(t['hotspots'])}]",
                "n_backbones": int(t["n_backbones"]),
            }
        )
        print(
            f"[OK] {name:14s} ({pdb_id} ch {chain_id} {res_start}-{res_end}, {len(clean_prot)} aa, "
            f"HETATMs={len(kept_het_summary)}, hotspots={len(hotspot_report)}/{len(t['hotspots'])}) -> {clean_pdb.name}"
        )

    manifest = {
        "protocol_version": cfg["protocol_version"],
        "monomer_cohort": cfg["monomer_cohort"],
        "targets": manifest_targets,
    }
    manifest_path = out_dir / "targets_prepared_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved target manifest -> {manifest_path}")
    return manifest


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return proper rotation R (det=+1) and translation t minimizing ||(P @ R.T + t) - Q||_F."""
    p_c, q_c = P.mean(axis=0), Q.mean(axis=0)
    H = (P - p_c).T @ (Q - q_c)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ S @ U.T
    return R, q_c - p_c @ R.T


def detect_diffused_chains(diffused_pdb: Path, expected_target_len: int | None = None) -> tuple[str, str | None]:
    """Auto-detect `(binder_chain, target_chain)` in a diffused RFdiffusion PDB across pre- and post-PR #348 naming."""
    struct = _load_structure(diffused_pdb, diffused_pdb.stem)
    model = next(struct.get_models())
    chain_info = []
    for ch in model.get_chains():
        prot = [r for r in ch.get_residues() if r.id[0] == " " and r.has_id("CA")]
        if not prot:
            continue
        frac_ga = sum(1 for r in prot if r.resname.strip() in ("GLY", "ALA")) / float(len(prot))
        chain_info.append((ch.id, len(prot), frac_ga))

    if len(chain_info) == 1:
        return chain_info[0][0], None

    # Prefer chain matching expected_target_len (and lower Gly/Ala fraction) as target
    target_c = None
    if expected_target_len is not None:
        matches = [c for c in chain_info if c[1] == expected_target_len]
        if matches:
            matches.sort(key=lambda x: x[2])
            target_c = matches[0][0]
    if target_c is None:
        # Target has native sequence (low Gly/Ala fraction); diffused binder is poly-Gly (~1.0)
        chain_info_sorted = sorted(chain_info, key=lambda x: x[2])
        target_c = chain_info_sorted[0][0]

    binder_candidates = [c for c in chain_info if c[0] != target_c]
    binder_candidates.sort(key=lambda x: x[2], reverse=True)
    binder_c = binder_candidates[0][0]
    return binder_c, target_c


def reattach_target_hetatm(
    diffused_pdb: Path,
    clean_target_pdb: Path,
    out_pdb: Path,
    diffused_target_chain: str = "auto",
    clean_target_chain: str | None = None,
) -> dict[str, object]:
    """Idempotently Kabsch-align clean target CA onto diffused target chain, append transformed
    HETATM lines with fresh sequential atom serials, and report binder-to-HETATM clash distance.
    """
    src_struct = _load_structure(clean_target_pdb, "src")
    dst_struct = _load_structure(diffused_pdb, "dst")
    src_model = next(src_struct.get_models())
    dst_model = next(dst_struct.get_models())

    if clean_target_chain is None:
        clean_target_chain = next(
            ch.id for ch in src_model.get_chains() if any(r.id[0] == " " for r in ch.get_residues())
        )
    src_ca = np.array(
        [r["CA"].coord for r in src_model[clean_target_chain].get_residues() if r.id[0] == " " and r.has_id("CA")],
        dtype=np.float64,
    )

    if diffused_target_chain == "auto":
        binder_chain, detected_target = detect_diffused_chains(diffused_pdb, expected_target_len=len(src_ca))
        if detected_target is None:
            raise ValueError(f"Could not detect a target chain in {diffused_pdb.name}")
        diffused_target_chain = detected_target
    else:
        binder_chain = next((ch.id for ch in dst_model.get_chains() if ch.id != diffused_target_chain), None)

    dst_ca = np.array(
        [r["CA"].coord for r in dst_model[diffused_target_chain].get_residues() if r.id[0] == " " and r.has_id("CA")],
        dtype=np.float64,
    )
    if len(src_ca) != len(dst_ca) or len(src_ca) < 10:
        raise ValueError(
            f"Target CA count mismatch for HETATM reattachment: clean={len(src_ca)} vs diffused[{diffused_target_chain}]={len(dst_ca)}"
        )

    R, t = _kabsch(src_ca, dst_ca)
    rmsd = float(np.sqrt(np.mean(np.sum((src_ca @ R.T + t - dst_ca) ** 2, axis=-1))))
    if rmsd > 1.5:
        raise ValueError(f"Target CA alignment RMSD too high ({rmsd:.2f} A > 1.5 A); verify diffused target chain ID!")

    # Strip existing HETATM/END lines for full idempotency on repeated runs, and compute next atom serial
    base_lines = []
    max_serial = 0
    for ln in diffused_pdb.read_text().splitlines():
        if ln.startswith(("HETATM", "END")) and not ln.startswith("ENDMDL"):
            continue
        if ln.startswith("ATOM  "):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except ValueError:
                pass
        base_lines.append(ln)
    if base_lines and not base_lines[-1].startswith("TER"):
        base_lines.append("TER")

    het_lines = []
    het_xyz_new = []
    serial = max_serial
    for line in clean_target_pdb.read_text().splitlines():
        if not line.startswith("HETATM"):
            continue
        resname = line[17:20].strip().upper()
        if resname in WATER_RESNAMES:
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        xyz_new = xyz @ R.T + t
        het_xyz_new.append(xyz_new)
        serial += 1
        # Reset altloc to ' ' and assign fresh sequential atom serial
        new_line = (
            f"HETATM{serial:5d}{line[11:16]} {line[17:21]}{diffused_target_chain}"
            f"{line[22:30]}{xyz_new[0]:8.3f}{xyz_new[1]:8.3f}{xyz_new[2]:8.3f}{line[54:]}"
        )
        het_lines.append(new_line)

    # Check minimum binder heavy-atom distance to reattached HETATM ligands (flags binder-pocket clashes)
    min_binder_het_dist = None
    if binder_chain is not None and binder_chain in dst_model and het_xyz_new:
        b_pts = np.array(
            [a.coord for r in dst_model[binder_chain].get_residues() if r.id[0] == " " for a in r.get_atoms() if not _is_hydrogen(a)],
            dtype=np.float64,
        )
        h_pts = np.asarray(het_xyz_new, dtype=np.float64)
        if len(b_pts) > 0:
            min_binder_het_dist = round(float(np.linalg.norm(b_pts[:, None, :] - h_pts[None, :, :], axis=-1).min()), 3)

    # Atomic write via temporary file in destination directory
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".reattach_", suffix=".pdb", dir=str(out_pdb.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(base_lines + het_lines + ["END"]) + "\n")
        os.replace(tmp_name, str(out_pdb))
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    return {
        "out_pdb": str(out_pdb),
        "binder_chain": binder_chain,
        "target_chain": diffused_target_chain,
        "target_ca_rmsd_A": round(rmsd, 4),
        "n_hetatm_atoms": len(het_lines),
        "min_binder_to_hetatm_A": min_binder_het_dist,
        "has_severe_hetatm_clash": bool(min_binder_het_dist is not None and min_binder_het_dist < 2.2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-json", type=Path, default=Path("benchmarks/wave1_targets.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("outputs/wave1_targets/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/wave1_targets/clean"))
    parser.add_argument("--reattach-hetatm", action="store_true", help="Reattach clean target HETATMs onto a diffused PDB")
    parser.add_argument("--diffused-pdb", type=Path, default=None)
    parser.add_argument("--clean-target-pdb", type=Path, default=None)
    parser.add_argument("--out-pdb", type=Path, default=None)
    parser.add_argument("--diffused-target-chain", type=str, default="auto")
    args = parser.parse_args()

    if args.reattach_hetatm:
        if not (args.diffused_pdb and args.clean_target_pdb and args.out_pdb):
            raise ValueError("--reattach-hetatm requires --diffused-pdb, --clean-target-pdb, and --out-pdb")
        res = reattach_target_hetatm(
            diffused_pdb=args.diffused_pdb,
            clean_target_pdb=args.clean_target_pdb,
            out_pdb=args.out_pdb,
            diffused_target_chain=args.diffused_target_chain,
        )
        print(json.dumps(res, indent=2))
    else:
        prepare_targets(args.targets_json, args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
