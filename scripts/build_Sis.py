#!/usr/bin/env python3
"""
Recompute the rotation-invariant spherical harmonic shape tables (`S0 .. S20`
and `P0 .. P20`, originally stored as `cells_rot_inv_rep.csv`) directly from
3D blastomere surface meshes.

Note: These `S0 .. S20` values are already pre-bundled inside
`data/clean_emb1_master.parquet` and `data/clean_emb5_master.parquet` so all
manuscript figure and benchmark scripts run directly. This script lets anyone
recompute the standalone `cells_rot_inv_rep` CSV tables from scratch—either
from the bundled `.npz` mesh archives (default, ~3 s) or from a folder of
Wavefront `.obj` files (`--obj-dir`).

Usage examples:
  # Recompute cells_rot_inv_rep CSVs for both embryos from bundled 3D meshes:
  python scripts/build_Sis.py

  # Recompute from an exported Wavefront .obj folder:
  python scripts/build_Sis.py --obj-dir ./exported_objs/Astec-Phmamm1 --output ./emb1_Sis.csv
"""

import argparse
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_DIR, log_stage, sph_harm_y
from src.spherical_harmonics import compute_mesh_areas_and_volumes
from src.studio_3d_renderer import (
    load_emb1_frame_meshes,
    load_emb5_frame_meshes,
    load_summary_pack,
)


def build_homeosphere_basis(lmax: int = 20):
    """
    Construct the exact real spherical harmonic basis Y_lm on the twice-subdivided
    unit reference icosphere S_2 (162 vertices), matching HomeoSphere `src/sphm.py`.
    """
    ico = np.load(DATA_DIR / "reference_icosphere_S2.npz")
    theta_azim = ico["theta"].astype(np.float64)
    phi_polar = ico["phi"].astype(np.float64)
    dA = ico["dA"].astype(np.float64)
    surface_area = float(np.sum(dA))

    basis_by_l = []
    for l in range(lmax + 1):
        rows = []
        for m in range(-l, l + 1):
            # sph_harm_y(n=l, m=m, polar=phi_polar, azimuthal=theta_azim) == old sph_harm(m, l, theta_azim, phi_polar)
            yc = sph_harm_y(l, m, phi_polar, theta_azim)
            if m == 0:
                ylm = yc.real
            elif m > 0:
                ylm = yc.real * np.sqrt(2.0)
            else:
                ylm = ((-1.0) ** m) * yc.imag * np.sqrt(2.0)
            rows.append(ylm)
        basis_by_l.append(np.array(rows, dtype=np.float64))  # (2l + 1, 162)
    return basis_by_l, dA, surface_area


def compute_Sl_Pl_batch(verts_batch: np.ndarray, faces: np.ndarray, basis_by_l, dA: np.ndarray, surface_area: float, lmax: int = 20):
    """
    Vectorized batch evaluation of HomeoSphere volume-normalized S_l (rounded to
    6 decimals, matching `cells_rot_inv_rep.csv`) and P_l across (N, 162, 3) meshes.
    """
    verts64 = verts_batch.astype(np.float64)
    _, _, vols, _ = compute_mesh_areas_and_volumes(verts64, faces)
    v_cent = verts64 - verts64.mean(axis=1, keepdims=True)
    r = np.linalg.norm(v_cent, axis=-1)
    r_eq = np.power(0.75 * vols / np.pi, 1.0 / 3.0)
    f_norm = r / r_eq[:, None]

    w_quad = (4.0 * np.pi / surface_area) * dA
    w_energy = dA / surface_area

    n_cells = len(verts64)
    S_out = np.zeros((n_cells, lmax + 1), dtype=np.float64)
    P_out = np.zeros((n_cells, lmax + 1), dtype=np.float64)
    f00_sq = None

    for l in range(lmax + 1):
        Y_l = basis_by_l[l]  # (2l + 1, 162)
        flm = (f_norm * w_quad[None, :]) @ Y_l.T  # (N, 2l + 1)
        if l == 0:
            f00_sq = flm[:, 0] ** 2
        slm = flm @ Y_l  # (N, 162)
        S_out[:, l] = np.round(np.sum((slm ** 2) * w_energy[None, :], axis=1), 6)
        P_out[:, l] = np.sum(flm ** 2, axis=1) / ((f00_sq * (2 * l + 1)) / (4.0 * np.pi))

    return S_out, P_out


def parse_obj_cells(obj_path: Path):
    cids, verts = [], []
    cur_cid, cur_v = None, []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("g "):
                if cur_cid is not None:
                    cids.append(cur_cid)
                    verts.append(cur_v)
                cur_cid = int(line[2:].strip().split(",")[1])
                cur_v = []
            elif line.startswith("v "):
                toks = line.split()
                cur_v.append((float(toks[1]), float(toks[2]), float(toks[3])))
    if cur_cid is not None:
        cids.append(cur_cid)
        verts.append(cur_v)
    return np.array(cids, dtype=np.int32), np.array(verts, dtype=np.float64)


def build_table_from_iter(frame_iter, faces, basis_by_l, dA, surface_area, lmax: int) -> pd.DataFrame:
    s_list, p_list, fr_list, id_list = [], [], [], []
    for fr, cids, verts in frame_iter:
        S_b, P_b = compute_Sl_Pl_batch(verts, faces, basis_by_l, dA, surface_area, lmax=lmax)
        s_list.append(S_b)
        p_list.append(P_b)
        fr_list.append(np.full(len(cids), fr, dtype=np.int32))
        id_list.append(cids.astype(np.int32))

    S_all = np.vstack(s_list)
    P_all = np.vstack(p_list)
    s_cols = [f"S{l}" for l in range(lmax + 1)]
    p_cols = [f"P{l}" for l in range(lmax + 1)]
    df = pd.DataFrame(np.hstack([S_all, P_all]), columns=s_cols + p_cols)
    df["fr"] = np.concatenate(fr_list)
    df["id"] = np.concatenate(id_list)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute S_0..S_{Lmax} (`cells_rot_inv_rep.csv`) from 3D cell meshes.")
    parser.add_argument("--embryo", choices=["1", "5", "all"], default="all", help="Which bundled embryo to process (default: 'all').")
    parser.add_argument("--lmax", type=int, default=20, help="Maximum spherical harmonic degree L_max (default: 20).")
    parser.add_argument("--obj-dir", type=Path, help="Optional directory of Wavefront .obj files to process instead of bundled .npz meshes.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "exported_Sis", help="Output directory for CSV tables (default: ./exported_Sis).")
    parser.add_argument("--output", type=Path, help="Explicit output CSV file path (used with --obj-dir).")
    args = parser.parse_args()

    t0 = time.time()
    summary = load_summary_pack()
    faces = np.array(summary["faces"], dtype=np.int32)
    basis_by_l, dA, surface_area = build_homeosphere_basis(lmax=args.lmax)

    if args.obj_dir is not None:
        obj_files = sorted(args.obj_dir.glob("*.obj"))
        if not obj_files:
            raise FileNotFoundError(f"No .obj files found in {args.obj_dir}")

        def obj_gen():
            for idx, p in enumerate(obj_files, 1):
                m = re.search(r"_t(\d+)\.obj$", p.name)
                fr = int(m.group(1)) if m else idx
                cids, verts = parse_obj_cells(p)
                yield fr, cids, verts

        df_out = build_table_from_iter(obj_gen(), faces, basis_by_l, dA, surface_area, args.lmax)
        out_csv = args.output or (args.output_dir / "cells_rot_inv_rep_from_obj.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_csv, index=False)
        log_stage(f"Saved {len(df_out):,d} rows to {out_csv} ({time.time() - t0:.1f} s)")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.embryo in ("1", "all"):
        def emb1_gen():
            for fr in range(1, 193):
                cids, verts = load_emb1_frame_meshes(fr)
                yield fr, cids, verts

        df1 = build_table_from_iter(emb1_gen(), faces, basis_by_l, dA, surface_area, args.lmax)
        out1 = args.output_dir / "cells_rot_inv_rep_emb1.csv"
        df1.to_csv(out1, index=False)
        log_stage(f"Saved Astec-Phmamm1 S_0..S_{args.lmax} table ({len(df1):,d} cells) -> {out1}")

    if args.embryo in ("5", "all"):
        def emb5_gen():
            for fr in range(1, 91):
                cids, verts = load_emb5_frame_meshes(fr)
                yield fr, cids, verts

        df5 = build_table_from_iter(emb5_gen(), faces, basis_by_l, dA, surface_area, args.lmax)
        out5 = args.output_dir / "cells_rot_inv_rep_emb5.csv"
        df5.to_csv(out5, index=False)
        log_stage(f"Saved Astec-Phmamm5 S_0..S_{args.lmax} table ({len(df5):,d} cells) -> {out5}")

    print(f"Completed S_l recomputation in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
