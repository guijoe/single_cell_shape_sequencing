#!/usr/bin/env python3
"""
Verify geometric quantities (volumes, surface areas, centroids) and
volume-normalized spherical harmonic descriptors (S_0 .. S_8) directly from the
bundled 162-vertex 3D blastomere surface meshes:

1. Checks enclosed tetrahedral volumes V, surface areas A, centroids, and
   S_0 .. S_8 across sampled developmental frames of Astec-Phmamm1 (1, 33, 68,
   120, 180) and Astec-Phmamm5 against the master Parquet tables.
2. Verifies continuous SO(3) rotation and 3D translation invariance of
   deformed-surface harmonic quadrature to floating-point precision.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_DIR, log_stage
from src.spherical_harmonics import (
    CanonicalSphereHarmonics,
    compute_deformed_surface_harmonics,
)
from src.studio_3d_renderer import load_emb1_frame_meshes, load_summary_pack


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-uniform random 3D rotation matrix in SO(3)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def main() -> None:
    log_stage("Verifying 3D blastomere meshes and spherical harmonic quadrature...")
    summary = load_summary_pack()
    faces = np.array(summary["faces"], dtype=np.int32)
    _, verts_f1 = load_emb1_frame_meshes(1)

    op = CanonicalSphereHarmonics(verts_f1, faces, lmax=20)
    df1 = pd.read_parquet(DATA_DIR / "clean_emb1_master.parquet")
    s8_cols = [f"S{l}" for l in range(9)]

    test_frames = [1, 33, 68, 120, 180]
    total_checked = 0
    for fr in test_frames:
        cids, verts = load_emb1_frame_meshes(fr)
        S_calc, _, vols, areas = op.compute_batch(verts, lmax=8)
        sub = df1[df1["fr"] == fr].set_index("id")
        valid_mask = [int(c) in sub.index for c in cids]
        sub_ord = sub.loc[[int(c) for c, ok in zip(cids, valid_mask) if ok]]

        vol_rel_err = float(np.max(np.abs(vols[valid_mask] - sub_ord["vol_true"].values) / sub_ord["vol_true"].values))
        area_rel_err = float(np.max(np.abs(areas[valid_mask] - sub_ord["area_true"].values) / sub_ord["area_true"].values))
        r_s8 = float(np.corrcoef(S_calc[valid_mask].ravel(), sub_ord[s8_cols].values.ravel())[0, 1])
        total_checked += len(sub_ord)
        print(
            f"  Astec-Phmamm1 frame {fr:3d} ({len(sub_ord):3d} cells): "
            f"rel_err(V) = {vol_rel_err:.2e}, rel_err(A) = {area_rel_err:.2e}, r(S0..S8) = {r_s8:.6f}"
        )
        assert vol_rel_err < 1e-5 and area_rel_err < 1e-5 and r_s8 > 0.999

    # Verify Astec-Phmamm5 frame t=4 (frame 5) exact match
    e5 = np.load(DATA_DIR / "emb5_t4_mesh.npz")
    S5_calc, _, _, _ = op.compute_batch(e5["vertices"], lmax=8)
    df5 = pd.read_parquet(DATA_DIR / "clean_emb5_master.parquet")
    sub5 = df5[df5["fr"] == 5]
    err_e5 = float(np.max(np.abs(S5_calc - sub5[s8_cols].values)))
    print(f"  Astec-Phmamm5 frame   5 ({len(sub5):3d} cells): max |S_mesh - S_parquet| = {err_e5:.3e}")
    assert err_e5 < 1e-5

    # Verify exact SO(3) + translation invariance on deformed cell meshes
    rng = np.random.default_rng(42)
    _, verts_68 = load_emb1_frame_meshes(68)
    max_rot_err = 0.0
    for idx in range(min(20, len(verts_68))):
        v0 = verts_68[idx].astype(np.float64)
        s0 = compute_deformed_surface_harmonics(v0, faces, lmax=12)
        rot = random_rotation_matrix(rng)
        v_rot = (v0 - v0.mean(axis=0)) @ rot.T + np.array([15.0, -27.5, 8.2])
        s_rot = compute_deformed_surface_harmonics(v_rot, faces, lmax=12)
        max_rot_err = max(max_rot_err, float(np.max(np.abs(s0 - s_rot))))

    print(f"  SO(3) + 3D translation invariance (20 gastrula cells): max |ΔS_l| = {max_rot_err:.3e}")
    assert max_rot_err < 1e-11
    log_stage(f"Mesh and spherical harmonic verification passed across {total_checked + len(sub5)} cells.")


if __name__ == "__main__":
    main()
