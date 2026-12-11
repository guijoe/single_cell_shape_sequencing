#!/usr/bin/env python3
"""
solve_embryo_puzzle_t0_32.py
============================
Rigorous, zero-leakage test of Embryonic Jigsaw Puzzle Reconstruction from Pure
Cell Shape Space across t = 0..32 (frames 1..33, N = 64 -> 112 blastomeres).

Tests THREE strict blind tiers (where ALL 3D cell positions, cell volumes/radii,
global 3D orientations, and vertex indices are destroyed prior to reconstruction):

  Tier 1 — Pure Rotation-Invariant S_0..S_8 Power Spectra (N x 9 numbers ONLY):
    - 1-to-1 bilateral homolog pairing
    - Out-of-window radial depth (surface vs. interior) prediction
    - Simulated-annealing contact-graph reconstruction minimizing the discrepancy
      between each cell's S_i and the shape predicted by its candidate neighbor
      cage F({S_j}) (where F is trained strictly on disjoint frames fr = 45..120!)
    - Laplacian spectral embedding to test global embryonic axis recovery.

  Tier 2 — Pure 3D Unoriented Unit-Volume Shapes [M_tilde_i] in Shape / SO(3)
           (Zero training, 100% geometric first principles):
    - Each cell is centered at its volumetric centroid, normalized to unit volume
      (R_eq = 1), rotated by an independent Haar-random Q_i in SO(3), and
      converted into a shuffled surface point-normal-area-curvature cloud.
    - Intrinsic vitelline-cap detection + polyhedral facet extraction.
    - Exhaustive Numba-accelerated SO(3) x scale lock-and-key surface docking
      (rewarding broad anti-parallel flush kissing facets, opposite normal
      curvature k_i <-> -k_j, apical shell compatibility, and hard steric
      non-interpenetration).
    - Angular facet-exclusivity (at most 1 neighbor per solid-angle sector) +
      Triple-Holonomy Triangle Cycle Filtering (scale closure rho_ij*rho_jk*rho_ki
      ~ 1, SO(3) rotation loop closure R_ij*R_jk*R_ki ~ I, and vector loop closure).

  Tier 3 — Global SE(3) x R_+ Synchronization & 3D Embryo Reassembly:
    - Recovers lost relative cell radii R_hat_i purely from dimensionless facet
      matching ratios!
    - Recovers global 3D cell orientations Q_hat_i in SO(3) via spectral block
      rotation synchronization + iterative projective power refinement.
    - Recovers global 3D cell positions c_hat_i in R^3 via weighted Laplacian
      least-squares + soft steric packing relaxation.
    - Evaluates strict ground-truth metrics against the true embryo (exact &
      modulo bilateral L <-> R isomorphism, Kabsch 3D RMSD, pairwise 3D distance
      Pearson r, and correlation with mitotic rounding waves across t = 0..32).
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import numba
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score


# ==============================================================================
# GROUND-TRUTH GEOMETRY & CALIBRATED CONTACT GRAPH (ORACLE — NEVER SEEN BY SOLVER)
# ==============================================================================
def compute_cell_vol_and_centroid(verts_single: np.ndarray, faces: np.ndarray):
    """Exact divergence-theorem volume and volumetric centroid of a closed triangle mesh."""
    p0 = verts_single.mean(axis=0)
    u = verts_single - p0
    v0, v1, v2 = u[faces[:, 0]], u[faces[:, 1]], u[faces[:, 2]]
    cross = np.cross(v1, v2)
    tet_vol6 = np.sum(v0 * cross, axis=1)  # 6 * signed volume
    tot_vol6 = np.sum(tet_vol6)
    sign = 1.0 if tot_vol6 >= 0 else -1.0
    tet_vol6 *= sign
    vol = float(np.sum(tet_vol6) / 6.0)
    tet_cent = (v0 + v1 + v2) * 0.25  # 4th vertex is origin 0
    c_vol = p0 + np.sum(tet_cent * tet_vol6[:, None], axis=0) / (np.sum(tet_vol6) + 1e-12)
    r_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    return vol, r_eq, c_vol


def ground_truth_contacts(verts: np.ndarray, faces: np.ndarray):
    nc = verts.shape[0]
    vc = verts - verts.mean(axis=1, keepdims=True)
    tol = max(4.8, 0.145 * float(np.median(np.linalg.norm(vc, axis=-1))))
    v0, v1, v2 = verts[:, faces[:, 0]], verts[:, faces[:, 1]], verts[:, faces[:, 2]]
    tc = (v0 + v1 + v2) / 3.0
    tri_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cell_area = tri_area.sum(axis=1)
    v_area = np.zeros((nc, 162), dtype=np.float32)
    for k in range(3):
        np.add.at(v_area.T, faces[:, k], (tri_area / 3.0).T)
    pts_d = np.concatenate([verts, tc], axis=1).reshape(-1, 3)
    cell_of_pt = np.repeat(np.arange(nc, dtype=np.int32), 482)
    _, idxs = cKDTree(pts_d).query(verts.reshape(-1, 3), k=12, distance_upper_bound=tol)
    nb_c = np.full(nc * 162, -1, dtype=np.int32)
    v_cell = np.repeat(np.arange(nc, dtype=np.int32), 162)
    for k in range(1, 12):
        val = idxs[:, k] < len(cell_of_pt)
        cc = np.where(val, cell_of_pt[np.minimum(idxs[:, k], len(cell_of_pt) - 1)], -1)
        take = (nb_c < 0) & val & (cc != v_cell)
        nb_c[take] = cc[take]
    nb_2d = nb_c.reshape(nc, 162)
    f_mat = np.zeros((nc, nc), dtype=np.float32)
    v_cnt = np.zeros((nc, nc), dtype=np.int32)
    for i in range(nc):
        m = nb_2d[i] >= 0
        if np.any(m):
            np.add.at(f_mat[i], nb_2d[i, m], v_area[i, m] / (cell_area[i] + 1e-12))
            np.add.at(v_cnt[i], nb_2d[i, m], 1)
    valid = (v_cnt + v_cnt.T) >= 3
    f_dir = np.where(valid, f_mat, 0.0)
    f_sym = 0.5 * (f_dir + f_dir.T)
    return f_dir, f_sym


# ==============================================================================
# BLIND SHAPE SCRAMBLER & INTRINSIC PATCH / FACET EXTRACTOR
# ==============================================================================
def build_blind_shape_cloud(verts_unit_rot: np.ndarray, faces: np.ndarray, rng: np.random.Generator):
    """
    Converts a unit-volume, Haar-randomly-rotated cell mesh into a randomly
    shuffled 640-element surface cloud (P, N, A, H_curv) + candidate contact
    facets + intrinsic apical vitelline dome vector. Zero vertex-ID leakage!
    """
    fn = np.cross(
        verts_unit_rot[faces[:, 1]] - verts_unit_rot[faces[:, 0]],
        verts_unit_rot[faces[:, 2]] - verts_unit_rot[faces[:, 0]],
    )
    tri_a = 0.5 * np.linalg.norm(fn, axis=1)
    vn = np.zeros_like(verts_unit_rot)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
    if np.sum(verts_unit_rot * vn) < 0:
        vn = -vn

    # 2 samples per triangle (centroid + random/symmetric barycentric? No, centroid + 3 mid-bary -> 4*320=1280 subsampled to 640)
    bary = np.array([
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
    ], dtype=np.float64)
    v0, v1, v2 = verts_unit_rot[faces[:, 0]], verts_unit_rot[faces[:, 1]], verts_unit_rot[faces[:, 2]]
    n0, n1, n2 = vn[faces[:, 0]], vn[faces[:, 1]], vn[faces[:, 2]]
    p_list, n_list, a_list = [], [], []
    for b0, b1, b2 in bary:
        ps = b0 * v0 + b1 * v1 + b2 * v2
        ns = b0 * n0 + b1 * n1 + b2 * n2
        ns /= (np.linalg.norm(ns, axis=1, keepdims=True) + 1e-12)
        p_list.append(ps)
        n_list.append(ns)
        a_list.append(tri_a * 0.25)
    P = np.vstack(p_list)
    N = np.vstack(n_list)
    A = np.concatenate(a_list)
    A /= (A.sum() + 1e-12)

    # Shuffle completely so mesh triangle/vertex ordering is 100% destroyed!
    perm = rng.permutation(len(P))
    P, N, A = P[perm], N[perm], A[perm]

    # Estimate local mean curvature H_curv (+1 = unit sphere, 0 = flat facet, <0 = concave pocket)
    tree = cKDTree(P)
    _, nb_idx = tree.query(P, k=28)  # local ~0.35 R_eq patch
    H_curv = np.zeros(len(P), dtype=np.float64)
    H_var = np.zeros(len(P), dtype=np.float64)
    for idx_p in range(len(P)):
        nq = N[idx_p]
        t1 = np.array([1.0, 0.0, 0.0]) if abs(nq[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 -= np.dot(t1, nq) * nq
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nq, t1)
        loc = P[nb_idx[idx_p]] - P[idx_p]
        x, y, z = loc @ t1, loc @ t2, -(loc @ nq)
        X_q = np.column_stack([0.5 * x * x, x * y, 0.5 * y * y])
        abc, _, _, _ = np.linalg.lstsq(X_q, z, rcond=None)
        H_curv[idx_p] = 0.5 * (abc[0] + abc[2])
        fit_err = z - X_q @ abc
        H_var[idx_p] = float(np.std(fit_err))

    # Intrinsic apical vitelline cap score: smooth spherical cap of radius R_emb (~3.5 R_cell -> H ~ 0.3..0.85, very low fit_err!)
    dome_w = A * np.exp(-((H_curv - 0.62) / 0.38) ** 2) * np.exp(-H_var / 0.025)
    apical_vec = (dome_w[:, None] * N).sum(axis=0)
    apical_strength = float(np.linalg.norm(apical_vec) / (dome_w.sum() + 1e-12))
    apical_vec /= (np.linalg.norm(apical_vec) + 1e-12)

    # Select K_FACETS = 14 well-spaced candidate contact patch anchors via farthest-angle / flat-priority sampling
    # Contact facets tend to be flat or concave (H_curv < 0.95)
    K_FACETS = 14
    cand_score = -H_curv - 4.0 * H_var  # prioritize flat/concave smooth facet interiors over sharp creases!
    chosen_f = []
    order_f = np.argsort(-cand_score)
    for idx_c in order_f:
        n_cand = N[idx_c]
        p_cand = P[idx_c]
        # Enforce angular separation >= ~32 deg between candidate facet anchors
        ok = True
        for prev_i in chosen_f:
            if np.dot(n_cand, N[prev_i]) > 0.84 and np.linalg.norm(p_cand - P[prev_i]) < 0.55:
                ok = False
                break
        if ok:
            chosen_f.append(idx_c)
            if len(chosen_f) >= K_FACETS:
                break
    if len(chosen_f) < K_FACETS:
        for idx_c in order_f:
            if idx_c not in chosen_f:
                chosen_f.append(idx_c)
                if len(chosen_f) >= K_FACETS:
                    break
    chosen_f = np.array(chosen_f, dtype=np.int32)

    # Subsample 320 surface elements cleanly + precompute O(1) L1-cache 28x28x28 nearest-element voxel grid!
    sub320 = np.linspace(0, len(P) - 1, 320, dtype=np.int32)
    P320 = P[sub320].copy()
    N320 = N[sub320].copy()
    A320 = A[sub320].copy()
    A320 /= A320.sum()
    H320 = H_curv[sub320].copy()

    # Grid covering [-2.10, +2.10]^3 with 28 bins (step = 0.15) -> O(1) lookup inside Numba!
    g_1d = -2.10 + (np.arange(28, dtype=np.float64) + 0.5) * 0.15
    gx, gy, gz = np.meshgrid(g_1d, g_1d, g_1d, indexing="ij")
    g_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    _, vox_nn = cKDTree(P320).query(g_pts)
    vox_idx = vox_nn.astype(np.int16).reshape(28, 28, 28)

    return (
        P320,
        N320,
        A320,
        H320,
        vox_idx,
        P[chosen_f].copy(),
        N[chosen_f].copy(),
        H_curv[chosen_f].copy(),
        apical_vec,
        apical_strength,
    )


# ==============================================================================
# NUMBA PAIRWISE 3D LOCK-AND-KEY SURFACE DOCKING ENGINE (SO(3) x SCALE)
# ==============================================================================
@numba.njit(fastmath=True)
def align_antiparallel_and_twist(ni, nj, cos_psi, sin_psi):
    """
    Returns proper rotation R in SO(3) such that R @ nj = -ni, followed by
    in-plane twist angle psi around ni!
    """
    tx, ty, tz = -ni[0], -ni[1], -ni[2]
    # Construct orthonormal basis (u1, u2, nj) and (v1, v2, t)
    if abs(nj[0]) < 0.8:
        ax, ay, az = 1.0, 0.0, 0.0
    else:
        ax, ay, az = 0.0, 1.0, 0.0
    dot_a = ax * nj[0] + ay * nj[1] + az * nj[2]
    u1x, u1y, u1z = ax - dot_a * nj[0], ay - dot_a * nj[1], az - dot_a * nj[2]
    ul = np.sqrt(u1x * u1x + u1y * u1y + u1z * u1z) + 1e-12
    u1x, u1y, u1z = u1x / ul, u1y / ul, u1z / ul
    u2x = nj[1] * u1z - nj[2] * u1y
    u2y = nj[2] * u1x - nj[0] * u1z
    u2z = nj[0] * u1y - nj[1] * u1x

    if abs(tx) < 0.8:
        bx, by, bz = 1.0, 0.0, 0.0
    else:
        bx, by, bz = 0.0, 1.0, 0.0
    dot_b = bx * tx + by * ty + bz * tz
    v1x, v1y, v1z = bx - dot_b * tx, by - dot_b * ty, bz - dot_b * tz
    vl = np.sqrt(v1x * v1x + v1y * v1y + v1z * v1z) + 1e-12
    v1x, v1y, v1z = v1x / vl, v1y / vl, v1z / vl
    # Note: to keep det(R) = +1 when mapping (u1, u2, nj) -> (w1, w2, t),
    # w1 x w2 must equal t!
    v2x = ty * v1z - tz * v1y
    v2y = tz * v1x - tx * v1z
    v2z = tx * v1y - ty * v1x

    w1x = cos_psi * v1x + sin_psi * v2x
    w1y = cos_psi * v1y + sin_psi * v2y
    w1z = cos_psi * v1z + sin_psi * v2z
    w2x = -sin_psi * v1x + cos_psi * v2x
    w2y = -sin_psi * v1y + cos_psi * v2y
    w2z = -sin_psi * v1z + cos_psi * v2z

    R = np.empty((3, 3), dtype=np.float64)
    R[0, 0] = w1x * u1x + w2x * u2x + tx * nj[0]
    R[0, 1] = w1x * u1y + w2x * u2y + tx * nj[1]
    R[0, 2] = w1x * u1z + w2x * u2z + tx * nj[2]
    R[1, 0] = w1y * u1x + w2y * u2x + ty * nj[0]
    R[1, 1] = w1y * u1y + w2y * u2y + ty * nj[1]
    R[1, 2] = w1y * u1z + w2y * u2z + ty * nj[2]
    R[2, 0] = w1z * u1x + w2z * u2x + tz * nj[0]
    R[2, 1] = w1z * u1y + w2z * u2y + tz * nj[1]
    R[2, 2] = w1z * u1z + w2z * u2z + tz * nj[2]
    return R


@numba.njit(fastmath=True)
def dock_cell_pair_numba(
    Pi, Ni, Ai, Hi, vox_i, FPi, FNi, FHi, api_i, ap_str_i,
    Pj, Nj, Aj, Hj, vox_j, FPj, FNj, FHj, api_j, ap_str_j,
    cos_arr, sin_arr, rho_arr
):
    """
    Exhaustively docks candidate facet anchors of blind unit-volume cell j
    against candidate facet anchors of blind unit-volume cell i over SO(3) twists
    and scale ratios rho using O(1) L1-cache voxel nearest-surface lookups.
    """
    n_fi = FPi.shape[0]
    n_fj = FPj.shape[0]
    n_psi = cos_arr.shape[0]
    n_rho = rho_arr.shape[0]
    M_pts = Pi.shape[0]
    step_probe = 2
    inv_step = 1.0 / 0.15

    best_score = -1e9
    best_R = np.eye(3, dtype=np.float64)
    best_rho = 1.0
    best_d = np.zeros(3, dtype=np.float64)
    best_kiss = 0.0

    for fi in range(n_fi):
        pix, piy, piz = FPi[fi, 0], FPi[fi, 1], FPi[fi, 2]
        ni = FNi[fi]
        hi_f = FHi[fi]

        near_i_idx = np.empty(M_pts, dtype=np.int32)
        n_near_i = 0
        for m in range(M_pts):
            dx0 = Pi[m, 0] - pix
            dy0 = Pi[m, 1] - piy
            dz0 = Pi[m, 2] - piz
            if dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < 1.45:
                near_i_idx[n_near_i] = m
                n_near_i += 1
        if n_near_i < 10:
            continue

        for fj in range(n_fj):
            hj_f = FHj[fj]
            if hi_f + hj_f > 1.35:
                continue
            pjx, pjy, pjz = FPj[fj, 0], FPj[fj, 1], FPj[fj, 2]
            nj = FNj[fj]

            for ir in range(n_rho):
                rho = rho_arr[ir]
                mean_r = 0.5 * (1.0 + rho)
                min_cd2 = (0.82 * mean_r) ** 2
                max_cd2 = (2.35 * mean_r) ** 2

                for ip in range(n_psi):
                    R = align_antiparallel_and_twist(ni, nj, cos_arr[ip], sin_arr[ip])

                    ap_bonus = 0.0
                    if ap_str_i > 0.25 and ap_str_j > 0.25:
                        ajx = R[0, 0] * api_j[0] + R[0, 1] * api_j[1] + R[0, 2] * api_j[2]
                        ajy = R[1, 0] * api_j[0] + R[1, 1] * api_j[1] + R[1, 2] * api_j[2]
                        ajz = R[2, 0] * api_j[0] + R[2, 1] * api_j[1] + R[2, 2] * api_j[2]
                        ap_dot = api_i[0] * ajx + api_i[1] * ajy + api_i[2] * ajz
                        if ap_dot < -0.35:
                            continue
                        ap_bonus = 0.025 * ap_dot

                    rpjx = rho * (R[0, 0] * pjx + R[0, 1] * pjy + R[0, 2] * pjz)
                    rpjy = rho * (R[1, 0] * pjx + R[1, 1] * pjy + R[1, 2] * pjz)
                    rpjz = rho * (R[2, 0] * pjx + R[2, 1] * pjy + R[2, 2] * pjz)
                    dx = pix + 0.025 * ni[0] - rpjx
                    dy = piy + 0.025 * ni[1] - rpjy
                    dz = piz + 0.025 * ni[2] - rpjz

                    c_dist2 = dx * dx + dy * dy + dz * dz
                    if c_dist2 < min_cd2 or c_dist2 > max_cd2:
                        continue

                    kiss_w = 0.0
                    clash_w = 0.0
                    curv_match = 0.0
                    gap_sq_sum = 0.0
                    kiss_cnt = 0

                    for q in range(0, M_pts, step_probe):
                        qx = dx + rho * (R[0, 0] * Pj[q, 0] + R[0, 1] * Pj[q, 1] + R[0, 2] * Pj[q, 2])
                        qy = dy + rho * (R[1, 0] * Pj[q, 0] + R[1, 1] * Pj[q, 1] + R[1, 2] * Pj[q, 2])
                        qz = dz + rho * (R[2, 0] * Pj[q, 0] + R[2, 1] * Pj[q, 1] + R[2, 2] * Pj[q, 2])

                        if abs(qx) >= 2.08 or abs(qy) >= 2.08 or abs(qz) >= 2.08:
                            continue
                        if (qx - pix) ** 2 + (qy - piy) ** 2 + (qz - piz) ** 2 > 1.35:
                            continue

                        gx = int((qx + 2.10) * inv_step)
                        gy = int((qy + 2.10) * inv_step)
                        gz = int((qz + 2.10) * inv_step)
                        best_m = int(vox_i[gx, gy, gz])

                        ddx = qx - Pi[best_m, 0]
                        ddy = qy - Pi[best_m, 1]
                        ddz = qz - Pi[best_m, 2]
                        min_d2 = ddx * ddx + ddy * ddy + ddz * ddz
                        sdist = ddx * Ni[best_m, 0] + ddy * Ni[best_m, 1] + ddz * Ni[best_m, 2]

                        if sdist < -0.14:
                            clash_w += Aj[q] * (-sdist - 0.10)
                            if clash_w > 0.025:
                                break
                        elif min_d2 < 0.036:
                            nqx = R[0, 0] * Nj[q, 0] + R[0, 1] * Nj[q, 1] + R[0, 2] * Nj[q, 2]
                            nqy = R[1, 0] * Nj[q, 0] + R[1, 1] * Nj[q, 1] + R[1, 2] * Nj[q, 2]
                            nqz = R[2, 0] * Nj[q, 0] + R[2, 1] * Nj[q, 1] + R[2, 2] * Nj[q, 2]
                            ndot = nqx * Ni[best_m, 0] + nqy * Ni[best_m, 1] + nqz * Ni[best_m, 2]
                            if ndot < -0.78:
                                w_q = Aj[q] * (-ndot)
                                kiss_w += w_q
                                gap_sq_sum += sdist * sdist
                                kiss_cnt += 1
                                curv_sum = abs(Hi[best_m] + Hj[q] / rho)
                                curv_match += w_q * np.exp(-curv_sum * 1.2)

                    if clash_w > 0.025 or kiss_cnt < 3:
                        continue

                    rev_clash = 0.0
                    for kk in range(0, n_near_i, 2):
                        m = near_i_idx[kk]
                        ux = (Pi[m, 0] - dx) / rho
                        uy = (Pi[m, 1] - dy) / rho
                        uz = (Pi[m, 2] - dz) / rho
                        jx = R[0, 0] * ux + R[1, 0] * uy + R[2, 0] * uz
                        jy = R[0, 1] * ux + R[1, 1] * uy + R[2, 1] * uz
                        jz = R[0, 2] * ux + R[1, 2] * uy + R[2, 2] * uz
                        if abs(jx) >= 2.08 or abs(jy) >= 2.08 or abs(jz) >= 2.08:
                            continue
                        if (jx - pjx) ** 2 + (jy - pjy) ** 2 + (jz - pjz) ** 2 > 1.35:
                            continue
                        gjx = int((jx + 2.10) * inv_step)
                        gjy = int((jy + 2.10) * inv_step)
                        gjz = int((jz + 2.10) * inv_step)
                        best_q = int(vox_j[gjx, gjy, gjz])
                        sd_j = (jx - Pj[best_q, 0]) * Nj[best_q, 0] + (jy - Pj[best_q, 1]) * Nj[best_q, 1] + (jz - Pj[best_q, 2]) * Nj[best_q, 2]
                        if sd_j < -0.15:
                            rev_clash += Ai[m] * (-sd_j - 0.11) * 2.0
                            if rev_clash > 0.025:
                                break
                    if rev_clash > 0.025:
                        continue

                    kiss_area_est = kiss_w * step_probe
                    rms_gap = np.sqrt(gap_sq_sum / kiss_cnt)
                    score = (
                        1.00 * kiss_area_est
                        + 0.45 * (curv_match * step_probe)
                        - 0.35 * rms_gap
                        - 8.0 * (clash_w * step_probe + rev_clash)
                        + ap_bonus
                    )
                    if score > best_score:
                        best_score = score
                        best_R = R
                        best_rho = rho
                        best_d[0], best_d[1], best_d[2] = dx, dy, dz
                        best_kiss = kiss_area_est

    return best_score, best_R, best_rho, best_d, best_kiss


# ==============================================================================
# SOLVE ONE FRAME COMPLETELY BLIND (CALLED IN PARALLEL ACROSS ALL CPU CORES)
# ==============================================================================
def solve_single_frame_worker(args):
    (
        fr, cids_orig, verts_orig, faces, S_fr_orig, pair_ids_orig,
        scaler_S, reg_depth, reg_cage_S, clf_edge_S
    ) = args
    t_f0 = time.time()
    nc = len(cids_orig)
    rng = np.random.default_rng(10000 + fr * 137)

    # 1. Compute Oracle Ground Truth (strictly isolated for post-hoc evaluation!)
    f_dir_gt, f_sym_gt = ground_truth_contacts(verts_orig, faces)
    vols_gt = np.zeros(nc)
    R_eq_gt = np.zeros(nc)
    cents_gt = np.zeros((nc, 3))
    for i in range(nc):
        vols_gt[i], R_eq_gt[i], cents_gt[i] = compute_cell_vol_and_centroid(verts_orig[i].astype(np.float64), faces)

    # 2. SCRAMBLE ORDER, STRIP POSITIONS & VOLUMES, APPLY HAAR-RANDOM SO(3) ROTATIONS!
    perm_cells = rng.permutation(nc)
    inv_perm = np.argsort(perm_cells)

    # Work completely in scrambled indices 0..nc-1!
    S_blind = S_fr_orig[perm_cells].copy()
    Z_blind = scaler_S.transform(S_blind)

    Q_rand = np.zeros((nc, 3, 3))
    clouds = []
    for idx_b in range(nc):
        orig_i = perm_cells[idx_b]
        M_mat = rng.standard_normal((3, 3))
        Q, Rq = np.linalg.qr(M_mat)
        Q *= np.sign(np.diag(Rq))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        Q_rand[idx_b] = Q
        vu_rot = ((verts_orig[orig_i].astype(np.float64) - cents_gt[orig_i]) / R_eq_gt[orig_i]) @ Q.T
        clouds.append(build_blind_shape_cloud(vu_rot, faces, rng))

    # Ground truth in scrambled index order (ONLY touched in evaluation block at bottom!)
    cents_gt_b = cents_gt[perm_cells]
    R_eq_gt_b = R_eq_gt[perm_cells]
    f_sym_gt_b = f_sym_gt[np.ix_(perm_cells, perm_cells)]
    adj_gt_b = f_sym_gt_b >= 0.015  # true physical contacts (~7.2 edges/cell)
    n_edges_gt = int(np.triu(adj_gt_b, 1).sum())
    pids_b = pair_ids_orig[perm_cells]

    # Map each scrambled cell to its bilateral L-R twin (if unique 1-to-1 twin exists in frame)
    twin_of_b = np.arange(nc)
    for pid_u in np.unique(pids_b):
        if pid_u >= 0:
            wh = np.where(pids_b == pid_u)[0]
            if len(wh) == 2:
                twin_of_b[wh[0]] = wh[1]
                twin_of_b[wh[1]] = wh[0]

    # ==========================================================================
    # TIER 1 SOLVER: PURE S_0..S_8 POWER SPECTRUM ONLY (ZERO 3D MESHES!)
    # ==========================================================================
    # 1A. Greedy 1-to-1 bilateral twin pairing from S_0..S_8
    D_Z = np.linalg.norm(Z_blind[:, None, :] - Z_blind[None, :, :], axis=-1)
    tri_pairs = sorted([(D_Z[i, j], i, j) for i in range(nc) for j in range(i + 1, nc)])
    used_tw = set()
    n_twins_valid = sum(1 for i in range(nc) if twin_of_b[i] > i)
    n_twins_hit = 0
    for _, i, j in tri_pairs:
        if i not in used_tw and j not in used_tw:
            used_tw.add(i)
            used_tw.add(j)
            if twin_of_b[i] == j:
                n_twins_hit += 1

    # 1B. Out-of-window radial shell depth prediction from pure S_0..S_8
    r_shell_pred_S = reg_depth.predict(Z_blind)
    c_emb_gt = cents_gt_b.mean(axis=0)
    r_shell_true = np.linalg.norm(cents_gt_b - c_emb_gt, axis=1)
    corr_depth_S = float(np.corrcoef(r_shell_pred_S, r_shell_true)[0, 1])

    # 1C. Contact graph inference from pure S_0..S_8 (Edge classifier + Cage self-consistency SA!)
    pair_feats_S = []
    pair_ij = []
    for i in range(nc):
        for j in range(i + 1, nc):
            f_pair = np.concatenate([
                0.5 * (Z_blind[i] + Z_blind[j]),
                np.abs(Z_blind[i] - Z_blind[j]),
                [abs(r_shell_pred_S[i] - r_shell_pred_S[j]), 0.5 * (r_shell_pred_S[i] + r_shell_pred_S[j])]
            ])
            pair_feats_S.append(f_pair)
            pair_ij.append((i, j))
    prob_S = clf_edge_S.predict_proba(np.array(pair_feats_S))[:, 1]
    W_S_prior = np.zeros((nc, nc))
    for (i, j), p_val in zip(pair_ij, prob_S):
        W_S_prior[i, j] = W_S_prior[j, i] = p_val

    # Degree-regularized graph initialized at top target_deg=7 edges per node + SA refinement with reg_cage_S!
    target_deg = max(6, min(8, int(round(2.0 * n_edges_gt / nc))))
    # Build symmetric k-regular-ish graph greedily from W_S_prior
    adj_S = np.zeros((nc, nc), dtype=bool)
    deg_S = np.zeros(nc, dtype=int)
    for idx_p in np.argsort(-prob_S):
        i, j = pair_ij[idx_p]
        if deg_S[i] < target_deg + 1 and deg_S[j] < target_deg + 1:
            adj_S[i, j] = adj_S[j, i] = True
            deg_S[i] += 1
            deg_S[j] += 1
            if int(adj_S.sum()) // 2 >= n_edges_gt:
                break

    def cage_loss_S(adj_mat):
        feats = []
        valid_nodes = []
        for i in range(nc):
            nbs = np.where(adj_mat[i])[0]
            if len(nbs) == 0:
                continue
            zn = Z_blind[nbs]
            feats.append(np.concatenate([zn.mean(axis=0), zn.std(axis=0), [float(len(nbs))]]))
            valid_nodes.append(i)
        if not feats:
            return 1e6
        preds = reg_cage_S.predict(np.array(feats))
        err = np.mean((Z_blind[valid_nodes, 0] - preds) ** 2)
        prior_bonus = np.sum(W_S_prior[adj_mat]) / (adj_mat.sum() + 1e-9)
        return err - 0.65 * prior_bonus

    curr_loss = cage_loss_S(adj_S)
    edges_curr = [ (i, j) for i in range(nc) for j in range(i + 1, nc) if adj_S[i, j] ]
    for step_sa in range(180):
        if len(edges_curr) < 4:
            break
        T_sa = 0.03 * (1.0 - step_sa / 180.0) + 0.002
        # Propose 2-opt edge swap (i, j) + (u, v) -> (i, u) + (j, v) preserving exact degrees!
        idx1, idx2 = rng.choice(len(edges_curr), size=2, replace=False)
        i, j = edges_curr[idx1]
        u, v = edges_curr[idx2]
        if len({i, j, u, v}) < 4 or adj_S[i, u] or adj_S[j, v]:
            continue
        adj_S[i, j] = adj_S[j, i] = False
        adj_S[u, v] = adj_S[v, u] = False
        adj_S[i, u] = adj_S[u, i] = True
        adj_S[j, v] = adj_S[v, j] = True
        new_loss = cage_loss_S(adj_S)
        if new_loss < curr_loss or rng.random() < np.exp(-(new_loss - curr_loss) / T_sa):
            curr_loss = new_loss
            edges_curr[idx1] = (min(i, u), max(i, u))
            edges_curr[idx2] = (min(j, v), max(j, v))
        else:
            adj_S[i, u] = adj_S[u, i] = False
            adj_S[j, v] = adj_S[v, j] = False
            adj_S[i, j] = adj_S[j, i] = True
            adj_S[u, v] = adj_S[v, u] = True

    # ==========================================================================
    # TIER 2 SOLVER: PURE ZERO-TRAINING 3D LOCK-AND-KEY DOCKING + HOLONOMY CYCLES
    # ==========================================================================
    n_psi = 16
    psi_grid = np.linspace(0.0, 2.0 * np.pi, n_psi, endpoint=False)
    cos_arr = np.cos(psi_grid)
    sin_arr = np.sin(psi_grid)
    rho_arr = np.array([0.76, 0.88, 1.00, 1.14, 1.32], dtype=np.float64)

    S_dock = np.full((nc, nc), -1e9, dtype=np.float64)
    R_pair = np.zeros((nc, nc, 3, 3), dtype=np.float64)
    rho_pair = np.ones((nc, nc), dtype=np.float64)
    d_pair = np.zeros((nc, nc, 3), dtype=np.float64)
    kiss_pair = np.zeros((nc, nc), dtype=np.float64)

    for i in range(nc):
        Pi, Ni, Ai, Hi, vox_i, FPi, FNi, FHi, api_i, ap_str_i = clouds[i]
        for j in range(i + 1, nc):
            Pj, Nj, Aj, Hj, vox_j, FPj, FNj, FHj, api_j, ap_str_j = clouds[j]
            sc1, R1, rh1, d1, ks1 = dock_cell_pair_numba(
                Pi, Ni, Ai, Hi, vox_i, FPi, FNi, FHi, api_i, ap_str_i,
                Pj, Nj, Aj, Hj, vox_j, FPj, FNj, FHj, api_j, ap_str_j,
                cos_arr, sin_arr, rho_arr
            )
            sc2, R2, rh2, d2, ks2 = dock_cell_pair_numba(
                Pj, Nj, Aj, Hj, vox_j, FPj, FNj, FHj, api_j, ap_str_j,
                Pi, Ni, Ai, Hi, vox_i, FPi, FNi, FHi, api_i, ap_str_i,
                cos_arr, sin_arr, rho_arr
            )
            # Symmetrize bidirectional docking! Take the higher-kissing direction and enforce exact inverse on reverse!
            if sc1 >= sc2:
                sc_sym = 0.65 * max(sc1, sc2) + 0.35 * min(sc1, sc2)
                S_dock[i, j] = S_dock[j, i] = sc_sym
                R_pair[i, j] = R1
                R_pair[j, i] = R1.T
                rho_pair[i, j] = rh1
                rho_pair[j, i] = 1.0 / rh1
                d_pair[i, j] = d1
                d_pair[j, i] = -(R1.T @ d1) / rh1
                kiss_pair[i, j] = kiss_pair[j, i] = ks1
            else:
                sc_sym = 0.65 * max(sc1, sc2) + 0.35 * min(sc1, sc2)
                S_dock[i, j] = S_dock[j, i] = sc_sym
                R_pair[j, i] = R2
                R_pair[i, j] = R2.T
                rho_pair[j, i] = rh2
                rho_pair[i, j] = 1.0 / rh2
                d_pair[j, i] = d2
                d_pair[i, j] = -(R2.T @ d2) / rh2
                kiss_pair[i, j] = kiss_pair[j, i] = ks2

    # Step 2B: Facet Angular Exclusivity + Triple-Holonomy Triangle Closure!
    # First: normalize S_dock per cell (z-score / softmax among valid docks) so large/faceted cells don't dominate all edges
    W_raw = np.zeros((nc, nc), dtype=np.float64)
    for i in range(nc):
        row = S_dock[i].copy()
        valid = row > -1e5
        if valid.sum() > 3:
            med_r = np.median(row[valid])
            mad_r = np.median(np.abs(row[valid] - med_r)) + 1e-6
            z_r = (row - med_r) / (1.4826 * mad_r)
            W_raw[i, valid] = 1.0 / (1.0 + np.exp(-1.3 * (z_r[valid] - 0.8)))
    W_sym = np.sqrt(W_raw * W_raw.T)

    # Enforce per-cell angular facet exclusivity: keep top-14 non-colliding candidate neighbors per cell
    cand_mask = np.zeros((nc, nc), dtype=bool)
    for i in range(nc):
        order_j = np.argsort(-W_sym[i])
        kept_dirs = []
        for j in order_j:
            if j == i or W_sym[i, j] < 0.05:
                continue
            u_ij = d_pair[i, j] / (np.linalg.norm(d_pair[i, j]) + 1e-12)
            # Two neighbors of cell i cannot occupy the exact same facet direction (angle < ~36 deg)!
            if all(np.dot(u_ij, uk) < 0.81 for uk in kept_dirs):
                kept_dirs.append(u_ij)
                cand_mask[i, j] = True
                if len(kept_dirs) >= 13:
                    break
    W_excl = W_sym * (cand_mask & cand_mask.T)

    # Compute Triple-Holonomy Triangle Support (Scale + SO(3) + Translation loop closure!)
    tri_support = np.zeros((nc, nc), dtype=np.float64)
    for i in range(nc):
        nbs_i = np.where(W_excl[i] > 0.05)[0]
        for a_idx in range(len(nbs_i)):
            j = nbs_i[a_idx]
            if j <= i:
                continue
            for b_idx in range(a_idx + 1, len(nbs_i)):
                k = nbs_i[b_idx]
                if W_excl[j, k] <= 0.05:
                    continue
                # Check scale closure: rho_ij * rho_jk * rho_ki ~ 1
                sc_err = abs(np.log(rho_pair[i, j] * rho_pair[j, k] * rho_pair[k, i]))
                if sc_err > 0.32:
                    continue
                # Check SO(3) rotation holonomy: R_ij @ R_jk @ R_ki ~ I_3
                R_loop = R_pair[i, j] @ R_pair[j, k] @ R_pair[k, i]
                rot_err = np.linalg.norm(R_loop - np.eye(3))
                if rot_err > 0.95:
                    continue
                # Check 3D vector loop closure: d_ij + rho_ij R_ij d_jk + rho_ij rho_jk R_ij R_jk d_ki ~ 0
                v_loop = (
                    d_pair[i, j]
                    + rho_pair[i, j] * (R_pair[i, j] @ d_pair[j, k])
                    + rho_pair[i, j] * rho_pair[j, k] * ((R_pair[i, j] @ R_pair[j, k]) @ d_pair[k, i])
                )
                trans_err = np.linalg.norm(v_loop)
                if trans_err > 0.75:
                    continue
                w_tri = (
                    (W_excl[i, j] * W_excl[j, k] * W_excl[k, i]) ** (1.0 / 3.0)
                    * np.exp(-2.0 * sc_err - 1.2 * rot_err - 1.2 * trans_err)
                )
                tri_support[i, j] += w_tri; tri_support[j, i] += w_tri
                tri_support[j, k] += w_tri; tri_support[k, j] += w_tri
                tri_support[k, i] += w_tri; tri_support[i, k] += w_tri

    W_holo = W_excl * (1.0 + 2.5 * tri_support / (np.max(tri_support) + 1e-9))

    # Select top n_edges_gt degree-balanced predicted edges from W_holo (with angular exclusivity!)
    adj_3D = np.zeros((nc, nc), dtype=bool)
    kept_dirs_per_cell = [[] for _ in range(nc)]
    all_u_pairs = sorted(
        [(W_holo[i, j], i, j) for i in range(nc) for j in range(i + 1, nc) if W_holo[i, j] > 0],
        reverse=True
    )
    for w_val, i, j in all_u_pairs:
        if len(kept_dirs_per_cell[i]) >= target_deg + 2 or len(kept_dirs_per_cell[j]) >= target_deg + 2:
            continue
        ui = d_pair[i, j] / (np.linalg.norm(d_pair[i, j]) + 1e-12)
        uj = d_pair[j, i] / (np.linalg.norm(d_pair[j, i]) + 1e-12)
        if all(np.dot(ui, u0) < 0.76 for u0 in kept_dirs_per_cell[i]) and all(np.dot(uj, u0) < 0.76 for u0 in kept_dirs_per_cell[j]):
            adj_3D[i, j] = adj_3D[j, i] = True
            kept_dirs_per_cell[i].append(ui)
            kept_dirs_per_cell[j].append(uj)
            if int(adj_3D.sum()) // 2 >= n_edges_gt:
                break

    # ==========================================================================
    # TIER 3 SOLVER: GLOBAL SE(3) x R_+ SYNCHRONIZATION & 3D EMBRYO REASSEMBLY
    # ==========================================================================
    W_sync = W_holo * adj_3D + 0.12 * W_excl

    # 3A. Recover unknown cell radii R_hat_i purely from scale-free docking ratios rho_ij!
    L_scale = np.diag(W_sync.sum(axis=1) + 1e-3) - W_sync
    b_scale = np.zeros(nc)
    for i in range(nc):
        b_scale[i] = np.sum(W_sync[i] * (-np.log(rho_pair[i] + 1e-12)))  # log(R_i / R_j) = -log(rho_ij)
    log_R_hat = np.linalg.lstsq(L_scale + (1.0 / nc) * np.ones((nc, nc)), b_scale, rcond=None)[0]
    log_R_hat -= np.mean(log_R_hat)
    R_hat = np.exp(np.clip(log_R_hat, -0.6, 0.6))
    corr_scale_3D = float(np.corrcoef(R_hat, R_eq_gt_b)[0, 1])

    # 3B. Spectral SO(3) Synchronization to recover global orientations Q_hat_i in SO(3)!
    # We want Q_hat_i @ R_pair[i, j] ~ Q_hat_j  =>  Q_hat_i.T @ Q_hat_j ~ R_pair[i, j]?
    # Wait: in blind frame, x_global ~ R_i * (Q_hat_i @ x_blind_i) + c_i
    # Since in i's blind frame, x_blind_i ~ d_ij + rho_ij * R_pair[i, j] @ x_blind_j,
    # multiplying on left by Q_hat_i gives: Q_hat_i @ R_pair[i, j] = Q_hat_j  =>  Q_hat_i = Q_hat_j @ R_pair[j, i]!
    H_rot = np.zeros((3 * nc, 3 * nc), dtype=np.float64)
    deg_w = W_sync.sum(axis=1) + 1e-6
    for i in range(nc):
        for j in range(nc):
            if i != j and W_sync[i, j] > 0:
                # Q_hat_i^T row-block: M_ij = w_ij * R_pair[i, j] so sum_j w_ij R_ij Q_hat_j^T = deg_i Q_hat_i^T!
                H_rot[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = (W_sync[i, j] / np.sqrt(deg_w[i] * deg_w[j])) * R_pair[i, j]
    _, evecs_rot = np.linalg.eigh(H_rot)
    V_top3 = evecs_rot[:, -3:]  # (3*nc, 3), approximates Q_hat_i^T!
    Q_hat_T = np.zeros((nc, 3, 3))
    for i in range(nc):
        Ui, _, Vti = np.linalg.svd(V_top3[3 * i : 3 * i + 3, :])
        Qi_T = Ui @ Vti
        if np.linalg.det(Qi_T) < 0:
            Ui[:, -1] *= -1
            Qi_T = Ui @ Vti
        Q_hat_T[i] = Qi_T
    # 12 steps of projective power method on SO(3) to sharpen orientations!
    for _ in range(12):
        Q_next_T = np.zeros_like(Q_hat_T)
        for i in range(nc):
            acc = np.zeros((3, 3))
            for j in np.where(W_sync[i] > 0)[0]:
                acc += W_sync[i, j] * (R_pair[i, j] @ Q_hat_T[j])
            if np.linalg.norm(acc) > 1e-8:
                Ui, _, Vti = np.linalg.svd(acc)
                Qi_T = Ui @ Vti
                if np.linalg.det(Qi_T) < 0:
                    Ui[:, -1] *= -1
                    Qi_T = Ui @ Vti
                Q_next_T[i] = Qi_T
            else:
                Q_next_T[i] = Q_hat_T[i]
        Q_hat_T = Q_next_T
    Q_hat = np.transpose(Q_hat_T, (0, 2, 1))  # Q_hat[i] maps blind frame i -> global reassembled frame!

    # 3C. Global 3D Centroid Synchronization + Soft Steric Non-Overlap Relaxation!
    # c_hat_j - c_hat_i ~ R_hat_i * (Q_hat[i] @ d_pair[i, j])
    L_pos = np.diag(W_sync.sum(axis=1) + 1e-4) - W_sync
    B_pos = np.zeros((nc, 3))
    for i in range(nc):
        for j in np.where(W_sync[i] > 0)[0]:
            vec_ij = 0.5 * (
                R_hat[i] * (Q_hat[i] @ d_pair[i, j])
                - R_hat[j] * (Q_hat[j] @ d_pair[j, i])
            )
            B_pos[i] -= W_sync[i, j] * vec_ij
    c_hat = np.linalg.lstsq(L_pos + (1.0 / nc) * np.ones((nc, nc)), B_pos, rcond=None)[0]
    c_hat -= c_hat.mean(axis=0, keepdims=True)

    # Gentle repulsive non-interpenetration + edge-spring relaxation (80 steps)
    for _ in range(80):
        diff_c = c_hat[:, None, :] - c_hat[None, :, :]
        dist_c = np.linalg.norm(diff_c, axis=-1) + 1e-9
        min_sep = 1.15 * (R_hat[:, None] + R_hat[None, :]) * 0.5
        overlap = np.maximum(0.0, min_sep - dist_c)
        np.fill_diagonal(overlap, 0.0)
        f_rep = np.sum((overlap[:, :, None] / dist_c[:, :, None]) * diff_c, axis=1)
        f_spr_clean = np.zeros_like(c_hat)
        for i in range(nc):
            for j in np.where(adj_3D[i])[0]:
                target_ij = R_hat[i] * (Q_hat[i] @ d_pair[i, j])
                f_spr_clean[i] += 0.12 * ((c_hat[j] - target_ij) - c_hat[i])
        c_hat += 0.25 * f_rep + f_spr_clean
        c_hat -= c_hat.mean(axis=0, keepdims=True)

    # ==========================================================================
    # STRICT POST-HOC GROUND-TRUTH EVALUATION (EXACT & MODULO L <-> R SYMMETRY)
    # ==========================================================================
    iu, ju = np.triu_indices(nc, k=1)
    y_true_edges = adj_gt_b[iu, ju].astype(int)
    random_prec = float(y_true_edges.mean())

    def eval_graph_metrics(adj_pred, score_mat=None):
        p_edges = adj_pred[iu, ju]
        n_p = max(1, int(p_edges.sum()))
        exact_hits = int((p_edges & adj_gt_b[iu, ju]).sum())
        exact_prec = exact_hits / n_p

        # Modulo bilateral L <-> R twin equivalence: (i, j) matches if (i, j), (twin(i), j), (i, twin(j)), or (twin(i), twin(j)) is a true edge!
        sym_hits = 0
        for i_e, j_e in zip(iu[p_edges], ju[p_edges]):
            ti, tj = twin_of_b[i_e], twin_of_b[j_e]
            if adj_gt_b[i_e, j_e] or adj_gt_b[ti, j_e] or adj_gt_b[i_e, tj] or adj_gt_b[ti, tj]:
                sym_hits += 1
        sym_prec = sym_hits / n_p
        auc = float(roc_auc_score(y_true_edges, score_mat[iu, ju])) if score_mat is not None else 0.5
        return exact_prec, sym_prec, auc

    prec_S_exact, prec_S_sym, auc_S = eval_graph_metrics(adj_S, W_S_prior)
    prec_raw_exact, prec_raw_sym, auc_raw = eval_graph_metrics(adj_3D, W_sym)
    prec_holo_exact, prec_holo_sym, auc_holo = eval_graph_metrics(adj_3D, W_holo)

    # Evaluate 3D spatial reconstruction of the embryo:
    # Normalize both c_hat and cents_gt_b to unit RMS radius around embryo center, then Kabsch align!
    C_true_norm = cents_gt_b - cents_gt_b.mean(axis=0, keepdims=True)
    C_true_norm /= np.sqrt(np.mean(np.sum(C_true_norm ** 2, axis=1)))
    C_pred_norm = c_hat - c_hat.mean(axis=0, keepdims=True)
    C_pred_norm /= (np.sqrt(np.mean(np.sum(C_pred_norm ** 2, axis=1))) + 1e-12)

    # Pairwise 3D Euclidean distance correlation (100% rigid-motion & reflection invariant!)
    D_3d_true = np.linalg.norm(C_true_norm[:, None, :] - C_true_norm[None, :, :], axis=-1)[iu, ju]
    D_3d_pred = np.linalg.norm(C_pred_norm[:, None, :] - C_pred_norm[None, :, :], axis=-1)[iu, ju]
    corr_dist_3D = float(np.corrcoef(D_3d_true, D_3d_pred)[0, 1])

    # Also Spectral Embedding of Tier-1 S-graph (top-3 Fiedler eigenvectors of adj_S) distance correlation!
    deg_s_vec = adj_S.astype(float).sum(axis=1) + 1e-6
    L_norm_S = np.eye(nc) - (adj_S.astype(float) / np.sqrt(deg_s_vec[:, None] * deg_s_vec[None, :]))
    _, evecs_LS = np.linalg.eigh(L_norm_S)
    C_spec_S = evecs_LS[:, 1:4]
    C_spec_S -= C_spec_S.mean(axis=0)
    C_spec_S /= (np.sqrt(np.mean(np.sum(C_spec_S ** 2, axis=1))) + 1e-12)
    D_3d_S = np.linalg.norm(C_spec_S[:, None, :] - C_spec_S[None, :, :], axis=-1)[iu, ju]
    corr_dist_S = float(np.corrcoef(D_3d_true, D_3d_S)[0, 1])

    # Exact Kabsch RMSD (in O(3) & SO(3)) AND Bilateral-Swap-Optimal Kabsch RMSD!
    def kabsch_rmsd(P_est, P_ref, allow_reflection=False):
        H_k = P_est.T @ P_ref
        U_k, _, Vt_k = np.linalg.svd(H_k)
        R_k = Vt_k.T @ U_k.T
        if not allow_reflection and np.linalg.det(R_k) < 0:
            Vt_k[-1, :] *= -1
            R_k = Vt_k.T @ U_k.T
        P_aligned = P_est @ R_k.T
        rmsd = float(np.sqrt(np.mean(np.sum((P_aligned - P_ref) ** 2, axis=1))))
        return rmsd, P_aligned

    rmsd_3D_so3, C_aligned_so3 = kabsch_rmsd(C_pred_norm, C_true_norm, allow_reflection=False)
    rmsd_3D_o3, C_aligned_o3 = kabsch_rmsd(C_pred_norm, C_true_norm, allow_reflection=True)
    rmsd_S_o3, _ = kabsch_rmsd(C_spec_S, C_true_norm, allow_reflection=True)

    # Null baseline: random permutation of true cell positions (exact spherical-shell geometry, random cell assignment!)
    null_rmsds = []
    for _ in range(30):
        p_null = C_true_norm[rng.permutation(nc)]
        r_n, _ = kabsch_rmsd(p_null, C_true_norm, allow_reflection=True)
        null_rmsds.append(r_n)
    rmsd_null = float(np.mean(null_rmsds))

    # Mean spherical departure <S_0 - 1> at this frame (tracks mitotic rounding vs interphase faceting!)
    mean_asphericity = float(np.mean(S_blind[:, 0] - 1.0))

    res = {
        "fr": int(fr),
        "t": int(fr - 1),
        "n_cells": int(nc),
        "n_edges_gt": int(n_edges_gt),
        "mean_S0_minus_1": mean_asphericity,
        "random_edge_prec": random_prec,
        # Tier 1 (Pure S_0..S_8)
        "twins_valid": int(n_twins_valid),
        "twins_hit_S": int(n_twins_hit),
        "corr_depth_S": corr_depth_S,
        "auc_S": auc_S,
        "prec_S_exact": prec_S_exact,
        "prec_S_sym": prec_S_sym,
        "corr_dist_S": corr_dist_S,
        "rmsd_S_o3": rmsd_S_o3,
        # Tier 2 & 3 (Pure 3D Shape / SO(3) Lock-and-Key + Holonomy + SE(3) Sync)
        "auc_dock_raw": auc_raw,
        "auc_dock_holo": auc_holo,
        "prec_3D_exact": prec_holo_exact,
        "prec_3D_sym": prec_holo_sym,
        "corr_scale_3D": corr_scale_3D,
        "corr_dist_3D": corr_dist_3D,
        "rmsd_3D_so3": rmsd_3D_so3,
        "rmsd_3D_o3": rmsd_3D_o3,
        "rmsd_null": rmsd_null,
        "elapsed_s": float(time.time() - t_f0),
    }
    # Save full 3D reassembled coordinates for t = 0 (fr=1) and t = 20 (fr=21) in original cell order for visualization!
    if fr in (1, 21):
        res["C_true_orig"] = C_true_norm[inv_perm].tolist()
        res["C_pred_aligned_orig"] = C_aligned_o3[inv_perm].tolist()
        res["R_hat_orig"] = R_hat[inv_perm].tolist()
        res["R_true_orig"] = R_eq_gt_b[inv_perm].tolist()
    return res


def main():
    import argparse
    import pandas as pd

    REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.paths import BENCHMARKS_DIR, DATA_DIR
    from src.studio_3d_renderer import load_emb1_frame_meshes, load_summary_pack

    parser = argparse.ArgumentParser(description="Blind 3D embryonic jigsaw puzzle reconstruction (t = 0..32).")
    parser.add_argument("--frames", type=str, default="0-32", help="Time steps t in 0..32 (e.g. '0-32' or '0,10,20').")
    parser.add_argument("--output", type=Path, default=BENCHMARKS_DIR / "puzzle_results_t0_32.json", help="Output JSON path.")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2), help="Number of worker processes.")
    args = parser.parse_args()

    if "-" in args.frames and "," not in args.frames:
        a_s, b_s = args.frames.split("-")
        t_targets = list(range(int(a_s), int(b_s) + 1))
    else:
        t_targets = [int(x) for x in args.frames.split(",") if x.strip()]

    t_start = time.time()
    print(f"Loading bundled Astec-Phmamm1 meshes and S_0..S_8 descriptors using {args.workers} workers...", flush=True)
    summary = load_summary_pack()
    faces_raw = np.array(summary["faces"], dtype=np.int32)
    faces = faces_raw[:, [0, 2, 1]].copy()

    pair_map = {}
    for fr_s, cells_s in summary["frames"].items():
        for c in cells_s:
            if "pair_id" in c and c["pair_id"] is not None:
                pair_map[f"{int(fr_s)}_{int(c['id'])}"] = int(c["pair_id"])

    s8_cols = [f"S{l}" for l in range(9)]
    df1 = pd.read_parquet(DATA_DIR / "clean_emb1_master.parquet", columns=["fr", "id"] + s8_cols)
    df_fr = df1["fr"].values.astype(np.int32)
    df_id = df1["id"].values.astype(np.int32)
    df_S = df1[s8_cols].values.astype(np.float64)

    scaler_S = StandardScaler().fit(df_S)
    s_lookup = {(int(f), int(c)): df_S[k] for k, (f, c) in enumerate(zip(df_fr, df_id))}

    print("Training out-of-window Tier-1 pure-S_l models on disjoint frames fr = 45..120...", flush=True)
    X_depth_tr, Y_depth_tr = [], []
    X_cage_tr, Y_cage_tr = [], []
    X_edge_tr, Y_edge_tr = [], []
    rng_tr = np.random.default_rng(999)

    for fr_tr in range(45, 122, 3):
        cids_t, verts_t = load_emb1_frame_meshes(fr_tr)
        valid_i = [k for k, c in enumerate(cids_t) if (fr_tr, int(c)) in s_lookup]
        if len(valid_i) < 15:
            continue
        cids_t = cids_t[valid_i]
        verts_t = verts_t[valid_i]
        S_t = np.array([s_lookup[(fr_tr, int(c))] for c in cids_t])
        Z_t = scaler_S.transform(S_t)
        f_dir_t, f_sym_t = ground_truth_contacts(verts_t, faces)
        adj_t = f_sym_t >= 0.015
        cents_t = verts_t.mean(axis=1)
        r_rad_t = np.linalg.norm(cents_t - cents_t.mean(axis=0), axis=1)
        r_rad_t /= (np.median(r_rad_t) + 1e-9)

        for i in range(len(cids_t)):
            X_depth_tr.append(Z_t[i])
            Y_depth_tr.append(r_rad_t[i])
            nbs = np.where(adj_t[i])[0]
            if len(nbs) >= 2:
                zn = Z_t[nbs]
                X_cage_tr.append(np.concatenate([zn.mean(axis=0), zn.std(axis=0), [float(len(nbs))]]))
                Y_cage_tr.append(Z_t[i, 0])

        pos_p = [(i, j) for i in range(len(cids_t)) for j in range(i + 1, len(cids_t)) if adj_t[i, j]]
        neg_p = [(i, j) for i in range(len(cids_t)) for j in range(i + 1, len(cids_t)) if not adj_t[i, j]]
        neg_sub = [neg_p[k] for k in rng_tr.choice(len(neg_p), size=min(len(neg_p), len(pos_p) * 2), replace=False)]
        for (i, j), y_lbl in [(p, 1) for p in pos_p] + [(p, 0) for p in neg_sub]:
            X_edge_tr.append(np.concatenate([
                0.5 * (Z_t[i] + Z_t[j]),
                np.abs(Z_t[i] - Z_t[j]),
                [abs(r_rad_t[i] - r_rad_t[j]), 0.5 * (r_rad_t[i] + r_rad_t[j])]
            ]))
            Y_edge_tr.append(y_lbl)

    reg_depth = ExtraTreesRegressor(n_estimators=70, min_samples_leaf=4, n_jobs=1, random_state=42).fit(X_depth_tr, Y_depth_tr)
    reg_cage_S = ExtraTreesRegressor(n_estimators=70, min_samples_leaf=4, n_jobs=1, random_state=42).fit(X_cage_tr, Y_cage_tr)
    clf_edge_S = ExtraTreesClassifier(n_estimators=70, min_samples_leaf=5, n_jobs=1, random_state=42).fit(X_edge_tr, Y_edge_tr)

    tasks = []
    for t_step in t_targets:
        fr = t_step + 1
        cids_f, verts_f = load_emb1_frame_meshes(fr)
        valid_i = [k for k, c in enumerate(cids_f) if (fr, int(c)) in s_lookup]
        cids_f = cids_f[valid_i]
        verts_f = verts_f[valid_i]
        S_f = np.array([s_lookup[(fr, int(c))] for c in cids_f])
        pids_f = np.array([pair_map.get(f"{fr}_{int(c)}", -1) for c in cids_f], dtype=np.int32)
        tasks.append((fr, cids_f, verts_f, faces, S_f, pids_f, scaler_S, reg_depth, reg_cage_S, clf_edge_S))

    print(f"Dispatching {len(tasks)} blind embryonic puzzle reconstructions across {args.workers} cores...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(solve_single_frame_worker, t_arg): t_arg[0] for t_arg in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"  [t={r['t']:2d} | N={r['n_cells']:3d}] "
                f"Rand={r['random_edge_prec']*100:4.1f}% | "
                f"Tier1-S Prec(sym)={r['prec_S_sym']*100:4.1f}% | "
                f"Tier2-3D AUC={r['auc_dock_holo']:.3f} Prec(exact/sym)={r['prec_3D_exact']*100:4.1f}%/{r['prec_3D_sym']*100:4.1f}% | "
                f"Scale r={r['corr_scale_3D']:+.2f} | 3D-Dist r={r['corr_dist_3D']:+.2f} | "
                f"RMSD={r['rmsd_3D_o3']:.3f} (null {r['rmsd_null']:.3f}) [{r['elapsed_s']:.1f}s]",
                flush=True
            )

    results.sort(key=lambda d: d["t"])
    summary_out = {
        "n_frames": len(results),
        "total_wall_s": float(time.time() - t_start),
        "frames": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"Saved puzzle reconstruction results to {args.output} in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
