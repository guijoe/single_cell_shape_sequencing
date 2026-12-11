#!/usr/bin/env python3
"""
Figure 2: Volume-normalized spherical harmonic descriptors (S_0 .. S_8),
rotation invariance, bilateral homolog pairing, and alignment-free cross-embryo matching.

Generates figures/figure2.png and figures/figure2.pdf.
"""

import gc
import os
import sys
import time
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, ConnectionPatch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# PATHS & RENDERER IMPORTS
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR

from src.studio_3d_renderer import (
    StudioDataStore,
    rotation_matrix_ypr,
    compute_smooth_vertex_normals,
    rasterize_triangles_numba,
    shade_and_ssao_numba,
    make_studio_backdrop,
    composite_with_drop_shadow,
)

# ==============================================================================
# JOURNAL-GRADE TYPOGRAPHY & STYLING (IDENTICAL TO FIGURE 1)
# ==============================================================================
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.95,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.6,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 7.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_panel(ax, grid=True):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.95)
        ax.spines[sp].set_color("#0F172A")
    if grid:
        ax.grid(True, color="#EEF2F6", lw=0.55, zorder=0)
    else:
        ax.grid(False)


def add_panel_header(fig, x_in, y_top_in, letter, title, W_fig, H_fig):
    """Places crisp journal-style bold lowercase panel letter + uniform sans-serif title."""
    fig.text(
        (x_in - 0.02) / W_fig, (y_top_in + 0.11) / H_fig,
        letter, fontsize=13.2, fontweight="bold", color="#0F172A", va="bottom", ha="left"
    )
    fig.text(
        (x_in + 0.23) / W_fig, (y_top_in + 0.125) / H_fig,
        title, fontsize=9.7, fontweight="bold", color="#1E293B", va="bottom", ha="left"
    )


def real_ylm(l, m, th, ph):
    yc = sph_harm_y(l, abs(m), th, ph)
    if m < 0:
        return np.sqrt(2.0) * ((-1) ** m) * yc.imag
    elif m == 0:
        return yc.real
    else:
        return np.sqrt(2.0) * ((-1) ** m) * yc.real


def compute_volume_cancelled_S(verts_single, tris, lmax=20):
    """Computes pure volume-cancelled spherical harmonic descriptors S_0..S_{lmax}."""
    v_c = verts_single - verts_single.mean(axis=0)
    v0, v1, v2 = v_c[tris[:, 0]], v_c[tris[:, 1]], v_c[tris[:, 2]]
    tri_a = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    dA = np.zeros(len(verts_single), dtype=np.float64)
    for k in range(3):
        np.add.at(dA, tris[:, k], tri_a / 3.0)
    A = float(np.sum(dA))
    vol = float(np.abs(np.sum(v0 * np.cross(v1, v2))) / 6.0)
    R_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    r = np.linalg.norm(v_c, axis=-1) + 1e-12
    r_tilde = r / R_eq  # Volume cancelled out (equivolumetric unit sphere = 1)
    th = np.arccos(np.clip(v_c[:, 2] / r, -1.0, 1.0))
    ph = np.mod(np.arctan2(v_c[:, 1], v_c[:, 0]), 2.0 * np.pi)
    w = (4.0 * np.pi / A) * dA

    S_vec = np.zeros(lmax + 1, dtype=np.float64)
    for l in range(lmax + 1):
        Y_l = np.array([real_ylm(l, m, th, ph) for m in range(-l, l + 1)])
        f_lm = (r_tilde * w) @ Y_l.T
        recon_l = f_lm @ Y_l
        S_vec[l] = np.sum((recon_l ** 2) * dA) / A
    return S_vec


def greedy_one_to_one_pairs(D_mat, pids_arr, valid_pids_set):
    """
    Strictly coherent symmetric 1-to-1 pairing: sorts pairwise distances from
    smallest to largest and pairs unmatched cells into disjoint 2-cell pairs.
    Every detected twin pair is 1 pair = 2 cells.
    """
    n_c = len(D_mat)
    tri = [(float(D_mat[i, j]), i, j) for i in range(n_c) for j in range(i + 1, n_c)]
    tri.sort(key=lambda x: x[0])
    used = set()
    matched_true_pids = []
    for _, i, j in tri:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            if pids_arr[i] in valid_pids_set and pids_arr[i] == pids_arr[j]:
                matched_true_pids.append(int(pids_arr[i]))
    return matched_true_pids


# ==============================================================================
# 3D RENDERING HELPERS (VOLUME-NORMALIZED CELL AT t = 0 & HERO EMBRYO AT t = 0)
# ==============================================================================
def render_panel_b_t0_strip(vc_t0_cell, faces_out, sh_projectors):
    """
    Reconstructs volume-cancelled single-cell spherical harmonic build-up at t = 0:
    L_max = 0 (exact sphere) -> 1 -> 2 -> 4 -> 8 -> Full mesh (t = 0).
    """
    nf_c = len(faces_out)
    v0, v1, v2 = vc_t0_cell[faces_out[:, 0]], vc_t0_cell[faces_out[:, 1]], vc_t0_cell[faces_out[:, 2]]
    vol_cell = float(np.abs(np.sum(v0 * np.cross(v1, v2))) / 6.0)
    R_eq_cell = (3.0 * vol_cell / (4.0 * np.pi)) ** (1.0 / 3.0)

    # Cancel out volume so we work purely in dimensionless shape coordinates v_tilde = v / R_eq
    v_tilde = vc_t0_cell / R_eq_cell
    r_tilde = np.linalg.norm(v_tilde, axis=1, keepdims=True)
    u_orig = v_tilde / (r_tilde + 1e-12)

    # Construct equilateral 162-vertex unit icosphere u_ico so L_max = 0 has uniform geodesic triangles
    adj = [set() for _ in range(162)]
    for fa, fb, fc in faces_out:
        adj[fa].update([fb, fc])
        adj[fb].update([fa, fc])
        adj[fc].update([fa, fb])
    adj = [sorted(s) for s in adj]

    u_ico = u_orig.copy()
    for _ in range(250):
        u_nb = np.array([u_ico[nbs].mean(axis=0) for nbs in adj])
        u_ico = 0.5 * u_ico + 0.5 * u_nb
        u_ico /= np.linalg.norm(u_ico, axis=1, keepdims=True)
    U_k, _, Vt_k = np.linalg.svd(u_ico.T @ u_orig)
    R_kab = Vt_k.T @ U_k.T
    if np.linalg.det(R_kab) < 0:
        Vt_k[-1, :] *= -1
        R_kab = Vt_k.T @ U_k.T
    u_ico = u_ico @ R_kab.T

    sh_stages = [
        (0,    "$L_{\\max} = 0$", "Sphere",     "#3288BD"),
        (1,    "$L_{\\max} = 1$", "Dipole",     "#66C2A5"),
        (2,    "$L_{\\max} = 2$", "Quadrupole", "#ABDDA4"),
        (4,    "$L_{\\max} = 4$", "Degree 4",   "#FDAE61"),
        (8,    "$L_{\\max} = 8$", "Nyquist",    "#F46D43"),
        (None, "Full mesh",       "($t = 0$)",  "#D53E4F"),
    ]

    # Exact 300 px/in column dimensions matching ax_b's 6.48 x 3.00 in box (1944 x 900 px -> 1:1!)
    W_B_COL, H_B_COL = 322, 900
    H_B_CELL = 530
    PAD_TOP = 185
    PAD_BOT = H_B_COL - H_B_CELL - PAD_TOP
    SS_B = 3

    _, evecs_b = np.linalg.eigh(np.cov(v_tilde.T))
    if np.linalg.det(evecs_b) < 0:
        evecs_b[:, 0] *= -1
    R_b_view = (rotation_matrix_ypr(24.0, -16.0, -28.0) @ evecs_b.T).astype(np.float32)
    max_r_b = float(np.max(r_tilde)) * 1.07

    imgs_sh, badges_sh = [], []
    for L_deg, st_lbl, sub_txt, hex_b in sh_stages:
        if L_deg is None:
            v_st = v_tilde.copy()
        else:
            H_proj = sh_projectors[L_deg].astype(np.float64)
            r_rec = np.clip(H_proj @ r_tilde, 0.15, None)
            if L_deg == 0:
                v_st = u_ico * r_rec
            else:
                v_st = u_orig * r_rec
        badges_sh.append(f"{st_lbl}\n{sub_txt}")

        vv_b = (R_b_view @ v_st.astype(np.float32).T).T[None, :, :]
        nv_b = compute_smooth_vertex_normals(vv_b, faces_out)
        col_b = np.broadcast_to(np.array(mcolors.to_rgb(hex_b), dtype=np.float32), (1, 162, 3)).copy()
        H_hi, W_hi = H_B_CELL * SS_B, W_B_COL * SS_B
        sc_hi = (W_hi * 0.435) / max_r_b
        scr_b = np.empty_like(vv_b)
        scr_b[:, :, 0] = W_hi * 0.5 + vv_b[:, :, 0] * sc_hi
        scr_b[:, :, 1] = H_hi * 0.5 - vv_b[:, :, 1] * sc_hi
        scr_b[:, :, 2] = vv_b[:, :, 2] * sc_hi

        z_b, n_b, c_b, id_b, ed_b, wf_b = rasterize_triangles_numba(
            scr_b[:, faces_out, :].reshape(nf_c, 3, 3),
            nv_b[:, faces_out, :].reshape(nf_c, 3, 3),
            col_b[:, faces_out, :].reshape(nf_c, 3, 3),
            np.zeros(nf_c, dtype=np.int32),
            np.ones(nf_c, dtype=np.uint8),
            H_hi, W_hi,
        )
        fg_b = shade_and_ssao_numba(
            z_b, n_b, c_b, id_b, ed_b, wf_b,
            z_scale=max_r_b * sc_hi, dark_bg=False,
            ssao_strength=0.38, furrow_strength=0.15, wire_thickness=1.12 * SS_B,
        )
        del z_b, n_b, c_b, id_b, ed_b, wf_b
        comp_b = composite_with_drop_shadow(fg_b, make_studio_backdrop(W_hi, H_hi, theme="light"), theme="light")
        del fg_b
        im_cell_b = np.asarray(Image.fromarray(comp_b).resize((W_B_COL, H_B_CELL), Image.LANCZOS)).copy()
        del comp_b
        padded_b = np.vstack([
            np.full((PAD_TOP, W_B_COL, 3), 255, dtype=np.uint8),
            im_cell_b,
            np.full((PAD_BOT, W_B_COL, 3), 255, dtype=np.uint8),
        ])
        imgs_sh.append(padded_b)

    sep_sh = np.full((imgs_sh[0].shape[0], 2, 3), 232, dtype=np.uint8)
    strip_sh = imgs_sh[0]
    for im_next in imgs_sh[1:]:
        strip_sh = np.hstack([strip_sh, sep_sh, im_next])
    return strip_sh, badges_sh


def render_hero_panel_c(verts_t0, faces_out, pids_t0, pid_to_col, R_twins):
    W_C_PX, H_C_PX, SS_C = 1480, 1294, 3
    W_C_HI, H_C_HI = W_C_PX * SS_C, H_C_PX * SS_C
    nf_c = len(faces_out)

    vc_t0_emb = (verts_t0 - verts_t0.reshape(-1, 3).mean(axis=0, keepdims=True)).astype(np.float32)
    norms_t0_w = compute_smooth_vertex_normals(vc_t0_emb, faces_out)
    vv_c = np.einsum("ij,cvj->cvi", R_twins, vc_t0_emb)
    nv_c = np.einsum("ij,cvj->cvi", R_twins, norms_t0_w)
    del vc_t0_emb, norms_t0_w

    max_r_c = float(np.percentile(np.linalg.norm(vv_c.reshape(-1, 3), axis=1), 99.6)) * 1.06
    ZOOM_C = 0.77
    sc_c_hi = (min(H_C_HI, W_C_HI) * 0.5 * ZOOM_C) / max_r_c
    cx_c_hi = W_C_HI * 0.425
    cy_c_hi = H_C_HI * 0.515

    sc_c_px = (min(H_C_PX, W_C_PX) * 0.5 * ZOOM_C) / max_r_c
    cell_cent_3d = vv_c.mean(axis=1)
    cell_px_xy = np.column_stack([
        W_C_PX * 0.425 + cell_cent_3d[:, 0] * sc_c_px,
        H_C_PX * 0.515 - cell_cent_3d[:, 1] * sc_c_px,
        cell_cent_3d[:, 2],
    ])

    v_cols_c = np.zeros((64, 162, 3), dtype=np.float32)
    is_op_c = np.zeros(64, dtype=bool)
    wf_c = np.zeros(64, dtype=np.uint8)
    for idx_c in range(64):
        pid_c = int(pids_t0[idx_c])
        if pid_c in pid_to_col:
            v_cols_c[idx_c, :, :] = mcolors.to_rgb(pid_to_col[pid_c])
            is_op_c[idx_c] = True
        else:
            v_cols_c[idx_c, :, :] = mcolors.to_rgb("#CBD5E1")
            is_op_c[idx_c] = False

    def build_tris_c(mask_bool):
        sel = np.where(mask_bool)[0]
        vs, ns, cs, wfs = vv_c[sel], nv_c[sel], v_cols_c[sel], wf_c[sel]
        scr = np.empty_like(vs)
        scr[:, :, 0] = cx_c_hi + vs[:, :, 0] * sc_c_hi
        scr[:, :, 1] = cy_c_hi - vs[:, :, 1] * sc_c_hi
        scr[:, :, 2] = vs[:, :, 2] * sc_c_hi
        nm = len(sel)
        return (
            scr[:, faces_out, :].reshape(nm * nf_c, 3, 3),
            ns[:, faces_out, :].reshape(nm * nf_c, 3, 3),
            cs[:, faces_out, :].reshape(nm * nf_c, 3, 3),
            np.repeat(sel.astype(np.int32), nf_c),
            np.repeat(wfs, nf_c),
        )

    s_op, n_op, c_op, id_op, w_op = build_tris_c(is_op_c)
    zbuf_c, nbuf_c, cbuf_c, idbuf_c, edbuf_c, wfbuf_c = rasterize_triangles_numba(
        s_op, n_op, c_op, id_op, w_op, H_C_HI, W_C_HI
    )
    del s_op, n_op, c_op, id_op, w_op
    fg_c = shade_and_ssao_numba(
        zbuf_c, nbuf_c, cbuf_c, idbuf_c, edbuf_c, wfbuf_c,
        z_scale=max_r_c * sc_c_hi, dark_bg=False,
        ssao_strength=0.42, furrow_strength=0.42, wire_thickness=1.0 * SS_C,
    )
    del nbuf_c, cbuf_c, edbuf_c, wfbuf_c
    gc.collect()

    s_gh, n_gh, c_gh, id_gh, w_gh = build_tris_c(~is_op_c)
    z_gh, n_gh_b, c_gh_b, id_gh_b, ed_gh_b, wf_gh_b = rasterize_triangles_numba(
        s_gh, n_gh, c_gh, id_gh, w_gh, H_C_HI, W_C_HI
    )
    del s_gh, n_gh, c_gh, id_gh, w_gh
    gh_c = shade_and_ssao_numba(
        z_gh, n_gh_b, c_gh_b, id_gh_b, ed_gh_b, wf_gh_b,
        z_scale=max_r_c * sc_c_hi, dark_bg=False,
        ssao_strength=0.22, furrow_strength=0.22, wire_thickness=0.9 * SS_C,
    )
    ndotv_gh = np.clip(n_gh_b[:, :, 2], 0.0, 1.0).copy()
    del n_gh_b, c_gh_b, ed_gh_b, wf_gh_b
    gc.collect()

    valid_gh = id_gh_b >= 0
    alpha_gh = (0.17 + 0.43 * ((1.0 - ndotv_gh) ** 2.1)) * valid_gh.astype(np.float32)
    del ndotv_gh
    in_front_c = valid_gh & (z_gh > zbuf_c)
    behind_empty_c = valid_gh & (idbuf_c < 0)

    # Compute exact visual interior center (pole of inaccessibility) of each opaque cell's visible pixels!
    id_vis_low = idbuf_c[::SS_C, ::SS_C].copy()
    occ_low = in_front_c[::SS_C, ::SS_C].copy()
    for idx_op in np.where(is_op_c)[0]:
        m_vis = (id_vis_low == idx_op) & (~occ_low)
        if np.count_nonzero(m_vis) < 25:
            m_vis = (id_vis_low == idx_op)
        if np.count_nonzero(m_vis) >= 10:
            dt_map = distance_transform_edt(m_vis)
            py_best, px_best = np.unravel_index(int(np.argmax(dt_map)), dt_map.shape)
            cell_px_xy[idx_op, 0] = float(px_best)
            cell_px_xy[idx_op, 1] = float(py_best)
            cell_px_xy[idx_op, 2] = 100.0
    del id_vis_low, occ_low
    del valid_gh, z_gh, zbuf_c, id_gh_b, idbuf_c

    a_front = alpha_gh[in_front_c]
    for ch_i in range(3):
        fg_c[in_front_c, ch_i] = fg_c[in_front_c, ch_i] * (1.0 - a_front) + gh_c[in_front_c, ch_i] * a_front
        fg_c[behind_empty_c, ch_i] = gh_c[behind_empty_c, ch_i]
    fg_c[in_front_c, 3] = np.maximum(fg_c[in_front_c, 3], a_front)
    fg_c[behind_empty_c, 3] = alpha_gh[behind_empty_c] * 0.85
    del gh_c, alpha_gh, a_front, in_front_c, behind_empty_c
    gc.collect()

    comp_c = composite_with_drop_shadow(fg_c, make_studio_backdrop(W_C_HI, H_C_HI, theme="light"), theme="light")
    del fg_c
    im_c_hero = np.asarray(Image.fromarray(comp_c).resize((W_C_PX, H_C_PX), Image.LANCZOS)).copy()
    del comp_c
    return im_c_hero, W_C_PX, H_C_PX, max_r_c, ZOOM_C, cell_px_xy


# ==============================================================================
# MAIN BUILD PIPELINE
# ==============================================================================
def main():
    log_stage("Loading MorphoDB t = 0 mesh & pure S_l spectra for Figure 2...")
    store = StudioDataStore.get()
    df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet")
    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
    parent_map1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    del lin1

    faces_out = store.faces.copy()
    sh_projectors = {k: v.copy() for k, v in store.sh_projectors.items()}

    # Extract ONLY frame 1 (t = 0) 3D meshes and frame 1..35 bilateral pair IDs
    fd_t0 = store.load_frame(1)
    cids_t0 = fd_t0["cell_ids"].astype(int).copy()
    verts_t0 = fd_t0["verts"].astype(np.float64).copy()
    del fd_t0

    cells_f1 = list(store.summary["frames"]["1"])
    pair_f1_map = {int(c["id"]): int(c["pair_id"]) for c in cells_f1}
    hemi_f1_map = {int(c["id"]): c["hemi"] for c in cells_f1}
    fate_f1_map = {int(c["id"]): c["fate"] for c in cells_f1}
    del cells_f1

    frame_cid_to_pid = {}
    for fr_k in range(1, 36):
        frame_cid_to_pid[fr_k] = {
            int(c["id"]): int(c["pair_id"]) for c in store.summary["frames"][str(fr_k)]
        }

    # Immediately free full 192-frame summary cache to keep memory tiny
    store._frame_cache.clear()
    StudioDataStore._instance = None
    del store
    log_stage("Released StudioDataStore cache after loading t = 0 meshes")

    # Select elongated, strictly star-shaped blastomere AT t = 0 (idx = 31, id = 50)
    # used consistently in BOTH Panel a (SO(3) rotation test) and Panel b (SH build-up)!
    T0_CELL_IDX = 31
    vc_t0_cell = (verts_t0[T0_CELL_IDX] - verts_t0[T0_CELL_IDX].mean(axis=0)).copy()

    # ==========================================================================
    # EXACT ARCHITECTURAL PHYSICAL COORDINATE GRID (INCHES — IDENTICAL TO FIG 1)
    # ==========================================================================
    W_FIG, H_FIG = 14.20, 16.35
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # --- ROW 1 (y = 12.92 .. 15.92 in, HEIGHT = 3.00 in) ---
    # Panel a (LEFT): t = 0 spherical harmonic build-up (x = 0.72 .. 7.20 in, w = 6.48 in)
    ax_a = make_ax(0.72, 12.92, 6.48, 3.00)
    # Panel b (RIGHT): 2x2 SO(3) rotation layout with 6 angles (x = 8.02 .. 13.32 in)
    ax_b_tl = make_ax(8.02, 14.62, 2.38, 1.24)
    ax_b_tr = make_ax(10.94, 14.62, 2.38, 1.24)
    ax_b_bl = make_ax(8.02, 12.92, 2.38, 1.24)
    ax_b_br = make_ax(10.94, 12.92, 2.38, 1.24)

    # --- ROW 2 (y = 4.62 .. 11.98 in, HEIGHT = 7.36 in; HERO + TWO EXACT SQUARES) ---
    ax_c = make_ax(0.72, 4.62, 8.42, 7.36)
    ax_d = make_ax(10.08, 8.74, 3.24, 3.24)
    ax_e = make_ax(10.08, 4.62, 3.24, 3.24)

    # --- ROW 3 (y = 0.68 .. 3.68 in: f = bandwidth, g = Emb1 vs Emb5 3D, h = cross-embryo B3 vs S_l) ---
    ax_f = make_ax(0.72, 0.68, 3.64, 3.00)
    ax_g = make_ax(5.06, 0.68, 4.10, 3.00)
    ax_h = make_ax(9.82, 0.68, 3.50, 3.00)

    # ==========================================================================
    # PANEL a: SPHERICAL HARMONIC BUILD-UP OF THE t = 0 CELL
    # ==========================================================================
    log_stage("Rendering Panel a (volume-cancelled SH build-up of t = 0 cell)...")
    strip_sh, badges_sh = render_panel_b_t0_strip(vc_t0_cell, faces_out, sh_projectors)
    del sh_projectors

    ax_a.set_xlim(0.0, 6.48)
    ax_a.set_ylim(0.0, 3.00)
    ax_a.imshow(strip_sh, extent=[0.0, 6.48, 0.0, 3.00], interpolation="lanczos", aspect="auto")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    style_panel(ax_a, grid=False)

    ax_a.text(
        0.50, 0.905,
        "$\\tilde{r}(\\theta,\\varphi) = \\sum_{l=0}^{L_{\\max}}\\sum_{m=-l}^{l} f_{lm}\\,Y_l^m(\\theta,\\varphi), \\qquad "
        "S_l = \\frac{1}{A}\\int_{\\mathcal{M}} \\left(\\sum_{m=-l}^{l} f_{lm}\\,Y_l^m(\\theta,\\varphi)\\right)^{\\!2}\\mathrm{d}A$",
        transform=ax_a.transAxes, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.75, alpha=0.97), zorder=7
    )

    for idx_s, b_txt in enumerate(badges_sh):
        is_nyq = (idx_s == 4)
        is_sph = (idx_s == 0)
        ax_a.text(
            (idx_s + 0.5) / 6.0, 0.032, b_txt, transform=ax_a.transAxes,
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            color="#991B1B" if is_nyq else ("#1E40AF" if is_sph else "#0F172A"),
            bbox=dict(
                boxstyle="round,pad=0.17",
                facecolor="#FEF2F2" if is_nyq else ("#EFF6FF" if is_sph else "white"),
                edgecolor="#F87171" if is_nyq else ("#93C5FD" if is_sph else "#CBD5E1"),
                alpha=0.96, lw=0.75 if (is_nyq or is_sph) else 0.6
            ), zorder=7
        )
        if idx_s < 5:
            ax_a.text(
                (idx_s + 1.0) / 6.0, 0.49, "$\\rightarrow$", transform=ax_a.transAxes,
                ha="center", va="center", fontsize=9.8, fontweight="bold", color="#64748B",
                bbox=dict(boxstyle="circle,pad=0.05", facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.92), zorder=8
            )

    add_panel_header(
        fig, 0.72, 15.92, "a",
        "Spherical harmonic build-up of a single cell at $t = 0$ ($L_{\\max} = 0 \\to \\mathrm{Full}$)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL b: SLIDE 25 ILLUSTRATION (6 NON-OVERLAPPING ROTATIONS -> 1 S_l POINT)
    # ==========================================================================
    log_stage("Rendering Panel b (SO(3) rotation illustration on t = 0 cell, 6 angles)...")
    n_rots = 6
    ring_rad = 295.0
    rot_cols = [plt.cm.tab10(k) for k in range(n_rots)]

    raw_vecs_rot = []
    sh_vecs_rot = []
    for k in range(n_rots):
        ang = 2.0 * np.pi * k / n_rots
        Rz = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang),  np.cos(ang), 0.0],
            [0.0,          0.0,         1.0],
        ], dtype=np.float64)
        v_rot = vc_t0_cell @ Rz.T
        shift_xy = np.array([ring_rad * np.cos(ang), ring_rad * np.sin(ang)])

        ax_b_tl.scatter(
            v_rot[:, 0] + shift_xy[0], v_rot[:, 1] + shift_xy[1],
            s=4.4, color=rot_cols[k], alpha=0.88, edgecolors="none", rasterized=True
        )
        ax_b_tr.scatter(
            v_rot[:, 0], v_rot[:, 1],
            s=4.4, color=rot_cols[k], alpha=0.74, edgecolors="none", rasterized=True
        )
        raw_vecs_rot.append(v_rot.reshape(-1))
        sh_vecs_rot.append(compute_volume_cancelled_S(v_rot, faces_out, lmax=20))

    del vc_t0_cell

    raw_pca_rot = PCA(n_components=2, random_state=42).fit_transform(np.array(raw_vecs_rot))
    sh_arr_rot = np.array(sh_vecs_rot)
    sh_centered_rot = sh_arr_rot - sh_arr_rot.mean(axis=0, keepdims=True)
    # Exact centered coordinates in S_l space (machine zero ~10^-16 -> single point at (0, 0)!)
    sh_pca_rot = sh_centered_rot[:, :2]

    for k in range(n_rots):
        ax_b_bl.scatter(
            [raw_pca_rot[k, 0]], [raw_pca_rot[k, 1]],
            s=36, facecolor=rot_cols[k], edgecolor="#0F172A", lw=0.55, zorder=4
        )
    # Plot subtle dashed circle through the 6 raw PCA points to emphasize the rotation ring
    r_pca_ring = float(np.mean(np.linalg.norm(raw_pca_rot, axis=1)))
    th_ring = np.linspace(0.0, 2.0 * np.pi, 120)
    ax_b_bl.plot(r_pca_ring * np.cos(th_ring), r_pca_ring * np.sin(th_ring),
                 ":", color="#94A3B8", lw=0.85, zorder=2)

    # Bottom-right: all 6 collapse onto the exact same point (0, 0)
    ax_b_br.scatter(
        sh_pca_rot[:, 0], sh_pca_rot[:, 1],
        s=46, facecolor="#DC2626", edgecolor="#0F172A", lw=0.75, zorder=5
    )
    ax_b_br.scatter([0.0], [0.0], s=125, facecolor="none", edgecolor="#DC2626", lw=1.0, ls="--", zorder=4)
    ax_b_br.text(
        0.50, 0.14, "All 6 rotations overlap at $(0, 0)$",
        transform=ax_b_br.transAxes, ha="center", va="bottom",
        fontsize=6.9, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.6)
    )

    # Exact 1:1 physical aspect on top-left, top-right, and bottom-left so rings/clouds are true circles!
    aspect_b = 2.38 / 1.24
    ax_b_tl.set_ylim(-415, 415); ax_b_tl.set_xlim(-415 * aspect_b, 415 * aspect_b)
    ax_b_tr.set_ylim(-112, 112); ax_b_tr.set_xlim(-112 * aspect_b, 112 * aspect_b)
    lim_bl = r_pca_ring * 1.26
    ax_b_bl.set_ylim(-lim_bl, lim_bl); ax_b_bl.set_xlim(-lim_bl * aspect_b, lim_bl * aspect_b)
    ax_b_br.set_xlim(-0.01, 0.01); ax_b_br.set_ylim(-0.01, 0.01)
    ax_b_br.set_xticks([-0.01, 0.0, 0.01])
    ax_b_br.set_yticks([-0.01, 0.0, 0.01])

    ax_b_tl.set_title("Rotated cell ($t = 0$, 6 angles)", fontsize=8.0, pad=3.0)
    ax_b_tr.set_title("Point cloud centered at origin", fontsize=8.0, pad=3.0)
    ax_b_bl.set_title("Raw coordinates (PCA)", fontsize=8.0, pad=3.0)
    ax_b_br.set_title("Spherical harmonics $S_l$ (PCA)", fontsize=8.0, pad=3.0)

    ax_b_tl.set_ylabel("$y$ ($\\mu$m)", fontsize=7.6, labelpad=1)
    ax_b_bl.set_xlabel("$\\mathrm{PC}_1$", fontsize=7.6, labelpad=1)
    ax_b_bl.set_ylabel("$\\mathrm{PC}_2$", fontsize=7.6, labelpad=1)
    ax_b_br.set_xlabel("$\\mathrm{PC}_1(S_l)$", fontsize=7.6, labelpad=1)

    for ax_sub in (ax_b_tl, ax_b_tr, ax_b_bl, ax_b_br):
        ax_sub.tick_params(labelsize=6.6, pad=1.5)
        style_panel(ax_sub, grid=True)

    add_panel_header(
        fig, 8.02, 15.92, "b",
        "Rotating a cell ($t = 0$) yields one $S_l$ representation",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # COMPUTE COHERENT 1-TO-1 TWIN PAIRING IN PURE STANDARDIZED S_0 .. S_L
    # ==========================================================================
    log_stage("Computing coherent 1-to-1 twin pairing on pure S_0..S_{L_max} (t = 0 and t = 0..34)...")
    early_df = df1[df1["fr"] <= 35].copy().reset_index(drop=True)
    del df1
    gc.collect()

    S_unit_all = early_df[[f"S{l}" for l in range(21)]].values
    S_std_all = StandardScaler().fit_transform(S_unit_all)
    del S_unit_all

    # Build per-frame slices of exact 2-cell bilateral homolog pairs (frames 1..35 = t 0..34)
    pair_slices = []
    tot_pairs_35 = 0
    tot_twinned_cells_35 = 0
    for fr_k in range(1, 36):
        grp = early_df[early_df["fr"] == fr_k]
        idxs_g = grp.index.values
        cid_pid = frame_cid_to_pid[fr_k]
        pids_g = np.array([cid_pid.get(int(cid), -1) for cid in grp["id"].values], dtype=int)
        vals, cnts = np.unique(pids_g[pids_g >= 0], return_counts=True)
        valid_pids = set(int(v) for v in vals[cnts == 2])
        tot_pairs_35 += len(valid_pids)
        tot_twinned_cells_35 += 2 * len(valid_pids)
        pair_slices.append((idxs_g, pids_g, valid_pids))

    # Align t = 0 rows strictly to verts_t0 / cids_t0 order
    row_map_t0 = {int(r.id): idx for idx, r in enumerate(early_df[early_df["fr"] == 1].itertuples(index=False))}
    t0_ord_idxs = np.array([row_map_t0[int(cid)] for cid in cids_t0], dtype=int)
    pids_t0 = np.array([pair_f1_map[int(cid)] for cid in cids_t0], dtype=int)
    valid_pids_t0 = set(int(p) for p in np.unique(pids_t0) if p >= 0)

    L_vals = np.arange(0, 21)
    t0_pairs_by_L = {}
    t0_pair_counts = []
    time_pair_counts = []
    hits_top1, hits_top3, hits_top5 = [], [], []

    for L in L_vals:
        # 1) t = 0 symmetric 1-to-1 pairing (64 cells -> 32 disjoint pairs)
        D0 = squareform(pdist(S_std_all[t0_ord_idxs, :L + 1], metric="euclidean"))
        matched_p0 = greedy_one_to_one_pairs(D0, pids_t0, valid_pids_t0)
        t0_pairs_by_L[int(L)] = matched_p0
        t0_pair_counts.append(len(matched_p0))

        # 2) t = 0..34 single-timepoint symmetric 1-to-1 pairing & Top-k neighbor rates
        c_pairs_t, c1, c3, c5 = 0, 0, 0, 0
        for idxs_g, pids_g, vp_set in pair_slices:
            Dt = squareform(pdist(S_std_all[idxs_g, :L + 1], metric="euclidean"))
            c_pairs_t += len(greedy_one_to_one_pairs(Dt, pids_g, vp_set))
            np.fill_diagonal(Dt, np.inf)
            ord_t = np.argsort(Dt, axis=1)
            for i_loc in range(len(idxs_g)):
                if pids_g[i_loc] not in vp_set:
                    continue
                nbr_pids = pids_g[ord_t[i_loc, :5]]
                if pids_g[i_loc] == nbr_pids[0]:
                    c1 += 1
                if pids_g[i_loc] in nbr_pids[:3]:
                    c3 += 1
                if pids_g[i_loc] in nbr_pids[:5]:
                    c5 += 1
        time_pair_counts.append(c_pairs_t)
        hits_top1.append(c1)
        hits_top3.append(c3)
        hits_top5.append(c5)

    t0_pair_counts = np.array(t0_pair_counts)
    time_pair_counts = np.array(time_pair_counts)
    pct_top1 = 100.0 * np.array(hits_top1) / tot_twinned_cells_35
    pct_top3 = 100.0 * np.array(hits_top3) / tot_twinned_cells_35
    pct_top5 = 100.0 * np.array(hits_top5) / tot_twinned_cells_35

    chance_pairs_t0 = 32.0 / 63.0
    chance_pairs_35 = sum(len(vp) / max(1, len(idxs_g) - 1) for idxs_g, _, vp in pair_slices)
    chance_top1_pct = 100.0 * np.mean([
        1.0 / max(1, len(idxs_g) - 1)
        for idxs_g, pids_g, vp in pair_slices
        for p_v in pids_g if p_v in vp
    ])

    best_L = 8
    matched_pids_t0 = sorted(t0_pairs_by_L[best_L])
    n_pairs_c = len(matched_pids_t0)
    n_cells_c = 2 * n_pairs_c
    n_unmatched_c = 64 - n_cells_c

    PAIR_PALETTE_8 = [
        "#E11D48",  # #1: Vivid Rose-Crimson
        "#2563EB",  # #2: Royal Cobalt
        "#059669",  # #3: Deep Emerald
        "#D97706",  # #4: Warm Amber
        "#7C3AED",  # #5: Electric Violet
        "#0891B2",  # #6: Cerulean Cyan
        "#DB2777",  # #7: Magenta Fuchsia
        "#65A30D",  # #8: Botanical Green
    ]
    pid_to_col = {pid: PAIR_PALETTE_8[i % len(PAIR_PALETTE_8)] for i, pid in enumerate(matched_pids_t0)}
    pid_to_num = {pid: i + 1 for i, pid in enumerate(matched_pids_t0)}

    # ==========================================================================
    # ROW 2 HERO PANEL c: DETECTED TWIN PAIRS ON THE 3D EMBRYO AT t = 0
    # ==========================================================================
    log_stage(f"Rendering Hero Panel c (3D embryo at t = 0: {n_pairs_c} pairs = {n_cells_c} cells)...")
    c1_cent = verts_t0.mean(axis=1) - verts_t0.reshape(-1, 3).mean(axis=0)
    lr_vecs = []
    for pid_u in valid_pids_t0:
        idxs_u = np.where(pids_t0 == pid_u)[0]
        if len(idxs_u) == 2:
            dv = c1_cent[idxs_u[0]] - c1_cent[idxs_u[1]]
            if dv[0] < 0:
                dv = -dv
            lr_vecs.append(dv / np.linalg.norm(dv))
    e_LR_c = np.mean(lr_vecs, axis=0)
    e_LR_c /= np.linalg.norm(e_LR_c)

    matched_cell_idxs = [i for i in range(64) if pids_t0[i] in pid_to_col]
    e_front_c = c1_cent[matched_cell_idxs].mean(axis=0)
    e_front_c = e_front_c - np.dot(e_front_c, e_LR_c) * e_LR_c
    e_front_c /= np.linalg.norm(e_front_c)
    e_up_c = np.cross(e_front_c, e_LR_c)
    e_up_c /= np.linalg.norm(e_up_c)
    if np.mean(c1_cent[[17, 25]] @ e_up_c) < np.mean(c1_cent[[61, 62]] @ e_up_c):
        e_up_c = -e_up_c
        e_LR_c = -e_LR_c
    R_twins = np.vstack([e_LR_c, e_up_c, e_front_c]).astype(np.float32)

    im_c_hero, W_C_PX, H_C_PX, max_r_c, ZOOM_C, cell_px_xy = render_hero_panel_c(
        verts_t0, faces_out, pids_t0, pid_to_col, R_twins
    )

    ax_c.set_xlim(0.0, W_C_PX)
    ax_c.set_ylim(H_C_PX, 0.0)
    ax_c.imshow(im_c_hero, extent=[0.0, W_C_PX, H_C_PX, 0.0], aspect="auto", interpolation="lanczos", zorder=2)
    ax_c.set_xticks([]); ax_c.set_yticks([])

    sym_x_px = W_C_PX * 0.425
    ax_c.plot([sym_x_px, sym_x_px], [H_C_PX * 0.056, H_C_PX * 0.945], "--", color="#334155", lw=1.35, alpha=0.82, zorder=5)
    ax_c.text(
        sym_x_px, H_C_PX * 0.043, "Left–Right bilateral symmetry axis",
        ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1", lw=0.6, alpha=0.95), zorder=6
    )
    ax_c.text(sym_x_px - 125, H_C_PX * 0.948, "Left hemisphere", ha="right", va="bottom", fontsize=8.0, fontweight="bold", color="#475569", zorder=6)
    ax_c.text(sym_x_px + 125, H_C_PX * 0.948, "Right hemisphere", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#475569", zorder=6)

    for pid_m in matched_pids_t0:
        p_num = pid_to_num[pid_m]
        for idx_cell in np.where(pids_t0 == pid_m)[0]:
            x_p, y_p, z_p = cell_px_xy[idx_cell]
            if z_p > -45.0:
                txt = ax_c.text(
                    x_p, y_p, str(p_num), ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color="white", zorder=7
                )
                txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    px_per_um_c = (min(H_C_PX, W_C_PX) * 0.5 * ZOOM_C) / max_r_c
    bar100_c = 100.0 * px_per_um_c
    ax_c.plot([W_C_PX - 260, W_C_PX - 260 + bar100_c], [H_C_PX - 68, H_C_PX - 68], "-", color="#0F172A", lw=2.6, zorder=6)
    ax_c.text(W_C_PX - 260 + 0.5 * bar100_c, H_C_PX - 82, "100 $\\mu$m", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=6)

    leg_c_items = []
    for idx_p, pid_m in enumerate(matched_pids_t0):
        p_idxs = np.where(pids_t0 == pid_m)[0]
        f_raw = fate_f1_map[int(cids_t0[p_idxs[0]])]
        f_short = (
            f_raw.replace("Anterior ", "Ant. ")
            .replace("Posterior ", "Post. ")
            .replace("1st Lineage, ", "1st ")
            .replace("2nd Lineage, ", "2nd ")
        )
        leg_c_items.append(
            Line2D(
                [0], [0], marker="o", color="w", label=f"#{idx_p + 1}: {f_short}",
                markerfacecolor=pid_to_col[pid_m], markeredgecolor="#0F172A", markeredgewidth=0.65, markersize=6.8
            )
        )
    leg_c_items.append(
        Line2D(
            [0], [0], marker="o", color="w", label=f"Unmatched cells (n = {n_unmatched_c})",
            markerfacecolor="#E2E8F0", markeredgecolor="#94A3B8", markeredgewidth=0.6, markersize=6.2
        )
    )
    leg_c_box = ax_c.legend(
        handles=leg_c_items, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.96, fontsize=7.3, labelspacing=0.40, handletextpad=0.40,
        title=f"Detected twin pairs ({n_pairs_c} pairs = {n_cells_c} cells)", title_fontsize=7.5
    )
    leg_c_box.get_title().set_fontweight("bold")
    style_panel(ax_c, grid=False)
    add_panel_header(
        fig, 0.72, 11.98, "c",
        f"Detected bilateral twin pairs on the 3D embryo ($t = 0$,  {n_pairs_c} pairs = {n_cells_c} cells)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL d (TOP-RIGHT EXACT SQUARE): TWIN PAIRS IN HARMONIC t-SNE(PCA) AT t = 0
    # ==========================================================================
    log_stage("Rendering Square Panel d (t = 0 harmonic t-SNE(PCA) on S_0..S_8)...")
    X_t0_nyq = S_std_all[t0_ord_idxs, :best_L + 1]
    emb_sh_t0 = TSNE(
        n_components=2, perplexity=12, random_state=42, init="pca", learning_rate="auto"
    ).fit_transform(X_t0_nyq)

    unmatched_mask = np.array([pids_t0[i] not in pid_to_col for i in range(64)])
    ax_d.scatter(
        emb_sh_t0[unmatched_mask, 0], emb_sh_t0[unmatched_mask, 1],
        s=30, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.50, alpha=0.78, zorder=2
    )

    x_span_d = float(emb_sh_t0[:, 0].ptp())
    y_span_d = float(emb_sh_t0[:, 1].ptp())

    for pid_m in matched_pids_t0:
        col_m = pid_to_col[pid_m]
        p_idxs = np.where(pids_t0 == pid_m)[0]
        if len(p_idxs) == 2:
            i0, i1 = p_idxs[0], p_idxs[1]
            ax_d.plot(
                [emb_sh_t0[i0, 0], emb_sh_t0[i1, 0]],
                [emb_sh_t0[i0, 1], emb_sh_t0[i1, 1]],
                "-", color=col_m, lw=1.65, alpha=0.95, zorder=5
            )
            for idx_cell in (i0, i1):
                hm = hemi_f1_map[int(cids_t0[idx_cell])]
                mk = "o" if hm == "L" else "^"
                ax_d.scatter(
                    [emb_sh_t0[idx_cell, 0]], [emb_sh_t0[idx_cell, 1]],
                    s=44 if mk == "o" else 50, marker=mk,
                    facecolor=col_m, edgecolor="#0F172A", lw=0.70, zorder=6
                )

    x0_d, x1_d = emb_sh_t0[:, 0].min(), emb_sh_t0[:, 0].max()
    y0_d, y1_d = emb_sh_t0[:, 1].min(), emb_sh_t0[:, 1].max()
    ax_d.set_xlim(x0_d - 0.16 * x_span_d, x1_d + 0.12 * x_span_d)
    ax_d.set_ylim(y0_d - 0.12 * y_span_d, y1_d + 0.24 * y_span_d)

    # Dashed zoom box around the 7-pair vegetal/chordamesoderm cluster + crisp magnified inset in empty lower-left!
    zx0, zx1, zy0, zy1 = -20.4, -6.6, 3.2, 9.8
    ax_d.add_patch(Rectangle(
        (zx0, zy0), zx1 - zx0, zy1 - zy0,
        fill=False, edgecolor="#334155", ls="--", lw=1.0, zorder=7
    ))
    ins_d = ax_d.inset_axes([0.055, 0.055, 0.48, 0.46])
    ins_d.set_facecolor("#F8FAFC")
    ins_d.scatter(
        emb_sh_t0[unmatched_mask, 0], emb_sh_t0[unmatched_mask, 1],
        s=22, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.45, alpha=0.65, zorder=2
    )
    ins_label_offsets = {
        1: ( 1.45, -0.55),
        2: (-1.45, -0.78),
        3: (-1.35,  0.55),
        4: ( 1.55,  0.52),
        5: (-1.55,  0.42),
        6: ( 1.15, -0.72),
        7: ( 0.00, -1.05),
    }
    for pid_m in matched_pids_t0:
        col_m = pid_to_col[pid_m]
        p_num = pid_to_num[pid_m]
        p_idxs = np.where(pids_t0 == pid_m)[0]
        if len(p_idxs) == 2:
            i0, i1 = p_idxs[0], p_idxs[1]
            ins_d.plot(
                [emb_sh_t0[i0, 0], emb_sh_t0[i1, 0]],
                [emb_sh_t0[i0, 1], emb_sh_t0[i1, 1]],
                "-", color=col_m, lw=1.7, alpha=0.95, zorder=5
            )
            mid_xy = 0.5 * (emb_sh_t0[i0] + emb_sh_t0[i1])
            dx, dy = emb_sh_t0[i1, 0] - emb_sh_t0[i0, 0], emb_sh_t0[i1, 1] - emb_sh_t0[i0, 1]
            ell_i = Ellipse(
                mid_xy, width=np.hypot(dx, dy) + 1.25, height=1.05,
                angle=np.rad2deg(np.arctan2(dy, dx)),
                facecolor=mcolors.to_rgba(col_m, 0.11), edgecolor=col_m, lw=1.05, zorder=4
            )
            ins_d.add_patch(ell_i)
            ox_i, oy_i = ins_label_offsets.get(p_num, (1.2, 0.5))
            ins_d.text(
                mid_xy[0] + ox_i, mid_xy[1] + oy_i, f"#{p_num}",
                fontsize=6.6, fontweight="bold", color=col_m, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor=col_m, lw=0.45, alpha=0.94),
                zorder=8
            )
            for idx_cell in (i0, i1):
                hm = hemi_f1_map[int(cids_t0[idx_cell])]
                mk = "o" if hm == "L" else "^"
                ins_d.scatter(
                    [emb_sh_t0[idx_cell, 0]], [emb_sh_t0[idx_cell, 1]],
                    s=42 if mk == "o" else 48, marker=mk,
                    facecolor=col_m, edgecolor="#0F172A", lw=0.7, zorder=6
                )
    ins_d.set_xlim(-21.6, -5.8)
    ins_d.set_ylim(2.7, 10.2)
    ins_d.set_xticks([]); ins_d.set_yticks([])
    for sp_i in ("top", "right", "left", "bottom"):
        ins_d.spines[sp_i].set_color("#334155")
        ins_d.spines[sp_i].set_linewidth(0.85)
    ins_d.text(
        0.04, 0.95, "Zoom (#1–#7)", transform=ins_d.transAxes,
        ha="left", va="top", fontsize=6.2, fontweight="bold", color="#334155"
    )
    fig.add_artist(ConnectionPatch(
        xyA=(zx0, zy0), coordsA=ax_d.transData,
        xyB=(0.0, 1.0), coordsB=ins_d.transAxes,
        linestyle=":", lw=0.90, color="#475569", zorder=6
    ))
    fig.add_artist(ConnectionPatch(
        xyA=(zx1, zy0), coordsA=ax_d.transData,
        xyB=(1.0, 1.0), coordsB=ins_d.transAxes,
        linestyle=":", lw=0.90, color="#475569", zorder=6
    ))

    ax_d.set_xlabel("Harmonic t-SNE 1 (PCA-initialized)")
    ax_d.set_ylabel("Harmonic t-SNE 2 (PCA-initialized)")

    leg_d = [
        Line2D(
            [0], [0], marker="o", color="#E11D48", lw=1.5,
            label=f"Twin pair: Left ($\\bullet$) / Right ($\\blacktriangle$) ({n_pairs_c} pairs)",
            markerfacecolor="#E11D48", markeredgecolor="#0F172A", markeredgewidth=0.7, markersize=5.2
        ),
        Line2D(
            [0], [0], marker="o", color="w", label=f"Unmatched cells (n = {n_unmatched_c})",
            markerfacecolor="#CBD5E1", markeredgecolor="#64748B", markeredgewidth=0.5, markersize=4.8
        ),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.3)
    style_panel(ax_d, grid=True)
    add_panel_header(fig, 10.08, 11.98, "d", "Twin cells in harmonic t-SNE ($t = 0$)", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL e (BOTTOM-RIGHT EXACT SQUARE): TEMPORAL CONTINUITY IN t-SNE(PCA) (t = 0..8)
    # ==========================================================================
    log_stage("Rendering Square Panel e (harmonic t-SNE(PCA) over t = 0..8 on S_0..S_8, no arrows)...")
    mask_08 = (early_df["fr"] <= 9).values
    sub_08 = early_df.loc[mask_08, ["fr", "id", "founder_id"]].reset_index(drop=True)
    X_08 = S_std_all[mask_08, :best_L + 1]
    del early_df, S_std_all
    gc.collect()

    emb_08 = TSNE(
        n_components=2, perplexity=25, random_state=42, init="pca", learning_rate="auto", max_iter=1500
    ).fit_transform(X_08)

    node_keys_08 = [(int(r.fr), int(r.id)) for r in sub_08.itertuples(index=False)]
    fnds_08 = sub_08["founder_id"].values.astype(int)
    f_rank = {fid: idx for idx, fid in enumerate(sorted(np.unique(fnds_08)))}
    xy_by_node_08 = {
        nd: (emb_08[i, 0], emb_08[i, 1], f_rank[fnds_08[i]])
        for i, nd in enumerate(node_keys_08)
    }
    child_count_08 = {}
    for nd in xy_by_node_08:
        p_nd = parent_map1.get(nd)
        if p_nd is not None:
            child_count_08[p_nd] = child_count_08.get(p_nd, 0) + 1

    span_2e = float(np.hypot(emb_08[:, 0].ptp(), emb_08[:, 1].ptp()))
    cmap_lin = plt.cm.tab20
    for nd, (x_curr, y_curr, f_i) in xy_by_node_08.items():
        p_nd = parent_map1.get(nd)
        if p_nd in xy_by_node_08 and child_count_08.get(p_nd, 0) == 1:
            x_prev, y_prev, _ = xy_by_node_08[p_nd]
            if np.hypot(x_curr - x_prev, y_curr - y_prev) < 0.085 * span_2e:
                ax_e.plot(
                    [x_prev, x_curr], [y_prev, y_curr],
                    "-", color=cmap_lin(f_i % 20), lw=1.35, alpha=0.86, zorder=2
                )

    for i, nd in enumerate(node_keys_08):
        col_l = cmap_lin(f_rank[fnds_08[i]] % 20)
        if nd[0] == 1:
            ax_e.scatter([emb_08[i, 0]], [emb_08[i, 1]], s=23, facecolor=col_l, edgecolor="#0F172A", lw=0.65, zorder=4)
        else:
            ax_e.scatter([emb_08[i, 0]], [emb_08[i, 1]], s=13, color=col_l, alpha=0.90, edgecolors="none", zorder=3, rasterized=True)

    x0_e, x1_e = emb_08[:, 0].min(), emb_08[:, 0].max()
    y0_e, y1_e = emb_08[:, 1].min(), emb_08[:, 1].max()
    ax_e.set_xlim(x0_e - 0.08 * (x1_e - x0_e), x1_e + 0.08 * (x1_e - x0_e))
    ax_e.set_ylim(y0_e - 0.08 * (y1_e - y0_e), y1_e + 0.18 * (y1_e - y0_e))
    ax_e.set_xlabel("Harmonic t-SNE 1 (PCA-initialized)")
    ax_e.set_ylabel("Harmonic t-SNE 2 (PCA-initialized)")
    leg_e = [
        Line2D(
            [0], [0], marker="o", color="#2563EB", lw=1.35,
            label="Founder clone track ($t = 0$–$8$, by clone)",
            markerfacecolor="#2563EB", markeredgecolor="#0F172A", markeredgewidth=0.65, markersize=5.0
        ),
    ]
    ax_e.legend(handles=leg_e, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.5)
    style_panel(ax_e, grid=True)
    add_panel_header(fig, 10.08, 7.86, "e", "Temporal continuity in harmonic t-SNE ($t = 0$–$8$)", W_FIG, H_FIG)

    # ==========================================================================
    # ROW 3: BANDWIDTH SELECTION (f) & UNALIGNED CROSS-EMBRYO PROOF (g, h)
    # ==========================================================================
    log_stage("Rendering Row 3 (bandwidth peak f + Emb1 vs Emb5 unaligned cross-embryo proof g, h)...")

    # --- Panel f: Cumulative detected twin pairs over t = 0..34 vs. L_max ---
    ax_f.axvspan(-0.6, best_L - 0.5, color="#EFF6FF", alpha=0.55, zorder=0, label="Under-resolved ($L < 8$)")
    ax_f.axvspan(best_L - 0.5, 20.8, color="#ECFDF5", alpha=0.50, zorder=0, label="Nyquist limit ($L \\geq 8$)")
    ax_f.plot(
        L_vals, time_pair_counts, "o-", color="#E11D48", lw=2.15, markersize=4.6, zorder=5,
        label=f"Detected twin pairs (peak {int(time_pair_counts[best_L])}/{tot_pairs_35})"
    )
    ax_f.axhline(
        chance_pairs_35, color="#64748B", ls="-.", lw=1.1, zorder=2,
        label=f"Random pairing ({chance_pairs_35:.1f} pairs)"
    )
    ax_f.axvline(best_L, color="#0F172A", ls="--", lw=1.2, zorder=3)
    ax_f.scatter([best_L], [time_pair_counts[best_L]], s=78, facecolor="#E11D48", edgecolor="#0F172A", lw=1.0, zorder=6)
    ax_f.annotate(
        f"$L_{{\\max}}^* = 8$ Nyquist peak:\n{int(time_pair_counts[best_L])} pairs ({2 * int(time_pair_counts[best_L])} cells)\n$t=0$: {int(t0_pair_counts[best_L])}/32 pairs",
        xy=(best_L, time_pair_counts[best_L]), xytext=(9.7, 172),
        fontsize=6.5, fontweight="bold", color="#9F1239",
        arrowprops=dict(arrowstyle="->", color="#9F1239", lw=0.95, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.65), zorder=7
    )
    ax_f.set_xticks(L_vals[::2])
    ax_f.set_xlim(-0.6, 20.8)
    ax_f.set_ylim(0, 214)
    ax_f.set_xlabel("Max harmonic degree $L_{\\max}$ ($S_0 \\dots S_{L_{\\max}}$)")
    ax_f.set_ylabel(f"Detected twin pairs ($t = 0$–$34$, out of {tot_pairs_35})")
    ax_f.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.1)
    style_panel(ax_f, grid=True)
    add_panel_header(fig, 0.72, 3.68, "f", "Within-embryo twin recovery peaks at $L_{\\max}^* = 8$", W_FIG, H_FIG)

    # --- Compute exact Emb1 (t=0) vs Emb5 (t=4, 64-cell stage) unaligned cross-embryo benchmark ---
    def _b3_and_s(verts_s, f_s, lmax_s=8):
        vc_s = verts_s - verts_s.mean(axis=0)
        v0s, v1s, v2s = vc_s[f_s[:, 0]], vc_s[f_s[:, 1]], vc_s[f_s[:, 2]]
        ta_s = 0.5 * np.linalg.norm(np.cross(v1s - v0s, v2s - v0s), axis=-1)
        dA_s = np.zeros(len(verts_s), dtype=np.float64)
        for kk in range(3):
            np.add.at(dA_s, f_s[:, kk], ta_s / 3.0)
        A_s = float(np.sum(dA_s))
        vol_s = float(np.abs(np.sum(v0s * np.cross(v1s, v2s))) / 6.0)
        Req_s = (3.0 * vol_s / (4.0 * np.pi)) ** (1.0 / 3.0)
        vt_s = vc_s / Req_s
        rt_s = np.linalg.norm(vt_s, axis=-1) + 1e-12
        th_s = np.arccos(np.clip(vt_s[:, 2] / rt_s, -1.0, 1.0))
        ph_s = np.mod(np.arctan2(vt_s[:, 1], vt_s[:, 0]), 2.0 * np.pi)
        w_s = (4.0 * np.pi / A_s) * dA_s
        S_s = np.zeros(lmax_s + 1, dtype=np.float64)
        for ll in range(lmax_s + 1):
            Yl_s = np.array([real_ylm(ll, mm, th_s, ph_s) for mm in range(-ll, ll + 1)])
            flm_s = (rt_s * w_s) @ Yl_s.T
            S_s[ll] = np.sum(((flm_s @ Yl_s) ** 2) * dA_s) / A_s
        return vt_s.reshape(-1), S_s

    npz5 = np.load(DATA_DIR / "emb5_t4_mesh.npz")
    faces5 = npz5["faces"].astype(np.int32)
    verts_e5 = npz5["vertices"].astype(np.float64)
    # Verify outward winding on faces5
    vc5_chk = verts_e5[0] - verts_e5[0].mean(axis=0)
    if np.sum(np.cross(vc5_chk[faces5[:, 1]] - vc5_chk[faces5[:, 0]], vc5_chk[faces5[:, 2]] - vc5_chk[faces5[:, 0]]) * ((vc5_chk[faces5[:, 0]] + vc5_chk[faces5[:, 1]] + vc5_chk[faces5[:, 2]]) / 3.0)) < 0:
        faces5 = faces5[:, [0, 2, 1]]

    df1_x = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "germ_layer"] + [f"S{l}" for l in range(9)])
    df5_m = pd.read_parquet(CLEAN_DIR / "clean_emb5_master.parquet", columns=["fr", "cx", "cy", "cz", "germ_layer"])
    df5_f5 = df5_m[df5_m["fr"] == 5].reset_index(drop=True)
    del df5_m
    c1_x = verts_t0.mean(axis=1)
    c5_x = verts_e5.mean(axis=1)
    _, m5_idx = linear_sum_assignment(cdist(c5_x, df5_f5[["cx", "cy", "cz"]].values))
    g5_x = df5_f5["germ_layer"].values[m5_idx]
    g1_map_x = df1_x[df1_x["fr"] == 1].set_index("id")["germ_layer"].to_dict()
    g1_x = np.array([g1_map_x.get(int(c), "UNK") for c in cids_t0])

    # Ground-truth anatomical correspondence Emb5 -> Emb1 via rigid SO(3) centroid alignment
    c1n_x = (c1_x - c1_x.mean(0)) / np.std(c1_x)
    c5n_x = (c5_x - c5_x.mean(0)) / np.std(c5_x)
    rng_x = np.random.default_rng(7)
    best_sc_x, best_R_x, best_perm_x = 1e9, None, None
    for _ in range(150):
        Q_x, _ = np.linalg.qr(rng_x.normal(size=(3, 3)))
        if np.linalg.det(Q_x) < 0:
            Q_x[:, 0] *= -1
        R_x = Q_x
        for _ in range(25):
            D_al = cdist(c1n_x, c5n_x @ R_x.T) + 0.35 * (g1_x[:, None] != g5_x[None, :])
            ri_x, ci_x = linear_sum_assignment(D_al)
            U_x, _, Vt_x = np.linalg.svd(c5n_x[ci_x].T @ c1n_x[ri_x])
            R_x = Vt_x.T @ U_x.T
            if np.linalg.det(R_x) < 0:
                Vt_x[-1, :] *= -1
                R_x = Vt_x.T @ U_x.T
        err_x = float(np.mean(np.linalg.norm(c1n_x[ri_x] - c5n_x[ci_x] @ R_x.T, axis=1)))
        ag_x = float(np.mean(g1_x == g5_x[ci_x]))
        sc_x = err_x - 0.5 * ag_x
        if sc_x < best_sc_x:
            best_sc_x, best_R_x, best_perm_x = sc_x, R_x.copy(), ci_x.copy()

    rot_angle_15 = float(np.degrees(np.arccos(np.clip((np.trace(best_R_x) - 1.0) / 2.0, -1.0, 1.0))))
    B1_x, S1_x = zip(*[_b3_and_s(v, faces_out, 8) for v in verts_t0])
    B5_x, S5_x = zip(*[_b3_and_s(v, faces5, 8) for v in verts_e5])
    B1_x, S1_x = np.array(B1_x), np.array(S1_x)
    B5_x, S5_x = np.array(B5_x)[best_perm_x], np.array(S5_x)[best_perm_x]
    verts_e5_ord = verts_e5[best_perm_x]
    pids5_x = pids_t0.copy()

    # Pooled Z-scaling strictly from Astec-Phmamm1 (same S_cols / Pool-Z as main text!)
    S_pool_x = df1_x[[f"S{l}" for l in range(9)]].values.astype(np.float64)
    del df1_x
    mu_p_x, sd_p_x = S_pool_x.mean(axis=0), S_pool_x.std(axis=0) + 1e-12
    D_B3_x = cdist(B1_x, B5_x, metric="euclidean")
    D_PZ_x = cdist((S1_x - mu_p_x) / sd_p_x, (S5_x - mu_p_x) / sd_p_x, metric="euclidean")

    rk_b3 = np.argsort(D_B3_x, axis=1)
    rk_pz = np.argsort(D_PZ_x, axis=1)
    b3_rates = [
        100.0 * np.mean([pids5_x[rk_b3[i, 0]] == pids_t0[i] for i in range(64)]),
        100.0 * np.mean([pids_t0[i] in pids5_x[rk_b3[i, :3]] for i in range(64)]),
        100.0 * np.mean([pids_t0[i] in pids5_x[rk_b3[i, :5]] for i in range(64)]),
    ]
    pz_rates = [
        100.0 * np.mean([pids5_x[rk_pz[i, 0]] == pids_t0[i] for i in range(64)]),
        100.0 * np.mean([pids_t0[i] in pids5_x[rk_pz[i, :3]] for i in range(64)]),
        100.0 * np.mean([pids_t0[i] in pids5_x[rk_pz[i, :5]] for i in range(64)]),
    ]
    chance_rates = [100.0 * 2.0 / 64.0, 100.0 * (1.0 - (62 * 61 * 60) / (64 * 63 * 62)), 100.0 * (1.0 - (62 * 61 * 60 * 59 * 58) / (64 * 63 * 62 * 61 * 60))]
    log_stage(f"Cross-embryo Emb1<->Emb5 (rot={rot_angle_15:.1f} deg): B3={np.round(b3_rates, 1)}% vs Pool-Z S_l={np.round(pz_rates, 1)}%")

    # Pick top 6 unique Top-1 matched cross-embryo homolog pairs (by smallest Pool-Z distance) to spotlight in Panel g!
    top1_hits_x = sorted(
        [(float(D_PZ_x[i, rk_pz[i, 0]]), i, int(rk_pz[i, 0]), int(pids_t0[i]))
         for i in range(64) if pids5_x[rk_pz[i, 0]] == pids_t0[i]],
        key=lambda t: t[0]
    )
    spot_e1, spot_e5 = {}, {}
    seen_pids_x = set()
    for _, i1_h, i5_h, pid_h in top1_hits_x:
        if pid_h not in seen_pids_x and len(seen_pids_x) < 6:
            col_h = PAIR_PALETTE_8[len(seen_pids_x)]
            spot_e1[i1_h] = col_h
            spot_e5[i5_h] = col_h
            seen_pids_x.add(pid_h)

    # --- Panel g: Side-by-side 3D renders of unaligned Emb1 vs Emb5 in raw lab orientations ---
    def _render_raw_emb(verts_emb, faces_emb, spot_dict, px_w=540, px_h=620, ss=2):
        vc_e = (verts_emb - verts_emb.reshape(-1, 3).mean(axis=0, keepdims=True)).astype(np.float32)
        nv_e = compute_smooth_vertex_normals(vc_e, faces_emb)
        max_r_e = float(np.percentile(np.linalg.norm(vc_e.reshape(-1, 3), axis=1), 99.5)) * 1.12
        W_hi, H_hi = px_w * ss, px_h * ss
        sc_hi = (min(W_hi, H_hi) * 0.445) / max_r_e
        scr_e = np.empty_like(vc_e)
        scr_e[:, :, 0] = W_hi * 0.5 + vc_e[:, :, 0] * sc_hi
        scr_e[:, :, 1] = H_hi * 0.5 - vc_e[:, :, 1] * sc_hi
        scr_e[:, :, 2] = vc_e[:, :, 2] * sc_hi
        cols_e = np.empty((len(vc_e), 162, 3), dtype=np.float32)
        for ci_e in range(len(vc_e)):
            hex_e = spot_dict.get(ci_e, "#CBD5E1")
            cols_e[ci_e] = np.array(mcolors.to_rgb(hex_e), dtype=np.float32)
        nf_e = len(faces_emb)
        n_cells_e = len(vc_e)
        z_e, n_e, c_e, id_e, ed_e, wf_e = rasterize_triangles_numba(
            scr_e[:, faces_emb, :].reshape(n_cells_e * nf_e, 3, 3),
            nv_e[:, faces_emb, :].reshape(n_cells_e * nf_e, 3, 3),
            cols_e[:, faces_emb, :].reshape(n_cells_e * nf_e, 3, 3),
            np.repeat(np.arange(n_cells_e, dtype=np.int32), nf_e),
            np.zeros(n_cells_e * nf_e, dtype=np.uint8),
            H_hi, W_hi,
        )
        fg_e = shade_and_ssao_numba(
            z_e, n_e, c_e, id_e, ed_e, wf_e,
            z_scale=max_r_e * sc_hi, dark_bg=False,
            ssao_strength=0.40, furrow_strength=0.18, wire_thickness=0.0,
        )
        comp_e = composite_with_drop_shadow(fg_e, np.ones((H_hi, W_hi, 3), dtype=np.float32), theme="light")
        return np.asarray(Image.fromarray(comp_e).resize((px_w, px_h), Image.LANCZOS)).copy()

    im_e1_raw = _render_raw_emb(verts_t0, faces_out, spot_e1)
    im_e5_raw = _render_raw_emb(verts_e5_ord, faces5, spot_e5)
    del verts_t0, faces_out, verts_e5, verts_e5_ord, faces5

    gap_px = np.full((im_e1_raw.shape[0], 36, 3), 255, dtype=np.uint8)
    im_g_pair = np.hstack([im_e1_raw, gap_px, im_e5_raw])
    ax_g.imshow(im_g_pair, aspect="auto", interpolation="lanczos")
    ax_g.set_xticks([]); ax_g.set_yticks([])
    for sp in ax_g.spines.values():
        sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(0.85)
    ax_g.text(0.24, 0.965, "Embryo 1 ($t = 0$, 64 cells)\nraw lab orientation", transform=ax_g.transAxes,
              ha="center", va="top", fontsize=6.7, fontweight="bold", color="#0F172A",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.6))
    ax_g.text(0.76, 0.965, "Embryo 5 (64 cells)\nraw lab orientation", transform=ax_g.transAxes,
              ha="center", va="top", fontsize=6.7, fontweight="bold", color="#0F172A",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.6))
    ax_g.text(0.50, 0.50, f"$\\Delta\\theta = {rot_angle_15:.1f}^\\circ$\n3D rotation", transform=ax_g.transAxes,
              ha="center", va="center", fontsize=6.6, fontweight="bold", color="#9F1239",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FDA4AF", alpha=0.96, lw=0.75))
    ax_g.text(0.50, 0.035, "Colors = Top-1 cross-embryo homologs matched zero-shot by $S_0 \\dots S_8$",
              transform=ax_g.transAxes, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#334155",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CBD5E1", alpha=0.94, lw=0.55))
    add_panel_header(fig, 5.06, 3.68, "g", "Unaligned Embryo 1 vs. Embryo 5 ($147.9^\\circ$ lab rotation)", W_FIG, H_FIG)

    # --- Panel h: Cross-embryo homolog recovery (B3 vs Pool-Z S_0..S_8, unaligned) ---
    xk = np.arange(3)
    w_k = 0.34
    bars_b3 = ax_h.bar(xk - w_k / 2, b3_rates, width=w_k, color="#64748B", edgecolor="#0F172A", lw=0.75, alpha=0.88,
                       label="Volume-free 3D vertices (486-D)", zorder=4)
    bars_pz = ax_h.bar(xk + w_k / 2, pz_rates, width=w_k, color="#E11D48", edgecolor="#0F172A", lw=0.75, alpha=0.92,
                       label="Pure harmonics $S_0 \\dots S_8$ (9-D)", zorder=4)
    for k_i, ch_v in enumerate(chance_rates):
        ax_h.plot([k_i - 0.40, k_i + 0.40], [ch_v, ch_v], "--", color="#0F172A", lw=1.05, zorder=5,
                  label="Random chance" if k_i == 0 else None)
    for k_i, (b_obj, val_b) in enumerate(zip(bars_b3, b3_rates)):
        y_txt = max(val_b + 0.9, chance_rates[k_i] + 1.0)
        ax_h.text(b_obj.get_x() + b_obj.get_width() / 2, y_txt, f"{val_b:.1f}%",
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#475569",
                  bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88), zorder=6)
    for k_i, (b_obj, val_p) in enumerate(zip(bars_pz, pz_rates)):
        mult_txt = f" ({val_p / max(b3_rates[k_i], 0.1):.1f}$\\times$)" if k_i in (0, 2) else ""
        ax_h.text(b_obj.get_x() + b_obj.get_width() / 2, val_p + 0.9, f"{val_p:.1f}%{mult_txt}",
                  ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#9F1239")

    ax_h.set_xticks(xk)
    ax_h.set_xticklabels(["Top-1\nhomolog", "Top-3\nhomolog", "Top-5\nhomolog"], fontsize=7.6)
    ax_h.set_ylim(0, 44.5)
    ax_h.set_ylabel("Cross-embryo homolog recovery (%)")
    ax_h.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.3)
    style_panel(ax_h, grid=True)
    add_panel_header(fig, 9.82, 3.68, "h", "Cross-embryo matching without alignment (Emb1 $\\leftrightarrow$ Emb5)", W_FIG, H_FIG)

    # ==========================================================================
    # EXPORT HIGH-RESOLUTION PNG (400 DPI) & VECTOR PDF
    # ==========================================================================
    log_stage("Exporting Figure 2 (PNG and publication vector PDF)...")
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"figure2.{ext}"
        fig.savefig(out_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        gc.collect()
        log_stage(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
