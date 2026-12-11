#!/usr/bin/env python3
"""
Figure 3: Local 3D neighbor cages mold single-cell geometry and constrain
blind embryonic puzzle reconstruction.

Generates figures/figure3.png and figures/figure3.pdf.
"""

import gc
import json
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
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# PATHS & STUDIO 3D RENDERER IMPORTS
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR

from src.studio_3d_renderer import (
    load_emb1_frame_meshes,
    load_summary_pack,
    rotation_matrix_ypr,
    compute_smooth_vertex_normals,
    rasterize_triangles_numba,
    shade_and_ssao_numba,
    make_studio_backdrop,
    composite_with_drop_shadow,
)

# ==============================================================================
# JOURNAL-GRADE TYPOGRAPHY & STYLING (IDENTICAL TO FIGURES 1 & 2)
# ==============================================================================
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.95,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 6.9,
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
    fig.text(
        (x_in - 0.02) / W_fig, (y_top_in + 0.11) / H_fig,
        letter, fontsize=13.2, fontweight="bold", color="#0F172A", va="bottom", ha="left"
    )
    fig.text(
        (x_in + 0.23) / W_fig, (y_top_in + 0.125) / H_fig,
        title, fontsize=9.6, fontweight="bold", color="#1E293B", va="bottom", ha="left"
    )


# ==============================================================================
# FAST BINARY MESH LOADER & CALIBRATED 3D MEMBRANE CONTACT GRAPH
# ==============================================================================
def load_bin_mesh(fr: int):
    return load_emb1_frame_meshes(fr)


def calibrated_contact_graph(verts: np.ndarray, faces: np.ndarray):
    """
    Computes exact 3D membrane contacts and shared surface-area fractions
    f_dir[i, j] = A_ij / A_i (matching ground-truth voxel contacts with r ~ 0.96).
    """
    nc = verts.shape[0]
    vc = verts - verts.mean(axis=1, keepdims=True)
    mean_rad = float(np.median(np.linalg.norm(vc, axis=-1)))
    tol = max(4.8, 0.145 * mean_rad)

    v0 = verts[:, faces[:, 0]]
    v1 = verts[:, faces[:, 1]]
    v2 = verts[:, faces[:, 2]]
    tc = (v0 + v1 + v2) / 3.0
    tri_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cell_area = tri_area.sum(axis=1)

    v_area = np.zeros((nc, 162), dtype=np.float32)
    for k in range(3):
        np.add.at(v_area.T, faces[:, k], (tri_area / 3.0).T)

    pts_dense = np.concatenate([verts, tc], axis=1).reshape(-1, 3)
    cell_of_pt = np.repeat(np.arange(nc, dtype=np.int32), 482)
    tree = cKDTree(pts_dense)

    v_flat = verts.reshape(-1, 3)
    v_cell = np.repeat(np.arange(nc, dtype=np.int32), 162)
    _, idxs = tree.query(v_flat, k=12, distance_upper_bound=tol)
    nb_c = np.full(len(v_flat), -1, dtype=np.int32)
    for k in range(1, 12):
        val = idxs[:, k] < len(cell_of_pt)
        safe_idx = np.minimum(idxs[:, k], len(cell_of_pt) - 1)
        cc = np.where(val, cell_of_pt[safe_idx], -1)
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
    valid_edge = (v_cnt + v_cnt.T) >= 3
    f_dir = np.where(valid_edge, f_mat, 0.0)
    f_sym = 0.5 * (f_dir + f_dir.T)
    return f_dir, f_sym


def normalize_cell_shape_mesh(verts_single: np.ndarray, faces_out: np.ndarray) -> np.ndarray:
    """Cancels out position and volume (v_tilde = (v - <v>) / R_eq) for pure 3D shape display."""
    vc = verts_single.astype(np.float64) - verts_single.mean(axis=0)
    v0, v1, v2 = vc[faces_out[:, 0]], vc[faces_out[:, 1]], vc[faces_out[:, 2]]
    vol = float(np.abs(np.sum(v0 * np.cross(v1, v2))) / 6.0)
    r_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    return (vc / (r_eq + 1e-12)).astype(np.float32)


def orient_principal_view(v_tilde: np.ndarray, yaw=18.0, pitch=-14.0, roll=28.0) -> np.ndarray:
    """Places longest principal axis broadside in the screen plane."""
    _, evecs = np.linalg.eigh(np.cov(v_tilde.astype(np.float64).T))
    R_axes = np.vstack([evecs[:, 2], evecs[:, 1], evecs[:, 0]])
    if np.linalg.det(R_axes) < 0:
        R_axes[2, :] *= -1
    R_v = rotation_matrix_ypr(yaw, pitch, roll) @ R_axes
    return (R_v @ v_tilde.T).T.astype(np.float32)


# ==============================================================================
# TWO-PASS OPAQUE + TRANSLUCENT GHOST MULTI-CELL STUDIO RENDERER
# ==============================================================================
def render_multicell_scene(
    verts_scene: np.ndarray,
    faces_out: np.ndarray,
    rgb_per_cell: np.ndarray,
    is_opaque: np.ndarray,
    w_px: int,
    h_px: int,
    max_r: float,
    zoom: float = 0.86,
    ss: int = 3,
    ghost_alpha_base: float = 0.16,
    ghost_fresnel: float = 0.42,
    wire_op: float = 1.0,
):
    """
    Renders a multi-cell 3D scene with opaque spotlighted cells and optional
    translucent Fresnel-glass ghost cells, returning (img_uint8, cell_px_xy).
    """
    nc = verts_scene.shape[0]
    nf = faces_out.shape[0]
    W_hi, H_hi = w_px * ss, h_px * ss
    sc_hi = (min(W_hi, H_hi) * 0.5 * zoom) / (max_r + 1e-9)

    v_f32 = verts_scene.astype(np.float32)
    n_all = compute_smooth_vertex_normals(v_f32, faces_out)
    scr = np.empty_like(v_f32)
    scr[:, :, 0] = W_hi * 0.5 + v_f32[:, :, 0] * sc_hi
    scr[:, :, 1] = H_hi * 0.5 - v_f32[:, :, 1] * sc_hi
    scr[:, :, 2] = v_f32[:, :, 2] * sc_hi

    c_vtx = np.repeat(rgb_per_cell[:, None, :].astype(np.float32), 162, axis=1)

    def pack_subset(mask_bool):
        idxs = np.where(mask_bool)[0]
        k = len(idxs)
        if k == 0:
            return None
        s_t = scr[idxs][:, faces_out, :].reshape(k * nf, 3, 3)
        n_t = n_all[idxs][:, faces_out, :].reshape(k * nf, 3, 3)
        c_t = c_vtx[idxs][:, faces_out, :].reshape(k * nf, 3, 3)
        id_t = np.repeat(idxs.astype(np.int32), nf)
        w_t = np.ones(k * nf, dtype=np.uint8)
        return s_t, n_t, c_t, id_t, w_t

    op_pack = pack_subset(is_opaque)
    s_op, n_op, c_op, id_op, w_op = op_pack
    zbuf, nbuf, cbuf, idbuf, edbuf, wfbuf = rasterize_triangles_numba(
        s_op, n_op, c_op, id_op, w_op, H_hi, W_hi
    )
    del s_op, n_op, c_op, id_op, w_op
    fg = shade_and_ssao_numba(
        zbuf, nbuf, cbuf, idbuf, edbuf, wfbuf,
        z_scale=max_r * sc_hi, dark_bg=False,
        ssao_strength=0.40, furrow_strength=0.40, wire_thickness=wire_op * ss,
    )
    del nbuf, cbuf, edbuf, wfbuf

    cents = v_f32.mean(axis=1)
    cell_px_xy = np.zeros((nc, 3), dtype=np.float64)
    cell_px_xy[:, 0] = w_px * 0.5 + cents[:, 0] * (sc_hi / ss)
    cell_px_xy[:, 1] = h_px * 0.5 - cents[:, 1] * (sc_hi / ss)
    cell_px_xy[:, 2] = cents[:, 2]

    gh_mask = ~is_opaque
    if np.any(gh_mask):
        s_gh, n_gh, c_gh, id_gh, w_gh = pack_subset(gh_mask)
        z_gh, n_gh_b, c_gh_b, id_gh_b, ed_gh_b, wf_gh_b = rasterize_triangles_numba(
            s_gh, n_gh, c_gh, id_gh, w_gh, H_hi, W_hi
        )
        del s_gh, n_gh, c_gh, id_gh, w_gh
        gh = shade_and_ssao_numba(
            z_gh, n_gh_b, c_gh_b, id_gh_b, ed_gh_b, wf_gh_b,
            z_scale=max_r * sc_hi, dark_bg=False,
            ssao_strength=0.20, furrow_strength=0.20, wire_thickness=0.85 * ss,
        )
        ndotv = np.clip(n_gh_b[:, :, 2], 0.0, 1.0).copy()
        del n_gh_b, c_gh_b, ed_gh_b, wf_gh_b

        valid_gh = id_gh_b >= 0
        alpha_gh = (ghost_alpha_base + ghost_fresnel * ((1.0 - ndotv) ** 2.1)) * valid_gh.astype(np.float32)
        in_front = valid_gh & (z_gh > zbuf)
        behind_empty = valid_gh & (idbuf < 0)

        id_vis_low = idbuf[::ss, ::ss].copy()
        occ_low = in_front[::ss, ::ss].copy()
        for idx_op in np.where(is_opaque)[0]:
            m_vis = (id_vis_low == idx_op) & (~occ_low)
            if np.count_nonzero(m_vis) < 20:
                m_vis = (id_vis_low == idx_op)
            if np.count_nonzero(m_vis) >= 8:
                dt_map = distance_transform_edt(m_vis)
                py_b, px_b = np.unravel_index(int(np.argmax(dt_map)), dt_map.shape)
                cell_px_xy[idx_op, 0] = float(px_b)
                cell_px_xy[idx_op, 1] = float(py_b)
                cell_px_xy[idx_op, 2] = 100.0

        a_front = alpha_gh[in_front]
        for ch_i in range(3):
            fg[in_front, ch_i] = fg[in_front, ch_i] * (1.0 - a_front) + gh[in_front, ch_i] * a_front
            fg[behind_empty, ch_i] = gh[behind_empty, ch_i]
        fg[in_front, 3] = np.maximum(fg[in_front, 3], a_front)
        fg[behind_empty, 3] = alpha_gh[behind_empty] * 0.85
        del gh, alpha_gh, z_gh, id_gh_b, in_front, behind_empty
    else:
        id_vis_low = idbuf[::ss, ::ss].copy()
        for idx_op in np.where(is_opaque)[0]:
            m_vis = (id_vis_low == idx_op)
            if np.count_nonzero(m_vis) >= 8:
                dt_map = distance_transform_edt(m_vis)
                py_b, px_b = np.unravel_index(int(np.argmax(dt_map)), dt_map.shape)
                cell_px_xy[idx_op, 0] = float(px_b)
                cell_px_xy[idx_op, 1] = float(py_b)
                cell_px_xy[idx_op, 2] = 100.0

    del zbuf, idbuf
    comp = composite_with_drop_shadow(fg, make_studio_backdrop(W_hi, H_hi, theme="light"), theme="light")
    del fg
    img_out = np.asarray(Image.fromarray(comp).resize((w_px, h_px), Image.LANCZOS)).copy()
    del comp
    return img_out, cell_px_xy


def contact_cmap_rgb(f_val: float, f_max: float = 0.16) -> np.ndarray:
    """Maps shared membrane contact fraction f_ij to a crisp Teal-Emerald -> Soft Slate gradient."""
    t = float(np.clip(f_val / max(f_max, 1e-6), 0.0, 1.0))
    # Low contact: cool blue-slate (#94A3B8) -> High contact: deep emerald-teal (#0F766E)
    c_low = np.array(mcolors.to_rgb("#94A3B8"), dtype=np.float32)
    c_mid = np.array(mcolors.to_rgb("#2DD4BF"), dtype=np.float32)
    c_hi = np.array(mcolors.to_rgb("#0F766E"), dtype=np.float32)
    if t < 0.5:
        u = t * 2.0
        return (1.0 - u) * c_low + u * c_mid
    else:
        u = (t - 0.5) * 2.0
        return (1.0 - u) * c_mid + u * c_hi


# ==============================================================================
# MAIN BUILD PIPELINE
# ==============================================================================
def main():
    t_start = time.time()
    log_stage("Loading MorphoDB pure S_0..S_8 spectra, lineage, and bilateral homolog map...")

    summary = load_summary_pack()
    faces_out = np.array(summary["faces"], dtype=np.int32)[:, [0, 2, 1]].copy()

    fr_id_to_pair = {}
    fr_id_to_hemi = {}
    fr_id_to_fate = {}
    exact_lr_by_fr = {}
    for fr_s, clist in summary["frames"].items():
        fr_i = int(fr_s)
        by_pid = {}
        for c in clist:
            cid = int(c["id"])
            pid = int(c.get("pair_id", -1))
            fr_id_to_pair[(fr_i, cid)] = pid
            fr_id_to_hemi[(fr_i, cid)] = str(c.get("hemi", ""))
            fr_id_to_fate[(fr_i, cid)] = str(c.get("fate", "Unknown"))
            if pid >= 0:
                by_pid.setdefault(pid, []).append(cid)
        exact_lr_by_fr[fr_i] = [(v[0], v[1]) for v in by_pid.values() if len(v) == 2]
    del summary
    gc.collect()

    df = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet", columns=[
        "S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "fr", "id", "founder_id"
    ])
    S_cols = [f"S{l}" for l in range(9)]
    scaler = StandardScaler()
    Z_all = scaler.fit_transform(df[S_cols].values.astype(np.float64))
    df["row_idx"] = np.arange(len(df))
    fr_id_to_row = {(int(r.fr), int(r.id)): int(r.row_idx) for r in df[["fr", "id", "row_idx"]].itertuples()}

    lin = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
    children_map = {}
    for r in lin.itertuples(index=False):
        children_map.setdefault((int(r.fr), int(r.id)), []).append((int(r.frp1), int(r.ch)))
    divisions = [(k, v[0], v[1]) for k, v in children_map.items() if len(v) == 2]
    del lin
    gc.collect()

    # ==========================================================================
    # 1. COMPUTE SISTER CELL TRAJECTORIES & EXTERNAL NEIGHBORHOOD DIVERGENCE
    # ==========================================================================
    log_stage(f"Analyzing {len(divisions)} binary divisions ({2 * len(divisions)} newborn sister cells)...")
    tau_dists = {tau: [] for tau in range(36)}
    sister_tracks = []
    for mom, d1_0, d2_0 in divisions:
        c1, c2 = d1_0, d2_0
        tr = []
        for tau in range(36):
            r1 = fr_id_to_row.get(c1, -1)
            r2 = fr_id_to_row.get(c2, -1)
            if r1 < 0 or r2 < 0:
                break
            d_s = float(np.linalg.norm(Z_all[r1] - Z_all[r2]))
            tau_dists[tau].append(d_s)
            tr.append((tau, c1[0], c1[1], c2[1], d_s))
            ch1 = children_map.get(c1, [])
            ch2 = children_map.get(c2, [])
            if len(ch1) != 1 or len(ch2) != 1:
                break
            c1, c2 = ch1[0], ch2[0]
        if len(tr) >= 25:
            sister_tracks.append((mom, tr))

    # ==========================================================================
    # 2. CALIBRATED 3D CONTACT GRAPH ACROSS SAMPLED FRAMES & SISTER FRAMES
    # ==========================================================================
    log_stage("Computing calibrated 3D membrane contact graphs & cage descriptors...")
    hop_d = {1: [], 2: [], 3: [], 4: [], 5: []}
    ef_all, ed_all = [], []
    X_m = {1: [], 2: [], 3: [], 4: [], 6: [], 8: [], "all": []}
    Y_z = []

    # Cache external neighbor shape signatures on every 2nd frame for Panel h sister stratification
    ext_sig_map = {}  # (fr, cid) -> dict of {nb_cid: (f_ij, z_nb)}

    for fr in range(1, 193, 2):
        cids, verts = load_bin_mesh(fr)
        rows = np.array([fr_id_to_row.get((fr, int(c)), -1) for c in cids], dtype=np.int32)
        vm = rows >= 0
        if vm.sum() < 8:
            continue
        cids, verts, rows = cids[vm], verts[vm], rows[vm]
        Z_fr = Z_all[rows]
        nc = len(cids)
        f_dir, f_sym = calibrated_contact_graph(verts, faces_out)

        # Store external neighbor map for sister-cage comparison
        for ii in range(nc):
            nbs = np.where(f_dir[ii] > 0)[0]
            if len(nbs) > 0:
                ext_sig_map[(fr, int(cids[ii]))] = (
                    cids[nbs].astype(int),
                    f_dir[ii, nbs].astype(np.float64),
                    Z_fr[nbs].astype(np.float64),
                )

        # Collect global hop & determinism statistics on every 4th frame (fr = 1, 5, 9, ...)
        if (fr - 1) % 4 == 0:
            D_s = np.linalg.norm(Z_fr[:, None, :] - Z_fr[None, :, :], axis=-1)
            sp = shortest_path(csr_matrix((f_sym > 0).astype(np.int32)), directed=False, unweighted=True)
            iu, ju = np.triu_indices(nc, k=1)
            for h_val in (1, 2, 3, 4):
                hop_d[h_val].append(D_s[iu, ju][sp[iu, ju] == h_val])
            hop_d[5].append(D_s[iu, ju][(sp[iu, ju] >= 5) & np.isfinite(sp[iu, ju])])

            m1 = f_sym[iu, ju] > 0
            ef_all.append(f_sym[iu, ju][m1])
            ed_all.append(D_s[iu, ju][m1])

            cents = verts.mean(axis=1)
            for i in range(nc):
                nbs = np.where(f_dir[i] > 0)[0]
                if len(nbs) < 3:
                    continue
                order = nbs[np.argsort(-f_dir[i, nbs])]
                w = f_dir[i, order]
                Z_nbs = Z_fr[order]

                for m_k in (1, 2, 3, 4, 6, 8, "all"):
                    sub_idx = slice(None) if m_k == "all" else slice(0, m_k)
                    sz = Z_nbs[sub_idx]
                    sw = w[sub_idx]
                    swn = sw / (sw.sum() + 1e-12)
                    wmean = (swn[:, None] * sz).sum(axis=0)
                    wstd = np.sqrt((swn[:, None] * (sz - wmean) ** 2).sum(axis=0))
                    if len(sz) >= 3:
                        su = cents[order[sub_idx]] - cents[order[sub_idx]].mean(axis=0)
                        su /= (np.sqrt((su ** 2).mean()) + 1e-9)
                        cov_u = (swn[:, None] * su).T @ su
                        evals_u = np.linalg.eigvalsh(cov_u)
                        asym = float(np.linalg.norm((swn[:, None] * su).sum(axis=0)))
                    else:
                        evals_u = np.zeros(3)
                        asym = 0.0
                    feat = np.concatenate([wmean, wstd, sz[0], evals_u, [asym, float(sw.sum()), float(len(sz))]])
                    X_m[m_k].append(feat)
                Y_z.append(Z_fr[i])

    # Exact 1-to-1 non-contacting bilateral L-R homologs across all frames
    exact_lr_dists = []
    for fr_i, pairs in exact_lr_by_fr.items():
        for id1, id2 in pairs:
            r1 = fr_id_to_row.get((fr_i, id1), -1)
            r2 = fr_id_to_row.get((fr_i, id2), -1)
            if r1 >= 0 and r2 >= 0:
                # Exclude midline touching pairs if present in ext_sig_map
                if (fr_i, id1) in ext_sig_map and id2 in ext_sig_map[(fr_i, id1)][0]:
                    continue
                exact_lr_dists.append(float(np.linalg.norm(Z_all[r1] - Z_all[r2])))
    exact_lr_dists = np.array(exact_lr_dists)

    hop_arrays = {h_k: np.concatenate(hop_d[h_k]) for h_k in (1, 2, 3, 4, 5)}
    ef_arr = np.concatenate(ef_all)
    ed_arr = np.concatenate(ed_all)
    del hop_d, ef_all, ed_all
    gc.collect()

    # Stratify sister tracks by external 3D neighborhood similarity (excluding mutual sister contact!)
    scored_sisters = []
    for mom, tr in sister_tracks:
        if len(tr) < 29:
            continue
        ext_d_list = []
        for tau_i in range(8, 26):
            _, fr_i, id1, id2, _ = tr[tau_i]
            if (fr_i, id1) in ext_sig_map and (fr_i, id2) in ext_sig_map:
                nb1, f1, z1 = ext_sig_map[(fr_i, id1)]
                nb2, f2, z2 = ext_sig_map[(fr_i, id2)]
                m1_e = nb1 != id2
                m2_e = nb2 != id1
                if np.any(m1_e) and np.any(m2_e):
                    w1 = f1[m1_e] / (f1[m1_e].sum() + 1e-12)
                    w2 = f2[m2_e] / (f2[m2_e].sum() + 1e-12)
                    mu1 = (w1[:, None] * z1[m1_e]).sum(axis=0)
                    mu2 = (w2[:, None] * z2[m2_e]).sum(axis=0)
                    sd1 = np.sqrt((w1[:, None] * (z1[m1_e] - mu1) ** 2).sum(axis=0))
                    sd2 = np.sqrt((w2[:, None] * (z2[m2_e] - mu2) ** 2).sum(axis=0))
                    ext_d_list.append(float(np.linalg.norm(np.concatenate([mu1 - mu2, 0.5 * (sd1 - sd2)]))))
        if len(ext_d_list) >= 4:
            scored_sisters.append((float(np.mean(ext_d_list)), tr))

    del ext_sig_map
    gc.collect()

    scored_sisters.sort(key=lambda x: x[0])
    n_tert = len(scored_sisters) // 3
    sis_sim_cages = [tr for _, tr in scored_sisters[:n_tert]]
    sis_div_cages = [tr for _, tr in scored_sisters[-n_tert:]]
    log_stage(f"Sister cage tertiles ready: n = {n_tert} pairs ({2 * n_tert} cells) per group")

    # ==========================================================================
    # 3. 5-FOLD CROSS-VALIDATED NEIGHBORHOOD DETERMINISM (PANEL d)
    # ==========================================================================
    log_stage("Running 5-fold CV for neighborhood shape determinism (m = 1 .. Full cage)...")
    Y_z_arr = np.array(Y_z)
    rng = np.random.default_rng(42)
    sub_cv = rng.choice(len(Y_z_arr), size=min(5500, len(Y_z_arr)), replace=False)
    Y_cv = Y_z_arr[sub_cv]

    m_keys = [1, 2, 3, 4, 6, 8, "all"]
    cv_r = []
    cv_r2 = []
    cv_r_std = []
    for m_k in m_keys:
        X_cv = np.array(X_m[m_k])[sub_cv]
        pred_cv = np.zeros_like(Y_cv[:, 0])
        fold_rs = []
        for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(X_cv):
            reg = ExtraTreesRegressor(n_estimators=90, min_samples_leaf=3, n_jobs=2, random_state=42)
            reg.fit(X_cv[tr_i], Y_cv[tr_i, 0])
            p_te = reg.predict(X_cv[te_i])
            pred_cv[te_i] = p_te
            fold_rs.append(float(np.corrcoef(Y_cv[te_i, 0], p_te)[0, 1]))
        cv_r.append(float(np.corrcoef(Y_cv[:, 0], pred_cv)[0, 1]))
        cv_r2.append(float(r2_score(Y_cv[:, 0], pred_cv)))
        cv_r_std.append(float(np.std(fold_rs)))

    # Shuffled-cage null control
    X_null = np.array(X_m["all"])[sub_cv][rng.permutation(len(sub_cv))]
    pred_null = np.zeros_like(Y_cv[:, 0])
    for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42).split(X_null):
        reg = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=5, n_jobs=2, random_state=42)
        reg.fit(X_null[tr_i], Y_cv[tr_i, 0])
        pred_null[te_i] = reg.predict(X_null[te_i])
    null_r = float(np.corrcoef(Y_cv[:, 0], pred_null)[0, 1])
    del X_m, Y_z, Y_z_arr, X_null
    gc.collect()
    log_stage(f"CV complete: m=1 r={cv_r[0]:.3f} (R^2={cv_r2[0]:.3f}) -> Full cage r={cv_r[-1]:.3f} (R^2={cv_r2[-1]:.3f})")

    # ==========================================================================
    # EXACT ARCHITECTURAL PHYSICAL COORDINATE GRID (14.20 x 16.35 in)
    # ==========================================================================
    W_FIG, H_FIG = 14.20, 16.35
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # --- ROW 1 (y = 12.92 .. 15.92 in, HEIGHT = 3.00 in) ---
    ax_a = make_ax(0.72, 12.92, 5.90, 3.00)
    ax_b = make_ax(7.12, 12.92, 6.20, 3.00)

    # --- ROW 2 (y = 4.62 .. 11.98 in, HEIGHT = 7.36 in; HERO SPLIT + TWO SQUARES) ---
    ax_c_3d = make_ax(0.72, 4.62, 3.74, 7.36)
    ax_c_map = make_ax(5.02, 4.62, 4.12, 7.36)
    ax_d = make_ax(10.08, 8.74, 3.24, 3.24)
    ax_e = make_ax(10.08, 4.62, 3.24, 3.24)

    # --- ROW 3 (y = 0.68 .. 3.68 in, HEIGHT = 3.00 in; ax_f labels fit inside 0.72..1.50 in!) ---
    ax_f = make_ax(1.52, 0.68, 2.94, 3.00)
    ax_g = make_ax(5.18, 0.68, 3.68, 3.00)
    ax_h = make_ax(9.64, 0.68, 3.68, 3.00)

    # ==========================================================================
    # LOAD SHOWCASE FRAME t = 20 (fr = 21, N = 88 CELLS) FOR PANELS a & c
    # ==========================================================================
    log_stage("Rendering Panel a (3D neighborhood cage sculpting cell #6 at t = 20)...")
    cids_21, verts_21 = load_bin_mesh(21)
    nc_21 = len(cids_21)
    cid_to_idx21 = {int(c): k for k, c in enumerate(cids_21)}
    rows_21 = np.array([fr_id_to_row[(21, int(c))] for c in cids_21])
    Z_21 = Z_all[rows_21]
    D_21 = np.linalg.norm(Z_21[:, None, :] - Z_21[None, :, :], axis=-1)
    f_dir_21, f_sym_21 = calibrated_contact_graph(verts_21, faces_out)

    # Focal cell: id = 6 (idx = 4), with 8 contacting neighbors & opposite-side twin id = 33 (idx = 29)
    focal_idx = cid_to_idx21[6]
    twin_idx = cid_to_idx21[33]
    nb_idxs = np.where(f_dir_21[focal_idx] > 0)[0]
    nb_idxs = nb_idxs[np.argsort(-f_dir_21[focal_idx, nb_idxs])]  # sorted n1..n8 by decreasing f_ij
    f_nbs = f_dir_21[focal_idx, nb_idxs]
    f_max_focal = float(f_nbs.max())

    # Orient local neighborhood so outward apical normal of cell #6 points toward camera (+Z):
    # all 8 neighbors arrange like a petal crown around cell #6 without blocking it!
    c_focal = verts_21[focal_idx].mean(axis=0)
    c_emb21 = verts_21.reshape(-1, 3).mean(axis=0)
    e_apical = c_focal - c_emb21
    e_apical /= (np.linalg.norm(e_apical) + 1e-9)
    ref_up = np.array([0.0, 1.0, 0.0]) if abs(e_apical[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e_ax_x = np.cross(ref_up, e_apical)
    e_ax_x /= np.linalg.norm(e_ax_x)
    e_ax_y = np.cross(e_apical, e_ax_x)
    R_a = rotation_matrix_ypr(14.0, -12.0, 10.0) @ np.vstack([e_ax_x, e_ax_y, e_apical])
    v_loc_all = verts_21 - c_focal[None, None, :]
    v_loc_rot = np.einsum("ij,cvj->cvi", R_a, v_loc_all)

    # Exact 300 px/in canvas for Panel a: 5.90 x 3.00 in -> 1770 x 900 px (3 cols of 590 x 900 px)
    W_A_COL, H_A_COL = 590, 900
    H_A_RENDER = 610
    PAD_A_TOP = 155
    PAD_A_BOT = H_A_COL - H_A_RENDER - PAD_A_TOP

    cage_idxs = np.concatenate([[focal_idx], nb_idxs])
    v_cage_base = v_loc_rot[cage_idxs].copy()  # (9, 162, 3), index 0 = focal, 1..8 = n1..n8
    cents_cage = v_cage_base.mean(axis=1)

    # Exploded cage for Col 1: pull each neighbor radially outward by 34% so facets & central cell shine
    v_cage_exp = v_cage_base.copy()
    for k_nb in range(1, len(cage_idxs)):
        dir_out = cents_cage[k_nb] - cents_cage[0]
        v_cage_exp[k_nb] += 0.36 * dir_out[None, :]
    max_r_a = float(np.max(np.linalg.norm(v_cage_exp.reshape(-1, 3), axis=1))) * 1.06

    rgb_cage = np.zeros((len(cage_idxs), 3), dtype=np.float32)
    rgb_cage[0] = np.array(mcolors.to_rgb("#F59E0B"), dtype=np.float32)  # Vivid Gold focal cell
    for k_nb in range(1, len(cage_idxs)):
        rgb_cage[k_nb] = contact_cmap_rgb(float(f_nbs[k_nb - 1]), f_max_focal)

    # Col 1: Exploded 8-neighbor cage around focal cell
    im_a1, _ = render_multicell_scene(
        v_cage_exp, faces_out, rgb_cage, np.ones(len(cage_idxs), dtype=bool),
        W_A_COL, H_A_RENDER, max_r_a, zoom=0.88, ss=3
    )

    # Col 2: ONLY focal cell + #1 largest-contact neighbor (other 7 as ultra-faint ghost wireframe)
    rgb_a2 = rgb_cage.copy()
    rgb_a2[2:] = np.array(mcolors.to_rgb("#CBD5E1"), dtype=np.float32)
    op_a2 = np.zeros(len(cage_idxs), dtype=bool)
    op_a2[0] = True
    op_a2[1] = True
    im_a2, _ = render_multicell_scene(
        v_cage_base, faces_out, rgb_a2, op_a2,
        W_A_COL, H_A_RENDER, max_r_a, zoom=0.88, ss=3, ghost_alpha_base=0.07, ghost_fresnel=0.22
    )

    # Col 3: Full intact 8-neighbor cage enclosing central cell (front-most 2 neighbors translucent glass so focal cell glows inside)
    op_a3 = np.ones(len(cage_idxs), dtype=bool)
    front_order = np.argsort(-cents_cage[1:, 2]) + 1
    op_a3[front_order[:2]] = False
    im_a3, _ = render_multicell_scene(
        v_cage_base, faces_out, rgb_cage, op_a3,
        W_A_COL, H_A_RENDER, max_r_a, zoom=0.88, ss=3, ghost_alpha_base=0.20, ghost_fresnel=0.45
    )

    canvas_a = np.full((H_A_COL, W_A_COL * 3, 3), 255, dtype=np.uint8)
    for k_col, im_col in enumerate((im_a1, im_a2, im_a3)):
        x0_c = k_col * W_A_COL
        canvas_a[PAD_A_TOP : PAD_A_TOP + H_A_RENDER, x0_c : x0_c + W_A_COL] = im_col

    ax_a.set_xlim(0, W_A_COL * 3)
    ax_a.set_ylim(H_A_COL, 0)
    ax_a.imshow(canvas_a, extent=[0, W_A_COL * 3, H_A_COL, 0], aspect="equal", interpolation="lanczos")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    a_titles = [
        ("Exploded 3D neighbor cage", f"Central cell #6 + {len(nb_idxs)} neighbors", "#0F766E"),
        ("1 neighbor: partial facet", f"Top contact $f_{{i,1}} = {f_nbs[0]*100:.1f}\\%$ area", "#0D9488"),
        ("Full cage: complete shape", f"All {len(nb_idxs)} neighbors ($\\sum f = {f_nbs.sum()*100:.0f}\\%$)", "#B45309"),
    ]
    for k_col, (t_top, t_bot, col_bd) in enumerate(a_titles):
        xc = (k_col + 0.5) * W_A_COL
        if k_col > 0:
            ax_a.plot([k_col * W_A_COL, k_col * W_A_COL], [65, H_A_COL - 65], ":", color="#CBD5E1", lw=0.95, zorder=4)
        ax_a.text(
            xc, 66, t_top, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=col_bd, lw=0.85), zorder=5
        )
        ax_a.text(
            xc, H_A_COL - 58, t_bot, ha="center", va="center", fontsize=7.3, fontweight="bold", color=col_bd,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", lw=0.65), zorder=5
        )

    style_panel(ax_a, grid=False)
    add_panel_header(
        fig, 0.72, 15.92, "a",
        "Physical 3D neighborhood sculpts cell shape ($t = 20$)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL b: SISTER CELLS FROM CYTOKINESIS TO INTERPHASE DIVERGENCE IN 3D
    # ==========================================================================
    log_stage("Rendering Panel b (3D sister cells: Mother -> tau=0 cytokinesis -> tau=20 diverged)...")
    # Showcase division: Mother (50, 75) -> Newborn sisters (51, 81) & (51, 82) [d_shape=0.82]
    # -> Mid-cycle sisters (71, 96) & (71, 97) [d_shape=4.23]
    cids_50, verts_50 = load_bin_mesh(50)
    cids_51, verts_51 = load_bin_mesh(51)
    cids_71, verts_71 = load_bin_mesh(71)

    idx_mom = int(np.where(cids_50 == 75)[0][0])
    idx_s0_1 = int(np.where(cids_51 == 81)[0][0])
    idx_s0_2 = int(np.where(cids_51 == 82)[0][0])
    idx_s20_1 = int(np.where(cids_71 == 96)[0][0])
    idx_s20_2 = int(np.where(cids_71 == 97)[0][0])

    d_sis_tau0 = float(np.linalg.norm(Z_all[fr_id_to_row[(51, 81)]] - Z_all[fr_id_to_row[(51, 82)]]))
    d_sis_tau20 = float(np.linalg.norm(Z_all[fr_id_to_row[(71, 96)]] - Z_all[fr_id_to_row[(71, 97)]]))

    # Exact 300 px/in canvas for Panel b: 6.20 x 3.00 in -> 1860 x 900 px (3 cols of 620 x 900 px)
    W_B_COL, H_B_COL = 620, 900
    H_B_RENDER = 610
    PAD_B_TOP = 155

    # Stage 1: Mother (50, 75) + nearest 7 local cage neighbors as translucent shell
    c_m50 = verts_50[idx_mom].mean(axis=0)
    d_m50 = np.linalg.norm(verts_50.mean(axis=1) - c_m50[None, :], axis=1)
    loc_50 = np.argsort(d_m50)[:8]
    R_b_mom = rotation_matrix_ypr(22.0, -16.0, 18.0)
    v_b1 = np.einsum("ij,cvj->cvi", R_b_mom, verts_50[loc_50] - c_m50[None, None, :])
    rgb_b1 = np.tile(np.array(mcolors.to_rgb("#CBD5E1"), dtype=np.float32), (len(loc_50), 1))
    rgb_b1[0] = np.array(mcolors.to_rgb("#7C3AED"), dtype=np.float32)  # Mother violet
    op_b1 = np.zeros(len(loc_50), dtype=bool)
    op_b1[0] = True
    max_r_b1 = float(np.max(np.linalg.norm(v_b1.reshape(-1, 3), axis=1))) * 1.05
    im_b1, _ = render_multicell_scene(
        v_b1, faces_out, rgb_b1, op_b1, W_B_COL, H_B_RENDER, max_r_b1, zoom=0.88, ss=3,
        ghost_alpha_base=0.14, ghost_fresnel=0.38
    )

    # Stage 2: Newborn sisters (51, 81) & (51, 82) at tau = 0 oriented broadside across cleavage furrow!
    c_pair51 = 0.5 * (verts_51[idx_s0_1].mean(axis=0) + verts_51[idx_s0_2].mean(axis=0))
    d_p51 = np.linalg.norm(verts_51.mean(axis=1) - c_pair51[None, :], axis=1)
    other_51 = [k for k in np.argsort(d_p51) if k not in (idx_s0_1, idx_s0_2)][:7]
    loc_51 = np.array([idx_s0_1, idx_s0_2] + other_51, dtype=int)

    e_sis = verts_51[idx_s0_2].mean(axis=0) - verts_51[idx_s0_1].mean(axis=0)
    e_sis /= (np.linalg.norm(e_sis) + 1e-9)
    tmp_up = np.array([0.0, 1.0, 0.0]) if abs(e_sis[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e_y = tmp_up - np.dot(tmp_up, e_sis) * e_sis
    e_y /= np.linalg.norm(e_y)
    e_z = np.cross(e_sis, e_y)
    R_sis = rotation_matrix_ypr(10.0, -14.0, 0.0) @ np.vstack([e_sis, e_y, e_z])

    v_b2 = np.einsum("ij,cvj->cvi", R_sis, verts_51[loc_51] - c_pair51[None, None, :])
    rgb_b2 = np.tile(np.array(mcolors.to_rgb("#CBD5E1"), dtype=np.float32), (len(loc_51), 1))
    rgb_b2[0] = np.array(mcolors.to_rgb("#E11D48"), dtype=np.float32)  # Sister d1 Rose
    rgb_b2[1] = np.array(mcolors.to_rgb("#FB7185"), dtype=np.float32)  # Sister d2 Coral-Rose
    op_b2 = np.zeros(len(loc_51), dtype=bool)
    op_b2[0] = True
    op_b2[1] = True
    max_r_b2 = float(np.max(np.linalg.norm(v_b2.reshape(-1, 3), axis=1))) * 1.05
    im_b2, _ = render_multicell_scene(
        v_b2, faces_out, rgb_b2, op_b2, W_B_COL, H_B_RENDER, max_r_b2, zoom=0.88, ss=3,
        ghost_alpha_base=0.13, ghost_fresnel=0.36
    )

    # Stage 3: Mid-cycle diverged sisters (71, 96) & (71, 97) at tau = 20 rendered side-by-side (volume-normalized pure shape!)
    vt_d1 = orient_principal_view(normalize_cell_shape_mesh(verts_71[idx_s20_1], faces_out))
    vt_d2 = orient_principal_view(normalize_cell_shape_mesh(verts_71[idx_s20_2], faces_out))
    vt_d1_shift = vt_d1 + np.array([-1.32, 0.0, 0.0], dtype=np.float32)
    vt_d2_shift = vt_d2 + np.array([+1.32, 0.0, 0.0], dtype=np.float32)
    v_b3 = np.stack([vt_d1_shift, vt_d2_shift], axis=0)
    rgb_b3 = np.array([
        mcolors.to_rgb("#E11D48"),
        mcolors.to_rgb("#2563EB"),
    ], dtype=np.float32)
    max_r_b3 = float(np.max(np.linalg.norm(v_b3.reshape(-1, 3), axis=1))) * 1.06
    im_b3, _ = render_multicell_scene(
        v_b3, faces_out, rgb_b3, np.array([True, True]), W_B_COL, H_B_RENDER, max_r_b3, zoom=0.88, ss=3
    )

    del verts_50, verts_51, verts_71
    gc.collect()

    canvas_b = np.full((H_B_COL, W_B_COL * 3, 3), 255, dtype=np.uint8)
    for k_col, im_col in enumerate((im_b1, im_b2, im_b3)):
        x0_c = k_col * W_B_COL
        canvas_b[PAD_B_TOP : PAD_B_TOP + H_B_RENDER, x0_c : x0_c + W_B_COL] = im_col

    ax_b.set_xlim(0, W_B_COL * 3)
    ax_b.set_ylim(H_B_COL, 0)
    ax_b.imshow(canvas_b, extent=[0, W_B_COL * 3, H_B_COL, 0], aspect="equal", interpolation="lanczos")
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    b_titles = [
        ("Mother before division", "$\\tau = -1$ ($t = 49$, rounding)", "#7C3AED"),
        ("Just after division ($\\tau = 0$)", f"Shared cage: $d_{{\\mathrm{{shape}}}} = {d_sis_tau0:.2f}$", "#E11D48"),
        ("Mid-cycle sisters ($\\tau = 20$)", f"Diverged cages: $d_{{\\mathrm{{shape}}}} = {d_sis_tau20:.2f}$", "#1D4ED8"),
    ]
    for k_col, (t_top, t_bot, col_bd) in enumerate(b_titles):
        xc = (k_col + 0.5) * W_B_COL
        if k_col > 0:
            ax_b.plot([k_col * W_B_COL, k_col * W_B_COL], [65, H_B_COL - 65], ":", color="#CBD5E1", lw=0.95, zorder=4)
        ax_b.text(
            xc, 66, t_top, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=col_bd, lw=0.85), zorder=5
        )
        ax_b.text(
            xc, H_B_COL - 58, t_bot, ha="center", va="center", fontsize=7.3, fontweight="bold", color=col_bd,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", lw=0.65), zorder=5
        )
    # Label d_1 and d_2 under Stage 3
    ax_b.text(2 * W_B_COL + W_B_COL * 0.28, PAD_B_TOP + H_B_RENDER - 36, "$d_1$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#E11D48")
    ax_b.text(2 * W_B_COL + W_B_COL * 0.72, PAD_B_TOP + H_B_RENDER - 36, "$d_2$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2563EB")

    style_panel(ax_b, grid=False)
    add_panel_header(
        fig, 7.12, 15.92, "b",
        "Sister cells from cytokinesis ($\\tau = 0$) to interphase divergence",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # HERO PANEL c: 3D PHYSICAL EMBRYO <-> HARMONIC SHAPE SPACE AT t = 20 (N=88)
    # ==========================================================================
    log_stage("Rendering Hero Panel c (3D physical embryo <-> harmonic t-SNE(PCA) at t = 20, N = 88)...")

    # Select 3 newborn sister pairs at fr = 21 (tau = 0) completely disjoint from {focal, twin} U nb_idxs!
    reserved_idxs = set([focal_idx, twin_idx] + list(nb_idxs))
    sis_candidates_21 = []
    for (fr_m, id_m), chs in children_map.items():
        if fr_m == 20 and len(chs) == 2:
            c1_id, c2_id = chs[0][1], chs[1][1]
            if c1_id in cid_to_idx21 and c2_id in cid_to_idx21:
                i1, i2 = cid_to_idx21[c1_id], cid_to_idx21[c2_id]
                if i1 not in reserved_idxs and i2 not in reserved_idxs:
                    sis_candidates_21.append((float(D_21[i1, i2]), i1, i2, c1_id, c2_id))
    sis_candidates_21.sort(key=lambda x: x[0])
    chosen_sis_21 = sis_candidates_21[:3]  # 3 newborn sister pairs = 6 cells!

    SIS_COLORS = ["#E11D48", "#7C3AED", "#2563EB"]  # S1 Rose, S2 Violet, S3 Cobalt

    # Orient 3D embryo at fr = 21 along Left-Right symmetry axis with focal + twin + sisters facing front!
    cents_21 = verts_21.mean(axis=1) - verts_21.reshape(-1, 3).mean(axis=0)
    e_lr = cents_21[twin_idx] - cents_21[focal_idx]
    e_lr /= np.linalg.norm(e_lr)
    spot_idxs = [focal_idx, twin_idx] + list(nb_idxs) + [x[1] for x in chosen_sis_21] + [x[2] for x in chosen_sis_21]
    e_front = cents_21[spot_idxs].mean(axis=0)
    e_front -= np.dot(e_front, e_lr) * e_lr
    e_front /= np.linalg.norm(e_front)
    e_up = np.cross(e_front, e_lr)
    e_up /= np.linalg.norm(e_up)
    R_c3d = np.vstack([e_lr, e_up, e_front]).astype(np.float32)

    v_21_centered = verts_21 - verts_21.reshape(-1, 3).mean(axis=0)[None, None, :]
    v_21_rot = np.einsum("ij,cvj->cvi", R_c3d, v_21_centered)
    # Shift slightly upward inside tall 3.92 x 7.36 in box so legend & summary card sit cleanly below!
    max_r_c = float(np.max(np.linalg.norm(v_21_rot.reshape(-1, 3), axis=1))) * 1.05

    rgb_21 = np.tile(np.array(mcolors.to_rgb("#CBD5E1"), dtype=np.float32), (nc_21, 1))
    op_21 = np.zeros(nc_21, dtype=bool)

    rgb_21[focal_idx] = np.array(mcolors.to_rgb("#F59E0B"), dtype=np.float32)
    op_21[focal_idx] = True
    rgb_21[twin_idx] = np.array(mcolors.to_rgb("#F59E0B"), dtype=np.float32)
    op_21[twin_idx] = True

    for k_nb, idx_nb in enumerate(nb_idxs):
        rgb_21[idx_nb] = contact_cmap_rgb(float(f_nbs[k_nb]), f_max_focal)
        op_21[idx_nb] = True

    for k_s, (_, i1, i2, _, _) in enumerate(chosen_sis_21):
        c_s = np.array(mcolors.to_rgb(SIS_COLORS[k_s]), dtype=np.float32)
        rgb_21[i1] = c_s
        rgb_21[i2] = c_s
        op_21[i1] = True
        op_21[i2] = True

    n_spot = int(op_21.sum())       # 1 + 1 + 8 + 6 = 16 cells
    n_bg_21 = nc_21 - n_spot        # 72 cells (16 + 72 = 88 cells!)

    # Exact 300 px/in canvas for ax_c_3d (3.74 x 7.36 in -> 1122 x 2208 px)
    W_C3D, H_C3D = 1122, 2208
    H_EMBRYO = 1320
    PAD_C_TOP = 165
    im_emb_21, px_xy_21 = render_multicell_scene(
        v_21_rot, faces_out, rgb_21, op_21, W_C3D, H_EMBRYO, max_r_c, zoom=0.90, ss=3,
        ghost_alpha_base=0.15, ghost_fresnel=0.40
    )
    del verts_21, v_21_centered, v_21_rot
    gc.collect()

    canvas_c3d = np.full((H_C3D, W_C3D, 3), 255, dtype=np.uint8)
    canvas_c3d[PAD_C_TOP : PAD_C_TOP + H_EMBRYO, :] = im_emb_21

    ax_c_3d.set_xlim(0, W_C3D)
    ax_c_3d.set_ylim(H_C3D, 0)
    ax_c_3d.imshow(canvas_c3d, extent=[0, W_C3D, H_C3D, 0], aspect="equal", interpolation="lanczos")
    ax_c_3d.set_xticks([])
    ax_c_3d.set_yticks([])

    # Subtitle banner inside ax_c_3d
    ax_c_3d.text(
        W_C3D * 0.5, 68, "3D physical embryo ($t = 20$, $N = 88$ cells)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8), zorder=6
    )

    # Bilateral axis line on 3D embryo
    mid_x_emb = 0.5 * (px_xy_21[focal_idx, 0] + px_xy_21[twin_idx, 0])
    ax_c_3d.plot(
        [mid_x_emb, mid_x_emb], [PAD_C_TOP + 55, PAD_C_TOP + H_EMBRYO - 55],
        "--", color="#475569", lw=1.15, alpha=0.80, zorder=5
    )
    ax_c_3d.text(
        mid_x_emb, PAD_C_TOP + 42, "L–R symmetry plane",
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.55, alpha=0.94), zorder=6
    )

    # Label focal star, twin triangle, top/grazing neighbors, and newborn sisters on 3D embryo
    def draw_3d_tag(idx_c, label_str, fg_col="white"):
        xp = px_xy_21[idx_c, 0]
        yp = PAD_C_TOP + px_xy_21[idx_c, 1]
        t_obj = ax_c_3d.text(
            xp, yp, label_str, ha="center", va="center", fontsize=7.6, fontweight="bold", color=fg_col, zorder=8
        )
        t_obj.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    draw_3d_tag(focal_idx, "★", "#FEF08A")
    draw_3d_tag(twin_idx, "▲", "#FEF08A")
    draw_3d_tag(nb_idxs[0], "n1")
    draw_3d_tag(nb_idxs[1], "n2")
    draw_3d_tag(nb_idxs[-1], f"n{len(nb_idxs)}")
    for k_s, (_, i1, i2, _, _) in enumerate(chosen_sis_21):
        xm = 0.5 * (px_xy_21[i1, 0] + px_xy_21[i2, 0])
        ym = PAD_C_TOP + 0.5 * (px_xy_21[i1, 1] + px_xy_21[i2, 1])
        t_s = ax_c_3d.text(
            xm, ym, f"S{k_s + 1}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=8
        )
        t_s.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#0F172A")])

    # Clean quantitative key card in lower portion of ax_c_3d (y = 1530 .. 2150 px)
    card_y0 = PAD_C_TOP + H_EMBRYO + 45
    ax_c_3d.add_patch(FancyBboxPatch(
        (58, card_y0), W_C3D - 116, H_C3D - card_y0 - 55,
        boxstyle="round,pad=14", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.95, zorder=4
    ))
    d_twin_21 = float(D_21[focal_idx, twin_idx])
    d_nb_min = float(D_21[focal_idx, nb_idxs[0]])
    d_nb_max = float(D_21[focal_idx, nb_idxs[-1]])
    r_fd_21 = float(np.corrcoef(f_nbs, D_21[focal_idx, nb_idxs])[0, 1])

    lines_card = [
        ("Spotlighted motifs ($16 + 72 = 88$ cells):", "#0F172A", True),
        (f"• Newborn sisters S1–S3 (3 pairs = 6 cells): $d_{{\\mathrm{{shape}}}} = {chosen_sis_21[0][0]:.2f}$–${chosen_sis_21[2][0]:.2f}$", "#BE123C", False),
        (f"• Focal ★ (#6) & L–R twin ▲ (#33): $d_{{\\mathrm{{shape}}}} = {d_twin_21:.2f}$ (5 hops apart)", "#B45309", False),
        (f"• Broad-contact n1 ($f = {f_nbs[0]*100:.1f}\\%$): $d_{{\\mathrm{{shape}}}} = {d_nb_min:.2f}$ (close to ★)", "#0F766E", False),
        (f"• Grazing n{len(nb_idxs)} ($f = {f_nbs[-1]*100:.1f}\\%$): $d_{{\\mathrm{{shape}}}} = {d_nb_max:.2f}$ (far; $r = {r_fd_21:.2f}$)", "#475569", False),
    ]
    for idx_ln, (txt_ln, col_ln, is_hdr) in enumerate(lines_card):
        ax_c_3d.text(
            84, card_y0 + 70 + idx_ln * 108, txt_ln,
            ha="left", va="center", fontsize=7.2 if is_hdr else 6.65,
            fontweight="bold" if is_hdr else "normal", color=col_ln, zorder=6
        )

    style_panel(ax_c_3d, grid=False)

    # --- Right half of Hero c: Harmonic t-SNE(PCA) on pure S_0..S_8 at t = 20 (N = 88 cells) ---
    emb_21 = TSNE(
        n_components=2, perplexity=16, random_state=42, init="pca", learning_rate="auto", max_iter=1500
    ).fit_transform(Z_21)

    bg_mask_21 = ~op_21
    ax_c_map.scatter(
        emb_21[bg_mask_21, 0], emb_21[bg_mask_21, 1],
        s=36, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.55, alpha=0.82, zorder=2,
        label=f"Other blastomeres ($n = {n_bg_21}$)"
    )

    # Spokes from focal cell ★ to its 8 physical 1-hop neighbors (thickness & color = shared contact f_ij!)
    xf_m, yf_m = emb_21[focal_idx]
    for k_nb, idx_nb in enumerate(nb_idxs):
        xn_m, yn_m = emb_21[idx_nb]
        c_nb = contact_cmap_rgb(float(f_nbs[k_nb]), f_max_focal)
        lw_nb = 0.85 + 2.2 * (float(f_nbs[k_nb]) / f_max_focal)
        ls_nb = "-" if k_nb < 3 else "--"
        ax_c_map.plot([xf_m, xn_m], [yf_m, yn_m], ls=ls_nb, color=c_nb, lw=lw_nb, alpha=0.85, zorder=3)
        ax_c_map.scatter(
            [xn_m], [yn_m], s=62, marker="o", facecolor=c_nb, edgecolor="#0F172A", lw=0.75, zorder=6
        )

    # Label key neighbors n1, n2, n8 cleanly with smart radial offset away from focal cell
    for k_lbl in (0, 1, len(nb_idxs) - 1):
        idx_nb = nb_idxs[k_lbl]
        xn_m, yn_m = emb_21[idx_nb]
        vx, vy = xn_m - xf_m, yn_m - yf_m
        vn = np.hypot(vx, vy) + 1e-9
        span_x = emb_21[:, 0].ptp()
        span_y = emb_21[:, 1].ptp()
        ox = 0.048 * span_x * (vx / vn)
        oy = 0.042 * span_y * (vy / vn)
        c_nb = contact_cmap_rgb(float(f_nbs[k_lbl]), f_max_focal)
        ax_c_map.text(
            xn_m + ox, yn_m + oy, f"n{k_lbl + 1} ({f_nbs[k_lbl]*100:.0f}%)",
            fontsize=6.8, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=c_nb, lw=0.75, alpha=0.94), zorder=9
        )

    # Focal cell ★ (#6) and opposite-side bilateral twin ▲ (#33)
    xt_m, yt_m = emb_21[twin_idx]
    ax_c_map.plot([xf_m, xt_m], [yf_m, yt_m], "-", color="#D97706", lw=2.2, zorder=7)
    mid_ft = 0.5 * (emb_21[focal_idx] + emb_21[twin_idx])
    dx_ft, dy_ft = xt_m - xf_m, yt_m - yf_m
    ax_c_map.add_patch(Ellipse(
        mid_ft, width=np.hypot(dx_ft, dy_ft) + 1.5, height=1.25,
        angle=np.rad2deg(np.arctan2(dy_ft, dx_ft)),
        facecolor=mcolors.to_rgba("#F59E0B", 0.16), edgecolor="#D97706", lw=1.15, ls="--", zorder=4
    ))
    ax_c_map.scatter([xf_m], [yf_m], s=145, marker="*", facecolor="#F59E0B", edgecolor="#0F172A", lw=0.95, zorder=8)
    ax_c_map.scatter([xt_m], [yt_m], s=82, marker="^", facecolor="#F59E0B", edgecolor="#0F172A", lw=0.90, zorder=8)
    ax_c_map.annotate(
        f"★ Focal #6 & ▲ L–R twin #33\n($d_{{\\mathrm{{shape}}}} = {d_twin_21:.2f}$, opposite sides!)",
        xy=mid_ft, xytext=(mid_ft[0] - 0.22 * emb_21[:, 0].ptp(), mid_ft[1] + 0.11 * emb_21[:, 1].ptp()),
        fontsize=6.9, fontweight="bold", color="#92400E",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.95, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.8), zorder=10
    )

    # 3 Newborn sister pairs S1..S3 (tau = 0) with non-overlapping label positions
    sis_lbl_shifts = [
        (+0.11, -0.055),  # S1: lower-right of dyad
        (-0.11, +0.015),  # S2: left of dyad
        (+0.01, +0.060),  # S3: cleanly above dyad
    ]
    for k_s, (d_val, i1, i2, _, _) in enumerate(chosen_sis_21):
        col_s = SIS_COLORS[k_s]
        p1, p2 = emb_21[i1], emb_21[i2]
        ax_c_map.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color=col_s, lw=2.2, zorder=7)
        mid_s = 0.5 * (p1 + p2)
        dxs, dys = p2[0] - p1[0], p2[1] - p1[1]
        ax_c_map.add_patch(Ellipse(
            mid_s, width=np.hypot(dxs, dys) + 1.35, height=1.10,
            angle=np.rad2deg(np.arctan2(dys, dxs)),
            facecolor=mcolors.to_rgba(col_s, 0.14), edgecolor=col_s, lw=1.1, zorder=5
        ))
        ax_c_map.scatter([p1[0], p2[0]], [p1[1], p2[1]], s=56, marker="D", facecolor=col_s, edgecolor="#0F172A", lw=0.75, zorder=8)
        sx_f, sy_f = sis_lbl_shifts[k_s]
        ax_c_map.text(
            mid_s[0] + sx_f * emb_21[:, 0].ptp(), mid_s[1] + sy_f * emb_21[:, 1].ptp(),
            f"S{k_s + 1} ($d={d_val:.2f}$)",
            fontsize=6.7, fontweight="bold", color=col_s, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=col_s, lw=0.7, alpha=0.95), zorder=9
        )

    x0_m, x1_m = emb_21[:, 0].min(), emb_21[:, 0].max()
    y0_m, y1_m = emb_21[:, 1].min(), emb_21[:, 1].max()
    ax_c_map.set_xlim(x0_m - 0.18 * (x1_m - x0_m), x1_m + 0.15 * (x1_m - x0_m))
    ax_c_map.set_ylim(y0_m - 0.12 * (y1_m - y0_m), y1_m + 0.34 * (y1_m - y0_m))
    ax_c_map.set_xlabel("Harmonic t-SNE 1 (PCA-initialized on $S_0 \\dots S_8$)")
    ax_c_map.set_ylabel("Harmonic t-SNE 2 (PCA-initialized on $S_0 \\dots S_8$)")

    # Inside-top subtitle banner matching ax_c_3d (zero collision with header c!)
    ax_c_map.text(
        0.50, 0.969, "Harmonic shape space ($t = 20$, $N = 88$ cells)",
        transform=ax_c_map.transAxes, ha="center", va="center",
        fontsize=8.3, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8), zorder=11
    )

    leg_c_handles = [
        Line2D([0], [0], marker="D", color="#E11D48", lw=1.8, label="Newborn sister pairs S1–S3 (3 pairs = 6 cells, $\\tau=0$)",
               markerfacecolor="#E11D48", markeredgecolor="#0F172A", markersize=5.3),
        Line2D([0], [0], marker="*", color="#D97706", lw=1.8, label="Focal cell ★ (#6) & opposite L–R twin ▲ (#33)",
               markerfacecolor="#F59E0B", markeredgecolor="#0F172A", markersize=8.2),
        Line2D([0], [0], marker="o", color="#0F766E", lw=2.0, label="Broad-contact 3D neighbors (n1, n2: high $f_{ij}$)",
               markerfacecolor="#0F766E", markeredgecolor="#0F172A", markersize=5.5),
        Line2D([0], [0], marker="o", color="#94A3B8", lw=1.0, ls="--", label="Grazing 3D neighbors (n7, n8: low $f_{ij}$, scattered)",
               markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=5.5),
        Line2D([0], [0], marker="o", color="w", label=f"Other blastomeres ($n = {n_bg_21}$)",
               markerfacecolor="#E2E8F0", markeredgecolor="#94A3B8", markersize=5.3),
    ]
    ax_c_map.legend(
        handles=leg_c_handles, loc="upper right", bbox_to_anchor=(0.985, 0.932),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=6.35, labelspacing=0.32
    )
    style_panel(ax_c_map, grid=True)
    add_panel_header(
        fig, 0.72, 11.98, "c",
        "What 'close' means in shape space: physical embryo vs. harmonic shape space ($t = 20$)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL d (TOP-RIGHT SQUARE): WHOLE NEIGHBORHOOD DETERMINES CELL SHAPE
    # ==========================================================================
    log_stage("Rendering Panel d (whole-neighborhood shape determinism vs. m neighbors)...")
    x_pos_d = np.arange(len(m_keys))
    x_lbl_d = ["1", "2", "3", "4", "6", "8", "Full\ncage"]

    ax_d.fill_between(
        x_pos_d,
        np.array(cv_r) - np.array(cv_r_std),
        np.array(cv_r) + np.array(cv_r_std),
        color="#0D9488", alpha=0.16, zorder=2
    )
    ax_d.plot(
        x_pos_d, cv_r, "o-", color="#0F766E", lw=2.2, markersize=5.6,
        markerfacecolor="#0F766E", markeredgecolor="#0F172A", markeredgewidth=0.75, zorder=5,
        label="Cross-validated Pearson $r$ ($S_0$)"
    )
    ax_d.plot(
        x_pos_d, cv_r2, "s--", color="#2563EB", lw=1.85, markersize=4.8,
        markerfacecolor="#2563EB", markeredgecolor="#0F172A", markeredgewidth=0.70, zorder=4,
        label="Explained variance $R^2$ ($S_0$)"
    )
    ax_d.axhline(
        null_r, color="#64748B", ls="-.", lw=1.1, zorder=2,
        label=f"Random-cage null ($r = {null_r:+.2f}$)"
    )

    ax_d.annotate(
        f"1 neighbor (in part):\n$r = {cv_r[0]:.2f}$, $R^2 = {cv_r2[0]:.2f}$",
        xy=(0, cv_r[0]), xytext=(0.65, 0.21),
        fontsize=6.7, fontweight="bold", color="#115E59",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.65), zorder=7
    )
    ax_d.annotate(
        f"Full 3D cage $\\mathcal{{N}}(i)$:\n$r = {cv_r[-1]:.2f}$, $R^2 = {cv_r2[-1]:.2f}$",
        xy=(len(m_keys) - 1, cv_r[-1]), xytext=(2.85, 0.80),
        fontsize=6.7, fontweight="bold", color="#0F172A",
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=0.9, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.7), zorder=7
    )

    ax_d.set_xticks(x_pos_d)
    ax_d.set_xticklabels(x_lbl_d)
    ax_d.set_xlim(-0.4, len(m_keys) - 0.55)
    ax_d.set_ylim(-0.08, 0.94)
    ax_d.set_xlabel("Contacting 3D neighbors included ($m$, ranked by $f_{ij}$)")
    ax_d.set_ylabel("Shape predictability ($r$ / $R^2$, 5-fold CV)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.3)
    style_panel(ax_d, grid=True)
    add_panel_header(fig, 10.08, 11.98, "d", "Whole 3D neighborhood determines cell shape", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL e (BOTTOM-RIGHT SQUARE): PAIRWISE COUPLING SCALES WITH SHARED CONTACT
    # ==========================================================================
    log_stage("Rendering Panel e (1-hop neighbor shape distance vs. shared contact fraction f_ij)...")
    # Compute 8 equal-count quantiles of shared membrane contact fraction ef_arr
    q_edges = np.percentile(ef_arr, np.linspace(0, 100, 9))
    bin_f_med, bin_d_med, bin_d_q25, bin_d_q75 = [], [], [], []
    for b_i in range(8):
        if b_i < 7:
            mb = (ef_arr >= q_edges[b_i]) & (ef_arr < q_edges[b_i + 1])
        else:
            mb = (ef_arr >= q_edges[b_i]) & (ef_arr <= q_edges[b_i + 1])
        bin_f_med.append(float(np.median(ef_arr[mb]) * 100.0))
        bin_d_med.append(float(np.median(ed_arr[mb])))
        bin_d_q25.append(float(np.percentile(ed_arr[mb], 25)))
        bin_d_q75.append(float(np.percentile(ed_arr[mb], 75)))

    bin_f_med = np.array(bin_f_med)
    bin_d_med = np.array(bin_d_med)
    non_nb_med = float(np.median(hop_arrays[3]))
    sis_med_0 = float(np.median(tau_dists[0]))

    ax_e.fill_between(bin_f_med, bin_d_q25, bin_d_q75, color="#0D9488", alpha=0.16, zorder=2, label="1-hop IQR (25th–75th pct)")
    ax_e.plot(
        bin_f_med, bin_d_med, "o-", color="#0F766E", lw=2.2, markersize=5.4,
        markerfacecolor="#0F766E", markeredgecolor="#0F172A", markeredgewidth=0.75, zorder=5,
        label=f"1-hop 3D neighbors ($n = {len(ed_arr):,}$ pairs)"
    )
    ax_e.axhline(
        non_nb_med, color="#64748B", ls="--", lw=1.15, zorder=3,
        label=f"Non-neighbors ($k_{{\\mathrm{{hop}}}}=3$: {non_nb_med:.2f})"
    )
    ax_e.axhline(
        sis_med_0, color="#E11D48", ls=":", lw=1.35, zorder=3,
        label=f"Newborn sisters ($\\tau=0$: {sis_med_0:.2f})"
    )

    ax_e.annotate(
        f"Grazing contact:\n$d_{{\\mathrm{{shape}}}} = {bin_d_med[0]:.2f}$\n(no closer than random)",
        xy=(bin_f_med[0], bin_d_med[0]), xytext=(1.05, 4.30),
        fontsize=6.4, fontweight="bold", color="#475569",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65), zorder=7
    )
    ax_e.annotate(
        f"Broad shared facet:\n$d_{{\\mathrm{{shape}}}} = {bin_d_med[-1]:.2f}$",
        xy=(bin_f_med[-1], bin_d_med[-1]), xytext=(8.8, 2.44),
        fontsize=6.6, fontweight="bold", color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.65), zorder=7
    )

    ax_e.set_xlim(0.0, max(bin_f_med) * 1.10)
    ax_e.set_ylim(1.90, 5.72)
    ax_e.set_xlabel("Shared membrane contact fraction $f_{ij}$ (% of cell area)")
    ax_e.set_ylabel("Pairwise shape distance $d_{\\mathrm{shape}}(i, j)$")
    ax_e.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.15)
    style_panel(ax_e, grid=True)
    add_panel_header(fig, 10.08, 7.86, "e", "Pairwise shape coupling scales with contact area", W_FIG, H_FIG)

    # ==========================================================================
    # ROW 3: HIERARCHY OF CLOSENESS (f) & SISTER CELL DYNAMICS (g, h)
    # ==========================================================================
    log_stage("Rendering Row 3 (Panels f, g, h: hierarchy of closeness & sister divergence)...")

    # --- Panel f: Horizontal boxplot/IQR comparison sorted strictly by median ---
    q25_f, q75_f = np.percentile(ef_arr, [25, 75])
    ed_q4 = ed_arr[ef_arr >= q75_f]
    ed_q1 = ed_arr[ef_arr <= q25_f]
    sis_0_arr = np.array(tau_dists[0])

    groups_f = [
        (f"Bilateral L–R twins\n({len(exact_lr_dists)} pairs = {2*len(exact_lr_dists)} cells)", exact_lr_dists, "#D97706"),
        (f"Newborn sisters ($\\tau=0$)\n({len(sis_0_arr)} pairs = {2*len(sis_0_arr)} cells)", sis_0_arr, "#E11D48"),
        ("Broad-contact 1-hop\n($f_{ij}$ Q4, >13% area)", ed_q4, "#0F766E"),
        ("All 1-hop 3D\nneighbors", hop_arrays[1], "#14B8A6"),
        ("Opposite side\n($k_{\\mathrm{hop}} \\geq 5$, folding)", hop_arrays[5], "#6366F1"),
        ("Non-neighbors\n($k_{\\mathrm{hop}} = 3$)", hop_arrays[3], "#64748B"),
        ("Grazing 1-hop\n($f_{ij}$ Q1, <3.6% area)", ed_q1, "#94A3B8"),
    ]
    groups_f.sort(key=lambda g: float(np.median(g[1])))

    y_pos_f = np.arange(len(groups_f))[::-1]  # Closest at top!
    for y_k, (lbl_g, arr_g, col_g) in zip(y_pos_f, groups_f):
        p10, p25, p50, p75, p90 = np.percentile(arr_g, [10, 25, 50, 75, 90])
        ax_f.plot([p10, p90], [y_k, y_k], "-", color=col_g, lw=1.35, zorder=3)
        ax_f.add_patch(plt.Rectangle(
            (p25, y_k - 0.25), p75 - p25, 0.50,
            facecolor=mcolors.to_rgba(col_g, 0.28), edgecolor=col_g, lw=1.25, zorder=4
        ))
        ax_f.plot([p50, p50], [y_k - 0.25, y_k + 0.25], "-", color="#0F172A", lw=2.0, zorder=5)
        ax_f.text(
            p75 + 0.12, y_k, f"{p50:.2f}", ha="left", va="center",
            fontsize=6.8, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="none", alpha=0.86), zorder=6
        )

    ax_f.set_yticks(y_pos_f)
    ax_f.set_yticklabels([g[0] for g in groups_f], fontsize=6.45)
    ax_f.set_xlim(0.75, 6.55)
    ax_f.set_ylim(-0.65, len(groups_f) - 0.35)
    ax_f.set_xlabel("Shape distance $d_{\\mathrm{shape}}$ (median & IQR)")
    style_panel(ax_f, grid=True)
    add_panel_header(fig, 0.72, 3.68, "f", "Hierarchy of closeness & hop folding in shape space", W_FIG, H_FIG)

    # --- Panel g: Unified sister colocalization at birth & 3D-neighborhood-driven divergence ---
    taus_h = np.arange(29)
    mins_h = taus_h * 2.0  # 0 .. 56 min
    med_all_g = np.array([np.median(tau_dists[t]) for t in taus_h])
    q25_all_g = np.array([np.percentile(tau_dists[t], 25) for t in taus_h])
    q75_all_g = np.array([np.percentile(tau_dists[t], 75) for t in taus_h])

    sim_mat = np.array([[tr[t][4] for t in taus_h] for tr in sis_sim_cages])
    div_mat = np.array([[tr[t][4] for t in taus_h] for tr in sis_div_cages])
    med_sim = gaussian_filter1d(np.median(sim_mat, axis=0), sigma=0.8)
    med_div = gaussian_filter1d(np.median(div_mat, axis=0), sigma=0.8)
    sem_sim = 1.253 * np.std(sim_mat, axis=0) / np.sqrt(len(sim_mat))
    sem_div = 1.253 * np.std(div_mat, axis=0) / np.sqrt(len(div_mat))

    nb1_med = float(np.median(hop_arrays[1]))

    ax_g.fill_between(mins_h, q25_all_g, q75_all_g, color="#FDA4AF", alpha=0.14, zorder=1)
    ax_g.fill_between(mins_h, med_div - sem_div, med_div + sem_div, color="#D97706", alpha=0.18, zorder=2)
    ax_g.fill_between(mins_h, med_sim - sem_sim, med_sim + sem_sim, color="#0F766E", alpha=0.18, zorder=2)

    ax_g.plot(
        mins_h, med_all_g, "-", color="#E11D48", lw=2.15, zorder=5,
        label=f"All sisters ({len(tau_dists[0])} pairs = {2 * len(tau_dists[0])} cells)"
    )
    ax_g.scatter([mins_h[0], mins_h[1]], [med_all_g[0], med_all_g[1]], s=44, facecolor="#E11D48", edgecolor="#0F172A", lw=0.85, zorder=7)
    ax_g.plot(
        mins_h, med_div, "-", color="#D97706", lw=2.10, zorder=6,
        label=f"Divergent 3D cages ({n_tert} pairs = {2 * n_tert} cells)"
    )
    ax_g.plot(
        mins_h, med_sim, "-", color="#0F766E", lw=2.10, zorder=6,
        label=f"Similar 3D cages ({n_tert} pairs = {2 * n_tert} cells)"
    )
    ax_g.axhline(nb1_med, color="#64748B", ls="--", lw=1.05, zorder=3, label=f"All 1-hop neighbors ({nb1_med:.2f})")

    ax_g.annotate(
        f"Just after division ($\\Delta t = 2$ min):\n$d_{{\\mathrm{{shape}}}} = {med_all_g[1]:.2f}$",
        xy=(2.0, med_all_g[1]), xytext=(19.5, 1.56),
        fontsize=6.55, fontweight="bold", color="#9F1239",
        arrowprops=dict(arrowstyle="->", color="#9F1239", lw=0.9, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.65), zorder=8
    )

    ax_g.set_xlim(-1.8, 57.5)
    ax_g.set_ylim(1.40, 4.78)
    ax_g.set_xlabel("Time since cytokinesis $\\Delta t$ (min)")
    ax_g.set_ylabel("Sister shape distance $d_{\\mathrm{shape}}(d_1, d_2)$")
    ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.95, labelspacing=0.28)
    style_panel(ax_g, grid=True)
    add_panel_header(fig, 5.18, 3.68, "g", "Sister birth colocalization & 3D-cage divergence", W_FIG, H_FIG)

    # --- Panel h: Blind shape-space niche reconstruction: radial depth & mitotic wave (t = 0..32) ---
    with open(BENCHMARKS_DIR / "puzzle_results_t0_32.json", "r") as fp_puz:
        puz_frames = json.load(fp_puz)["frames"]

    t_puz = np.array([r["t"] for r in puz_frames], dtype=np.float64)
    r_depth_puz = np.array([r["corr_depth_S"] for r in puz_frames], dtype=np.float64)
    prec_sym_puz = np.array([r["prec_S_sym"] for r in puz_frames], dtype=np.float64)
    rand_prec_puz = np.array([r["random_edge_prec"] for r in puz_frames], dtype=np.float64)
    r_3d_puz = np.array([r["corr_dist_S"] for r in puz_frames], dtype=np.float64)

    # Shade Interphase (t = 0..19, 64-79 cells) vs. Mitotic division wave (t = 20..32, 88 -> 112 cells)
    ax_h.axvspan(-0.8, 19.5, color="#F8FAFC", alpha=0.75, zorder=0)
    ax_h.axvspan(19.5, 33.0, color="#FFF1F2", alpha=0.65, zorder=0)
    ax_h.axvline(19.5, color="#E11D48", ls="--", lw=1.05, alpha=0.80, zorder=2)

    ax_h.plot(
        t_puz, r_depth_puz, "o-", color="#2563EB", lw=2.05, markersize=3.3,
        markerfacecolor="#2563EB", markeredgecolor="#0F172A", markeredgewidth=0.55, zorder=6,
        label=f"Radial shell depth $r$ (peak {r_depth_puz.max():.2f})"
    )
    ax_h.plot(
        t_puz, prec_sym_puz, "s-", color="#0F766E", lw=1.95, markersize=3.1,
        markerfacecolor="#0F766E", markeredgecolor="#0F172A", markeredgewidth=0.55, zorder=5,
        label="Local contact precision (L–R sym.)"
    )
    ax_h.plot(
        t_puz, rand_prec_puz, ":", color="#0F766E", lw=1.15, alpha=0.85, zorder=3,
        label="Random contact chance (7–11%)"
    )
    ax_h.plot(
        t_puz, r_3d_puz, "--", color="#64748B", lw=1.45, zorder=4,
        label="Global 3D embryo GPS $r$ ($\\approx 0.03$)"
    )

    pk_idx_h = int(np.argmax(r_depth_puz))
    ax_h.scatter([t_puz[pk_idx_h]], [r_depth_puz[pk_idx_h]], s=62, facecolor="#2563EB", edgecolor="#0F172A", lw=0.95, zorder=7)
    ax_h.annotate(
        f"Peak radial niche:\n$r = {r_depth_puz[pk_idx_h]:.2f}$ ($t = {int(t_puz[pk_idx_h])}$)",
        xy=(t_puz[pk_idx_h], r_depth_puz[pk_idx_h]), xytext=(6.2, 0.42),
        fontsize=6.45, fontweight="bold", color="#1E40AF",
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=0.9, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.65), zorder=8
    )
    ax_h.text(
        26.2, 0.96, "Mitotic wave\n($64 \\to 112$ cells)",
        ha="center", va="center", fontsize=6.45, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#FDA4AF", lw=0.65, alpha=0.95), zorder=8
    )

    ax_h.set_xlim(-0.8, 32.8)
    ax_h.set_ylim(-0.12, 1.12)
    ax_h.set_xlabel("Developmental time $t$ (frames, $t = 0$–$32$)")
    ax_h.set_ylabel("Blind shape-space recovery ($r$ / precision)")
    ax_h.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.85, labelspacing=0.26)
    style_panel(ax_h, grid=True)
    add_panel_header(fig, 9.64, 3.68, "h", "Radial depth & mitotic-wave niche ($t = 0$–$32$)", W_FIG, H_FIG)

    # ==========================================================================
    # EXPORT HIGH-RESOLUTION PNG (400 DPI) & VECTOR PDF
    # ==========================================================================
    log_stage("Exporting Figure 3 (figure3.png & .pdf)...")
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"figure3.{ext}"
        fig.savefig(out_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        gc.collect()
        log_stage(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")

    log_stage(f"Completed Figure 3 build cleanly in {time.time() - t_start:.1f} s!")


if __name__ == "__main__":
    main()
