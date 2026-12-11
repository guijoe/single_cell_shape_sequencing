#!/usr/bin/env python3
"""
Figure 4: Single-cell trajectories oscillate between interphase cage molding
and mitotic rounding across cleavage waves.

Generates figures/figure4.png and figures/figure4.pdf.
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
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
# UNIFIED PAPER COLOR PALETTE & JOURNAL-GRADE TYPOGRAPHY (MATCHING FIGS 1–3)
# ==============================================================================
COL_SLATE_INK = "#0F172A"
COL_SLATE_SUB = "#1E293B"
COL_COBALT    = "#2563EB"
COL_TEAL      = "#0F766E"
COL_TEAL_MID  = "#0D9488"
COL_ROSE      = "#E11D48"
COL_AMBER     = "#D97706"
COL_VIOLET    = "#7C3AED"
COL_BG_DOTS   = "#94A3B8"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": COL_SLATE_INK,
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
    "legend.fontsize": 6.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_panel(ax, grid=True, lw=0.95):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(lw)
        ax.spines[sp].set_color(COL_SLATE_INK)
    if grid:
        ax.grid(True, color="#EEF2F6", lw=0.55, zorder=0)
    else:
        ax.grid(False)


def add_panel_header(fig, x_in, y_top_in, letter, title, W_fig, H_fig):
    """Places crisp journal-style bold lowercase panel letter + uniform sans-serif title."""
    fig.text(
        (x_in - 0.02) / W_fig, (y_top_in + 0.11) / H_fig,
        letter, fontsize=13.2, fontweight="bold", color=COL_SLATE_INK, va="bottom", ha="left"
    )
    fig.text(
        (x_in + 0.23) / W_fig, (y_top_in + 0.125) / H_fig,
        title, fontsize=9.7, fontweight="bold", color=COL_SLATE_SUB, va="bottom", ha="left"
    )


def volume_normalize_mesh(verts_single, faces_out):
    """Centers a single 162-vertex mesh and cancels out volume (R_eq = 1)."""
    vc = verts_single - verts_single.mean(axis=0)
    v0, v1, v2 = vc[faces_out[:, 0]], vc[faces_out[:, 1]], vc[faces_out[:, 2]]
    vol = float(np.abs(np.sum(v0 * np.cross(v1, v2))) / 6.0)
    r_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    return vc / (r_eq + 1e-12)


def orient_principal_view(v_tilde):
    """Places longest principal axis broadside in (X, Y) so mid-cycle 3D elongation is clear."""
    _, evecs = np.linalg.eigh(np.cov(v_tilde.T))
    R_axes = np.vstack([evecs[:, 2], evecs[:, 1], evecs[:, 0]])
    if np.linalg.det(R_axes) < 0:
        R_axes[2, :] *= -1
    R_v = rotation_matrix_ypr(16.0, -14.0, 32.0) @ R_axes
    return (R_v @ v_tilde.T).T.astype(np.float32)


def orient_predivision_view(v_tilde, roll_deg=18.0):
    """
    Views a pre-division rounded blastomere cleanly across its isotropic equatorial
    cortical dome (with gentle studio tilt), avoiding cleavage-axis foreshortening
    distortion and demonstrating spherical uniformity across germ layers.
    """
    _, evecs = np.linalg.eigh(np.cov(v_tilde.T))
    # Place the two nearly equal equatorial principal axes in (X, Y) and gentle studio angle
    R_axes = np.vstack([evecs[:, 1], evecs[:, 0], evecs[:, 2]])
    if np.linalg.det(R_axes) < 0:
        R_axes[2, :] *= -1
    R_v = rotation_matrix_ypr(14.0, -12.0, roll_deg) @ R_axes
    return (R_v @ v_tilde.T).T.astype(np.float32)


def render_single_cell_tile(vv_oriented, faces_out, hex_col, w_px, h_cell_px, max_r_shared, ss=3):
    """Renders one volume-normalized 3D cell mesh at exact shared scale into w_px x h_cell_px."""
    nf = len(faces_out)
    vv_b = vv_oriented[None, :, :]
    nv_b = compute_smooth_vertex_normals(vv_b, faces_out)
    col_b = np.broadcast_to(np.array(mcolors.to_rgb(hex_col), dtype=np.float32), (1, 162, 3)).copy()
    H_hi, W_hi = h_cell_px * ss, w_px * ss
    sc_hi = (min(W_hi, H_hi) * 0.43) / max_r_shared

    scr = np.empty_like(vv_b)
    scr[:, :, 0] = W_hi * 0.5 + vv_b[:, :, 0] * sc_hi
    scr[:, :, 1] = H_hi * 0.5 - vv_b[:, :, 1] * sc_hi
    scr[:, :, 2] = vv_b[:, :, 2] * sc_hi

    zb, nb, cb, idb, edb, wfb = rasterize_triangles_numba(
        scr[:, faces_out, :].reshape(nf, 3, 3),
        nv_b[:, faces_out, :].reshape(nf, 3, 3),
        col_b[:, faces_out, :].reshape(nf, 3, 3),
        np.zeros(nf, dtype=np.int32),
        np.ones(nf, dtype=np.uint8),
        H_hi, W_hi,
    )
    fg = shade_and_ssao_numba(
        zb, nb, cb, idb, edb, wfb,
        z_scale=max_r_shared * sc_hi, dark_bg=False,
        ssao_strength=0.38, furrow_strength=0.16, wire_thickness=1.08 * ss,
    )
    del zb, nb, cb, idb, edb, wfb
    comp = composite_with_drop_shadow(fg, make_studio_backdrop(W_hi, H_hi, theme="light"), theme="light")
    del fg
    im_out = np.asarray(Image.fromarray(comp).resize((w_px, h_cell_px), Image.LANCZOS)).copy()
    del comp
    return im_out


# ==============================================================================
# MAIN BUILD PIPELINE
# ==============================================================================
def main():
    log_stage("Loading MorphoDB datasets & target single-cell meshes for Figure 4...")
    df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet")
    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")

    # Build complete 192-frame clonal mother-daughter lineage map
    parent_map1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    for fr_next in range(181, 193):
        prev_df = df1[df1["fr"] == fr_next - 1]
        curr_df = df1[df1["fr"] == fr_next]
        _, idxs = cKDTree(prev_df[["cx", "cy", "cz"]].values).query(curr_df[["cx", "cy", "cz"]].values)
        prev_ids = prev_df["id"].values
        for c_id, p_idx in zip(curr_df["id"].values, idxs):
            parent_map1[(fr_next, int(c_id))] = (fr_next - 1, int(prev_ids[p_idx]))

    children_map1 = {}
    for ch_nd, pr_nd in parent_map1.items():
        children_map1.setdefault(pr_nd, []).append(ch_nd)

    div_nodes_curated = {
        (int(fr_v), int(id_v))
        for (fr_v, id_v), cnt in lin1.groupby(["fr", "id"]).size().items() if cnt >= 2
    }
    del lin1

    # Track Founder ID 6 across all 192 frames (t = 0..191)
    curr_nd = (1, 6)
    track_f6 = [curr_nd]
    while curr_nd in children_map1:
        curr_nd = sorted(children_map1[curr_nd])[0]
        track_f6.append(curr_nd)

    s0_lookup = df1.set_index(["fr", "id"])["S0"].to_dict()
    s1_lookup = df1.set_index(["fr", "id"])["S1"].to_dict()

    # 5 stages of Founder ID 6 across a complete mitotic cycle for Panel b
    panel_b_t_list = [19, 31, 51, 60, 84]
    panel_b_nodes = [track_f6[t_val] for t_val in panel_b_t_list]

    # Specimen cells for Panel f:
    # Left (just before division, lag = -1..-2 mitotic rounding): 3 smooth spherical cells across distinct germ layers
    div_specimens = [
        (149, 483, "Epidermis",    COL_COBALT),
        (61,    2, "Neural Plate", COL_VIOLET),
        (103,  85, "Endoderm",     COL_ROSE),
    ]
    # Right (middle of cycle, t = 79 interphase peak): 3 mid-cycle cells across germ layers
    mid_specimens = [
        (80, 175, "Epidermis", COL_COBALT),
        (80,  54, "Notochord", COL_TEAL),
        (80, 206, "Endoderm",  COL_ROSE),
    ]

    # Load ONLY the 11 single-cell meshes needed for Panels b and f, then release store!
    store = StudioDataStore.get()
    faces_out = store.faces.copy()

    def fetch_single_mesh(fr_num, cid_num):
        fd = store.load_frame(fr_num)
        idx_m = int(np.where(fd["cell_ids"].astype(int) == int(cid_num))[0][0])
        return fd["verts"][idx_m].astype(np.float64).copy()

    meshes_b = [fetch_single_mesh(fr_n, cid_n) for (fr_n, cid_n) in panel_b_nodes]
    meshes_f_div = [fetch_single_mesh(fr_n, cid_n) for (fr_n, cid_n, _, _) in div_specimens]
    meshes_f_mid = [fetch_single_mesh(fr_n, cid_n) for (fr_n, cid_n, _, _) in mid_specimens]

    store._frame_cache.clear()
    StudioDataStore._instance = None
    del store
    log_stage("Released StudioDataStore after extracting 11 single-cell meshes")

    # ==========================================================================
    # EXACT ARCHITECTURAL PHYSICAL COORDINATE GRID (14.20 x 17.50 in)
    # ==========================================================================
    W_FIG, H_FIG = 14.20, 17.50
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # --- ROW 1 (y = 14.02 .. 16.92 in, HEIGHT = 2.90 in): a & b ---
    ax_a = make_ax(0.72, 14.02, 6.12, 2.90)
    ax_b = make_ax(7.48, 14.02, 5.84, 2.90)

    # --- ROW 2 (y = 10.22 .. 13.02 in, HEIGHT = 2.80 in): c (lineage) & d (average +/- SD) ---
    ax_c = make_ax(0.72, 10.22, 5.92, 2.80)
    ax_d = make_ax(7.40, 10.22, 5.92, 2.80)

    # --- ROW 3 (y = 4.54 .. 9.22 in, FULL-WIDTH CENTRAL HERO = 12.60 in wide): e ---
    ax_e_top = make_ax(0.72, 6.04, 12.60, 3.18)
    ax_e_bot = make_ax(0.72, 4.54, 12.60, 1.32)

    # --- ROW 4 (y = 0.68 .. 3.56 in, HEIGHT = 2.88 in): f & g ---
    ax_f = make_ax(0.72, 0.68, 6.48, 2.88)
    ax_g = make_ax(8.00, 0.68, 5.32, 2.88)

    # Shared synchronous mitotic wave definitions across Panels d & e
    wave_bands = [
        (11,  20, 14, "Wave I\n($t = 14$)"),
        (43,  53, 48, "Wave II\n($t = 48$)"),
        (88,  98, 91, "Wave III\n($t = 91$)"),
        (145, 160, 155, "Wave IV\n($t = 155$)"),
    ]
    mid_peaks = [
        (33,  "Mid-cycle peak ($t = 33$)"),
        (79,  "Mid-cycle peak ($t = 79$)"),
        (122, "Mid-cycle peak ($t = 122$)"),
    ]

    # ==========================================================================
    # PANEL a: TIME SERIES OF A SINGLE CELL (FOUNDER ID 6, t = 0..191)
    # ==========================================================================
    log_stage("Rendering Panel a (single-cell S_0(t) time series)...")
    t_f6 = np.array([nd[0] - 1 for nd in track_f6], dtype=float)
    s0_f6 = np.array([s0_lookup[nd] for nd in track_f6], dtype=float)
    divs_f6 = [nd for nd in track_f6 if len(children_map1.get(nd, [])) >= 2]
    div_t_f6 = [nd[0] - 1 for nd in divs_f6]

    ax_a.fill_between(t_f6, 1.0, s0_f6, color="#CCFBF1", alpha=0.50, zorder=1)
    ax_a.plot(t_f6, s0_f6, "-", color=COL_TEAL, lw=1.50, alpha=0.92, zorder=3, label="Single tracked cell (Founder ID 6)")
    ax_a.scatter(t_f6, s0_f6, s=10.5, color=COL_TEAL, edgecolors="none", zorder=4, rasterized=True)
    ax_a.axhline(1.0, color=COL_SLATE_INK, ls=":", lw=0.95, zorder=2, label="Exact sphere ($S_0 = 1$)")

    for idx_d, dt_v in enumerate(div_t_f6):
        ax_a.axvline(
            dt_v, color=COL_ROSE, ls="--", lw=1.20, alpha=0.88, zorder=2,
            label="Cell division ($S_0 \\to 1.025$)" if idx_d == 0 else None
        )

    for kd in range(len(div_t_f6) - 1):
        t_mid = 0.5 * (div_t_f6[kd] + div_t_f6[kd + 1])
        dt_frames = div_t_f6[kd + 1] - div_t_f6[kd]
        ax_a.text(
            t_mid, 1.224, f"Cycle {kd + 1} ({dt_frames} frames)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9F1239",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.65), zorder=6
        )

    b_stage_cols = [COL_COBALT, COL_TEAL_MID, COL_AMBER, COL_COBALT, COL_ROSE]
    b_num_offsets = [(0, -0.018), (-8, 0.017), (-9.5, -0.004), (8.5, -0.014), (0, 0.018)]
    for k_st, (t_st, col_st, (ox, oy)) in enumerate(zip(panel_b_t_list, b_stage_cols, b_num_offsets), 1):
        y_st = s0_f6[int(t_st)]
        ax_a.scatter([t_st], [y_st], s=54, facecolor=col_st, edgecolor=COL_SLATE_INK, lw=0.95, zorder=7)
        ax_a.text(
            t_st + ox, y_st + oy, f"({k_st})",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=col_st,
            bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor=col_st, lw=0.55, alpha=0.95), zorder=8
        )

    ax_a.set_xlim(-2, 193)
    ax_a.set_ylim(0.995, 1.244)
    ax_a.set_xlabel("Developmental time $t$ (frames, $4.00$–$8.70\\text{ hpf}$)")
    ax_a.set_ylabel("Monopole deformation $S_0(t)$")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.7)
    style_panel(ax_a, grid=True)
    add_panel_header(fig, 0.72, 16.92, "a", "Time series of a single cell across division cycles (Founder ID 6)", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL b: SINGLE-CELL 3D GEOMETRY THROUGH TIME (MESH EVOLUTION)
    # ==========================================================================
    log_stage("Rendering Panel b (5-stage 3D mesh evolution of Founder ID 6)...")
    v_b_norm = [
        orient_predivision_view(volume_normalize_mesh(m, faces_out)) if idx_m in (0, 3)
        else orient_principal_view(volume_normalize_mesh(m, faces_out))
        for idx_m, m in enumerate(meshes_b)
    ]
    del meshes_b
    max_r_b = max(float(np.max(np.linalg.norm(v, axis=1))) for v in v_b_norm) * 1.07

    # Exact 300 px/in strip matching ax_b's 5.84 x 2.90 in box (5 * 348 + 4 * 3 = 1752 x 870 px)
    W_B_COL, H_B_COL = 348, 870
    H_B_CELL = 510
    PAD_TOP_B = 180
    PAD_BOT_B = H_B_COL - H_B_CELL - PAD_TOP_B

    b_phase_names = ["Division", "Elongating", "Mid-cycle", "Pre-division", "Daughter"]
    imgs_b_evol = []
    for k_st, (vv_st, t_st, nd_st, col_st, ph_nm) in enumerate(
        zip(v_b_norm, panel_b_t_list, panel_b_nodes, b_stage_cols, b_phase_names), 1
    ):
        im_tile = render_single_cell_tile(vv_st, faces_out, col_st, W_B_COL, H_B_CELL, max_r_b, ss=3)
        padded = np.vstack([
            np.full((PAD_TOP_B, W_B_COL, 3), 255, dtype=np.uint8),
            im_tile,
            np.full((PAD_BOT_B, W_B_COL, 3), 255, dtype=np.uint8),
        ])
        imgs_b_evol.append((padded, f"({k_st}) $t = {t_st}$\n{ph_nm}\n$S_0 = {s0_lookup[nd_st]:.3f}$", col_st))

    sep_b = np.full((H_B_COL, 3, 3), 232, dtype=np.uint8)
    strip_b = imgs_b_evol[0][0]
    for im_p, _, _ in imgs_b_evol[1:]:
        strip_b = np.hstack([strip_b, sep_b, im_p])

    ax_b.set_xlim(0.0, 5.84)
    ax_b.set_ylim(0.0, 2.90)
    ax_b.imshow(strip_b, extent=[0.0, 5.84, 0.0, 2.90], interpolation="lanczos", aspect="auto")
    ax_b.set_xticks([]); ax_b.set_yticks([])
    style_panel(ax_b, grid=False)

    ax_b.text(
        0.50, 0.912,
        "Volume-normalized 3D cell mesh evolution: rounding at division $\\leftrightarrow$ mid-cycle elongation",
        transform=ax_b.transAxes, ha="center", va="center", fontsize=7.6, fontweight="bold", color=COL_SLATE_SUB,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7), zorder=7
    )

    for idx_s, (_, lbl_b, col_st) in enumerate(imgs_b_evol):
        ax_b.text(
            (idx_s + 0.5) / 5.0, 0.032, lbl_b, transform=ax_b.transAxes,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=COL_SLATE_INK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col_st, lw=0.75, alpha=0.96), zorder=7
        )
        if idx_s < 4:
            ax_b.text(
                (idx_s + 1.0) / 5.0, 0.50, "$\\rightarrow$", transform=ax_b.transAxes,
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="#64748B",
                bbox=dict(boxstyle="circle,pad=0.05", facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.92), zorder=8
            )

    add_panel_header(fig, 7.48, 16.92, "b", "Single-cell 3D geometry through time (mesh evolution)", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL c (MOVED ABOVE VARIABILITY HERO): SINGLE-CELL LINEAGE INCLUDING DAUGHTERS
    # ==========================================================================
    log_stage("Rendering Panel c (single-cell lineage time series including diverging daughters)...")

    def trace_leaf_branches(root_node, max_branches=4):
        branches = [[root_node]]
        completed = []
        for _ in range(191):
            new_branches = []
            for br in branches:
                last = br[-1]
                chs = sorted(children_map1.get(last, []))
                if not chs:
                    completed.append(br)
                elif len(chs) == 1:
                    new_branches.append(br + [chs[0]])
                else:
                    new_branches.append(br + [chs[0]])
                    if len(new_branches) + len(branches) <= max_branches + 2:
                        new_branches.append(br + [chs[1]])
            branches = new_branches[:max_branches]
        return branches + completed[:max_branches]

    br_list = trace_leaf_branches((1, 6), max_branches=4)
    br_cols = [COL_COBALT, COL_TEAL, COL_AMBER, COL_ROSE]
    bifurcation_nodes = set()
    for br in br_list[:4]:
        for nd in br:
            if len(children_map1.get(nd, [])) >= 2:
                bifurcation_nodes.add(nd)

    for b_idx, br in enumerate(reversed(br_list[:4])):
        tf_b = [nd[0] - 1 for nd in br if nd in s0_lookup]
        s0_b = [s0_lookup[nd] for nd in br if nd in s0_lookup]
        col_b = br_cols[b_idx % len(br_cols)]
        ax_c.plot(tf_b, s0_b, "-", color=col_b, lw=1.35, alpha=0.86, zorder=2 + b_idx)
        ax_c.scatter(
            tf_b, s0_b, s=9.5, color=col_b, edgecolors="none", zorder=3 + b_idx,
            label=f"Clonal daughter branch {b_idx + 1}", rasterized=True
        )

    bif_t = [nd[0] - 1 for nd in sorted(bifurcation_nodes) if nd in s0_lookup]
    bif_y = [s0_lookup[nd] for nd in sorted(bifurcation_nodes) if nd in s0_lookup]
    ax_c.scatter(
        bif_t, bif_y, s=34, marker="o", facecolor="white", edgecolor=COL_SLATE_INK,
        lw=1.1, zorder=9, label="Lineage division bifurcation"
    )

    ax_c.axhline(1.0, color=COL_SLATE_INK, ls=":", lw=0.85, zorder=1)
    ax_c.set_xlim(-2, 193)
    ax_c.set_ylim(0.996, 1.232)
    ax_c.set_xlabel("Developmental time $t$ (frames, $4.00$–$8.70\\text{ hpf}$)")
    ax_c.set_ylabel("Monopole deformation $S_0(t)$")
    ax_c.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=6.5, columnspacing=0.8, handletextpad=0.35
    )
    style_panel(ax_c, grid=True)
    add_panel_header(fig, 0.72, 13.02, "c", "Single-cell lineage across divisions (including diverging daughters)", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL d (MOVED ABOVE VARIABILITY HERO): AVERAGE CELL +/- STANDARD DEVIATION
    # ==========================================================================
    log_stage("Rendering Panel d (population average cell <S_0(t)> +/- 1 SD over time)...")
    S_cols = [f"S{l}" for l in range(21)]
    pop_sd_series = df1.groupby("fr")[S_cols].apply(lambda g: float(np.std(g.values)))
    t_all = pop_sd_series.index.values.astype(int) - 1
    sd_vals = pop_sd_series.values

    mean_s0 = df1.groupby("fr")["S0"].mean().values
    std_s0 = df1.groupby("fr")["S0"].std().values

    for idx_w, (w0, w1, _, _) in enumerate(wave_bands):
        ax_d.axvspan(
            w0, w1, color="#FFE4E6", alpha=0.50, zorder=1,
            label="Synchronous division wave" if idx_w == 0 else None
        )

    ax_d.fill_between(
        t_all, np.maximum(1.0, mean_s0 - std_s0), mean_s0 + std_s0,
        color="#CCFBF1", alpha=0.72, edgecolor="#14B8A6", lw=0.75, zorder=2,
        label="Population $\\pm 1\\,\\mathrm{SD}$"
    )
    ax_d.plot(t_all, mean_s0, "-", color=COL_TEAL, lw=2.05, zorder=4, label="Average cell $\\langle S_0(t) \\rangle$")
    ax_d.axhline(1.0, color=COL_SLATE_INK, ls=":", lw=0.85, zorder=2, label="Sphere bound ($S_0 = 1$)")

    ax_d.set_xlim(-2, 193)
    ax_d.set_ylim(0.995, 1.215)
    ax_d.set_xlabel("Developmental time $t$ (frames, $4.00$–$8.70\\text{ hpf}$)")
    ax_d.set_ylabel("Average cell shape $\\langle S_0 \\rangle \\pm \\mathrm{SD}$")
    ax_d.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=6.5, columnspacing=0.8
    )
    style_panel(ax_d, grid=True)
    add_panel_header(fig, 7.40, 13.02, "d", "Population average cell shape $\\pm$ standard deviation over time", W_FIG, H_FIG)

    # ==========================================================================
    # FULL-WIDTH CENTRAL HERO PANEL e: POPULATION SHAPE VARIABILITY OVER TIME
    # ==========================================================================
    log_stage("Rendering Full-Width Hero Panel e (population shape variability across full figure width)...")
    cell_cnt_series = df1.groupby("fr").size()
    n_cells_t = cell_cnt_series.values

    divs_per_t = np.zeros(192, dtype=float)
    for (fr_d, _) in div_nodes_curated:
        if 1 <= fr_d <= 192:
            divs_per_t[fr_d - 1] += 1.0
    divs_wave_5 = np.convolve(divs_per_t, np.ones(5), mode="same")

    for idx_w, (w0, w1, t_min, _) in enumerate(wave_bands):
        ax_e_top.axvspan(
            w0, w1, color="#FFE4E6", alpha=0.52, zorder=1,
            label="Synchronous mitotic wave (variability trough)" if idx_w == 0 else None
        )
        ax_e_bot.axvspan(w0, w1, color="#FFE4E6", alpha=0.52, zorder=1)
        ax_e_top.axvline(t_min, color=COL_ROSE, ls="--", lw=1.10, alpha=0.78, zorder=2)
        ax_e_bot.axvline(t_min, color=COL_ROSE, ls="--", lw=1.10, alpha=0.78, zorder=2)

    ax_e_top.fill_between(t_all, 0.2292, sd_vals, color="#EFF6FF", alpha=0.65, zorder=2)
    ax_e_top.plot(t_all, sd_vals, "-", color="white", lw=4.2, zorder=3)
    ax_e_top.plot(
        t_all, sd_vals, "-", color=COL_COBALT, lw=2.65, zorder=4,
        label="Cellular shape standard deviation $\\sigma_{\\mathrm{shape}}(t)$"
    )

    min_y_offsets = [(0, -0.00048), (0, -0.00048), (0, -0.00048), (0, 0.00065)]
    for idx_m, ((_, _, t_min, w_lbl), (ox, oy)) in enumerate(zip(wave_bands, min_y_offsets)):
        y_m = sd_vals[t_min]
        ax_e_top.scatter(
            [t_min], [y_m], s=70, facecolor=COL_ROSE, edgecolor=COL_SLATE_INK, lw=1.0, zorder=6,
            label="Mitotic rounding minimum" if idx_m == 0 else None
        )
        ax_e_top.text(
            t_min + ox, y_m + oy, w_lbl,
            ha="center", va="top" if oy < 0 else "bottom", fontsize=7.2, fontweight="bold", color="#9F1239",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.70, alpha=0.96), zorder=7
        )

    for idx_pk, (t_pk, pk_lbl) in enumerate(mid_peaks):
        y_p = sd_vals[t_pk]
        ax_e_top.scatter(
            [t_pk], [y_p], s=70, marker="D", facecolor=COL_AMBER, edgecolor=COL_SLATE_INK, lw=1.0, zorder=6,
            label="Mid-cycle interphase peak (diverse shapes)" if idx_pk == 0 else None
        )
        ax_e_top.text(
            t_pk, y_p + 0.00040, pk_lbl,
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.70, alpha=0.96), zorder=7
        )

    ax_e_top.annotate(
        "Just before division:\nsimilar spheres (Panel f, left)",
        xy=(48, sd_vals[48]), xytext=(61, 0.22975),
        fontsize=7.2, fontweight="bold", color="#9F1239",
        arrowprops=dict(arrowstyle="-|>", color=COL_ROSE, lw=1.15),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FECDD3", lw=0.75), zorder=8
    )
    ax_e_top.annotate(
        "Middle of cycle:\ndiverse shapes (Panel f, right)",
        xy=(79, sd_vals[79]), xytext=(99, 0.23835),
        fontsize=7.2, fontweight="bold", color="#92400E",
        arrowprops=dict(arrowstyle="-|>", color=COL_AMBER, lw=1.15),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FDE68A", lw=0.75), zorder=8
    )

    ax_e_top.set_xlim(-1.5, 192.5)
    ax_e_top.set_ylim(0.2288, 0.2404)
    ax_e_top.set_xticklabels([])
    ax_e_top.set_ylabel("Shape variability $\\sigma_{\\mathrm{shape}}(t)$", fontsize=8.8)
    ax_e_top.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.96, fontsize=7.2, columnspacing=1.0
    )
    style_panel(ax_e_top, grid=True, lw=1.12)

    # Synchronized bottom strip across full width: Mitotic division burst rate + cell count N(t)
    ax_e_bot.bar(
        t_all[:180], divs_wave_5[:180], width=0.95, color=COL_ROSE, alpha=0.70, zorder=3,
        label="Mitotic divisions (5-frame window)"
    )
    ax_e_bot.set_xlim(-1.5, 192.5)
    ax_e_bot.set_ylim(0, 56)
    ax_e_bot.set_xlabel("Developmental time $t$ (frames, $4.00$–$8.70\\text{ hpf}$)", fontsize=8.8)
    ax_e_bot.set_ylabel("Divisions / 5 fr", color="#9F1239", fontsize=8.1)
    ax_e_bot.tick_params(axis="y", colors="#9F1239")
    style_panel(ax_e_bot, grid=True, lw=1.12)

    ax_e_cnt = ax_e_bot.twinx()
    ax_e_cnt.plot(t_all, n_cells_t, "-", color=COL_SLATE_INK, lw=1.85, zorder=5)
    ax_e_cnt.set_ylim(0, 820)
    ax_e_cnt.set_ylabel("Total cells $N(t)$", color=COL_SLATE_INK, fontsize=8.1)
    for sp_c in ("top", "right", "left", "bottom"):
        ax_e_cnt.spines[sp_c].set_visible(False)

    leg_eb = [
        Line2D([0], [0], color=COL_ROSE, lw=5.0, alpha=0.72, label="Mitotic divisions (5-frame sliding window)"),
        Line2D([0], [0], color=COL_SLATE_INK, lw=1.85, label="Embryo cell count $N(t)$ ($64 \\to 758$ cells)"),
    ]
    ax_e_bot.legend(
        handles=leg_eb, loc="upper left", ncol=2, frameon=True, facecolor="white",
        edgecolor="#CBD5E1", framealpha=0.96, fontsize=7.1, columnspacing=1.2
    )

    add_panel_header(
        fig, 0.72, 9.22, "e",
        "Population cellular shape variability over time (minimal at synchronous mitotic waves)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL f: SPECIMEN 3D CELLS JUST BEFORE DIVISION VS. MIDDLE OF CYCLE
    # ==========================================================================
    log_stage("Rendering Panel f (specimen 3D cells: just before division vs. middle of cycle)...")
    v_div_norm = [
        orient_predivision_view(volume_normalize_mesh(m, faces_out), roll_deg=18.0 + 10.0 * k_i)
        for k_i, m in enumerate(meshes_f_div)
    ]
    v_mid_norm = [orient_principal_view(volume_normalize_mesh(m, faces_out)) for m in meshes_f_mid]
    del meshes_f_div, meshes_f_mid

    max_r_f = max(
        float(np.max(np.linalg.norm(v, axis=1))) for v in (v_div_norm + v_mid_norm)
    ) * 1.07

    # Exact 300 px/in dimensions matching ax_f's 6.48 x 2.88 in box (6 * 320 + 8 + 16 = 1944 x 864 px)
    W_F_COL, H_F_COL = 320, 864
    H_F_CELL = 490
    PAD_TOP_F = 194
    PAD_BOT_F = H_F_COL - H_F_CELL - PAD_TOP_F

    def build_padded_tile(vv_k, hex_c):
        im_t = render_single_cell_tile(vv_k, faces_out, hex_c, W_F_COL, H_F_CELL, max_r_f, ss=3)
        return np.vstack([
            np.full((PAD_TOP_F, W_F_COL, 3), 255, dtype=np.uint8),
            im_t,
            np.full((PAD_BOT_F, W_F_COL, 3), 255, dtype=np.uint8),
        ])

    imgs_div = [build_padded_tile(vv_k, hex_c) for vv_k, (_, _, _, hex_c) in zip(v_div_norm, div_specimens)]
    imgs_mid = [build_padded_tile(vv_k, hex_c) for vv_k, (_, _, _, hex_c) in zip(v_mid_norm, mid_specimens)]
    del v_div_norm, v_mid_norm, faces_out

    sep_thin = np.full((H_F_COL, 2, 3), 236, dtype=np.uint8)
    sep_mid = np.hstack([
        np.full((H_F_COL, 7, 3), 255, dtype=np.uint8),
        np.full((H_F_COL, 2, 3), 148, dtype=np.uint8),
        np.full((H_F_COL, 7, 3), 255, dtype=np.uint8),
    ])
    strip_f = np.hstack([
        imgs_div[0], sep_thin, imgs_div[1], sep_thin, imgs_div[2],
        sep_mid,
        imgs_mid[0], sep_thin, imgs_mid[1], sep_thin, imgs_mid[2],
    ])

    ax_f.set_xlim(0.0, 6.48)
    ax_f.set_ylim(0.0, 2.88)
    ax_f.imshow(strip_f, extent=[0.0, 6.48, 0.0, 2.88], interpolation="lanczos", aspect="auto")
    ax_f.set_xticks([]); ax_f.set_yticks([])
    style_panel(ax_f, grid=False)

    ax_f.text(
        0.248, 0.914, "Just before division (similar rounded spheres)",
        transform=ax_f.transAxes, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.7), zorder=7
    )
    ax_f.text(
        0.752, 0.914, "Middle of cycle (diverse lineage geometries)",
        transform=ax_f.transAxes, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.7), zorder=7
    )

    x_fracs_div = [0.083, 0.248, 0.413]
    x_fracs_mid = [0.587, 0.752, 0.917]
    for xf, (fr_k, cid_k, gl_lbl, hex_c) in zip(x_fracs_div, div_specimens):
        s0_v = s0_lookup[(fr_k, cid_k)]
        ax_f.text(
            xf, 0.032, f"{gl_lbl}\n$S_0 = {s0_v:.3f}$",
            transform=ax_f.transAxes, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=COL_SLATE_INK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=hex_c, lw=0.75, alpha=0.96), zorder=7
        )
    for xf, (fr_k, cid_k, gl_lbl, hex_c) in zip(x_fracs_mid, mid_specimens):
        s0_v = s0_lookup[(fr_k, cid_k)]
        ax_f.text(
            xf, 0.032, f"{gl_lbl}\n$S_0 = {s0_v:.3f}$",
            transform=ax_f.transAxes, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=COL_SLATE_INK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=hex_c, lw=0.75, alpha=0.96), zorder=7
        )

    add_panel_header(
        fig, 0.72, 3.56, "f",
        "Specimen 3D cells just before division vs. middle of cycle",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL g: SPECIMEN SINGLE CELLS MOVING IN SHAPE SPACE (S_0 vs. S_1)
    # ==========================================================================
    log_stage("Rendering Panel g (single-cell trajectories in S_0 vs. S_1 shape space with complete legend)...")

    def trace_single_cycle(start_node):
        seg = [start_node]
        curr = start_node
        while len(children_map1.get(curr, [])) == 1:
            curr = children_map1[curr][0]
            seg.append(curr)
        return seg

    specimen_cycles = [
        ((11,   31), "Notochord ($t = 10$–$65$)",    COL_TEAL),
        ((109, 283), "Endoderm ($t = 108$–$164$)",   COL_ROSE),
        ((88,  260), "Neural Plate ($t = 87$–$136$)", COL_VIOLET),
        ((82,  157), "Epidermis ($t = 81$–$126$)",   COL_COBALT),
    ]

    n_total_states = len(df1)
    ax_g.scatter(
        df1["S0"].values[::5], df1["S1"].values[::5] * 1e4,
        s=4.2, color=COL_BG_DOTS, alpha=0.35, edgecolors="none", zorder=1, rasterized=True
    )
    del df1
    gc.collect()

    leg_g_handles = []
    for st_nd, cyc_lbl, col_c in specimen_cycles:
        seg = trace_single_cycle(st_nd)
        s0_raw = np.array([s0_lookup[n] for n in seg], dtype=float)
        s1_raw = np.array([s1_lookup[n] * 1e4 for n in seg], dtype=float)

        s0_sm = gaussian_filter1d(s0_raw, sigma=1.6, mode="nearest")
        s1_sm = gaussian_filter1d(s1_raw, sigma=1.6, mode="nearest")
        s0_sm[0], s0_sm[-1] = s0_raw[0], s0_raw[-1]
        s1_sm[0], s1_sm[-1] = s1_raw[0], s1_raw[-1]

        ax_g.plot(s0_sm, s1_sm, "-", color="white", lw=2.9, alpha=0.85, zorder=3)
        ax_g.plot(s0_sm, s1_sm, "-", color=col_c, lw=1.90, alpha=0.96, zorder=4)
        leg_g_handles.append(Line2D([0], [0], color=col_c, lw=2.0, label=cyc_lbl))

        n_pts = len(s0_sm)
        for q_idx in (n_pts // 4, (3 * n_pts) // 4):
            ax_g.annotate(
                "", xy=(s0_sm[q_idx + 1], s1_sm[q_idx + 1]),
                xytext=(s0_sm[q_idx - 1], s1_sm[q_idx - 1]),
                arrowprops=dict(arrowstyle="-|>", color=col_c, lw=1.35, mutation_scale=9.5),
                zorder=5
            )
        pk_i = int(np.argmax(s0_sm))
        ax_g.scatter([s0_sm[0], s0_sm[-1]], [s1_sm[0], s1_sm[-1]],
                     s=34, marker="o", facecolor="white", edgecolor=col_c, lw=1.3, zorder=6)
        ax_g.scatter([s0_sm[pk_i]], [s1_sm[pk_i]],
                     s=42, marker="D", facecolor=col_c, edgecolor=COL_SLATE_INK, lw=0.75, zorder=7)

    # Explicitly include background embryonic states & cycle landmark symbols in legend!
    leg_g_handles.append(
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=4.6,
            markerfacecolor=COL_BG_DOTS, markeredgecolor="none", alpha=0.82,
            label=f"All embryonic cell states ($n = {n_total_states:,}$)"
        )
    )
    leg_g_handles.append(
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=5.2,
            markerfacecolor="white", markeredgecolor=COL_SLATE_INK, markeredgewidth=1.1,
            label="Birth / division ($S_0 \\to 1$)"
        )
    )
    leg_g_handles.append(
        Line2D(
            [0], [0], marker="D", linestyle="None", markersize=5.2,
            markerfacecolor=COL_AMBER, markeredgecolor=COL_SLATE_INK, markeredgewidth=0.75,
            label="Mid-cycle peak"
        )
    )

    ax_g.axvline(1.028, color="#64748B", ls="--", lw=0.95, zorder=2)
    ax_g.text(
        1.031, 7.30, "Division\nregion", ha="left", va="top",
        fontsize=6.6, fontweight="bold", color="#475569", zorder=6
    )

    ax_g.set_xlim(1.005, 1.345)
    ax_g.set_ylim(-0.25, 7.65)
    ax_g.set_xlabel("Monopole deformation $S_0$")
    ax_g.set_ylabel("Dipole asymmetry $S_1$ ($\\times 10^{-4}$)")
    ax_g.legend(
        handles=leg_g_handles, loc="upper right", ncol=2, frameon=True, facecolor="white",
        edgecolor="#CBD5E1", framealpha=0.96, fontsize=5.95,
        labelspacing=0.28, columnspacing=0.65, handletextpad=0.38
    )
    style_panel(ax_g, grid=True)
    add_panel_header(fig, 8.00, 3.56, "g", "Single-cell trajectories in shape space ($S_0$ vs. $S_1$)", W_FIG, H_FIG)

    # ==========================================================================
    # EXPORT HIGH-RESOLUTION PNG (400 DPI) & VECTOR PDF
    # ==========================================================================
    log_stage("Exporting Figure 4 (PNG and publication vector PDF)...")
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"figure4.{ext}"
        fig.savefig(out_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        gc.collect()
        log_stage(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
