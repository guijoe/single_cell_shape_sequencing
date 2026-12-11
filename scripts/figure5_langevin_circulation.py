#!/usr/bin/env python3
"""
Figure 5: Phase-space velocity field, Langevin drift, multiplicative noise,
cytokinesis-aligned rounding, and cross-embryo replication in Astec-Phmamm5.

Generates figures/figure5.png and figures/figure5.pdf.
"""

import gc
import os
import sys
import time
import threading
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

# PATHS & STYLING (MATCHING FIGURES 1–4 DRAFT SERIES)
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR

COL_SLATE_INK = "#0F172A"
COL_SLATE_SUB = "#1E293B"
COL_ROSE      = "#E11D48"
COL_AMBER     = "#D97706"
COL_TEAL      = "#0F766E"

PPTX_HOT_CMAP = LinearSegmentedColormap.from_list(
    "pptx_hot", plt.cm.hot(np.linspace(0.0, 0.88, 256))
)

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
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_panel(ax, grid=False, lw=0.95):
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


def build_phase_grid(
    X_arr, V_arr, A_arr,
    nx=42, nv=42,
    x_lim=(-0.085, 0.38), v_lim=(-0.22, 0.24),
    min_cnt=5, sigma_sm=1.2,
):
    xe = np.linspace(x_lim[0], x_lim[1], nx + 1)
    ve = np.linspace(v_lim[0], v_lim[1], nv + 1)
    xc = 0.5 * (xe[:-1] + xe[1:])
    vc = 0.5 * (ve[:-1] + ve[1:])
    XX, VV = np.meshgrid(xc, vc)
    cnt, _, _ = np.histogram2d(X_arr, V_arr, bins=[xe, ve])
    a_sum, _, _ = np.histogram2d(X_arr, V_arr, bins=[xe, ve], weights=A_arr)
    a2_sum, _, _ = np.histogram2d(X_arr, V_arr, bins=[xe, ve], weights=A_arr ** 2)
    cnt_T = cnt.T
    pop = cnt_T >= min_cnt
    F_raw = np.zeros_like(cnt_T)
    sig_raw = np.zeros_like(cnt_T)
    F_raw[pop] = a_sum.T[pop] / cnt_T[pop]
    var_a = np.maximum(0.0, (a2_sum.T[pop] / cnt_T[pop]) - F_raw[pop] ** 2)
    sig_raw[pop] = np.sqrt(0.1 * var_a)

    w_sm = ndimage.gaussian_filter(pop.astype(float), sigma=sigma_sm)
    mask_sm = w_sm > 0.18
    F_sm = np.where(
        mask_sm,
        ndimage.gaussian_filter(F_raw * pop, sigma=sigma_sm) / np.maximum(w_sm, 1e-6),
        np.nan,
    )
    sig_sm = np.where(
        mask_sm,
        ndimage.gaussian_filter(sig_raw * pop, sigma=1.1) / np.maximum(ndimage.gaussian_filter(pop.astype(float), sigma=1.1), 1e-6),
        np.nan,
    )
    return xe, ve, xc, vc, XX, VV, pop, mask_sm, F_sm, sig_sm


def main():
    log_stage("Loading clean intra-cycle pure-S_l (L_max* = 8) kinematics for Embryo 1 & Embryo 5...")
    from sklearn.decomposition import PCA
    S8_cols = [f"S{l}" for l in range(9)]
    df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "cx", "cy", "cz"] + S8_cols)
    df5 = pd.read_parquet(CLEAN_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "cx", "cy", "cz"] + S8_cols)
    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")

    # Fit unscaled PCA strictly on pure volume-cancelled S_0..S_8 (consensus bandwidth L_max* = 8)
    pca_s8 = PCA(n_components=1, random_state=42).fit(df1[S8_cols].values)
    if np.corrcoef(pca_s8.transform(df1[S8_cols].values)[:, 0], df1["S0"].values)[0, 1] < 0:
        pca_s8.components_[0] *= -1.0
    df1["X_s8"] = pca_s8.transform(df1[S8_cols].values)[:, 0]
    df5["X_s8"] = pca_s8.transform(df5[S8_cols].values)[:, 0]

    parent_map1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    for fr_next in range(181, 193):
        prev_df = df1[df1["fr"] == fr_next - 1]
        curr_df = df1[df1["fr"] == fr_next]
        _, idxs = cKDTree(prev_df[["cx", "cy", "cz"]].values).query(curr_df[["cx", "cy", "cz"]].values)
        prev_ids = prev_df["id"].values
        for c_id, p_idx in zip(curr_df["id"].values, idxs):
            parent_map1[(fr_next, int(c_id))] = (fr_next - 1, int(prev_ids[p_idx]))

    children_map1 = defaultdict(list)
    for ch_node, p_node in parent_map1.items():
        children_map1[p_node].append(ch_node)

    parent_map5 = {}
    for fr_next in range(2, 91):
        prev_df = df5[df5["fr"] == fr_next - 1]
        curr_df = df5[df5["fr"] == fr_next]
        _, idxs = cKDTree(prev_df[["cx", "cy", "cz"]].values).query(curr_df[["cx", "cy", "cz"]].values)
        prev_ids = prev_df["id"].values
        for c_id, p_idx in zip(curr_df["id"].values, idxs):
            parent_map5[(fr_next, int(c_id))] = (fr_next - 1, int(prev_ids[p_idx]))
    children_map5 = defaultdict(list)
    for ch_node, p_node in parent_map5.items():
        children_map5[p_node].append(ch_node)

    def extract_interior_xva(df_in, p_map, ch_map):
        x_lu = {(int(r.fr), int(r.id)): float(r.X_s8) for r in df_in[["fr", "id", "X_s8"]].itertuples(index=False)}
        xs, vs, as_ = [], [], []
        for curr, x0 in x_lu.items():
            p = p_map.get(curr)
            if p is None or len(ch_map.get(p, [])) != 1:
                continue
            chs = ch_map.get(curr, [])
            if len(chs) != 1:
                continue
            nxt = chs[0]
            if p not in x_lu or nxt not in x_lu:
                continue
            xm, xp = x_lu[p], x_lu[nxt]
            xs.append(x0)
            vs.append(0.5 * (xp - xm) / 0.1)
            as_.append((xp - 2.0 * x0 + xm) / 0.01)
        return np.array(xs), np.array(vs), np.array(as_)

    X1_arr, V1_arr, A1_arr = extract_interior_xva(df1, parent_map1, children_map1)
    X5_arr, V5_arr, A5_arr = extract_interior_xva(df5, parent_map5, children_map5)
    s0_map1 = df1.set_index(["fr", "id"])["S0"].to_dict()
    del df1, df5, lin1
    gc.collect()

    # ==========================================================================
    # EXACT ARCHITECTURAL PHYSICAL COORDINATE GRID (14.20 x 11.40 in)
    # ==========================================================================
    W_FIG, H_FIG = 14.20, 11.40
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # Top-Left 2x2 Hero: Panel a + colorbar
    ax_a  = make_ax(0.72, 4.46, 7.64, 6.36)
    cax_a = make_ax(8.48, 4.46, 0.16, 6.36)

    # Right Stack: Panel b (drift) & Panel c (noise) + dedicated colorbars
    ax_b  = make_ax(9.82, 8.04, 3.24, 2.78)
    cax_b = make_ax(13.16, 8.04, 0.14, 2.78)

    ax_c  = make_ax(9.82, 4.46, 3.24, 2.78)
    cax_c = make_ax(13.16, 4.46, 0.14, 2.78)

    # Bottom Row: Panel d (cytokinesis alignment) & Panel e (Embryo 5 replication)
    ax_d  = make_ax(0.72, 0.68, 7.92, 2.78)
    ax_e  = make_ax(9.82, 0.68, 3.48, 2.78)

    # ==========================================================================
    # HERO PANEL a: PHASE-SPACE VELOCITY FIELD (V, F(X, V)) IN EMBRYO 1
    # ==========================================================================
    log_stage("Rendering Hero Panel a (phase-space velocity field & clockwise limit cycle)...")
    xe1, ve1, xc1, vc1, XX1, VV1, pop1, mask1, F_sm1, sig_sm1 = build_phase_grid(
        X1_arr, V1_arr, A1_arr,
        nx=42, nv=42, x_lim=(-0.085, 0.38), v_lim=(-0.22, 0.24), min_cnt=5, sigma_sm=1.2
    )
    n_trans_1 = len(X1_arr)
    del X1_arr, V1_arr, A1_arr

    ax_a.set_facecolor("white")
    ax_a.scatter(XX1.ravel(), VV1.ravel(), c="#1E293B", s=3.2, marker=".", alpha=0.82, zorder=1)

    m_q = mask1 & (~np.isnan(F_sm1))
    U_q = VV1[m_q]
    W_q = F_sm1[m_q]
    acc_mag = np.hypot(U_q / np.percentile(np.abs(U_q), 92), W_q / np.percentile(np.abs(W_q), 92))
    acc_norm = np.clip(acc_mag / np.percentile(acc_mag, 96), 0.0, 1.0)

    x_span1 = xc1[-1] - xc1[0]
    v_span1 = vc1[-1] - vc1[0]
    norm_len = np.hypot(U_q / x_span1, W_q / v_span1) + 1e-9
    arrow_len = np.clip(acc_norm, 0.38, 1.08) * 0.032
    U_plot = (U_q / x_span1) / norm_len * arrow_len * x_span1
    W_plot = (W_q / v_span1) / norm_len * arrow_len * v_span1

    q_a = ax_a.quiver(
        XX1[m_q], VV1[m_q], U_plot, W_plot, acc_norm,
        cmap=PPTX_HOT_CMAP, clim=(0.0, 1.0),
        angles="xy", scale_units="xy", scale=1.0, pivot="tail",
        width=0.0036, headwidth=3.8, headlength=4.5, headaxislength=4.0, zorder=4
    )
    cbar_a = fig.colorbar(q_a, cax=cax_a)
    cbar_a.set_label("Normalized phase-space speed", fontweight="bold", fontsize=8.3)
    cbar_a.outline.set_edgecolor(COL_SLATE_INK)
    cbar_a.outline.set_linewidth(0.85)

    ax_a.axhline(0.0, color="#64748B", ls=":", lw=0.95, alpha=0.75, zorder=2)
    ax_a.set_xlim(-0.095, 0.39)
    ax_a.set_ylim(-0.235, 0.255)
    ax_a.set_xlabel(
        "Shape coordinate $X = \\mathrm{PC}_1(S_0 \\dots S_8)$  (left: mitotic sphere $\\longrightarrow$ right: elongated interphase)",
        fontsize=8.8
    )
    ax_a.set_ylabel("Morphological velocity $V = dX/dt$", fontsize=8.8)

    ax_a.text(
        0.97, 0.94, "Post-mitotic daughter\nelongation ($V > 0$, rightward)",
        transform=ax_a.transAxes, fontsize=7.9, fontweight="bold", color="#9F1239",
        ha="right", va="top", zorder=10,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.8, alpha=0.96)
    )
    ax_a.text(
        0.97, 0.50, "Interphase\nturnaround\n($F < 0$)",
        transform=ax_a.transAxes, fontsize=7.7, fontweight="bold", color=COL_SLATE_SUB,
        ha="right", va="center", zorder=10,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, alpha=0.96)
    )
    ax_a.text(
        0.97, 0.06, "Pre-mitotic cortical\nrounding ($V < 0$, leftward)",
        transform=ax_a.transAxes, fontsize=7.9, fontweight="bold", color="#92400E",
        ha="right", va="bottom", zorder=10,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.8, alpha=0.96)
    )
    style_panel(ax_a, grid=False, lw=1.10)
    add_panel_header(
        fig, 0.72, 10.82, "a",
        f"Phase-space velocity field $(V,\\ F(X,V))$ unveils the clockwise mitotic limit cycle ($N = {n_trans_1:,}$)",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # PANEL b: DETERMINISTIC DRIFT F(X, V) = <A | X, V>
    # ==========================================================================
    log_stage("Rendering Panel b (deterministic drift F(X, V))...")
    ax_b.set_facecolor("#F1F5F9")
    F_plot_b = np.ma.masked_invalid(F_sm1)
    f_lo, f_hi = np.nanpercentile(F_sm1, [4, 96])
    im_b = ax_b.pcolormesh(
        xe1, ve1, np.clip(F_plot_b, f_lo, f_hi),
        cmap=PPTX_HOT_CMAP, vmin=f_lo, vmax=f_hi, shading="flat", rasterized=True
    )
    cbar_b = fig.colorbar(im_b, cax=cax_b)
    cbar_b.set_label("Drift $F(X, V)$", fontsize=7.8)
    cbar_b.outline.set_edgecolor(COL_SLATE_INK)
    cbar_b.outline.set_linewidth(0.85)
    ax_b.axhline(0.0, color="#475569", ls=":", lw=0.85)
    ax_b.set_xlabel("Shape $X$")
    ax_b.set_ylabel("Velocity $V$")
    style_panel(ax_b, grid=False)
    add_panel_header(fig, 9.82, 10.82, "b", "Deterministic drift $F(X, V) = \\langle A \\mid X, V \\rangle$", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL c: MULTIPLICATIVE NOISE AMPLITUDE sigma(X, V)
    # ==========================================================================
    log_stage("Rendering Panel c (multiplicative noise amplitude sigma(X, V))...")
    ax_c.set_facecolor("#F1F5F9")
    sig_plot_c = np.ma.masked_invalid(sig_sm1)
    s_lo, s_hi = np.nanpercentile(sig_sm1, [4, 96])
    im_c = ax_c.pcolormesh(
        xe1, ve1, np.clip(sig_plot_c, s_lo, s_hi),
        cmap=PPTX_HOT_CMAP, vmin=s_lo, vmax=s_hi, shading="flat", rasterized=True
    )
    cbar_c = fig.colorbar(im_c, cax=cax_c)
    cbar_c.set_label("Noise $\\sigma(X, V)$", fontsize=7.8)
    cbar_c.outline.set_edgecolor(COL_SLATE_INK)
    cbar_c.outline.set_linewidth(0.85)
    ax_c.axhline(0.0, color="#475569", ls=":", lw=0.85)
    ax_c.set_xlabel("Shape $X$")
    ax_c.set_ylabel("Velocity $V$")
    style_panel(ax_c, grid=False)
    add_panel_header(fig, 9.82, 7.24, "c", "Multiplicative noise $\\sigma(X, V)$", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL d: CYTOKINESIS-ALIGNED MITOTIC ROUNDING & DAUGHTER RE-ELONGATION
    # ==========================================================================
    log_stage("Rendering Panel d (cytokinesis-aligned rounding & daughter re-elongation)...")
    div_events = [nd for nd, chs in children_map1.items() if nd[0] < 180 and len(chs) >= 2]
    rel_lags = np.arange(-12, 13)
    aligned_tr = []
    for (f_div, id_div) in div_events:
        tr = np.full(len(rel_lags), np.nan)
        cf, cid = f_div, id_div
        for k in range(0, -13, -1):
            if (cf, cid) in s0_map1:
                tr[k + 12] = s0_map1[(cf, cid)]
            if (cf, cid) in parent_map1:
                cf, cid = parent_map1[(cf, cid)]
            else:
                break
        c_nodes = children_map1.get((f_div, id_div), [])
        for k in range(1, 13):
            vals = [s0_map1[nd] for nd in c_nodes if nd in s0_map1]
            if vals:
                tr[k + 12] = np.mean(vals)
            nxt_n = []
            for nd in c_nodes:
                nxt_n.extend(children_map1.get(nd, []))
            c_nodes = nxt_n
            if not c_nodes:
                break
        if np.sum(~np.isnan(tr)) >= 15:
            aligned_tr.append(tr)

    aligned_mat = np.array(aligned_tr)
    t_rel_min = rel_lags * 1.476
    med_s0 = np.nanmedian(aligned_mat, axis=0)
    q25_s0 = np.nanpercentile(aligned_mat, 25, axis=0)
    q75_s0 = np.nanpercentile(aligned_mat, 75, axis=0)

    ax_d.fill_between(
        t_rel_min, q25_s0, q75_s0,
        color="#FFE4E6", alpha=0.82, edgecolor="#FDA4AF", lw=0.75, zorder=2,
        label=f"25–75% IQR ($n = {len(aligned_tr)}$ divisions)"
    )
    ax_d.plot(
        t_rel_min, med_s0, "o-", color=COL_ROSE, lw=2.15, markersize=4.4,
        markeredgecolor=COL_SLATE_INK, markeredgewidth=0.55, zorder=4,
        label="Median $S_0(\\tau - t_{\\mathrm{div}})$"
    )
    ax_d.axvline(0.0, color=COL_SLATE_INK, ls="--", lw=1.25, zorder=3, label="Cytokinesis ($\\tau = t_{\\mathrm{div}}$)")

    ax_d.text(
        -16.8, 1.033, "Pre-mitotic cortical rounding ($V < 0$)",
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.65), zorder=5
    )
    ax_d.text(
        1.5, 1.033, "Daughter re-elongation ($V > 0$)",
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.65), zorder=5
    )

    ax_d.set_xlim(-18.5, 18.5)
    ax_d.set_ylim(1.025, 1.138)
    ax_d.set_xlabel("Time relative to cytokinesis $\\tau - t_{\\mathrm{div}}$ (min)")
    ax_d.set_ylabel("Monopole deformation $S_0$")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.9)
    style_panel(ax_d, grid=True)
    add_panel_header(fig, 0.72, 3.46, "d", "Cytokinesis-aligned mitotic rounding and daughter re-elongation", W_FIG, H_FIG)

    # ==========================================================================
    # PANEL e: INDEPENDENT CROSS-EMBRYO REPLICATION IN EMBRYO 5
    # ==========================================================================
    log_stage("Rendering Panel e (independent replication in Embryo 5)...")
    n_trans_5 = len(X5_arr)
    _, _, xc5, vc5, XX5, VV5, _, mask5, F_sm5, _ = build_phase_grid(
        X5_arr, V5_arr, A5_arr,
        nx=28, nv=28, x_lim=(-0.085, 0.34), v_lim=(-0.22, 0.24), min_cnt=4, sigma_sm=1.1
    )
    del X5_arr, V5_arr, A5_arr
    gc.collect()

    ax_e.set_facecolor("white")
    ax_e.scatter(XX5.ravel(), VV5.ravel(), c="#1E293B", s=2.2, marker=".", alpha=0.80, zorder=1)
    m_q5 = mask5 & (~np.isnan(F_sm5))
    U5, W5 = VV5[m_q5], F_sm5[m_q5]
    mag5 = np.hypot(U5 / (np.percentile(np.abs(U5), 92) + 1e-9), W5 / (np.percentile(np.abs(W5), 92) + 1e-9))
    norm5 = np.clip(mag5 / (np.percentile(mag5, 96) + 1e-9), 0.0, 1.0)
    x_span5 = xc5[-1] - xc5[0]
    v_span5 = vc5[-1] - vc5[0]
    nlen5 = np.hypot(U5 / x_span5, W5 / v_span5) + 1e-9
    alen5 = np.clip(norm5, 0.40, 1.08) * 0.045
    ax_e.quiver(
        XX5[m_q5], VV5[m_q5],
        (U5 / x_span5) / nlen5 * alen5 * x_span5,
        (W5 / v_span5) / nlen5 * alen5 * v_span5,
        norm5, cmap=PPTX_HOT_CMAP, clim=(0.0, 1.0),
        angles="xy", scale_units="xy", scale=1.0, pivot="tail",
        width=0.0046, headwidth=3.8, headlength=4.4, zorder=4
    )
    ax_e.axhline(0.0, color="#64748B", ls=":", lw=0.85)
    ax_e.set_xlim(-0.095, 0.35)
    ax_e.set_ylim(-0.235, 0.255)
    ax_e.set_xlabel("Shape $X$")
    ax_e.set_ylabel("Velocity $V$")
    style_panel(ax_e, grid=False)
    add_panel_header(fig, 9.82, 3.46, "e", f"Replication in Embryo 5 ($N = {n_trans_5:,}$)", W_FIG, H_FIG)

    # ==========================================================================
    # EXPORT HIGH-RESOLUTION PNG (400 DPI) & VECTOR PDF
    # ==========================================================================
    log_stage("Exporting Figure 5 (PNG and publication vector PDF)...")
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"figure5.{ext}"
        fig.savefig(out_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        gc.collect()
        log_stage(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
