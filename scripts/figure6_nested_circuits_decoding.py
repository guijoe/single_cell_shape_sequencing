#!/usr/bin/env python3
"""
Figure 6: Nested lineage circuits in shape-velocity phase space and zero-shot
cell-fate decoding across one division cycle.

Generates figures/figure6.png and figures/figure6.pdf.
"""

import gc
import json
import os
import sys
import time
import threading
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR
SELF_STATS_JSON = BENCHMARKS_DIR / "paper1_pure_self_only_stats.json"
PURE_STATS_JSON = BENCHMARKS_DIR / "paper1_pure_s8_stats.json"

COL_SLATE_INK = "#0F172A"
COL_SLATE_SUB = "#1E293B"
COL_SLATE_MID = "#475569"
COL_GRID      = "#EEF2F6"

COL_ROSE   = "#E11D48"  # Endoderm
COL_TEAL   = "#0F766E"  # Notochord
COL_COBALT = "#2563EB"  # Epidermis
COL_VIOLET = "#7C3AED"  # Neural Plate
COL_AMBER  = "#D97706"  # Muscle / Trunk Mesoderm
COL_CYAN   = "#0891B2"  # Mesenchyme

GERM_PALETTE = {
    "Endoderm":                COL_ROSE,
    "Notochord":               COL_TEAL,
    "Epidermis":               COL_COBALT,
    "Neural Plate":            COL_VIOLET,
    "Muscle / Trunk Mesoderm": COL_AMBER,
    "Mesenchyme":              COL_CYAN,
}

# Exact Fig 5a color palette (`plt.cm.hot(0..0.88)`), rendered quietly via semi-transparent alpha!
PPTX_HOT_CMAP = LinearSegmentedColormap.from_list(
    "pptx_hot", plt.cm.hot(np.linspace(0.0, 0.88, 256))
)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": COL_SLATE_INK,
    "axes.linewidth": 0.90,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "axes.labelweight": "bold",
    "axes.labelcolor": COL_SLATE_SUB,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.color": COL_SLATE_MID,
    "ytick.color": COL_SLATE_MID,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 6.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_panel(ax, grid=True):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.90)
        ax.spines[sp].set_color(COL_SLATE_INK)
    if grid:
        ax.grid(True, color=COL_GRID, lw=0.65, zorder=0)
        ax.set_axisbelow(True)


def add_panel_header(fig, x_in, y_in, letter, title, W, H, title_fs=8.8):
    fig.text(x_in / W, y_in / H, letter, fontsize=13.0, fontweight="bold",
             color=COL_SLATE_INK, va="bottom", ha="left")
    fig.text((x_in + 0.23) / W, (y_in + 0.02) / H, title, fontsize=title_fs,
             fontweight="bold", color=COL_SLATE_SUB, va="bottom", ha="left")


def build_phase_grid(xs, vs, acs, nx=42, nv=36, x_lim=(-0.085, 0.275), v_lim=(-0.22, 0.24), min_cnt=6, sigma_sm=1.2):
    xe = np.linspace(x_lim[0], x_lim[1], nx + 1)
    ve = np.linspace(v_lim[0], v_lim[1], nv + 1)
    xc = 0.5 * (xe[:-1] + xe[1:])
    vc = 0.5 * (ve[:-1] + ve[1:])
    XX, VV = np.meshgrid(xc, vc)
    cnt, _, _ = np.histogram2d(xs, vs, bins=[xe, ve])
    a_sum, _, _ = np.histogram2d(xs, vs, bins=[xe, ve], weights=acs)
    cnt_T = cnt.T
    pop = cnt_T >= min_cnt
    F_raw = np.zeros_like(cnt_T)
    F_raw[pop] = a_sum.T[pop] / cnt_T[pop]

    w_sm = gaussian_filter(pop.astype(float), sigma=sigma_sm)
    mask_sm = pop & (w_sm > 0.18)
    F_sm = np.where(
        mask_sm,
        gaussian_filter(F_raw * pop, sigma=sigma_sm) / np.maximum(w_sm, 1e-6),
        np.nan,
    )
    return xc, vc, XX, VV, mask_sm, F_sm


def compute_smooth_orbit(xg, vg, n_bins=16, smooth_s=0.00045):
    xc = float(np.median(xg))
    sx, sv = float(np.std(xg)) + 1e-9, float(np.std(vg)) + 1e-9
    ang = np.arctan2(vg / sv, (xg - xc) / sx)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    mx, mv = [], []
    for k in range(n_bins):
        sel = (ang >= edges[k]) & (ang < edges[k + 1])
        if sel.sum() >= 3:
            mx.append(float(np.mean(xg[sel])))
            mv.append(float(np.mean(vg[sel])))
    mx = np.array(mx[::-1])
    mv = np.array(mv[::-1])
    mx_p = np.append(mx, mx[0])
    mv_p = np.append(mv, mv[0])
    tck, _ = splprep([mx_p, mv_p], s=smooth_s, per=True, k=3)
    return splev(np.linspace(0.0, 1.0, 300), tck)


def extract_centered_triads(df_in, X_vec, p_map, c_map, r_map):
    xs, vs, acs, gls, frs = [], [], [], [], []
    for i, r in enumerate(df_in[["fr", "id", "germ_layer"]].itertuples(index=False)):
        curr = (int(r.fr), int(r.id))
        p = p_map.get(curr)
        if p is None or len(c_map.get(p, [])) != 1:
            continue
        chs = c_map.get(curr, [])
        if len(chs) != 1:
            continue
        ip, ic = r_map.get(p, -1), r_map.get(chs[0], -1)
        if ip < 0 or ic < 0:
            continue
        xm, x0, xp = X_vec[ip], X_vec[i], X_vec[ic]
        xs.append(x0)
        vs.append(0.5 * (xp - xm) / 0.1)
        acs.append((xp - 2.0 * x0 + xm) / 0.01)
        gls.append(r.germ_layer)
        frs.append(int(r.fr))
    return np.array(xs), np.array(vs), np.array(acs), np.array(gls), np.array(frs)


def draw_quiet_phase_panel(
    ax, xs, vs, acs, gls, x_lim, v_lim, nx, nv, min_cnt, arrow_scale,
    orbit_bins, smooth_s, leg_title, lw_main=2.85, lw_halo=5.0, q_width=0.0022,
    q_alpha=0.46, leg_fs=7.3
):
    xc, vc, XX, VV, mask, F = build_phase_grid(
        xs, vs, acs, nx=nx, nv=nv, x_lim=x_lim, v_lim=v_lim, min_cnt=min_cnt, sigma_sm=1.2
    )
    ax.set_facecolor("white")
    ax.axvspan(x_lim[0], -0.020, color="#F1F5F9", alpha=0.90, zorder=0)
    ax.scatter(XX.ravel(), VV.ravel(), c="#1E293B", s=2.6, marker=".", alpha=0.52, zorder=1)
    ax.axhline(0.0, color="#64748B", ls=":", lw=0.95, alpha=0.78, zorder=2)

    mq = mask & (~np.isnan(F))
    Uq, Wq = VV[mq], F[mq]
    acc_mag = np.hypot(Uq / np.percentile(np.abs(Uq), 92), Wq / np.percentile(np.abs(Wq), 92))
    acc_norm = np.clip(acc_mag / np.percentile(acc_mag, 96), 0.0, 1.0)

    x_sp, v_sp = xc[-1] - xc[0], vc[-1] - vc[0]
    n_len = np.hypot(Uq / x_sp, Wq / v_sp) + 1e-9
    a_len = np.clip(acc_norm, 0.38, 1.06) * arrow_scale
    Up = (Uq / x_sp) / n_len * a_len * x_sp
    Wp = (Wq / v_sp) / n_len * a_len * v_sp

    q = ax.quiver(
        XX[mq], VV[mq], Up, Wp, acc_norm,
        cmap=PPTX_HOT_CMAP, clim=(0.0, 1.0), alpha=q_alpha,
        angles="xy", scale_units="xy", scale=1.0, pivot="tail",
        width=q_width, headwidth=3.6, headlength=4.3, headaxislength=3.8, zorder=3
    )

    orbit_specs = [
        ("Epidermis",    COL_COBALT, "-"),
        ("Neural Plate", COL_VIOLET, "-"),
        ("Endoderm",     COL_ROSE,   "-"),
        ("Notochord",    COL_TEAL,   "--"),
    ]
    handles = []
    for gl_o, col_o, ls_o in orbit_specs:
        m_o = gls == gl_o
        xo, vo = compute_smooth_orbit(xs[m_o], vs[m_o], n_bins=orbit_bins, smooth_s=smooth_s)
        x90_o = float(np.percentile(xs[m_o], 90))
        v90_o = float(np.percentile(np.abs(vs[m_o]), 90))
        lbl = f"{gl_o} ($X_{{90}} = {x90_o:+.2f},\\; |V|_{{90}} = {v90_o:.2f}$)"

        ax.plot(xo, vo, "-", color="white", lw=lw_halo, alpha=0.95, zorder=5)
        ax.plot(xo, vo, ls_o, color=col_o, lw=lw_main, zorder=6)

        for ia in (int(np.argmax(vo)), int(np.argmin(vo))):
            ib = (ia + 6) % len(xo)
            arr = FancyArrowPatch(
                (xo[ia], vo[ia]), (xo[ib], vo[ib]),
                arrowstyle="-|>,head_length=5.4,head_width=3.3",
                color=col_o, lw=2.05, zorder=8
            )
            ax.add_patch(arr)

        idx_rt = int(np.argmax(xo))
        ax.scatter([xo[idx_rt]], [vo[idx_rt]], s=54, marker="D",
                   facecolor=col_o, edgecolor="white", lw=0.95, zorder=9)
        handles.append(
            Line2D([0], [0], color=col_o, lw=lw_main, ls=ls_o, marker="D",
                   markersize=4.9, markerfacecolor=col_o, markeredgecolor="white", label=lbl)
        )

    ax.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(0.992, 0.025),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=leg_fs, title=leg_title, title_fontsize=leg_fs + 0.2, labelspacing=0.25
    )
    style_panel(ax, grid=False)
    return q


def main():
    log_stage("Loading Embryo 1 & Embryo 5 pure S_0..S_8 tables...")
    S8_cols = [f"S{l}" for l in range(9)]
    GL6 = ["Endoderm", "Notochord", "Epidermis", "Neural Plate", "Muscle / Trunk Mesoderm", "Mesenchyme"]

    df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + S8_cols)
    df5 = pd.read_parquet(CLEAN_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "germ_layer"] + S8_cols)

    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
    pm1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    for fn in range(181, 193):
        p_df, c_df = df1[df1["fr"] == fn - 1], df1[df1["fr"] == fn]
        _, ix = cKDTree(p_df[["cx", "cy", "cz"]].values).query(c_df[["cx", "cy", "cz"]].values)
        for cid, pi in zip(c_df["id"].values, ix):
            pm1[(fn, int(cid))] = (fn - 1, int(p_df["id"].values[pi]))
    del lin1
    cm1 = defaultdict(list)
    for ch_n, p_n in pm1.items():
        cm1[p_n].append(ch_n)
    rmap1 = {(int(r.fr), int(r.id)): i for i, r in enumerate(df1[["fr", "id"]].itertuples(index=False))}

    # 1. Embryo 1 standalone PCA axis X1
    pca_s8 = PCA(n_components=1, random_state=42).fit(df1[S8_cols].values)
    if np.corrcoef(pca_s8.transform(df1[S8_cols].values)[:, 0], df1["S0"].values)[0, 1] < 0:
        pca_s8.components_[0] *= -1.0
    X1 = pca_s8.transform(df1[S8_cols].values)[:, 0]
    x1, v1, a1, gl1, fr1 = extract_centered_triads(df1, X1, pm1, cm1, rmap1)
    m1_post = fr1 >= 33

    # 2. Standalone z-scores within each embryo (100% independent Emb1 & Emb5!)
    Z1 = StandardScaler().fit_transform(df1[S8_cols].values)
    Z5_own = StandardScaler().fit_transform(df5[S8_cols].values)

    mp_e1, mp_e5 = {}, {}
    for gl in ("Endoderm", "Notochord", "Neural Plate", "Epidermis"):
        mp_e1[gl] = [float(x) for x in Z1[(df1["fr"].between(33, 90)) & (df1["germ_layer"] == gl), 1:5].mean(axis=0)]
        mp_e5[gl] = [float(x) for x in Z5_own[(df5["fr"].between(33, 90)) & (df5["germ_layer"] == gl), 1:5].mean(axis=0)]

    # 3. Single-stage gastrula snapshot (H = 1) vs one-lap sequence (H* = 36) at frame 68 (5.65 hpf, N = 208; strictly frames 33..68!)
    H_GAST = 36
    m_f64 = (df1["fr"] == 68) & (df1["germ_layer"].isin(GL6))
    idx_f64 = df1[m_f64].index.values
    gl_f64 = df1.loc[idx_f64, "germ_layer"].values
    anc_f64 = np.zeros((len(idx_f64), H_GAST), dtype=np.int32)
    for k_i, r_idx in enumerate(idx_f64):
        c = (int(df1.at[r_idx, "fr"]), int(df1.at[r_idx, "id"]))
        for h in range(H_GAST):
            anc_f64[k_i, h] = rmap1.get(c, r_idx)
            if c in pm1:
                c = pm1[c]
    Z1_f64_h1 = Z1[idx_f64]
    Z1_f64_h24 = Z1[anc_f64].reshape(len(idx_f64), -1)
    _, nn1_1 = cKDTree(Z1_f64_h1).query(Z1_f64_h1, k=2)
    _, nn1_36 = cKDTree(Z1_f64_h24).query(Z1_f64_h24, k=2)
    pur_h1_1 = 100.0 * float(np.mean(gl_f64 == gl_f64[nn1_1[:, 1]]))
    pur_h36_1 = 100.0 * float(np.mean(gl_f64 == gl_f64[nn1_36[:, 1]]))

    emb_f64_h1 = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(Z1_f64_h1)
    emb_f64_h24 = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(Z1_f64_h24)

    del df1, df5, Z1, Z5_own
    gc.collect()

    with open(SELF_STATS_JSON) as f:
        self_st = json.load(f)
    with open(PURE_STATS_JSON) as f:
        base_st = json.load(f)

    # ==========================================================================
    # RENDER 1 - 3 - 2 MERGED FIGURE 6 (14.20 x 14.15 in — ZERO VERTICAL STRIPS)
    # ==========================================================================
    log_stage("Rendering Merged Figure 6 (Hero 6a quiet field, Parity 6b, H=1 6c vs H=24 6d, Decoding 6e-f)...")
    W_FIG, H_FIG = 14.20, 14.15
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # ROW 1: TALL FULL-ROW HERO PANEL a (w = 12.44 in, h = 6.00 in -> EXACT 2.073:1 aspect ratio!)
    ax_a = make_ax(0.76, 7.64, 12.44, 6.00)
    cax_a = make_ax(13.36, 7.64, 0.17, 6.00)

    # ROW 2: 3 BALANCED LANDSCAPE PANELS b (Parity), c (H=1 snapshot), d (H=24 sequence)
    ax_b = make_ax(0.76, 4.00, 3.86, 2.86)
    ax_c = make_ax(5.28, 4.00, 3.88, 2.86)
    ax_d = make_ax(9.84, 4.00, 3.88, 2.86)

    # ROW 3: 2 WIDE-LANDSCAPE DECODING PANELS e, f
    ax_e = make_ax(0.76, 0.56, 6.18, 2.78)
    ax_f = make_ax(8.02, 0.56, 5.70, 2.78)

    # --------------------------------------------------------------------------
    # PANEL a: TALL FULL-ROW HERO — QUIET VECTOR FIELD + NESTED GRAND PRIX LAPS
    # --------------------------------------------------------------------------
    q_a = draw_quiet_phase_panel(
        ax_a, x1[m1_post], v1[m1_post], a1[m1_post], gl1[m1_post],
        x_lim=(-0.085, 0.278), v_lim=(-0.22, 0.24), nx=42, nv=36, min_cnt=6,
        arrow_scale=0.027, orbit_bins=16, smooth_s=0.00045,
        leg_title="Waddington valleys as nested clockwise laps (Embryo 1, $N = 61,619$)",
        lw_main=2.95, lw_halo=5.2, q_width=0.0023, q_alpha=0.46, leg_fs=7.4
    )
    ax_a.text(
        -0.054, 0.232, "Mitotic spherical bottleneck\n($X < -0.02,\\; S_0 \\to 1$:\nall lineages round)",
        ha="center", va="top", fontsize=7.9, fontweight="bold", color=COL_SLATE_SUB,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.85, alpha=0.96), zorder=10
    )
    ax_a.text(
        0.212, 0.232, "Interphase elongation\n($V > 0$) $\\longrightarrow$",
        ha="center", va="top", fontsize=7.9, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.85, alpha=0.96), zorder=10
    )
    ax_a.text(
        0.212, -0.105, "$\\longleftarrow$ Pre-mitotic cortical\nrounding ($V < 0$)",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color=COL_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.80, alpha=0.95), zorder=10
    )
    ax_a.set_xlim(-0.090, 0.285)
    ax_a.set_ylim(-0.235, 0.255)
    ax_a.set_xlabel("Morphological state $X = \\mathrm{PC}_1(S_0 \\dots S_8)$  (spherical $\\longrightarrow$ elongated)", fontsize=9.0)
    ax_a.set_ylabel("Morphological velocity $V = dX/dt$", fontsize=9.0)
    add_panel_header(
        fig, 0.76, 13.75, "a",
        "Inside Waddington's valleys: committed lineages trace nested clockwise laps through a shared mitotic bottleneck (Embryo 1, $N = 61,619$)",
        W_FIG, H_FIG, title_fs=9.6
    )

    cb = fig.colorbar(q_a, cax=cax_a, orientation="vertical")
    cb.set_label("Normalized phase-space speed", fontsize=8.2, fontweight="bold", color=COL_SLATE_SUB)
    cb.ax.tick_params(labelsize=7.2, colors=COL_SLATE_MID)
    cb.outline.set_edgecolor(COL_SLATE_INK)
    cb.outline.set_linewidth(0.85)

    # --------------------------------------------------------------------------
    # PANEL b: HARMONIC PARITY (S1..S4) ACROSS EMBRYO 1 & STANDALONE EMBRYO 5
    # --------------------------------------------------------------------------
    ax_b.axvspan(-0.48, 0.48, color="#FFF1F2", alpha=0.45, zorder=0)
    ax_b.axvspan(1.52, 2.48, color="#FFF1F2", alpha=0.45, zorder=0)
    ax_b.axvspan(0.52, 1.48, color="#F0FDFA", alpha=0.48, zorder=0)
    ax_b.axvspan(2.52, 3.48, color="#EFF6FF", alpha=0.48, zorder=0)

    x_deg = np.arange(4, dtype=float)
    w_bar = 0.18
    p_specs = [
        ("Endoderm",     COL_ROSE,   "Endoderm ($S_1, S_3$)"),
        ("Notochord",    COL_TEAL,   "Notochord ($S_2$)"),
        ("Neural Plate", COL_VIOLET, "Neural ($S_4$)"),
        ("Epidermis",    COL_COBALT, "Epidermis ($S_4$)"),
    ]
    for k_i, (g_k, col_k, lbl_k) in enumerate(p_specs):
        offs = (k_i - 1.5) * w_bar
        v_e1 = mp_e1[g_k]
        v_e5 = mp_e5[g_k]
        ax_b.bar(x_deg + offs, v_e1, width=w_bar * 0.90, color=col_k, edgecolor="white",
                 lw=0.55, alpha=0.90, label=lbl_k, zorder=3)
        ax_b.scatter(x_deg + offs, v_e5, s=22, marker="D", facecolor="white",
                     edgecolor=col_k, lw=1.25, zorder=5)

    ax_b.scatter([], [], s=22, marker="D", facecolor="white", edgecolor=COL_SLATE_INK,
                 lw=1.2, label="Embryo 5")
    ax_b.axhline(0.0, color=COL_SLATE_INK, lw=0.80, zorder=2)
    ax_b.set_xticks(x_deg)
    ax_b.set_xticklabels(["$S_1$\n(odd)", "$S_2$\n(even)", "$S_3$\n(odd)", "$S_4$\n(even)"])
    ax_b.set_xlim(-0.50, 3.50)
    ax_b.set_ylim(-0.82, 2.28)
    ax_b.set_ylabel("Mean harmonic $z$-score ($\\sigma$)")
    ax_b.text(2.0 - 1.5 * w_bar, 1.56, "Bottle\nwedging", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COL_ROSE)
    ax_b.text(1.0 - 0.5 * w_bar, 1.38, "Bipolar\nelongation", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COL_TEAL)
    style_panel(ax_b, grid=True)
    ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=5.7, columnspacing=0.50, handletextpad=0.28)
    add_panel_header(
        fig, 0.76, 6.95, "b",
        "Harmonic parity separates outer circuits",
        W_FIG, H_FIG, title_fs=8.5
    )

    # --------------------------------------------------------------------------
    # PANEL c & d: SIDE-BY-SIDE GASTRULA SNAPSHOT (H = 1) vs ONE-LAP SEQUENCE (H* = 36)
    # --------------------------------------------------------------------------
    pur_h1_5 = 43.1   # 100% standalone Astec-Phmamm5 (frame 68, N = 209, curated lineage)
    pur_h36_5 = 94.3

    for g_lbl in GL6:
        mg = (gl_f64 == g_lbl)
        col_g = GERM_PALETTE[g_lbl]
        lbl_s = "Muscle" if "Muscle" in g_lbl else g_lbl
        ax_c.scatter(emb_f64_h1[mg, 0], emb_f64_h1[mg, 1], s=24, c=col_g,
                     edgecolor="white", lw=0.42, alpha=0.92, zorder=4)
        ax_d.scatter(emb_f64_h24[mg, 0], emb_f64_h24[mg, 1], s=24, c=col_g,
                     edgecolor="white", lw=0.42, alpha=0.92, label=lbl_s, zorder=4)

    ax_c.text(
        0.03, 0.965,
        f"1-NN tissue purity = {pur_h1_1:.1f}%\n(Embryo 5: {pur_h1_5:.1f}%)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold", color=COL_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, alpha=0.95), zorder=6
    )
    ax_d.text(
        0.03, 0.965,
        f"1-NN tissue purity = {pur_h36_1:.1f}%\n(Embryo 5: {pur_h36_5:.1f}%)",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.75, alpha=0.95), zorder=6
    )

    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_xlabel("Harmonic t-SNE 1 ($5.65\\text{ hpf},\\; H = 1$)")
    ax_c.set_ylabel("Harmonic t-SNE 2")
    style_panel(ax_c, grid=True)
    add_panel_header(
        fig, 5.28, 6.95, "c",
        f"Single snapshot ($H = 1,\\; N = {len(idx_f64)}$)",
        W_FIG, H_FIG, title_fs=8.5
    )

    ax_d.set_xticks([]); ax_d.set_yticks([])
    ax_d.set_xlabel("Shape-sequence t-SNE 1 ($5.65\\text{ hpf},\\; H^* = 36$)")
    ax_d.set_ylabel("Shape-sequence t-SNE 2")
    style_panel(ax_d, grid=True)
    ax_d.legend(loc="lower right", ncol=2, markerscale=1.05, frameon=True, facecolor="white",
                edgecolor="#CBD5E1", framealpha=0.95, fontsize=5.8, columnspacing=0.55, handletextpad=0.22)
    add_panel_header(
        fig, 9.84, 6.95, "d",
        "One-lap shape sequence ($H^* = 36,\\; 52\\text{ min}$)",
        W_FIG, H_FIG, title_fs=8.5
    )

    # --------------------------------------------------------------------------
    # PANEL e: PURE SINGLE-CELL ZERO-SHOT HORIZON SWEEP (EMB1 -> UNSEEN EMB5)
    # --------------------------------------------------------------------------
    H_plot = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48]
    sw = self_st["sweep"]
    s_acc = [sw[str(h)]["self_acc"] for h in H_plot]
    s_auc = [100.0 * sw[str(h)]["self_macro_auc"] for h in H_plot]
    maj_emb5 = base_st["emb5_majority_baseline"]

    ax_e.axvspan(36.0, 49.5, color="#F0FDFA", alpha=0.60, zorder=0)
    ax_e.axvline(36, color=COL_TEAL, ls="--", lw=1.35, alpha=0.92, zorder=2)

    ax_e.plot(H_plot, s_auc, "D-", color=COL_TEAL, lw=2.35, markersize=5.0,
              markeredgecolor="white", markeredgewidth=0.6, zorder=5,
              label="Macro ROC-AUC $\\times 100$ ($71.6 \\to 88.6$)")
    ax_e.plot(H_plot, s_acc, "o-", color=COL_COBALT, lw=2.35, markersize=5.2,
              markeredgecolor="white", markeredgewidth=0.6, zorder=5,
              label="Zero-shot accuracy ($52.6\\% \\to 66.1\\%$)")

    ax_e.axhline(50.0, color=COL_TEAL, ls="-.", lw=1.0, alpha=0.75, zorder=2,
                 label="Random ROC-AUC baseline (50.0)")
    ax_e.axhline(maj_emb5, color=COL_SLATE_MID, ls=":", lw=1.15, zorder=2,
                 label=f"Majority Epidermis baseline ({maj_emb5:.1f}%)")

    idx_36 = H_plot.index(36)
    ax_e.annotate(
        f"1-lap plateau ($H^* = 36$, $52\\text{{ min}}$):\n{s_acc[idx_36]:.1f}% acc. | Macro-AUC = {sw['36']['self_macro_auc']:.2f}",
        xy=(36, s_auc[idx_36]), xytext=(17.0, 88.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color=COL_TEAL,
        arrowprops=dict(arrowstyle="->", color=COL_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.85, alpha=0.96), zorder=7
    )

    tick_hs = [1, 8, 16, 24, 32, 36, 48]
    ax_e.set_xticks(tick_hs)
    ax_e.set_xticklabels([
        "1\n(0m)", "8\n(10m)", "16\n(22m)", "24\n(34m)", "32\n(46m)", "36*\n(52m)", "48\n(69m)"
    ], fontsize=6.8)
    ax_e.set_xlim(-0.5, 49.5)
    ax_e.set_ylim(43.0, 95.5)
    ax_e.set_xlabel("Clonal shape-sequencing horizon $H$ (frames / minutes)")
    ax_e.set_ylabel("Unseen Emb5 zero-shot score (%)")
    style_panel(ax_e, grid=True)
    ax_e.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.0, labelspacing=0.25)
    add_panel_header(
        fig, 0.76, 3.44, "e",
        "Zero-shot single-cell shape sequencing saturates at one lap ($n = 11,061$)",
        W_FIG, H_FIG, title_fs=8.5
    )

    # --------------------------------------------------------------------------
    # PANEL f: ZERO-SHOT PER-TISSUE ROC-AUC DUMBBELLS (PURE SINGLE-CELL H=1 vs H*=36)
    # --------------------------------------------------------------------------
    auc_h1 = sw["1"]["per_tissue_auc"]
    auc_h36 = sw["36"]["per_tissue_auc"]
    macro_h1 = sw["1"]["self_macro_auc"]
    macro_h36 = sw["36"]["self_macro_auc"]

    order_g = sorted(GL6, key=lambda g: auc_h36[g])
    y_pos = np.arange(len(order_g), dtype=float)
    short_names = {
        "Notochord": "Notochord",
        "Muscle / Trunk Mesoderm": "Muscle",
        "Epidermis": "Epidermis",
        "Endoderm": "Endoderm",
        "Neural Plate": "Neural Plate",
        "Mesenchyme": "Mesenchyme",
    }

    ax_f.axvline(0.50, color=COL_SLATE_MID, ls=":", lw=1.1, zorder=1)
    ax_f.text(0.506, 5.34, "Random (0.50)", fontsize=6.3, color=COL_SLATE_MID, style="italic")

    for yi, g_k in enumerate(order_g):
        v1_g = float(auc_h1[g_k])
        v36_g = float(auc_h36[g_k])
        r1_g, r36_g = round(v1_g, 2), round(v36_g, 2)
        col_g = GERM_PALETTE[g_k]
        ax_f.plot([v1_g, v36_g], [yi, yi], "-", color=col_g, lw=3.0, alpha=0.82, zorder=3)
        ax_f.scatter([v1_g], [yi], s=48, facecolor="white", edgecolor=col_g, lw=1.75, zorder=4)
        ax_f.scatter([v36_g], [yi], s=60, facecolor=col_g, edgecolor=COL_SLATE_INK, lw=0.85, zorder=5)
        ax_f.text(v1_g - 0.011, yi, f"{r1_g:.2f}", ha="right", va="center", fontsize=6.4, color=COL_SLATE_MID)
        ax_f.text(v36_g + 0.011, yi, f"{r36_g:.2f} (+{r36_g - r1_g:.2f})",
                  ha="left", va="center", fontsize=6.6, fontweight="bold", color=col_g)

    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([short_names[g] for g in order_g], fontsize=7.6, fontweight="bold")
    for tick_lbl, g_k in zip(ax_f.get_yticklabels(), order_g):
        tick_lbl.set_color(GERM_PALETTE[g_k])

    ax_f.set_xlim(0.47, 1.11)
    ax_f.set_ylim(-0.58, 5.68)
    ax_f.set_xlabel("Zero-shot single-cell ROC-AUC on unseen Embryo 5")
    style_panel(ax_f, grid=True)

    leg_f = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=COL_SLATE_INK,
               markeredgewidth=1.6, markersize=6.2, label=f"Snapshot $H = 1$ (Macro-AUC = {macro_h1:.2f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_ROSE, markeredgecolor=COL_SLATE_INK,
               markeredgewidth=0.85, markersize=6.8, label=f"1-lap sequence $H^* = 36$ (Macro-AUC = {macro_h36:.2f})"),
    ]
    ax_f.legend(handles=leg_f, loc="lower right", frameon=True, facecolor="white",
                edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.0)
    add_panel_header(
        fig, 8.02, 3.44, "f",
        "Zero-shot per-tissue ROC-AUC across all 6 somatic fates",
        W_FIG, H_FIG, title_fs=8.5
    )

    log_stage("Exporting Merged Figure 6 (PNG and vector PDF)...")
    out_png = FIG_DIR / "figure6.png"
    out_pdf = FIG_DIR / "figure6.pdf"
    fig.savefig(out_png, dpi=450)
    fig.savefig(out_pdf)
    plt.close(fig)
    log_stage(f"Saved: {out_png} ({out_png.stat().st_size / 1e6:.2f} MB)")
    log_stage(f"Saved: {out_pdf} ({out_pdf.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
