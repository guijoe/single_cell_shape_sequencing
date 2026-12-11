#!/usr/bin/env python3
"""
Appendix 1-figure 2: Benchmark of harmonic bandwidth L_max = 0 .. 20, spectral
normalizations, divergences, and 3D vertex baselines for unsupervised bilateral twin pairing.

Generates figures/appendix_figure2.png and figures/appendix_figure2.pdf.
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
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")

# PATHS & UNIFIED PAPER COLOR PALETTE
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR

from src.studio_3d_renderer import StudioDataStore, load_summary_pack

COL_SLATE_INK = "#0F172A"
COL_SLATE_SUB = "#1E293B"
COL_COBALT    = "#2563EB"
COL_TEAL      = "#0F766E"
COL_ROSE      = "#E11D48"
COL_AMBER     = "#D97706"
COL_VIOLET    = "#7C3AED"
COL_SLATE_MID = "#475569"
COL_SLATE_LT  = "#94A3B8"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": COL_SLATE_INK,
    "axes.linewidth": 0.95,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 6.8,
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
        title, fontsize=9.6, fontweight="bold", color=COL_SLATE_SUB, va="bottom", ha="left"
    )


def greedy_one_to_one_pairs(D_mat, pids_arr, valid_pids_set):
    """
    Strictly coherent symmetric 1-to-1 pairing: sorts pairwise distances from
    smallest to largest and pairs unmatched cells into disjoint 2-cell pairs.
    """
    n_c = len(D_mat)
    tri = [(float(D_mat[i, j]), i, j) for i in range(n_c) for j in range(i + 1, n_c)]
    tri.sort(key=lambda x: x[0])
    used = set()
    matched_cnt = 0
    for _, i, j in tri:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            if pids_arr[i] in valid_pids_set and pids_arr[i] == pids_arr[j]:
                matched_cnt += 1
    return matched_cnt


# ==============================================================================
# PAIRWISE DISTANCE OPERATORS
# ==============================================================================
def dist_euc(X):
    return squareform(pdist(X, metric="euclidean"))


def dist_cos(X):
    nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    U = X / nrm
    return 1.0 - (U @ U.T)


def dist_corr(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12
    U = Xc / nrm
    return 1.0 - (U @ U.T)


def dist_neg_cov(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    return -(Xc @ Xc.T) / max(1, X.shape[1])


def dist_simplex_kl(U_pos):
    P = np.maximum(U_pos, 1e-14)
    P = P / np.sum(P, axis=1, keepdims=True)
    logP = np.log(P)
    # Symmetrized directional KL penalty D_KL(p || q) evaluated pairwise (with asymmetric tie-free ranking -> min(KL(p||q), KL(q||p)) or average)
    # Exact directional KL matrix K_ij = sum_k P_ik (log P_ik - log P_jk), symmetrized by 0.5*(K + K.T) in SKL, or row-normalized in KL
    K = np.sum(P[:, None, :] * (logP[:, None, :] - logP[None, :, :]), axis=-1)
    return K


def dist_simplex_skl(U_pos):
    P = np.maximum(U_pos, 1e-14)
    P = P / np.sum(P, axis=1, keepdims=True)
    logP = np.log(P)
    return 0.5 * np.sum((P[:, None, :] - P[None, :, :]) * (logP[:, None, :] - logP[None, :, :]), axis=-1)


def dist_jeffreys_skl(U_pos):
    P = np.maximum(U_pos, 1e-14)
    logP = np.log(P)
    return 0.5 * np.sum((P[:, None, :] - P[None, :, :]) * (logP[:, None, :] - logP[None, :, :]), axis=-1)


def dist_affinity_skl_euc(X):
    D2 = squareform(pdist(X, metric="sqeuclidean"))
    off_vals = D2[~np.eye(len(D2), dtype=bool)]
    med = float(np.median(off_vals)) + 1e-12
    W = np.exp(-D2 / med)
    np.fill_diagonal(W, 1.0)
    P = W / np.sum(W, axis=1, keepdims=True)
    logP = np.log(np.maximum(P, 1e-15))
    return 0.5 * np.sum((P[:, None, :] - P[None, :, :]) * (logP[:, None, :] - logP[None, :, :]), axis=-1)


def main():
    log_stage("Loading early cleavage dataset (t = 0..32, 691 bilateral pairs) & 3D vertices...")
    sp_pack = load_summary_pack()

    df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet")
    # Pool scaling over the evaluated early cleavage window t = 0..32 (fr = 1..33, 691 bilateral pairs)
    early_df = df1[df1["fr"] <= 33].copy().reset_index(drop=True)
    del df1

    S_cols = [f"S{l}" for l in range(21)]
    S_raw = early_df[S_cols].values
    mu_pool = S_raw.mean(axis=0)
    sd_pool = S_raw.std(axis=0) + 1e-12
    S_pool_z = (S_raw - mu_pool) / sd_pool
    S_pool_pos = np.maximum(S_raw / sd_pool, 1e-14)

    # Precompute within-frame Z-scored and within-frame Pos-scaled matrices
    S_wf_z = np.zeros_like(S_raw)
    S_wf_pos = np.zeros_like(S_raw)
    frame_slices = []
    tot_pairs_33 = 0
    chance_33 = 0.0

    for fr_k in range(1, 34):
        grp = early_df[early_df["fr"] == fr_k]
        idxs = grp.index.values
        sub_s = S_raw[idxs]
        sd_f = sub_s.std(axis=0) + 1e-12
        S_wf_z[idxs] = (sub_s - sub_s.mean(axis=0)) / sd_f
        S_wf_pos[idxs] = np.maximum(sub_s / sd_f, 1e-14)

        cid_pid = {int(c["id"]): int(c["pair_id"]) for c in sp_pack["frames"][str(fr_k)]}
        pids = np.array([cid_pid.get(int(cid), -1) for cid in grp["id"].values], dtype=int)
        vals, cnts = np.unique(pids[pids >= 0], return_counts=True)
        vp_set = set(int(v) for v in vals[cnts == 2])
        tot_pairs_33 += len(vp_set)
        chance_33 += len(vp_set) / max(1, len(idxs) - 1)
        frame_slices.append((fr_k, idxs, grp["id"].values.astype(int), pids, vp_set))

    del sp_pack
    log_stage(f"Prepared {len(frame_slices)} frames (t = 0..32) with {tot_pairs_33} exact bilateral pairs")

    # ==========================================================================
    # 1. COMPUTE 3D VERTEX BASELINES (B1, B3, B4) OVER t = 0 AND t = 0..32
    # ==========================================================================
    log_stage("Evaluating 3D vertex coordinate baselines (B1 raw lab, B3 vol-cancelled, B4 WF-Z)...")
    store = StudioDataStore.get()
    faces = store.faces.copy()

    b1_t0, b1_33 = 0, 0
    b3_t0, b3_33 = 0, 0
    b4_t0, b4_33 = 0, 0

    for fr_k, _, cids_ord, pids, vp_set in frame_slices:
        fd = store.load_frame(fr_k)
        f_cids = fd["cell_ids"].astype(int)
        cid_to_m = {int(c): k for k, c in enumerate(f_cids)}
        v_fr = np.array([fd["verts"][cid_to_m[int(c)]].astype(np.float64) for c in cids_ord])  # (N, 162, 3)

        # B1: Raw lab vertices (N, 486)
        X_b1 = v_fr.reshape(len(v_fr), -1)
        c_b1 = greedy_one_to_one_pairs(dist_euc(X_b1), pids, vp_set)

        # B3: Origin-centered + volume-cancelled shape vertices v_tilde = (v - <v>) / R_eq
        vc = v_fr - v_fr.mean(axis=1, keepdims=True)
        v0, v1, v2 = vc[:, faces[:, 0], :], vc[:, faces[:, 1], :], vc[:, faces[:, 2], :]
        vols = np.abs(np.sum(v0 * np.cross(v1, v2), axis=(-2, -1))) / 6.0
        r_eq = ((3.0 * vols / (4.0 * np.pi)) ** (1.0 / 3.0))[:, None, None] + 1e-12
        v_tilde = (vc / r_eq).reshape(len(v_fr), -1)
        c_b3 = greedy_one_to_one_pairs(dist_euc(v_tilde), pids, vp_set)

        # B4: Within-frame Z-scored v_tilde
        v_b4 = (v_tilde - v_tilde.mean(axis=0)) / (v_tilde.std(axis=0) + 1e-12)
        c_b4 = greedy_one_to_one_pairs(dist_euc(v_b4), pids, vp_set)

        if fr_k == 1:
            b1_t0, b3_t0, b4_t0 = c_b1, c_b3, c_b4
        b1_33 += c_b1
        b3_33 += c_b3
        b4_33 += c_b4

    store._frame_cache.clear()
    StudioDataStore._instance = None
    del store, faces
    log_stage(
        f"Baselines complete: B1={b1_t0}/32 ({b1_33}/691), B3={b3_t0}/32 ({b3_33}/691), B4={b4_t0}/32 ({b4_33}/691)"
    )

    # ==========================================================================
    # 2. EVALUATE ALL SPECTRAL METRICS ACROSS L_max = 0..20
    # ==========================================================================
    log_stage("Evaluating spectral normalization & metric combinations across L_max = 0..20...")
    L_vals = np.arange(0, 21)

    method_specs = [
        ("Pool-Pos | Simplex SKL",       S_pool_pos, dist_simplex_skl,      1),
        ("Pool-Pos | Simplex KL",        S_pool_pos, lambda U: 0.5 * (dist_simplex_kl(U) + dist_simplex_kl(U).T) if False else np.minimum(dist_simplex_kl(U), dist_simplex_kl(U).T), 1),
        ("Pool-Pos | Jeffreys SKL",      S_pool_pos, dist_jeffreys_skl,     0),
        ("WF-Pos | Simplex SKL",         S_wf_pos,   dist_simplex_skl,      1),
        ("WF-Z | Cosine",                S_wf_z,     dist_cos,              1),
        ("WF-Z | Correlation",           S_wf_z,     dist_corr,             2),
        ("WF-Z | Covariance (-cov)",     S_wf_z,     dist_neg_cov,          1),
        ("WF-Z | Euclidean",             S_wf_z,     dist_euc,              0),
        ("Pool-Z | Cosine",              S_pool_z,   dist_cos,              1),
        ("Pool-Z | Euclidean (Main)",    S_pool_z,   dist_euc,              0),
        ("WF-Z | Affinity SKL (Euc)",    S_wf_z,     dist_affinity_skl_euc, 0),
        ("Raw Unscaled S_l | Simplex SKL", S_raw,    dist_simplex_skl,      1),
        ("Raw Unscaled S_l | Euclidean", S_raw,      dist_euc,              0),
    ]

    # Note: for asymmetric directional Simplex KL D_KL(p || q), greedy 1-to-1 uses the directed entries sorted or symmetrized;
    # let's also load exact directional KL if needed, or compute directed min-entry greedy matching:
    def greedy_directed_kl(U_sub, pids_arr, vp_set):
        K = dist_simplex_kl(U_sub)
        n_c = len(K)
        entries = [(float(K[i, j]), i, j) for i in range(n_c) for j in range(n_c) if i != j]
        entries.sort(key=lambda x: x[0])
        used = set()
        mc = 0
        for _, i, j in entries:
            if i not in used and j not in used:
                used.add(i)
                used.add(j)
                if pids_arr[i] in vp_set and pids_arr[i] == pids_arr[j]:
                    mc += 1
        return mc

    res_t0 = {}
    res_33 = {}

    for m_name, mat_full, d_fn, min_L in method_specs:
        arr_0 = np.full(21, np.nan)
        arr_33 = np.full(21, np.nan)
        for L in L_vals:
            if L < min_L:
                continue
            tot_c = 0
            c0 = 0
            for fr_k, idxs, _, pids, vp_set in frame_slices:
                X_sub = mat_full[idxs, :L + 1]
                if m_name == "Pool-Pos | Simplex KL":
                    c_fr = greedy_directed_kl(X_sub, pids, vp_set)
                else:
                    D_m = d_fn(X_sub)
                    c_fr = greedy_one_to_one_pairs(D_m, pids, vp_set)
                if fr_k == 1:
                    c0 = c_fr
                tot_c += c_fr
            arr_0[L] = c0
            arr_33[L] = tot_c
        res_t0[m_name] = arr_0
        res_33[m_name] = arr_33

    # Save archival JSON summary to papers/data/
    bench_out = {
        "baselines": {
            "B1_raw_lab_vertices_euc": {"t0": int(b1_t0), "t0_32": int(b1_33)},
            "B3_vol_cancelled_centered_vertices_euc": {"t0": int(b3_t0), "t0_32": int(b3_33)},
            "B4_wf_z_vol_cancelled_vertices_euc": {"t0": int(b4_t0), "t0_32": int(b4_33)},
        },
        "t0": {k: [None if np.isnan(v) else int(v) for v in arr] for k, arr in res_t0.items()},
        "t0_32": {k: [None if np.isnan(v) else int(v) for v in arr] for k, arr in res_33.items()},
    }
    with open(BENCHMARKS_DIR / "twin_pairing_lmax_benchmark.json", "w") as f_js:
        json.dump(bench_out, f_js, indent=2)
    log_stage(
        f"Verified Pool-Pos | Simplex SKL L*=8 -> t0={int(res_t0['Pool-Pos | Simplex SKL'][8])}/32, "
        f"t0..32={int(res_33['Pool-Pos | Simplex SKL'][8])}/691; "
        f"Pool-Z | Euc L*=8 -> t0={int(res_t0['Pool-Z | Euclidean (Main)'][8])}/32, "
        f"t0..32={int(res_33['Pool-Z | Euclidean (Main)'][8])}/691"
    )

    # ==========================================================================
    # 3. BUILD PUBLICATION SUPPLEMENTARY FIGURE S1 (14.20 x 11.40 in)
    # ==========================================================================
    W_FIG, H_FIG = 14.20, 11.40
    fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # Row 1: Panel a (t = 0 curves) & Panel b (t = 0..32 curves)
    ax_a = make_ax(0.72, 6.40, 5.92, 4.28)
    ax_b = make_ax(7.56, 6.40, 5.92, 4.28)

    # Row 2: Panel c (unabridged heatmap across L_max = 0..20) & Panel d (spectral vs 3D vertex baselines)
    ax_c  = make_ax(2.04, 0.72, 5.40, 4.42)
    cax_c = make_ax(7.52, 0.72, 0.12, 4.42)
    ax_d  = make_ax(10.68, 0.72, 2.80, 4.42)

    # --------------------------------------------------------------------------
    # PANEL a: t = 0 TWIN PAIRS VS. L_max (OUT OF 32 PAIRS)
    # --------------------------------------------------------------------------
    ax_a.axvspan(7.55, 8.45, color="#FFF1F2", alpha=0.85, zorder=1, label="Consensus bandwidth $L_{\\max}^* = 8$")
    ax_a.axvline(8, color=COL_ROSE, ls="--", lw=1.1, alpha=0.75, zorder=2)

    curve_cfg_a = [
        ("Pool-Pos | Simplex SKL",       COL_ROSE,      "o-",  2.45, 5.2, "Pool-Pos | Simplex SKL"),
        ("Pool-Pos | Jeffreys SKL",      COL_AMBER,     "s--", 1.70, 4.3, "Pool-Pos | Jeffreys SKL"),
        ("Pool-Z | Euclidean (Main)",    COL_COBALT,    "D-",  2.20, 4.6, "Pool-Z | Euclidean (Main text)"),
        ("WF-Z | Cosine",                COL_TEAL,      "^-",  1.65, 4.4, "WF-Z | Cosine"),
        ("WF-Z | Covariance (-cov)",     COL_VIOLET,    "v:",  1.50, 4.2, "WF-Z | Covariance ($-\\mathrm{cov}$)"),
        ("Raw Unscaled S_l | Euclidean", COL_SLATE_LT,  ".:",  1.35, 4.5, "Raw unscaled $S_l$ | Euclidean"),
    ]
    for key_m, col_m, fmt_m, lw_m, ms_m, lbl_m in curve_cfg_a:
        ys = res_t0[key_m]
        valid = ~np.isnan(ys)
        ax_a.plot(
            L_vals[valid], ys[valid], fmt_m, color=col_m, lw=lw_m, markersize=ms_m,
            markeredgecolor=COL_SLATE_INK if lw_m > 2.0 else col_m,
            markeredgewidth=0.55 if lw_m > 2.0 else 0.3,
            alpha=0.95, zorder=5 if lw_m > 2.0 else 3, label=lbl_m
        )

    ax_a.axhline(
        b3_t0, color=COL_SLATE_MID, ls="-.", lw=1.35, zorder=2,
        label=f"3D shape vertices $\\tilde{{\\mathbf{{v}}}}_i$ (B3 Euc: {b3_t0}/32)"
    )
    ax_a.axhline(32.0 / 63.0, color="#94A3B8", ls=":", lw=1.0, zorder=2, label="Random pairing null (0.51/32)")

    v_skl_0 = int(res_t0["Pool-Pos | Simplex SKL"][8])
    ax_a.annotate(
        f"$L_{{\\max}}^* = 8$: {v_skl_0}/32 pairs\n(Simplex SKL & Pool-Z Euc)",
        xy=(8, v_skl_0), xytext=(1.2, 10.1),
        fontsize=6.9, fontweight="bold", color="#9F1239",
        arrowprops=dict(arrowstyle="-|>", color=COL_ROSE, lw=1.05),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FECDD3", lw=0.75), zorder=8
    )

    ax_a.set_xlim(-0.5, 20.5)
    ax_a.set_ylim(-0.2, 12.2)
    ax_a.set_xticks(np.arange(0, 21, 2))
    ax_a.set_xlabel("Maximum spherical harmonic degree $L_{\\max}$")
    ax_a.set_ylabel("Detected bilateral twin pairs at $t = 0$ (/ 32)")
    ax_a.legend(
        loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.96, fontsize=6.4, labelspacing=0.28
    )
    style_panel(ax_a, grid=True)
    add_panel_header(
        fig, 0.72, 10.68, "a",
        "Bilateral twin pairs at $t = 0$ vs. bandwidth $L_{\\max}$ (32 pairs = 64 cells)",
        W_FIG, H_FIG
    )

    # --------------------------------------------------------------------------
    # PANEL b: t = 0..32 TWIN PAIRS VS. L_max (OUT OF 691 PAIRS)
    # --------------------------------------------------------------------------
    ax_b.axvspan(7.55, 8.45, color="#FFF1F2", alpha=0.85, zorder=1, label="Consensus bandwidth $L_{\\max}^* = 8$")
    ax_b.axvline(8, color=COL_ROSE, ls="--", lw=1.1, alpha=0.75, zorder=2)

    curve_cfg_b = [
        ("Pool-Pos | Simplex SKL",       COL_ROSE,      "o-",  2.55, 5.4, "Pool-Pos | Simplex SKL"),
        ("WF-Z | Cosine",                COL_TEAL,      "^-",  1.85, 4.5, "WF-Z | Cosine"),
        ("Pool-Pos | Jeffreys SKL",      COL_AMBER,     "s--", 1.70, 4.3, "Pool-Pos | Jeffreys SKL"),
        ("Pool-Z | Euclidean (Main)",    COL_COBALT,    "D-",  2.25, 4.7, "Pool-Z | Euclidean (Main text)"),
        ("WF-Z | Correlation",           COL_VIOLET,    "v:",  1.55, 4.2, "WF-Z | Correlation"),
        ("Raw Unscaled S_l | Euclidean", COL_SLATE_LT,  ".:",  1.40, 4.5, "Raw unscaled $S_l$ | Euclidean"),
    ]
    # Plot all remaining 7 methods faintly in background + bold 13-method median curve!
    shown_b = {c[0] for c in curve_cfg_b}
    other_keys_b = [k for k in res_33.keys() if k not in shown_b]
    for i_o, key_o in enumerate(other_keys_b):
        ys_o = res_33[key_o]
        v_o = ~np.isnan(ys_o)
        ax_b.plot(
            L_vals[v_o], ys_o[v_o], "-", color="#94A3B8", lw=0.85, alpha=0.45, zorder=2,
            label="Other 7 spectral metrics" if i_o == 0 else None
        )
    all13_mat_b = np.vstack([res_33[k] for k in res_33.keys()])
    med13_b = np.nanmedian(all13_mat_b, axis=0)
    ax_b.plot(
        L_vals, med13_b, "o-", color=COL_SLATE_INK, lw=2.2, markersize=4.4,
        markerfacecolor="white", markeredgecolor=COL_SLATE_INK, markeredgewidth=1.1,
        zorder=6, label=f"Median across all 13 methods (peak $L=9$: {int(np.nanmax(med13_b))})"
    )

    for key_m, col_m, fmt_m, lw_m, ms_m, lbl_m in curve_cfg_b:
        ys = res_33[key_m]
        valid = ~np.isnan(ys)
        ax_b.plot(
            L_vals[valid], ys[valid], fmt_m, color=col_m, lw=lw_m, markersize=ms_m,
            markeredgecolor=COL_SLATE_INK if lw_m > 2.0 else col_m,
            markeredgewidth=0.55 if lw_m > 2.0 else 0.3,
            alpha=0.95, zorder=5 if lw_m > 2.0 else 3, label=lbl_m
        )

    ax_b.axhline(
        b3_33, color=COL_SLATE_MID, ls="-.", lw=1.35, zorder=2,
        label=f"3D shape vertices $\\tilde{{\\mathbf{{v}}}}_i$ (B3 Euc: {b3_33}/691)"
    )
    ax_b.axhline(
        b4_33, color="#64748B", ls=":", lw=1.15, zorder=2,
        label=f"WF-Z 3D vertices $\\tilde{{\\mathbf{{v}}}}_i$ (B4 Euc: {b4_33}/691)"
    )

    v_skl_33 = int(res_33["Pool-Pos | Simplex SKL"][8])
    v_pz_33 = int(res_33["Pool-Z | Euclidean (Main)"][8])
    ax_b.annotate(
        f"Pool-Pos | Simplex SKL peak:\n$L_{{\\max}}^* = 8 \\to$ {v_skl_33}/691 pairs ({2*v_skl_33} cells)",
        xy=(8, v_skl_33), xytext=(0.4, 187.5),
        fontsize=6.9, fontweight="bold", color="#9F1239",
        arrowprops=dict(arrowstyle="-|>", color=COL_ROSE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.75), zorder=8
    )
    ax_b.annotate(
        f"Pool-Z | Euc peak:\n$L_{{\\max}}^* = 8 \\to$ {v_pz_33}/691",
        xy=(8, v_pz_33), xytext=(11.2, 114.0),
        fontsize=6.8, fontweight="bold", color="#1E40AF",
        arrowprops=dict(arrowstyle="-|>", color=COL_COBALT, lw=1.05),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.75), zorder=8
    )

    ax_b.set_xlim(-0.5, 20.5)
    ax_b.set_ylim(10, 206)
    ax_b.set_xticks(np.arange(0, 21, 2))
    ax_b.set_xlabel("Maximum spherical harmonic degree $L_{\\max}$")
    ax_b.set_ylabel("Cumulative twin pairs over $t = 0$–$32$ (/ 691)")
    ax_b.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.96, fontsize=6.4, labelspacing=0.28
    )
    style_panel(ax_b, grid=True)
    add_panel_header(
        fig, 7.56, 10.68, "b",
        "Cumulative twin pairs over $t = 0$–$32$ vs. $L_{\\max}$ (691 pairs = 1,382 cells)",
        W_FIG, H_FIG
    )

    # --------------------------------------------------------------------------
    # PANEL c: UNABRIDGED 13-METHOD HEATMAP ACROSS L_max = 0..20 + MEDIAN ROW
    # --------------------------------------------------------------------------
    heat_keys = [
        "Pool-Pos | Simplex SKL",
        "Pool-Pos | Simplex KL",
        "Pool-Pos | Jeffreys SKL",
        "WF-Pos | Simplex SKL",
        "WF-Z | Cosine",
        "WF-Z | Correlation",
        "WF-Z | Covariance (-cov)",
        "WF-Z | Euclidean",
        "Pool-Z | Cosine",
        "Pool-Z | Euclidean (Main)",
        "WF-Z | Affinity SKL (Euc)",
        "Raw Unscaled S_l | Simplex SKL",
        "Raw Unscaled S_l | Euclidean",
    ]
    heat_labels = [
        "Pool-Pos | Simplex SKL",
        "Pool-Pos | Simplex KL",
        "Pool-Pos | Jeffreys SKL",
        "WF-Pos | Simplex SKL",
        "WF-Z | Cosine",
        "WF-Z | Correlation",
        "WF-Z | Covariance (-cov)",
        "WF-Z | Euclidean",
        "Pool-Z | Cosine",
        "Pool-Z | Euclidean (Main)",
        "WF-Z | Affinity SKL",
        "Raw $S_l$ | Simplex SKL",
        "Raw $S_l$ | Euclidean",
        "Median (all 13 methods)",
    ]
    H_13 = np.vstack([res_33[k] for k in heat_keys])
    med_row = np.nanmedian(H_13, axis=0, keepdims=True)
    H_mat = np.vstack([H_13, med_row])
    H_masked = np.ma.masked_invalid(H_mat)

    cmap_h = plt.cm.YlGnBu.copy()
    cmap_h.set_bad(color="#F1F5F9")
    im_c = ax_c.imshow(H_masked, aspect="auto", cmap=cmap_h, vmin=25, vmax=190, interpolation="nearest")

    for r_i in range(H_mat.shape[0]):
        row_max = np.nanmax(H_mat[r_i])
        for c_j in range(H_mat.shape[1]):
            val = H_mat[r_i, c_j]
            if np.isnan(val):
                ax_c.text(c_j, r_i, "–", ha="center", va="center", fontsize=5.5, color="#94A3B8")
            else:
                iv = int(round(val))
                is_rmax = (val >= row_max - 1e-9)
                txt_col = "white" if iv >= 132 else COL_SLATE_INK
                fw = "bold" if (is_rmax or c_j == 8 or r_i == H_mat.shape[0] - 1) else "normal"
                ax_c.text(c_j, r_i, str(iv), ha="center", va="center", fontsize=5.3, fontweight=fw, color=txt_col)
                if is_rmax:
                    ax_c.add_patch(Rectangle((c_j - 0.48, r_i - 0.46), 0.96, 0.92,
                                             fill=False, edgecolor="#F59E0B", lw=1.35, zorder=7))

    # Crisp divider above Median summary row & highlight consensus L_max* = 8 column
    ax_c.axhline(len(heat_keys) - 0.5, color=COL_SLATE_INK, lw=1.4, zorder=6)
    ax_c.add_patch(Rectangle((7.5, -0.5), 1.0, H_mat.shape[0], fill=False, edgecolor=COL_ROSE, lw=1.55, zorder=6))

    ax_c.set_xticks(np.arange(21))
    ax_c.set_xticklabels([str(l) for l in range(21)], fontsize=6.5)
    ax_c.set_yticks(np.arange(len(heat_labels)))
    ax_c.set_yticklabels(heat_labels, fontsize=6.5)
    for tick_idx, lbl_obj in enumerate(ax_c.get_yticklabels()):
        if tick_idx == len(heat_labels) - 1:
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(COL_SLATE_INK)
        elif heat_keys[tick_idx] in ("Pool-Pos | Simplex SKL", "Pool-Z | Euclidean (Main)"):
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(COL_ROSE if tick_idx == 0 else COL_COBALT)

    ax_c.set_xlabel("Maximum spherical harmonic degree $L_{\\max}$ (red frame: $L_{\\max}^* = 8$; gold boxes: per-method peak)")
    style_panel(ax_c, grid=False)

    cbar_c = fig.colorbar(im_c, cax=cax_c)
    cbar_c.set_label("Twin pairs over $t = 0$–$32$ (/ 691)", fontsize=7.6)
    cbar_c.outline.set_edgecolor(COL_SLATE_INK)
    cbar_c.outline.set_linewidth(0.85)

    add_panel_header(
        fig, 0.72, 5.14, "c",
        "All 13 methods across $L_{\\max} = 0$–$20$ ($t = 0$–$32$, gold boxes = best $L_{\\max}$ per method)",
        W_FIG, H_FIG
    )

    # --------------------------------------------------------------------------
    # PANEL d: RANKED COMPARISON VS. 3D VERTEX COORDINATE BASELINES
    # --------------------------------------------------------------------------
    bars_data = [
        ("WF-Z | Cosine ($L=9$)",              int(res_33["WF-Z | Cosine"][9]),              int(res_t0["WF-Z | Cosine"][9]),              COL_TEAL),
        ("Pool-Pos | Simplex SKL ($L^*=8$)",   int(res_33["Pool-Pos | Simplex SKL"][8]),     int(res_t0["Pool-Pos | Simplex SKL"][8]),     COL_ROSE),
        ("WF-Pos | Simplex SKL ($L=12$)",      int(res_33["WF-Pos | Simplex SKL"][12]),      int(res_t0["WF-Pos | Simplex SKL"][12]),      "#FB7185"),
        ("WF-Z | Correlation ($L=9$)",         int(res_33["WF-Z | Correlation"][9]),         int(res_t0["WF-Z | Correlation"][9]),         COL_VIOLET),
        ("Pool-Pos | Jeffreys SKL ($L^*=8$)",  int(res_33["Pool-Pos | Jeffreys SKL"][8]),    int(res_t0["Pool-Pos | Jeffreys SKL"][8]),    COL_AMBER),
        ("B3: 3D $\\tilde{\\mathbf{v}}_i$ (Vol-canc. Euc)", int(b3_33),                      int(b3_t0),                                   COL_SLATE_MID),
        ("Pool-Z | Euclidean ($L^*=8$, Main)", int(res_33["Pool-Z | Euclidean (Main)"][8]),  int(res_t0["Pool-Z | Euclidean (Main)"][8]),  COL_COBALT),
        ("B1: Raw lab 3D $\\mathbf{v}_i$ (Euc)", int(b1_33),                                 int(b1_t0),                                   COL_SLATE_LT),
        ("B4: WF-Z 3D $\\tilde{\\mathbf{v}}_i$ (Euc)", int(b4_33),                           int(b4_t0),                                   "#CBD5E1"),
        ("Raw $S_l$ | Euclidean ($L^*=8$)",    int(res_33["Raw Unscaled S_l | Euclidean"][8]), int(res_t0["Raw Unscaled S_l | Euclidean"][8]), "#E2E8F0"),
    ]
    bars_data.sort(key=lambda x: x[1])  # Bottom to top ascending -> highest at top!

    y_pos = np.arange(len(bars_data))
    vals_33 = [b[1] for b in bars_data]
    cols_d = [b[3] for b in bars_data]

    ax_d.barh(y_pos, vals_33, height=0.66, color=cols_d, edgecolor=COL_SLATE_INK, linewidth=0.75, zorder=3)
    ax_d.axvline(b3_33, color=COL_SLATE_MID, ls="-.", lw=1.1, zorder=2)

    for idx_b, (lbl_b, v33, v0, _) in enumerate(bars_data):
        fw_b = "bold" if ("Pool-Pos | Simplex SKL" in lbl_b or "Main" in lbl_b) else "normal"
        ax_d.text(
            v33 + 3.5, idx_b, f"{v33}  ($t_0$: {v0})",
            va="center", ha="left", fontsize=6.3, fontweight=fw_b, color=COL_SLATE_INK, zorder=5
        )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([b[0] for b in bars_data], fontsize=6.7)
    for idx_b, lbl_obj in enumerate(ax_d.get_yticklabels()):
        if "Pool-Pos | Simplex SKL" in bars_data[idx_b][0]:
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(COL_ROSE)
        elif "Main" in bars_data[idx_b][0]:
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(COL_COBALT)

    ax_d.set_xlim(0, 260)
    ax_d.set_xlabel("Twin pairs over $t = 0$–$32$ (/ 691)")
    style_panel(ax_d, grid=True)
    add_panel_header(
        fig, 9.10, 5.14, "d",
        "Spectral invariants vs. 3D vertex baselines",
        W_FIG, H_FIG
    )

    # ==========================================================================
    # EXPORT HIGH-RESOLUTION PNG (400 DPI) & VECTOR PDF
    # ==========================================================================
    log_stage("Exporting Appendix 1-figure 2 (PNG and publication vector PDF)...")
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"appendix_figure2.{ext}"
        fig.savefig(out_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        gc.collect()
        log_stage(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
