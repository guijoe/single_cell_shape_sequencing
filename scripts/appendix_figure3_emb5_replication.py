#!/usr/bin/env python3
"""
Appendix 1-figure 3: Standalone out-of-sample replication of nested morphogenetic
circuits and single-stage gastrula unfolding computed exclusively within Astec-Phmamm5.

Generates figures/appendix_figure3.png and figures/appendix_figure3.pdf.
"""

from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import figure6_nested_circuits_decoding as f6
RAW5_LIN = DATA_DIR / "lineage_emb5.csv"


def knn1_purity(X_feat, labels):
    _, nn = cKDTree(X_feat).query(X_feat, k=2)
    return 100.0 * float(np.mean(labels[nn[:, 1]] == labels))


def main():
    f6.log_stage("Loading Astec-Phmamm5 standalone pure S_0..S_8 table & curated lineage...")
    S8_cols = [f"S{l}" for l in range(9)]
    GL6 = ["Endoderm", "Notochord", "Epidermis", "Neural Plate", "Muscle / Trunk Mesoderm", "Mesenchyme"]

    df5 = pd.read_parquet(CLEAN_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + S8_cols)
    if RAW5_LIN.exists():
        lin5 = pd.read_csv(RAW5_LIN, sep=r"\s+")
        pm5 = {(int(r.frp1) + 1, int(r.ch)): (int(r.fr) + 1, int(r.id)) for r in lin5.itertuples(index=False)}
    else:
        pm5 = {}
        for fn in range(2, 91):
            p_df, c_df = df5[df5["fr"] == fn - 1], df5[df5["fr"] == fn]
            _, ix = cKDTree(p_df[["cx", "cy", "cz"]].values).query(c_df[["cx", "cy", "cz"]].values)
            for cid, pi in zip(c_df["id"].values, ix):
                pm5[(fn, int(cid))] = (fn - 1, int(p_df["id"].values[pi]))
    cm5 = defaultdict(list)
    for ch_n, p_n in pm5.items():
        cm5[p_n].append(ch_n)
    rmap5 = {(int(r.fr), int(r.id)): i for i, r in enumerate(df5[["fr", "id"]].itertuples(index=False))}

    # 100% STANDALONE EMBRYO 5 PCA AXIS X_5!
    pca5 = PCA(n_components=1, random_state=42).fit(df5[S8_cols].values)
    if np.corrcoef(pca5.transform(df5[S8_cols].values)[:, 0], df5["S0"].values)[0, 1] < 0:
        pca5.components_[0] *= -1.0
    X5 = pca5.transform(df5[S8_cols].values)[:, 0]

    x5, v5, a5, gl5, fr5 = f6.extract_centered_triads(df5, X5, pm5, cm5, rmap5)
    m5_post = fr5 >= 33

    # 100% STANDALONE EMBRYO 5 STANDARDIZATION & FRAME-68 GASTRULA UNFOLDING (H* = 36, STRICTLY POST-112-CELL)!
    Z5_own = StandardScaler().fit_transform(df5[S8_cols].values)
    H_GAST = 36
    m_f64 = (df5["fr"] == 68) & (df5["germ_layer"].isin(GL6))
    idx_f64 = df5[m_f64].index.values
    gl_f64 = df5.loc[idx_f64, "germ_layer"].values
    anc_f64 = np.zeros((len(idx_f64), H_GAST), dtype=np.int32)
    for k_i, r_idx in enumerate(idx_f64):
        c = (int(df5.at[r_idx, "fr"]), int(df5.at[r_idx, "id"]))
        for h in range(H_GAST):
            anc_f64[k_i, h] = rmap5.get(c, r_idx)
            if c in pm5:
                c = pm5[c]
    Z5_f64_h1 = Z5_own[idx_f64]
    Z5_f64_h24 = Z5_own[anc_f64].reshape(len(idx_f64), -1)
    pur5_h1 = knn1_purity(Z5_f64_h1, gl_f64)
    pur5_h24 = knn1_purity(Z5_f64_h24, gl_f64)
    print(f"Standalone Emb5 frame 68 (N={len(idx_f64)}): 1-NN purity H=1 -> {pur5_h1:.1f}%, H*=36 -> {pur5_h24:.1f}%")

    emb5_h1 = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(Z5_f64_h1)
    emb5_h24 = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(Z5_f64_h24)

    W_FIG, H_FIG = 14.20, 10.55
    fig = f6.plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

    def make_ax(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

    # Top Row: EXACT SAME 12.44 x 6.00 in (2.073:1) aspect ratio as Main Fig 6a!
    ax_a = make_ax(0.76, 4.08, 12.44, 6.00)
    cax_a = make_ax(13.36, 4.08, 0.17, 6.00)

    # Bottom Row: 2 Wide-Landscape Gastrula Unfolding Panels (b: H=1, c: H=24)
    ax_b = make_ax(0.76, 0.56, 5.95, 2.82)
    ax_c = make_ax(7.58, 0.56, 5.95, 2.82)

    q_a = f6.draw_quiet_phase_panel(
        ax_a, x5[m5_post], v5[m5_post], a5[m5_post], gl5[m5_post],
        x_lim=(-0.085, 0.278), v_lim=(-0.24, 0.26), nx=30, nv=26, min_cnt=4,
        arrow_scale=0.031, orbit_bins=12, smooth_s=0.00080,
        leg_title=f"Independent Embryo 5 nested clockwise laps ($N = {int(m5_post.sum()):,d}$, standalone PCA)",
        lw_main=2.95, lw_halo=5.2, q_width=0.0024, q_alpha=0.46, leg_fs=7.4
    )
    ax_a.text(
        -0.054, 0.248, "Mitotic spherical bottleneck\n($X_5 < -0.02,\\; S_0 \\to 1$:\nall lineages round)",
        ha="center", va="top", fontsize=7.9, fontweight="bold", color=f6.COL_SLATE_SUB,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.85, alpha=0.96), zorder=10
    )
    ax_a.text(
        0.212, 0.248, "Interphase elongation\n($V_5 > 0$) $\\longrightarrow$",
        ha="center", va="top", fontsize=7.9, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.85, alpha=0.96), zorder=10
    )
    ax_a.text(
        0.212, -0.115, "$\\longleftarrow$ Pre-mitotic cortical\nrounding ($V_5 < 0$)",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color=f6.COL_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.80, alpha=0.95), zorder=10
    )
    ax_a.set_xlim(-0.090, 0.285)
    ax_a.set_ylim(-0.255, 0.275)
    ax_a.set_xlabel("Embryo 5 morphological state $X_5 = \\mathrm{PC}_1(S_0^{(5)} \\dots S_8^{(5)})$  (spherical $\\longrightarrow$ elongated)", fontsize=9.0)
    ax_a.set_ylabel("Morphological velocity $V_5 = dX_5/dt$", fontsize=9.0)
    f6.add_panel_header(
        fig, 0.76, 10.18, "a",
        f"Independent Embryo 5 phase-space circuits (frames $33$–$90$, $N = {int(m5_post.sum()):,d}$, computed 100% within Astec-Phmamm5)",
        W_FIG, H_FIG, title_fs=9.5
    )

    cb = fig.colorbar(q_a, cax=cax_a, orientation="vertical")
    cb.set_label("Normalized phase-space speed", fontsize=8.2, fontweight="bold", color=f6.COL_SLATE_SUB)
    cb.ax.tick_params(labelsize=7.2, colors=f6.COL_SLATE_MID)
    cb.outline.set_edgecolor(f6.COL_SLATE_INK)
    cb.outline.set_linewidth(0.85)

    for g_lbl in GL6:
        mg = (gl_f64 == g_lbl)
        col_g = f6.GERM_PALETTE[g_lbl]
        lbl_s = "Muscle" if "Muscle" in g_lbl else g_lbl
        ax_b.scatter(emb5_h1[mg, 0], emb5_h1[mg, 1], s=28, c=col_g, edgecolor="white", lw=0.45, alpha=0.92, zorder=4)
        ax_c.scatter(emb5_h24[mg, 0], emb5_h24[mg, 1], s=28, c=col_g, edgecolor="white", lw=0.45, alpha=0.92, label=lbl_s, zorder=4)

    ax_b.text(
        0.03, 0.96, f"Embryo 5 snapshot ($H = 1$):\n1-NN tissue purity = {pur5_h1:.1f}%",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color=f6.COL_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, alpha=0.95), zorder=6
    )
    ax_c.text(
        0.03, 0.96, f"Embryo 5 sequence ($H^* = 36$):\n1-NN tissue purity = {pur5_h24:.1f}%",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.75, alpha=0.95), zorder=6
    )

    ax_b.set_xticks([]); ax_b.set_yticks([])
    ax_b.set_xlabel("Embryo 5 harmonic t-SNE 1 ($5.65\\text{ hpf}$, frame $68,\\; H = 1$)")
    ax_b.set_ylabel("Harmonic t-SNE 2")
    f6.style_panel(ax_b, grid=True)
    f6.add_panel_header(
        fig, 0.76, 3.48, "b",
        f"Embryo 5 single snapshot ($H = 1,\\; N = {len(idx_f64)}$ somatic cells)",
        W_FIG, H_FIG, title_fs=8.7
    )

    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_xlabel("Embryo 5 shape-sequence t-SNE 1 ($5.65\\text{ hpf}$, frame $68,\\; H^* = 36$)")
    ax_c.set_ylabel("Shape-sequence t-SNE 2")
    f6.style_panel(ax_c, grid=True)
    ax_c.legend(loc="lower right", ncol=2, markerscale=1.1, frameon=True, facecolor="white",
                edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.2, columnspacing=0.6, handletextpad=0.25)
    f6.add_panel_header(
        fig, 7.58, 3.48, "c",
        f"Embryo 5 one-lap shape sequence ($H^* = 36,\\; N = {len(idx_f64)}$ somatic cells)",
        W_FIG, H_FIG, title_fs=8.7
    )

    out_png = FIG_DIR / "appendix_figure3.png"
    out_pdf = FIG_DIR / "appendix_figure3.pdf"
    fig.savefig(out_png, dpi=450)
    fig.savefig(out_pdf)
    f6.plt.close(fig)
    f6.log_stage(f"Saved: {out_png} ({out_png.stat().st_size / 1e6:.2f} MB)")
    f6.log_stage(f"Saved: {out_pdf} ({out_pdf.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
