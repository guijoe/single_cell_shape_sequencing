#!/usr/bin/env python3
"""
Figure 1: Single-cell surface standardization onto a 162-vertex spherical mesh template.

Generates figures/figure1.png and figures/figure1.pdf from Astec-Phmamm1 3D
cell meshes and lineage trajectories.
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
from scipy.spatial import cKDTree, ConvexHull
from scipy.interpolate import CubicSpline
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import DATA_DIR, BENCHMARKS_DIR, FIGURES_DIR, get_rss_mb, log_stage, sph_harm_y
CLEAN_DIR = DATA_DIR
FIG_DIR = FIGURES_DIR

from PIL import Image
import matplotlib.colors as mcolors

from src.studio_3d_renderer import (
    StudioDataStore,
    render_custom_embryo_studio,
    rotation_matrix_ypr,
    compute_smooth_vertex_normals,
    rasterize_triangles_numba,
    shade_and_ssao_numba,
    make_studio_backdrop,
    composite_with_drop_shadow,
)

# ==============================================================================
# JOURNAL-GRADE TYPOGRAPHY & STYLING
# ==============================================================================
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.95,
    "axes.grid": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ENDODERM_RED = "#E11D48"
OTHER_SLATE = "#2563EB"
OTHER_INDIGO_3D = "#60A5FA"
MESH_AMBER_A = "#D97706"
# Exact 10 vegetal endoderm progenitors (5 bilateral pairs: A7.1, A7.2, A7.5, B7.1, B7.2) in raw cellMap.csv at t = 0
# (0-based chronological cell indices in Astec-pm1_intrareg_post_t001.obj)
ENDO_OBJ_IDX = [17, 22, 25, 31, 34, 38, 39, 46, 48, 54]
VEG_CAM_IDX = [7, 14, 17, 18, 22, 25, 26, 27, 31, 34, 38, 39, 46, 48, 54, 55]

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
        title, fontsize=9.8, fontweight="bold", color="#1E293B", va="bottom", ha="left"
    )

# ==============================================================================
# LOAD DATA & LINEAGE
# ==============================================================================
print("Loading MorphoDB datasets & 3D meshes...")
store = StudioDataStore.get()
df1 = pd.read_parquet(CLEAN_DIR / "clean_emb1_master.parquet")
lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
faces_raw = np.array(store.summary["faces"], dtype=np.int32)

parent_map1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
for fr_next in range(181, 193):
    prev_df = df1[df1["fr"] == fr_next - 1]
    curr_df = df1[df1["fr"] == fr_next]
    _, idxs = cKDTree(prev_df[["cx", "cy", "cz"]].values).query(curr_df[["cx", "cy", "cz"]].values)
    prev_ids = prev_df["id"].values
    for c_id, p_idx in zip(curr_df["id"].values, idxs):
        parent_map1[(fr_next, int(c_id))] = (fr_next - 1, int(prev_ids[p_idx]))

# ==============================================================================
# EXACT ARCHITECTURAL PHYSICAL COORDINATE GRID (INCHES)
# ==============================================================================
W_FIG, H_FIG = 14.20, 16.35
fig = plt.figure(figsize=(W_FIG, H_FIG), facecolor="white")

def make_ax(x_in, y_in, w_in, h_in):
    return fig.add_axes([x_in / W_FIG, y_in / H_FIG, w_in / W_FIG, h_in / H_FIG])

# --- ROW 1 (y = 12.92 .. 15.92 in, EQUAL HEIGHT = 3.00 in) ---
ax_a = make_ax(0.72, 12.92, 4.62, 3.00)
ax_b = make_ax(5.60, 12.92, 7.72, 3.00)

# --- ROW 2 (y = 4.62 .. 11.98 in, HEIGHT = 7.36 in) ---
ax_c = make_ax(0.72, 4.62, 8.42, 7.36)
ax_d = make_ax(10.08, 8.74, 3.24, 3.24)
ax_e = make_ax(10.08, 4.62, 3.24, 3.24)

# --- ROW 3 (y = 0.68 .. 3.68 in, HEIGHT = 3.00 in; f = scatter + 1:1 3D cell morphology card) ---
ax_f = make_ax(0.72, 0.68, 2.68, 3.00)
ax_f_mesh = make_ax(3.48, 0.68, 1.60, 3.00)
ax_g = make_ax(5.70, 0.68, 3.46, 3.00)
ax_h = make_ax(9.84, 0.68, 3.48, 3.00)
cax_h = make_ax(13.44, 0.68, 0.15, 3.00)

# ==============================================================================
# PANEL a: 3D SINGLE-CELL LEVEL-SET HOMEOMORPHISM (DISTINCT CYAN -> AMBER PALETTE!)
# ==============================================================================
print("Rendering Panel a (4x-supersampled 3D geodesic icosphere & deformed blastomere)...")
fdata74 = store.load_frame(74)
v74 = fdata74["verts"].astype(np.float64)
vc74 = v74 - v74.mean(axis=1, keepdims=True)
covs74 = np.einsum("cvi,cvj->cij", vc74, vc74) / 162.0
evals74 = np.linalg.eigvalsh(covs74)
c_idx74 = int(np.argmax(evals74[:, 2] / (evals74[:, 0] + 1e-6)))
v_cell = vc74[c_idx74 : c_idx74 + 1]
r_mean = float(np.mean(np.linalg.norm(v_cell[0], axis=1)))

# Construct true equilateral 2-frequency geodesic icosphere S2 preserving exact vertex IDs 0..161
adj_sets = [set() for _ in range(162)]
for fa, fb, fc in faces_raw:
    adj_sets[fa].update([fb, fc])
    adj_sets[fb].update([fa, fc])
    adj_sets[fc].update([fa, fb])
adj_list = [sorted(list(s)) for s in adj_sets]

u_ico = v_cell[0] / (np.linalg.norm(v_cell[0], axis=1, keepdims=True) + 1e-9)
for _ in range(250):
    u_nb = np.array([u_ico[nbs].mean(axis=0) for nbs in adj_list])
    u_ico = 0.5 * u_ico + 0.5 * u_nb
    u_ico /= np.linalg.norm(u_ico, axis=1, keepdims=True)

# Proper Kabsch rotation aligning homologous vertices of S2 with S1^(c)(t)
U_k, _, Vt_k = np.linalg.svd(u_ico.T @ v_cell[0])
R_kab = Vt_k.T @ U_k.T
if np.linalg.det(R_kab) < 0:
    Vt_k[-1, :] *= -1
    R_kab = Vt_k.T @ U_k.T
v_sph = ((u_ico @ R_kab.T) * r_mean)[None, :, :]

YAW_A, PITCH_A, ROLL_A = 30.0, -18.0, 8.0
ZOOM_SPH, ZOOM_CEL = 0.80, 0.82
PX_A = 640

im_sph = render_custom_embryo_studio(
    v_sph, faces_raw, base_colors=["#0891B2"], wireframe_mode="all",
    width=PX_A, height=PX_A, supersample=4, yaw=YAW_A, pitch=PITCH_A, roll=ROLL_A, theme="light", zoom=ZOOM_SPH
)
im_cel = render_custom_embryo_studio(
    v_cell, faces_raw, base_colors=[MESH_AMBER_A], wireframe_mode="all",
    width=PX_A, height=PX_A, supersample=4, yaw=YAW_A, pitch=PITCH_A, roll=ROLL_A, theme="light", zoom=ZOOM_CEL
)

# Use exact physical inches of ax_a (4.62 x 3.00 in) as data coords -> 100% 1:1 circular sphere!
ax_a.set_xlim(0.0, 4.62)
ax_a.set_ylim(0.0, 3.00)
EXT_SPH = [0.06, 1.64, 0.74, 2.32]   # exact 1.58 x 1.58 in square!
EXT_CEL = [2.98, 4.56, 0.74, 2.32]   # exact 1.58 x 1.58 in square!
ax_a.imshow(im_sph, extent=EXT_SPH, aspect="auto", interpolation="lanczos", zorder=2)
ax_a.imshow(im_cel, extent=EXT_CEL, aspect="auto", interpolation="lanczos", zorder=2)

def project_mesh_vertices_to_extent(verts_single, ext, zoom_val):
    v_c = verts_single - np.mean(verts_single, axis=0)
    R_m = rotation_matrix_ypr(YAW_A, PITCH_A, ROLL_A)
    vv = (R_m @ v_c.T).T
    max_r = float(np.percentile(np.linalg.norm(vv, axis=1), 99.6)) * 1.05
    sc = (PX_A * 0.5 * zoom_val) / max_r
    u = 0.5 + (vv[:, 0] * sc) / PX_A
    v = 0.5 + (vv[:, 1] * sc) / PX_A
    x_ax = ext[0] + u * (ext[1] - ext[0])
    y_ax = ext[2] + v * (ext[3] - ext[2])
    return x_ax, y_ax, vv[:, 2]

xs_sph, ys_sph, zs_sph = project_mesh_vertices_to_extent(v_sph[0], EXT_SPH, ZOOM_SPH)
xs_cel, ys_cel, zs_cel = project_mesh_vertices_to_extent(v_cell[0], EXT_CEL, ZOOM_CEL)

front_mask = (zs_sph > 0.22 * np.max(zs_sph)) & (zs_cel > 0.15 * np.max(zs_cel))
front_idx = np.where(front_mask)[0]
v_top = int(front_idx[np.argmax(ys_sph[front_idx] + 0.35 * xs_sph[front_idx])])
v_mid = int(front_idx[np.argmax(xs_sph[front_idx] - 0.55 * np.abs(ys_sph[front_idx] - 1.53))])
v_bot = int(front_idx[np.argmin(ys_sph[front_idx] - 0.35 * xs_sph[front_idx])])

for v_idx, rad_c in [(v_top, -0.15), (v_mid, 0.0), (v_bot, 0.15)]:
    p0 = (xs_sph[v_idx], ys_sph[v_idx])
    p1 = (xs_cel[v_idx], ys_cel[v_idx])
    corr_arc = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad_c}",
        arrowstyle="-|>,head_width=3.0,head_length=4.2",
        linestyle=(0, (3, 2.5)), lw=0.90, color="#64748B", alpha=0.82, zorder=4
    )
    ax_a.add_patch(corr_arc)
    ax_a.scatter([p0[0]], [p0[1]], s=20, facecolor="#67E8F9", edgecolor="#0F172A", lw=0.8, zorder=6)
    ax_a.scatter([p1[0]], [p1[1]], s=20, facecolor="#FDE68A", edgecolor="#92400E", lw=0.8, zorder=6)

# Prominent, publication-sized mathematical typography in Panel a
ax_a.text(
    2.31, 2.72, "$\\Delta\\mathbf{P}_i = -\\nu\\nabla_i E + \\lambda_{\\mathrm{reg}}\\,\\mathcal{L}(\\mathbf{P}_i)$",
    ha="center", va="center", fontsize=10.6, fontweight="bold", color="#92400E",
    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.75, alpha=0.96), zorder=8
)
arr_ls = FancyArrowPatch(
    (1.66, 1.53), (2.96, 1.53),
    arrowstyle="Simple,tail_width=2.8,head_width=8.6,head_length=8.2",
    color="#B45309", lw=0.8, zorder=7
)
ax_a.add_patch(arr_ls)
ax_a.text(
    2.31, 1.71, "$\\Phi_t : \\mathcal{S}_2 \\longrightarrow \\mathcal{S}_1^{(c)}(t)$",
    ha="center", va="bottom", fontsize=10.8, fontweight="bold", color="#0F172A",
    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.94), zorder=8
)
ax_a.text(
    2.31, 1.35, "$\\mathbf{P}_i(0) \\mapsto \\mathbf{P}_i(t)$",
    ha="center", va="top", fontsize=9.5, fontweight="bold", color="#334155",
    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.94), zorder=8
)

ax_a.text(0.88, 0.56, "Reference icosphere $\\mathcal{S}_2$\n($N_v = 162,\\; N_f = 320$)",
          ha="center", va="top", fontsize=8.4, fontweight="bold", color="#0E7490")
ax_a.text(3.74, 0.56, "Segmented cell mesh $\\mathcal{S}_1^{(c)}(t)$\n(162 Lagrangian vertices)",
          ha="center", va="top", fontsize=8.4, fontweight="bold", color="#92400E")
ax_a.set_xticks([]); ax_a.set_yticks([])
style_panel(ax_a, grid=False)
add_panel_header(fig, 0.72, 15.92, "a", "Single-cell 3D level-set surface homeomorphism", W_FIG, H_FIG)

# ==============================================================================
# PANEL b: 4-STAGE WHOLE-EMBRYO RECONSTRUCTIONS (FIXED SCALE + BILATERAL SYMMETRY!)
# ==============================================================================
print("Rendering Panel b (4x-supersampled fixed-scale bilateral 3D embryos at t = 0, 60, 120, 180)...")
# Build exact orthonormal Left-Right / A-P / Vegetal camera rotation R_sym from t=0 bilateral homologs
fd_b1 = store.load_frame(1)
v_b1 = fd_b1["verts"].astype(np.float64)
cids_b1 = fd_b1["cell_ids"].astype(int)
cent_b1 = v_b1.mean(axis=1) - v_b1.reshape(-1, 3).mean(axis=0)
id_to_idx_b1 = {int(cid): i for i, cid in enumerate(cids_b1)}

pair_groups_b1 = {}
for cd in store.summary["frames"]["1"]:
    pid = int(cd["pair_id"])
    if pid >= 0:
        pair_groups_b1.setdefault(pid, []).append(id_to_idx_b1[int(cd["id"])])

lr_diffs = []
for pid, idxs in pair_groups_b1.items():
    if len(idxs) == 2:
        d_lr = cent_b1[idxs[0]] - cent_b1[idxs[1]]
        if d_lr[0] < 0:
            d_lr = -d_lr
        lr_diffs.append(d_lr / np.linalg.norm(d_lr))
e_LR = np.mean(lr_diffs, axis=0); e_LR /= np.linalg.norm(e_LR)

e_veg = cent_b1[VEG_CAM_IDX].mean(axis=0)
e_veg = e_veg - np.dot(e_veg, e_LR) * e_LR
e_veg /= np.linalg.norm(e_veg)  # points from embryo center toward viewer (+Z)
e_AP = np.cross(e_veg, e_LR); e_AP /= np.linalg.norm(e_AP)
if np.mean(cent_b1[[17, 25]] @ e_AP) < np.mean(cent_b1[[61, 62]] @ e_AP):
    e_AP = -e_AP
    e_LR = -e_LR
R_sym = np.vstack([e_LR, e_AP, e_veg]).astype(np.float32)
faces_out = store.faces

W_B_SUB, H_B_SUB = 520, 540
FIXED_MAX_R_UM = 362.0
ZOOM_B = 0.84

def render_fixed_scale_bilateral_embryo(verts_raw, base_colors, supersample=4):
    verts = np.asarray(verts_raw, dtype=np.float32)
    emb_c = np.mean(verts.reshape(-1, 3), axis=0, keepdims=True)
    vc = verts - emb_c[None, :, :]
    norms_w = compute_smooth_vertex_normals(vc, faces_out)
    vv = np.einsum("ij,cvj->cvi", R_sym, vc)
    nv = np.einsum("ij,cvj->cvi", R_sym, norms_w)
    n_c = len(verts)
    v_cols = np.zeros((n_c, 162, 3), dtype=np.float32)
    for c_i in range(n_c):
        v_cols[c_i, :, :] = mcolors.to_rgb(base_colors[c_i])
    H_hi, W_hi = int(H_B_SUB * supersample), int(W_B_SUB * supersample)
    scale_px = (min(H_hi, W_hi) * 0.5 * ZOOM_B) / FIXED_MAX_R_UM
    scr = np.empty_like(vv)
    scr[:, :, 0] = W_hi * 0.5 + vv[:, :, 0] * scale_px
    scr[:, :, 1] = H_hi * 0.5 - vv[:, :, 1] * scale_px
    scr[:, :, 2] = vv[:, :, 2] * scale_px
    nf = len(faces_out)
    zbuf, nbuf, cbuf, idbuf, edist, wflag = rasterize_triangles_numba(
        scr[:, faces_out, :].reshape(n_c * nf, 3, 3),
        nv[:, faces_out, :].reshape(n_c * nf, 3, 3),
        v_cols[:, faces_out, :].reshape(n_c * nf, 3, 3),
        np.repeat(np.arange(n_c, dtype=np.int32), nf),
        np.zeros(n_c * nf, dtype=np.uint8),
        H_hi, W_hi,
    )
    fg = shade_and_ssao_numba(
        zbuf, nbuf, cbuf, idbuf, edist, wflag,
        z_scale=FIXED_MAX_R_UM * scale_px, dark_bg=False,
        ssao_strength=0.44, furrow_strength=0.44, wire_thickness=1.2 * supersample,
    )
    comp = composite_with_drop_shadow(fg, make_studio_backdrop(W_hi, H_hi, theme="light"), theme="light")
    return np.asarray(Image.fromarray(comp).resize((W_B_SUB, H_B_SUB), Image.LANCZOS))

stage_specs = [
    (1,   "t = 0 (4.0 hpf)"),
    (61,  "t = 60 (5.5 hpf)"),
    (121, "t = 120 (7.0 hpf)"),
    (181, "t = 180 (8.4 hpf)"),
]
imgs_b, stage_labels_b = [], []
endo_set = set(ENDO_OBJ_IDX)
for fr_s, t_hdr in stage_specs:
    fd_s = store.load_frame(fr_s)
    n_c_s = len(fd_s["verts"])
    stage_labels_b.append(f"{t_hdr}\n{n_c_s} cells")
    if fr_s == 1:
        cols_s = [ENDODERM_RED if idx_o in endo_set else OTHER_INDIGO_3D for idx_o in range(n_c_s)]
    else:
        cols_s = [OTHER_INDIGO_3D] * n_c_s
    im_b = render_fixed_scale_bilateral_embryo(fd_s["verts"], cols_s, supersample=4)
    padded = np.vstack([
        np.full((55, W_B_SUB, 3), 255, dtype=np.uint8),
        im_b,
        np.full((85, W_B_SUB, 3), 255, dtype=np.uint8),
    ])
    imgs_b.append(padded)

sep_b = np.full((imgs_b[0].shape[0], 3, 3), 226, dtype=np.uint8)
strip_b = np.hstack([imgs_b[0], sep_b, imgs_b[1], sep_b, imgs_b[2], sep_b, imgs_b[3]])
ax_b.imshow(strip_b, interpolation="lanczos", aspect="auto")
ax_b.set_xticks([]); ax_b.set_yticks([])
style_panel(ax_b, grid=False)

for idx_s, lbl_s in enumerate(stage_labels_b):
    ax_b.text(
        (idx_s + 0.5) / 4.0, 0.028, lbl_s, transform=ax_b.transAxes,
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.96, lw=0.6)
    )

# Physical 100 um scale bar in Panel b (upper-right corner, valid across all 4 fixed-scale embryos!)
px_per_um_b = (min(H_B_SUB, W_B_SUB) * 0.5 * ZOOM_B) / FIXED_MAX_R_UM
bar_frac_b = (100.0 * px_per_um_b) / float(strip_b.shape[1])
ax_b.plot([0.976 - bar_frac_b, 0.976], [0.900, 0.900], "-", color="#0F172A", lw=2.3, transform=ax_b.transAxes, zorder=7)
ax_b.text(0.976 - 0.5 * bar_frac_b, 0.918, "100 $\\mu$m", transform=ax_b.transAxes,
          ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=7)

leg_b = [
    Line2D([0], [0], marker="o", color="w", label="Endoderm cells (t = 0, n = 10)", markerfacecolor=ENDODERM_RED, markeredgecolor="#7F1D1D", markersize=7.0),
    Line2D([0], [0], marker="o", color="w", label="Other blastomeres", markerfacecolor=OTHER_INDIGO_3D, markeredgecolor="#312E81", markersize=7.0),
]
ax_b.legend(handles=leg_b, loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=7.3, columnspacing=1.0)
add_panel_header(fig, 5.60, 15.92, "b", "Whole-embryo 3D reconstructions (vegetal left–right symmetry view, fixed scale)", W_FIG, H_FIG)

# ==============================================================================
# ROW 2: (c) LARGE EMBRYONIC CLOUD  |  (d) 3D SINGLE-CELL TRACKING  |  (e) SQUARE CENTERED CLOUD
# ==============================================================================
print("Rendering Row 2 (Panels c, 3D d, and square centered e)...")
fdata1 = store.load_frame(1)
verts1 = fdata1["verts"]
cids1 = fdata1["cell_ids"]
meta1 = fdata1["meta_by_id"]

emb_origin = np.mean(verts1.reshape(-1, 3), axis=0, keepdims=True)
v_emb = verts1 - emb_origin[None, :, :]
pca_v = PCA(n_components=2, random_state=42).fit(v_emb.reshape(-1, 3))
v_emb_2d = pca_v.transform(v_emb.reshape(-1, 3)).reshape(len(cids1), 162, 2)
v_cent_2d = pca_v.transform((verts1 - np.mean(verts1, axis=1, keepdims=True)).reshape(-1, 3)).reshape(len(cids1), 162, 2)

# --- Panel c: Large Paper 1d Raw Embryonic Vertex Cloud (8.42 x 7.36 in, exact 1:1 um scale!) ---
for c_i, cid in enumerate(cids1):
    col_c = store.fates_palette.get(meta1.get(int(cid), {}).get("fate", "Unknown"), "#38BDF8")
    ax_c.scatter(v_emb_2d[c_i, :, 0], v_emb_2d[c_i, :, 1], s=6.5, color=col_c, alpha=0.76, edgecolors="none", zorder=2, rasterized=True)
    ax_c.scatter([np.mean(v_emb_2d[c_i, :, 0])], [np.mean(v_emb_2d[c_i, :, 1])], s=38, color=col_c, edgecolor="#0F172A", lw=0.75, zorder=4)

ax_c.set_xlim(-287.45, 307.44)
ax_c.set_ylim(-260.0, 260.0)
ax_c.set_xlabel("Embryonic spatial axis 1 ($\\mu$m)")
ax_c.set_ylabel("Embryonic spatial axis 2 ($\\mu$m)")

ax_c.plot([175.0, 275.0], [-232.0, -232.0], "-", color="#0F172A", lw=2.4, zorder=6)
ax_c.text(225.0, -223.0, "100 $\\mu$m", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=6)

leg_c = [
    Line2D([0], [0], marker="o", color="w", label="Membrane vertices (162 / cell)", markerfacecolor="#3B82F6", alpha=0.85, markersize=5.0),
    Line2D([0], [0], marker="o", color="w", label="Blastomere centroids (N = 64)", markerfacecolor="#F59E0B", markeredgecolor="#0F172A", markeredgewidth=0.8, markersize=6.8),
]
ax_c.legend(handles=leg_c, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=8.0)
style_panel(ax_c, grid=True)
add_panel_header(fig, 0.72, 11.98, "c", "Embryonic membrane point cloud (t = 0,  64 cells × 162 vertices = 10,368 points)", W_FIG, H_FIG)

# --- Panel d: Exact Square (3.24 x 3.24 in) 3D Single-Cell Point-Cloud & Vertex Tracking (t = 0, 20, 40) ---
ax_d.set_xticks([]); ax_d.set_yticks([])
style_panel(ax_d, grid=False)
add_panel_header(fig, 10.08, 11.98, "d", "3D single-cell vertex tracking (t = 0, 20, 40)", W_FIG, H_FIG)

children_map1 = {}
for ch_nd, pr_nd in parent_map1.items():
    children_map1.setdefault(pr_nd, []).append(ch_nd)

# Track founder cell (obj_idx = 39: smooth, coherent 3D migration before 1st division)
# in embryonic body-centered coordinates (subtracting per-frame whole-embryo drift!)
TRACK_OBJ_IDX = 39
cur_cid_3d = int(cids1[TRACK_OBJ_IDX])
seq_3d_raw = [verts1[TRACK_OBJ_IDX].astype(np.float64) - emb_origin]
for fr_k in range(1, 41):
    cur_cid_3d = children_map1[(fr_k, cur_cid_3d)][0][1]
    fd_n = store.load_frame(fr_k + 1)
    emb_c_n = fd_n["verts"].astype(np.float64).reshape(-1, 3).mean(axis=0)
    m_idx = int(np.where(fd_n["cell_ids"].astype(int) == cur_cid_3d)[0][0])
    seq_3d_raw.append(fd_n["verts"][m_idx].astype(np.float64) - emb_c_n)
seq_3d_raw = np.array(seq_3d_raw)  # (41, 162, 3)

# Express in orthonormal 3D trajectory coordinates (um) centered at t=0 centroid so migration is broadside!
c0_3d = seq_3d_raw[0].mean(axis=0)
c40_3d = seq_3d_raw[40].mean(axis=0)
e1_tr = c40_3d - c0_3d; e1_tr /= np.linalg.norm(e1_tr)
_, evecs_c0 = np.linalg.eigh(np.cov((seq_3d_raw[0] - c0_3d).T))
e3_tr = evecs_c0[:, 2] - np.dot(evecs_c0[:, 2], e1_tr) * e1_tr
e3_tr /= np.linalg.norm(e3_tr)
e2_tr = np.cross(e3_tr, e1_tr); e2_tr /= np.linalg.norm(e2_tr)
R_tr3 = np.vstack([e1_tr, e2_tr, e3_tr])
seq_3d = np.einsum("ij,tvj->tvi", R_tr3, seq_3d_raw - c0_3d[None, None, :])

# Inset 3D perspective axes cleanly inside ax_d's exact 3.24 x 3.24 in square frame (with room on right for z-label!)
ax_d3 = fig.add_axes([10.02 / W_FIG, 8.78 / H_FIG, 3.06 / W_FIG, 2.94 / H_FIG], projection="3d", facecolor="none")
COL_3D_0, COL_3D_1, COL_3D_2 = "#1D4ED8", "#059669", "#DB2777"  # Cobalt Blue, Emerald Green, Vivid Magenta

edges_mesh = sorted({(min(int(a), int(b)), max(int(a), int(b))) for f in faces_out for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))})
for s_t, col_s, al_w in [(0, COL_3D_0, 0.13), (20, COL_3D_1, 0.13), (40, COL_3D_2, 0.15)]:
    pts_s = seq_3d[s_t]
    for u_e, v_e in edges_mesh:
        ax_d3.plot([pts_s[u_e, 0], pts_s[v_e, 0]], [pts_s[u_e, 1], pts_s[v_e, 1]], [pts_s[u_e, 2], pts_s[v_e, 2]],
                   color=col_s, lw=0.34, alpha=al_w)
    ax_d3.scatter(pts_s[:, 0], pts_s[:, 1], pts_s[:, 2], s=9.5, color=col_s, alpha=0.82, depthshade=True, edgecolors="none")

# Highlight 8 well-separated front-facing homologous 3D vertex trajectories P_i(t) across t = 0 -> 20 -> 40
# Camera (elev=21, azim=-66) looks from negative y / positive z, so sort front-facing vertices first
cam_dir = np.array([np.cos(np.deg2rad(21)) * np.cos(np.deg2rad(-66)),
                    np.cos(np.deg2rad(21)) * np.sin(np.deg2rad(-66)),
                    np.sin(np.deg2rad(21))])
v_order = np.argsort(-(seq_3d[20] @ cam_dir))
chosen_v3 = []
for v_i in v_order:
    v_i = int(v_i)
    if all(np.linalg.norm(seq_3d[20, v_i] - seq_3d[20, u]) > 42.0 for u in chosen_v3):
        chosen_v3.append(v_i)
    if len(chosen_v3) >= 8:
        break

# Exact C^2 natural cubic spline passing dead-center through t = 0, 20, 40 (with smoothed t = 10, 30 knots)
t_knots = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
t_dense = np.linspace(0.0, 40.0, 120)
w_gauss = np.exp(-0.5 * ((np.arange(-6, 7) / 3.0) ** 2))
w_gauss /= w_gauss.sum()

for v_i in chosen_v3:
    tr_raw = seq_3d[:, v_i, :]  # (41, 3)
    tr_pad = np.pad(tr_raw, ((6, 6), (0, 0)), mode="edge")
    tr_sm = np.column_stack([np.convolve(tr_pad[:, c_k], w_gauss, mode="valid") for c_k in range(3)])
    knot_pts = np.vstack([tr_raw[0], tr_sm[10], tr_raw[20], tr_sm[30], tr_raw[40]])
    cs = CubicSpline(t_knots, knot_pts, axis=0, bc_type="natural")
    curve = cs(t_dense)  # (120, 3), exact at t = 0, 20, 40!

    # Crisp white halo behind dark trajectory line so every path reads Effortlessly over 3D point clouds
    ax_d3.plot(curve[:, 0], curve[:, 1], curve[:, 2], "-", color="white", lw=2.3, alpha=0.85)
    ax_d3.plot(curve[:, 0], curve[:, 1], curve[:, 2], "-", color="#0F172A", lw=1.25, alpha=0.96)

    dv_end = curve[-1] - curve[-8]
    ax_d3.quiver(curve[-8, 0], curve[-8, 1], curve[-8, 2], dv_end[0], dv_end[1], dv_end[2],
                 color="#0F172A", lw=1.25, arrow_length_ratio=0.65)
    for s_t, col_s in [(0, COL_3D_0), (20, COL_3D_1), (40, COL_3D_2)]:
        ax_d3.scatter([seq_3d[s_t, v_i, 0]], [seq_3d[s_t, v_i, 1]], [seq_3d[s_t, v_i, 2]],
                      s=30, facecolor=col_s, edgecolor="#0F172A", lw=0.85, depthshade=False)

pts_3steps = np.vstack([seq_3d[0], seq_3d[20], seq_3d[40]])
ax_d3.set_xlim(pts_3steps[:, 0].min() - 10, pts_3steps[:, 0].max() + 10)
ax_d3.set_ylim(pts_3steps[:, 1].min() - 10, pts_3steps[:, 1].max() + 10)
ax_d3.set_zlim(pts_3steps[:, 2].min() - 10, pts_3steps[:, 2].max() + 10)
ax_d3.set_xticks([-100, 0, 100, 200])
ax_d3.set_yticks([-50, 0, 50])
ax_d3.set_zticks([-50, 0, 50])
ax_d3.set_box_aspect((1.58, 0.92, 0.96), zoom=0.90)
ax_d3.view_init(elev=21.0, azim=-66.0)
for axis_obj in (ax_d3.xaxis, ax_d3.yaxis, ax_d3.zaxis):
    axis_obj.pane.set_facecolor((0.975, 0.985, 1.0, 1.0))
    axis_obj.pane.set_edgecolor("#CBD5E1")
    axis_obj._axinfo["grid"]["color"] = "#E2E8F0"
    axis_obj._axinfo["grid"]["linewidth"] = 0.5
ax_d3.tick_params(axis="x", which="major", labelsize=6.5, pad=-2)
ax_d3.tick_params(axis="y", which="major", labelsize=6.3, pad=-2)
ax_d3.tick_params(axis="z", which="major", labelsize=6.5, pad=-1)
ax_d3.set_xlabel("$\\Delta x'$ ($\\mu$m)", fontsize=7.1, labelpad=-4)
ax_d3.set_ylabel("$\\Delta y'$ ($\\mu$m)", fontsize=7.0, labelpad=-5)
ax_d3.set_zlabel("$\\Delta z'$ ($\\mu$m)", fontsize=7.1, labelpad=-3)

leg_d = [
    Line2D([0], [0], marker="o", color="w", label="$t = 0$", markerfacecolor=COL_3D_0, markeredgecolor="#0F172A", markeredgewidth=0.6, markersize=5.4),
    Line2D([0], [0], marker="o", color="w", label="$t = 20$", markerfacecolor=COL_3D_1, markeredgecolor="#0F172A", markeredgewidth=0.6, markersize=5.4),
    Line2D([0], [0], marker="o", color="w", label="$t = 40$", markerfacecolor=COL_3D_2, markeredgecolor="#0F172A", markeredgewidth=0.6, markersize=5.4),
    Line2D([0], [0], color="#0F172A", lw=1.25, label="Vertex $\\mathbf{P}_i(t)$"),
]
ax_d.legend(handles=leg_d, loc="upper center", ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
            framealpha=0.96, fontsize=6.5, handletextpad=0.3, columnspacing=0.65, bbox_to_anchor=(0.5, 0.992))

# Link Panel c -> Panel d around the tracked cell's t=0 cloud in Panel c
xy_tr_c = v_emb_2d[TRACK_OBJ_IDX]
mx_c = 0.5 * (xy_tr_c[:, 0].min() + xy_tr_c[:, 0].max())
my_c = 0.5 * (xy_tr_c[:, 1].min() + xy_tr_c[:, 1].max())
hs_c = 0.65 * max(np.ptp(xy_tr_c[:, 0]), np.ptp(xy_tr_c[:, 1]))
rect_c = Rectangle(
    (mx_c - hs_c, my_c - hs_c), 2 * hs_c, 2 * hs_c,
    fill=False, edgecolor="#0F172A", ls="--", lw=1.35, zorder=6, clip_on=True
)
ax_c.add_patch(rect_c)
ax_c.text(
    mx_c - hs_c + 4.5, my_c + hs_c - 4.5, "Panel d", fontsize=7.6, fontweight="bold",
    color="#0F172A", va="top", ha="left", clip_on=True,
    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#64748B", alpha=0.96, lw=0.7), zorder=7
)

# --- Panel e: Exact Square (3.24 x 3.24 in) Origin-Centered Blastomere Cloud ---
for c_i, cid in enumerate(cids1):
    col_c = store.fates_palette.get(meta1.get(int(cid), {}).get("fate", "Unknown"), "#38BDF8")
    ax_e.scatter(v_cent_2d[c_i, :, 0], v_cent_2d[c_i, :, 1], s=3.2, color=col_c, alpha=0.50, edgecolors="none", zorder=2, rasterized=True)

r_med = float(np.median(np.linalg.norm(v_cent_2d.reshape(-1, 2), axis=1)))
th_c = np.linspace(0, 2 * np.pi, 120)
ax_e.plot(r_med * np.cos(th_c), r_med * np.sin(th_c), "--", color=ENDODERM_RED, lw=1.5, zorder=4, label=f"Median radius ({r_med:.0f} $\\mu$m)")
ax_e.scatter([0], [0], s=52, marker="+", color="#0F172A", lw=1.8, zorder=5, label="Common origin (0, 0)")
ax_e.set_xlim(-118.0, 118.0)
ax_e.set_ylim(-118.0, 118.0)
ax_e.set_xlabel("Centered axis 1 ($\\mu$m)")
ax_e.set_ylabel("Centered axis 2 ($\\mu$m)")
ax_e.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.1)
style_panel(ax_e, grid=True)
add_panel_header(fig, 10.08, 7.86, "e", "Origin-centered blastomere cloud", W_FIG, H_FIG)

# ==============================================================================
# ROW 3: (f) t-SNE + 1:1 3D COLUMNAR MESHES | (g) t-SNE t=0-8 | (h) Paper 1e Tracks
# ==============================================================================
print("Rendering Row 3 (Panels f + 3D morphology comparison, g, h)...")

# --- Panel f (left): t-SNE (PCA init) at t = 0 (Endoderm vs. other cells) ---
v_t1_cent = verts1 - verts1.mean(axis=1, keepdims=True)
X_t0 = v_t1_cent.reshape(len(v_t1_cent), -1)
emb_t0 = TSNE(n_components=2, perplexity=15, random_state=42, init="pca", learning_rate="auto").fit_transform(X_t0)
is_endo_t0 = np.array([idx_o in endo_set for idx_o in range(len(cids1))])

ax_f.scatter(emb_t0[~is_endo_t0, 0], emb_t0[~is_endo_t0, 1], s=42, facecolor=OTHER_SLATE, edgecolor="white", lw=0.55, alpha=0.90, zorder=3, label=f"Other (n = {int((~is_endo_t0).sum())})")
ax_f.scatter(emb_t0[is_endo_t0, 0], emb_t0[is_endo_t0, 1], s=52, facecolor=ENDODERM_RED, edgecolor="white", lw=0.65, zorder=4, label=f"Endoderm (n = {int(is_endo_t0.sum())})")

# Highlight the two exemplar cells rendered in 3D right next to the scatter plot (obj_idx 31 & 16)
IDX_EX_ENDO, IDX_EX_OTHER = 31, 16
ax_f.scatter([emb_t0[IDX_EX_ENDO, 0]], [emb_t0[IDX_EX_ENDO, 1]], s=82, facecolor=ENDODERM_RED, edgecolor="#0F172A", lw=1.35, zorder=6)
ax_f.scatter([emb_t0[IDX_EX_OTHER, 0]], [emb_t0[IDX_EX_OTHER, 1]], s=82, facecolor=OTHER_SLATE, edgecolor="#0F172A", lw=1.35, zorder=6)

x0_f, x1_f = emb_t0[:, 0].min(), emb_t0[:, 0].max()
y0_f, y1_f = emb_t0[:, 1].min(), emb_t0[:, 1].max()
ax_f.set_xlim(x0_f - 0.09 * (x1_f - x0_f), x1_f + 0.10 * (x1_f - x0_f))
ax_f.set_ylim(y0_f - 0.09 * (y1_f - y0_f), y1_f + 0.28 * (y1_f - y0_f))
ax_f.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.2)
ax_f.set_xlabel("t-SNE 1 (PCA-initialized)")
ax_f.set_ylabel("t-SNE 2 (PCA-initialized)")
style_panel(ax_f, grid=True)
add_panel_header(fig, 0.72, 3.68, "f", "Centered cloud t-SNE & 3D cell morphology (t = 0)", W_FIG, H_FIG)

# --- Panel f (right): Side-by-side 1:1-scale 3D meshes showing highly columnar Endoderm vs. cuboidal Other ---
v1_f64 = verts1.astype(np.float64)
emb_c_t0 = v1_f64.reshape(-1, 3).mean(axis=0)

def orient_blastomere_upright(verts_c):
    vc = verts_c - verts_c.mean(axis=0)
    rad_out = verts_c.mean(axis=0) - emb_c_t0
    _, evecs = np.linalg.eigh(np.cov(vc.T))
    e_long = evecs[:, 2]
    if np.dot(e_long, rad_out) < 0:
        e_long = -e_long  # +Y = apical cap, -Y = deep wedged/basal stalk
    # Put narrower transverse axis along X so both cells fit cleanly side-by-side, then yaw 22 deg for 3D depth
    e_x = evecs[:, 0]
    e_z = np.cross(e_x, e_long); e_z /= np.linalg.norm(e_z)
    if e_z[2] < 0:
        e_z = -e_z; e_x = -e_x
    R_base = np.vstack([e_x, e_long, e_z])
    R_view = rotation_matrix_ypr(22.0, -10.0, 0.0)
    vv = (R_view @ R_base @ vc.T).T
    # Shift bottom (-Y) to y = 0 so both cells stand on the exact same basal baseline!
    vv[:, 1] -= np.min(vv[:, 1])
    vv[:, 0] -= 0.5 * (np.min(vv[:, 0]) + np.max(vv[:, 0]))
    return vv

vv_endo_ex = orient_blastomere_upright(v1_f64[IDX_EX_ENDO])
vv_other_ex = orient_blastomere_upright(v1_f64[IDX_EX_OTHER])
h_endo_um = float(np.ptp(vv_endo_ex[:, 1]))
h_other_um = float(np.ptp(vv_other_ex[:, 1]))

W_FM, H_FM, SS_FM = 480, 900, 4  # exact 1.60 : 3.00 aspect (300 px / inch)
PX_PER_UM_FM = 1.42              # exact shared physical scale for BOTH cells!
Y_BASE_IN = 0.74

# Place both cells in a single 4x-supersampled Z-buffer scene at identical physical scale
X_ENDO_IN, X_OTHER_IN = 0.43, 1.18
W_FM_HI, H_FM_HI = W_FM * SS_FM, H_FM * SS_FM
sc_fm_hi = PX_PER_UM_FM * SS_FM

pair_world = np.stack([vv_endo_ex, vv_other_ex], axis=0).astype(np.float32)
pair_norms = compute_smooth_vertex_normals(pair_world, faces_out)
pair_cols = np.zeros((2, 162, 3), dtype=np.float32)
pair_cols[0, :, :] = mcolors.to_rgb(ENDODERM_RED)
pair_cols[1, :, :] = mcolors.to_rgb(OTHER_INDIGO_3D)

scr_fm = np.empty_like(pair_world)
for c_k, x_in_k in enumerate([X_ENDO_IN, X_OTHER_IN]):
    cx_hi = (x_in_k / 1.60) * W_FM_HI
    by_hi = (1.0 - Y_BASE_IN / 3.00) * H_FM_HI
    scr_fm[c_k, :, 0] = cx_hi + pair_world[c_k, :, 0] * sc_fm_hi
    scr_fm[c_k, :, 1] = by_hi - pair_world[c_k, :, 1] * sc_fm_hi
    scr_fm[c_k, :, 2] = pair_world[c_k, :, 2] * sc_fm_hi

nf_fm = len(faces_out)
z_fm, n_fm, c_fm, id_fm, ed_fm, wf_fm = rasterize_triangles_numba(
    scr_fm[:, faces_out, :].reshape(2 * nf_fm, 3, 3),
    pair_norms[:, faces_out, :].reshape(2 * nf_fm, 3, 3),
    pair_cols[:, faces_out, :].reshape(2 * nf_fm, 3, 3),
    np.repeat(np.arange(2, dtype=np.int32), nf_fm),
    np.ones(2 * nf_fm, dtype=np.uint8),
    H_FM_HI, W_FM_HI,
)
fg_fm = shade_and_ssao_numba(
    z_fm, n_fm, c_fm, id_fm, ed_fm, wf_fm,
    z_scale=130.0 * sc_fm_hi, dark_bg=False,
    ssao_strength=0.38, furrow_strength=0.20, wire_thickness=1.20 * SS_FM,
)
comp_fm = composite_with_drop_shadow(fg_fm, make_studio_backdrop(W_FM_HI, H_FM_HI, theme="light"), theme="light")
del z_fm, n_fm, c_fm, id_fm, ed_fm, wf_fm, fg_fm
im_fm = np.asarray(Image.fromarray(comp_fm).resize((W_FM, H_FM), Image.LANCZOS)).copy()
del comp_fm
gc.collect()

ax_f_mesh.set_xlim(0.0, 1.60)
ax_f_mesh.set_ylim(0.0, 3.00)
ax_f_mesh.imshow(im_fm, extent=[0.0, 1.60, 0.0, 3.00], aspect="auto", interpolation="lanczos", zorder=2)
ax_f_mesh.plot([0.10, 1.50], [Y_BASE_IN, Y_BASE_IN], ":", color="#94A3B8", lw=0.95, zorder=3)

# Vertical 100 um physical scale bar inside ax_f_mesh
bar100_in = (100.0 * PX_PER_UM_FM) / 300.0
y_sb0 = 1.72
ax_f_mesh.plot([1.22, 1.22], [y_sb0, y_sb0 + bar100_in], "-", color="#0F172A", lw=2.1, zorder=6)
ax_f_mesh.plot([1.18, 1.26], [y_sb0, y_sb0], "-", color="#0F172A", lw=1.4, zorder=6)
ax_f_mesh.plot([1.18, 1.26], [y_sb0 + bar100_in, y_sb0 + bar100_in], "-", color="#0F172A", lw=1.4, zorder=6)
ax_f_mesh.text(1.28, y_sb0 + 0.5 * bar100_in, "100\n$\\mu$m", ha="left", va="center", fontsize=6.9, fontweight="bold", color="#0F172A", zorder=6)

ax_f_mesh.text(0.80, 2.86, "3D cell meshes (1:1 scale)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1E293B", zorder=6)
ax_f_mesh.text(X_ENDO_IN, 0.62, f"Endoderm\ncolumnar\n({h_endo_um:.0f} $\\mu$m)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#9F1239", zorder=6)
ax_f_mesh.text(X_OTHER_IN, 0.62, f"Other\ncuboidal\n({h_other_um:.0f} $\\mu$m)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#1E40AF", zorder=6)
ax_f_mesh.set_xticks([]); ax_f_mesh.set_yticks([])
style_panel(ax_f_mesh, grid=False)

# Cross-axes dashed callout pointers linking exemplar scatter points in ax_f -> 3D meshes in ax_f_mesh
con_endo = ConnectionPatch(
    xyA=(emb_t0[IDX_EX_ENDO, 0], emb_t0[IDX_EX_ENDO, 1]), coordsA=ax_f.transData,
    xyB=(X_ENDO_IN - 0.22, Y_BASE_IN + 0.72 * (h_endo_um * PX_PER_UM_FM / 300.0)), coordsB=ax_f_mesh.transData,
    arrowstyle="-|>", mutation_scale=8.5, shrinkA=4.5, shrinkB=2.0,
    linestyle=(0, (3, 2)), lw=1.05, color="#9F1239", alpha=0.90, zorder=12
)
con_other = ConnectionPatch(
    xyA=(emb_t0[IDX_EX_OTHER, 0], emb_t0[IDX_EX_OTHER, 1]), coordsA=ax_f.transData,
    xyB=(X_OTHER_IN - 0.20, Y_BASE_IN + 0.45 * (h_other_um * PX_PER_UM_FM / 300.0)), coordsB=ax_f_mesh.transData,
    arrowstyle="-|>", mutation_scale=8.5, shrinkA=4.5, shrinkB=2.0,
    linestyle=(0, (3, 2)), lw=1.05, color="#1E40AF", alpha=0.88, zorder=12
)
fig.add_artist(con_endo)
fig.add_artist(con_other)

# --- Panel g: t-SNE (PCA init) over t = 0..8 colored by founder lineage (EXACT cell_id matching via store!) ---
f1_rank_map = {int(cid): idx for idx, cid in enumerate(cids1.astype(int))}
mats_08, node_keys_08, f_idx_08 = [], [], []
for fr_k in range(1, 10):
    fd_k = store.load_frame(fr_k)
    vc = fd_k["verts"].astype(np.float64)
    vc = vc - vc.mean(axis=1, keepdims=True)
    for row_i, cid_val in enumerate(fd_k["cell_ids"].astype(int)):
        curr = (fr_k, int(cid_val))
        anc = curr
        while anc in parent_map1:
            anc = parent_map1[anc]
        f_idx = f1_rank_map.get(anc[1], row_i % 64)
        mats_08.append(vc[row_i].reshape(-1))
        node_keys_08.append(curr)
        f_idx_08.append(f_idx)

f_idx_08 = np.array(f_idx_08)
emb_08 = TSNE(n_components=2, perplexity=25, random_state=42, init="pca", learning_rate="auto").fit_transform(np.array(mats_08))
xy_by_node_08 = {nd: (emb_08[i, 0], emb_08[i, 1], f_idx_08[i]) for i, nd in enumerate(node_keys_08)}

child_count_08 = {}
for nd in xy_by_node_08:
    p_nd = parent_map1.get(nd)
    if p_nd is not None:
        child_count_08[p_nd] = child_count_08.get(p_nd, 0) + 1

cmap_lin = plt.cm.tab20
for nd, (x_curr, y_curr, f_i) in xy_by_node_08.items():
    p_nd = parent_map1.get(nd)
    if p_nd in xy_by_node_08 and child_count_08.get(p_nd, 0) == 1:
        x_prev, y_prev, _ = xy_by_node_08[p_nd]
        if np.hypot(x_curr - x_prev, y_curr - y_prev) < 6.0:
            ax_g.plot([x_prev, x_curr], [y_prev, y_curr], "-", color=cmap_lin(f_i % 20), lw=1.20, alpha=0.82, zorder=2)

for i, nd in enumerate(node_keys_08):
    col_l = cmap_lin(f_idx_08[i] % 20)
    if nd[0] == 1:
        ax_g.scatter([emb_08[i, 0]], [emb_08[i, 1]], s=22, facecolor=col_l, edgecolor="#0F172A", lw=0.6, zorder=4)
    else:
        ax_g.scatter([emb_08[i, 0]], [emb_08[i, 1]], s=13, color=col_l, alpha=0.88, edgecolors="none", zorder=3, rasterized=True)

x0_g, x1_g = emb_08[:, 0].min(), emb_08[:, 0].max()
y0_g, y1_g = emb_08[:, 1].min(), emb_08[:, 1].max()
ax_g.set_xlim(x0_g - 0.08 * (x1_g - x0_g), x1_g + 0.08 * (x1_g - x0_g))
ax_g.set_ylim(y0_g - 0.08 * (y1_g - y0_g), y1_g + 0.18 * (y1_g - y0_g))
leg_g = [
    Line2D([0], [0], marker="o", color="#2563EB", lw=1.2, label="Founder clone track (t = 0–8)", markerfacecolor="#2563EB", markeredgecolor="#0F172A", markeredgewidth=0.6, markersize=5.2),
]
ax_g.legend(handles=leg_g, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.2)
ax_g.set_xlabel("t-SNE 1 (PCA-initialized)")
ax_g.set_ylabel("t-SNE 2 (PCA-initialized)")
style_panel(ax_g, grid=True)
add_panel_header(fig, 5.70, 3.68, "g", "Centered cloud t-SNE (t = 0–8, by clone)", W_FIG, H_FIG)

# --- Panel h: Paper 1e — Continuous parent->daughter tracks in centered Cartesian PCA (t = 0..31) ---
cent_lookup = {}
for fr_i in range(1, 33):
    for cd in store.summary["frames"].get(str(fr_i), []):
        cent_lookup[(fr_i, int(cd["id"]))] = (cd["cent_xy"][0], cd["cent_xy"][1], cd["fate"])

for (fr_c, id_c), (xc, yc, fate_c) in cent_lookup.items():
    p_node = parent_map1.get((fr_c, id_c))
    if p_node in cent_lookup:
        xp, yp, _ = cent_lookup[p_node]
        col_f = store.fates_palette.get(fate_c, "#3B82F6")
        ax_h.plot([xp, xc], [yp, yc], "-", color=col_f, lw=0.95, alpha=0.50, zorder=2)

all_e_pts = [(fr_c - 1, xc, yc) for (fr_c, _), (xc, yc, _) in cent_lookup.items()]
sc_h = ax_h.scatter(
    [p[1] for p in all_e_pts], [p[2] for p in all_e_pts],
    c=[p[0] for p in all_e_pts], cmap="viridis", vmin=0, vmax=31,
    s=11, alpha=0.90, edgecolors="none", zorder=3, rasterized=True
)
for (fr_c, _), (xc, yc, fate_c) in cent_lookup.items():
    if fr_c == 1:
        ax_h.scatter([xc], [yc], s=24, facecolor=store.fates_palette.get(fate_c, "#3B82F6"), edgecolor="#0F172A", lw=0.6, zorder=4)

ax_h.set_xlim(-465.0, 485.0)
ax_h.set_ylim(-300.0, 245.0)
leg_h = [
    Line2D([0], [0], marker="o", color="w", label="Founder state (t = 0, N = 64)", markerfacecolor="#F59E0B", markeredgecolor="#0F172A", markeredgewidth=0.6, markersize=5.5),
]
ax_h.legend(handles=leg_h, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.2)
ax_h.set_xlabel("Centered coordinate $\\mathrm{PC}_1(\\tilde{\\mathbf{P}})$")
ax_h.set_ylabel("Centered coordinate $\\mathrm{PC}_2(\\tilde{\\mathbf{P}})$")
style_panel(ax_h, grid=True)
add_panel_header(fig, 9.84, 3.68, "h", "Lineage tracks in centered PCA (t = 0–31)", W_FIG, H_FIG)

cb_h = fig.colorbar(sc_h, cax=cax_h)
cb_h.set_label("Time step $t$ (4.00–4.76 hpf)", fontsize=8.0)

# ==============================================================================
# EXPORT HIGH-RESOLUTION PNG (450 DPI) & VECTOR PDF
# ==============================================================================
print("Exporting 450 DPI PNG and publication vector PDF...")
for ext in ("png", "pdf"):
    out_p = FIG_DIR / f"figure1.{ext}"
    fig.savefig(out_p, dpi=450, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    print(f"Saved: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")
