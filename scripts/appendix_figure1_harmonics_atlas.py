#!/usr/bin/env python3
"""
Appendix 1-figure 1: Real spherical harmonics Y_l^m(theta, phi), scale-by-scale
reconstruction of an invaginating endoderm cell (l = 0 .. 8), and SO(3) invariance of S_l.

Generates figures/appendix_figure1.png and figures/appendix_figure1.pdf.
"""

import gc
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, Rectangle

warnings.filterwarnings("ignore")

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
# STANDARDIZED PAPER COLOR CHART & TYPOGRAPHY
# ==============================================================================
C_CRIMSON = "#E11D48"   # Endoderm / Positive (+) lobe / Original orientation
C_COBALT  = "#2563EB"   # Epidermis / Negative (-) lobe / Rotated orientation
C_TEAL    = "#0F766E"   # Notochord / Fidelity curve
C_AMBER   = "#D97706"   # Mid-cycle / Highlight
C_VIOLET  = "#7C3AED"   # Neural Plate
C_SLATE   = "#64748B"   # Secondary text
C_INK     = "#0F172A"   # Primary ink

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": C_INK,
    "axes.linewidth": 0.9,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Diverging colormap: Cobalt (-1) -> Crisp Pearl (0) -> Rose-Crimson (+1)
DIV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "cobalt_pearl_crimson",
    [(0.0, "#1D4ED8"), (0.25, "#60A5FA"), (0.50, "#F8FAFC"), (0.75, "#FB7185"), (1.0, "#BE123C")],
    N=256,
)


def real_ylm(l, m, th, ph):
    """Orthonormal real spherical harmonic Y_l^m(theta, phi)."""
    if m == 0:
        return np.real(sph_harm_y(l, 0, th, ph))
    elif m > 0:
        return np.sqrt(2.0) * ((-1) ** m) * np.real(sph_harm_y(l, m, th, ph))
    else:
        return np.sqrt(2.0) * ((-1) ** (-m)) * np.imag(sph_harm_y(l, -m, th, ph))


def create_geodesic_sphere(subdivisions=4):
    """Creates a clean unit geodesic icosphere (subdivisions=4 -> 2,562 vertices, 5,120 faces)."""
    phi_g = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  phi_g,  0], [ 1,  phi_g,  0], [-1, -phi_g,  0], [ 1, -phi_g,  0],
        [ 0, -1,  phi_g], [ 0,  1,  phi_g], [ 0, -1, -phi_g], [ 0,  1, -phi_g],
        [ phi_g,  0, -1], [ phi_g,  0,  1], [-phi_g,  0, -1], [-phi_g,  0,  1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    for _ in range(subdivisions):
        edge_mid = {}
        new_verts = list(verts)
        new_faces = []

        def midpoint(a, b):
            key = (a, b) if a < b else (b, a)
            if key not in edge_mid:
                m_pt = 0.5 * (new_verts[a] + new_verts[b])
                m_pt /= np.linalg.norm(m_pt)
                edge_mid[key] = len(new_verts)
                new_verts.append(m_pt)
            return edge_mid[key]

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([
                [a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca],
            ])
        verts = np.array(new_verts, dtype=np.float64)
        faces = np.array(new_faces, dtype=np.int32)

    # Ensure outward winding
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    cent = (v0 + v1 + v2) / 3.0
    flip = np.sum(cross * cent, axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return verts, faces


def render_mesh_rgba(verts, faces, vert_colors, R_view, max_r, px=220, ss=2, wire=False):
    """Renders a 3D mesh with smooth Phong shading + SSAO on a pure white studio background."""
    nf = len(faces)
    vv = (R_view @ verts.astype(np.float32).T).T[None, :, :]
    nv = compute_smooth_vertex_normals(vv, faces)
    col = vert_colors.astype(np.float32)[None, :, :]

    W_hi, H_hi = px * ss, px * ss
    sc_hi = (W_hi * 0.435) / max_r
    scr = np.empty_like(vv)
    scr[:, :, 0] = W_hi * 0.5 + vv[:, :, 0] * sc_hi
    scr[:, :, 1] = H_hi * 0.5 - vv[:, :, 1] * sc_hi
    scr[:, :, 2] = vv[:, :, 2] * sc_hi

    wf_flag = np.ones(nf, dtype=np.uint8) if wire else np.zeros(nf, dtype=np.uint8)
    z_b, n_b, c_b, id_b, ed_b, wf_b = rasterize_triangles_numba(
        scr[:, faces, :].reshape(nf, 3, 3),
        nv[:, faces, :].reshape(nf, 3, 3),
        col[:, faces, :].reshape(nf, 3, 3),
        np.zeros(nf, dtype=np.int32),
        wf_flag,
        H_hi, W_hi,
    )
    fg = shade_and_ssao_numba(
        z_b, n_b, c_b, id_b, ed_b, wf_b,
        z_scale=max_r * sc_hi, dark_bg=False,
        ssao_strength=0.34, furrow_strength=0.12 if wire else 0.0,
        wire_thickness=0.95 * ss if wire else 0.0,
    )
    bg_white = np.ones((H_hi, W_hi, 3), dtype=np.float32)
    comp = composite_with_drop_shadow(fg, bg_white, theme="light")
    out = np.asarray(Image.fromarray(comp).resize((px, px), Image.LANCZOS)).copy()
    return out


def compute_sh_full(verts_single, faces, lmax=8):
    """Exact volume-cancelled spherical harmonic expansion f_{lm} and invariants S_l."""
    v_c = verts_single - verts_single.mean(axis=0)
    v0, v1, v2 = v_c[faces[:, 0]], v_c[faces[:, 1]], v_c[faces[:, 2]]
    tri_a = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    dA = np.zeros(len(verts_single), dtype=np.float64)
    for k in range(3):
        np.add.at(dA, faces[:, k], tri_a / 3.0)
    A = float(np.sum(dA))
    vol = float(np.abs(np.sum(v0 * np.cross(v1, v2))) / 6.0)
    R_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    v_tilde = v_c / R_eq
    r_tilde = np.linalg.norm(v_tilde, axis=-1) + 1e-12
    th = np.arccos(np.clip(v_tilde[:, 2] / r_tilde, -1.0, 1.0))
    ph = np.mod(np.arctan2(v_tilde[:, 1], v_tilde[:, 0]), 2.0 * np.pi)
    w = (4.0 * np.pi / A) * dA

    f_dict = {}
    S_vec = np.zeros(lmax + 1, dtype=np.float64)
    band_fields = {}
    for l in range(lmax + 1):
        Y_l = np.array([real_ylm(l, m, th, ph) for m in range(-l, l + 1)])
        f_lm = (r_tilde * w) @ Y_l.T
        f_dict[l] = f_lm
        recon_l = f_lm @ Y_l
        band_fields[l] = recon_l
        S_vec[l] = float(np.sum((recon_l ** 2) * dA) / A)

    return v_tilde, r_tilde, th, ph, dA, A, f_dict, S_vec, band_fields


def main():
    print("Building supplementary spherical harmonics atlas...", flush=True)

    # ------------------------------------------------------------------
    # 1. High-res unit geodesic sphere for Panel a & Panel b top row
    # ------------------------------------------------------------------
    u_hi, f_hi = create_geodesic_sphere(subdivisions=4)
    th_hi = np.arccos(np.clip(u_hi[:, 2], -1.0, 1.0))
    ph_hi = np.mod(np.arctan2(u_hi[:, 1], u_hi[:, 0]), 2.0 * np.pi)
    R_basis_view = rotation_matrix_ypr(28.0, -20.0, 0.0).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Load iconic invaginating Endoderm bottle cell (Astec-Phmamm1, frame 80, cell 206)
    # ------------------------------------------------------------------
    store = StudioDataStore.get()
    faces_162 = store.faces.astype(np.int32).copy()
    fd_80 = store.load_frame(80)
    cids_80 = fd_80["cell_ids"].astype(int)
    idx_cell = int(np.where(cids_80 == 206)[0][0])
    v_raw = fd_80["verts"][idx_cell].astype(np.float64).copy()
    del fd_80
    store._frame_cache.clear()
    StudioDataStore._instance = None
    del store

    # Ensure outward winding on 162-vertex mesh
    vc_t = v_raw - v_raw.mean(axis=0)
    v0, v1, v2 = vc_t[faces_162[:, 0]], vc_t[faces_162[:, 1]], vc_t[faces_162[:, 2]]
    if np.sum(np.cross(v1 - v0, v2 - v0) * ((v0 + v1 + v2) / 3.0)) < 0:
        faces_162 = faces_162[:, [0, 2, 1]]
    # Align principal axis vertically so the bottle-cell elongation & wedging are unmistakable
    vc0 = v_raw - v_raw.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(vc0.T))
    # Sort ascending so evecs[:, 2] is longest axis -> map to Z (vertical)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    v_aligned = vc0 @ evecs

    v_tilde, r_tilde, th_c, ph_c, dA, A, f_orig, S_orig, band_c = compute_sh_full(v_aligned, faces_162, lmax=8)

    # Construct exact float64 3D SO(3) rotation (60 deg yaw, 42 deg pitch, -35 deg roll)
    def rot64(yaw_deg, pitch_deg, roll_deg):
        cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
        cr, sr = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        return Rz @ Ry @ Rx

    R_rot3d = rot64(60.0, 42.0, -35.0)
    v_rotated = v_aligned @ R_rot3d.T
    _, _, _, _, _, _, f_rot, S_rot, _ = compute_sh_full(v_rotated, faces_162, lmax=8)
    max_diff_S = float(np.max(np.abs(S_orig - S_rot)))
    print(f"Endoderm bottle cell (fr=80, cid=206): S0={S_orig[0]:.4f}, sqrt(S0)={np.sqrt(S_orig[0]):.4f}, max |Delta S_l| = {max_diff_S:.2e}")

    # Weighted least-squares harmonic projection with tiny Laplace-Beltrami smoothness
    # regularization so high-degree (l=6..8) interpolation between the 162 vertices never rings.
    # (At L_max=0, penalty is 0 so the WLS constant is identically <r_tilde>_A = sqrt(S_0)!)
    sw = np.sqrt(dA / A)
    Y_cols_162 = []
    Y_cols_hi = []
    deg_slices = []
    pen_diag = []
    c_ptr = 0
    for l in range(9):
        Y_l_162 = np.array([real_ylm(l, m, th_c, ph_c) for m in range(-l, l + 1)]).T  # (162, 2l+1)
        Y_l_hi  = np.array([real_ylm(l, m, th_hi, ph_hi) for m in range(-l, l + 1)]).T  # (N_hi, 2l+1)
        Y_cols_162.append(Y_l_162)
        Y_cols_hi.append(Y_l_hi)
        deg_slices.append((c_ptr, c_ptr + 2 * l + 1))
        pen_diag.extend([2.5e-5 * (l * (l + 1)) ** 2] * (2 * l + 1))
        c_ptr += 2 * l + 1

    Y_all_162 = np.hstack(Y_cols_162)
    Y_all_hi  = np.hstack(Y_cols_hi)
    pen_diag = np.array(pen_diag, dtype=np.float64)

    r_mean_A = float(np.sum(r_tilde * dA) / A)
    ss_tot = float(np.sum(((r_tilde - r_mean_A) ** 2) * dA) / A)
    cum_r2 = np.zeros(9)
    cum_hi_list = []
    band_hi = {}
    for l in range(9):
        n_cols_l = deg_slices[l][1]
        A_mat = Y_all_162[:, :n_cols_l] * sw[:, None]
        b_vec = r_tilde * sw
        AtA = A_mat.T @ A_mat + np.diag(pen_diag[:n_cols_l])
        coef_l = np.linalg.solve(AtA, A_mat.T @ b_vec)
        rec_162 = Y_all_162[:, :n_cols_l] @ coef_l
        ss_res = float(np.sum(((r_tilde - rec_162) ** 2) * dA) / A)
        cum_r2[l] = max(0.0, 1.0 - ss_res / ss_tot)
        rec_hi = Y_all_hi[:, :n_cols_l] @ coef_l
        cum_hi_list.append(rec_hi)
        band_hi[l] = rec_hi if l == 0 else (rec_hi - cum_hi_list[l - 1])
    print("Cumulative R^2 (l=0..8):", np.round(cum_r2, 4))

    # ------------------------------------------------------------------
    # 3. Build Figure Layout (12.6 x 11.4 in, 300 DPI)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(12.6, 11.4), dpi=300, facecolor="white")

    # Panel labels & section headers
    def add_panel_header(x, y, letter, title):
        fig.text(x, y, letter, fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")
        fig.text(x + 0.022, y - 0.002, title, fontsize=10.2, fontweight="bold", color=C_INK, va="top", ha="left")

    # ==================================================================
    # PANEL A: REAL SPHERICAL HARMONIC BASIS PYRAMID (l = 0..4, 25 modes)
    # ==================================================================
    add_panel_header(
        0.020, 0.985, "a",
        r"Real spherical harmonic basis modes $Y_l^m(\theta, \varphi)$ for degrees $l = 0\text{–}4$ (radial perturbations $r = 1 + \alpha Y_l^m$)"
    )

    row_meta = [
        (0, "Monopole",     "mean radius"),
        (1, "Dipole",       "polar asymmetry"),
        (2, "Quadrupole",   "elongation / flattening"),
        (3, "Octupole",     "wedging / pear-like"),
        (4, "Hexadecapole", "4-fold / coarse faceting"),
    ]

    # Pyramid geometry: 5 rows, up to 9 columns across x = [0.195, 0.985]
    x_left_pyr = 0.200
    x_right_pyr = 0.980
    col_step = (x_right_pyr - x_left_pyr) / 9.0
    x_center_pyr = 0.5 * (x_left_pyr + x_right_pyr)
    cell_w = col_step * 0.94
    cell_h = 0.080
    y_top_row0 = 0.878
    row_step = 0.089

    for l, name, geom_desc in row_meta:
        y0 = y_top_row0 - l * row_step
        # Left descriptive label
        fig.text(
            0.032, y0 + cell_h * 0.58,
            f"$l = {l}$  ({2*l+1} {'mode' if l==0 else 'modes'})",
            fontsize=8.6, fontweight="bold", color=C_INK, va="center", ha="left",
        )
        fig.text(
            0.032, y0 + cell_h * 0.27,
            f"{name}: {geom_desc}",
            fontsize=7.6, color=C_SLATE, va="center", ha="left",
        )
        # Subtle horizontal guide line
        if l < 4:
            line_y = y0 - 0.008
            fig.lines.append(plt.Line2D(
                [0.030, 0.982], [line_y, line_y],
                transform=fig.transFigure, color="#E2E8F0", lw=0.7, zorder=0
            ))

        for m in range(-l, l + 1):
            Y_val = real_ylm(l, m, th_hi, ph_hi)
            if l == 0:
                v_mode = u_hi.copy()
                c_mode = np.tile(np.array(mcolors.to_rgb(C_CRIMSON), dtype=np.float32), (len(u_hi), 1))
                max_r_m = 1.48
            else:
                ymax = float(np.max(np.abs(Y_val))) + 1e-12
                y_norm = Y_val / ymax
                r_mod = 1.0 + 0.42 * y_norm
                v_mode = u_hi * r_mod[:, None]
                c_mode = DIV_CMAP(0.5 + 0.5 * y_norm)[:, :3].astype(np.float32)
                max_r_m = 1.48

            img_m = render_mesh_rgba(v_mode, f_hi, c_mode, R_basis_view, max_r=max_r_m, px=210, ss=2, wire=False)
            x0 = x_center_pyr + (m - 0.5) * col_step
            ax_m = fig.add_axes([x0, y0 + 0.010, cell_w, cell_h * 0.92])
            ax_m.imshow(img_m)
            ax_m.axis("off")
            ax_m.text(
                0.5, -0.06, f"$m = {m:+d}$" if m != 0 else "$m = 0$",
                transform=ax_m.transAxes, fontsize=7.0, color=C_SLATE,
                ha="center", va="top",
            )

    # Compact colorbar for Panel a (top right empty corner of pyramid)
    ax_cb = fig.add_axes([0.785, 0.925, 0.175, 0.013])
    grad = np.linspace(-1, 1, 256)[None, :]
    ax_cb.imshow(grad, aspect="auto", cmap=DIV_CMAP, extent=[-1, 1, 0, 1])
    ax_cb.set_yticks([])
    ax_cb.set_xticks([-1, 0, 1])
    ax_cb.set_xticklabels([r"$-1$ (inward)", "0 (nodal)", r"$+1$ (outward)"], fontsize=7.0)
    ax_cb.set_title(r"Normalized mode sign $Y_l^m / \max|Y_l^m|$", fontsize=7.4, fontweight="bold", pad=4)

    # ==================================================================
    # PANEL B: BAND-BY-BAND DECOMPOSITION OF REAL ENDODERM BOTTLE CELL
    # ==================================================================
    add_panel_header(
        0.020, 0.495, "b",
        rf"Band-by-band spectral decomposition of an invaginating Endoderm bottle cell (frame 80, cell 206; $S_0 = {S_orig[0]:.3f},\;\sqrt{{S_0}} = {np.sqrt(S_orig[0]):.3f}$)"
    )

    R_cell_view = rotation_matrix_ypr(22.0, -14.0, 0.0).astype(np.float32)

    # Unit directions of the 162-vertex mesh
    u_162 = v_tilde / (r_tilde[:, None] + 1e-12)
    max_r_cell = float(np.max(r_tilde)) * 1.10

    x_b_left = 0.095
    x_b_right = 0.982
    n_cols_b = 10
    col_w_b = (x_b_right - x_b_left) / n_cols_b
    im_w_b = col_w_b * 0.92
    im_h_b = 0.084
    y_row_band = 0.378
    y_row_cum  = 0.278

    # Row labels on the left of Panel b
    fig.text(0.025, y_row_band + im_h_b * 0.56, "Band\n" + r"$\delta\tilde{r}_l(\theta,\varphi)$",
             fontsize=8.0, fontweight="bold", color=C_INK, va="center", ha="left")
    fig.text(0.025, y_row_band + im_h_b * 0.14, "(on unit sphere)",
             fontsize=6.8, color=C_SLATE, va="center", ha="left")

    fig.text(0.025, y_row_cum + im_h_b * 0.56, "Cumulative\n" + r"$\tilde{r}_{\leq L_{\max}}$",
             fontsize=8.0, fontweight="bold", color=C_INK, va="center", ha="left")
    fig.text(0.025, y_row_cum + im_h_b * 0.14, "(reconstructed)",
             fontsize=6.8, color=C_SLATE, va="center", ha="left")

    cum_field_hi = np.zeros(len(u_hi), dtype=np.float64)
    for idx_col in range(n_cols_b):
        x0 = x_b_left + idx_col * col_w_b

        if idx_col < 9:
            l = idx_col
            # Row 1: individual band mapped on unit sphere
            fld = band_hi[l]
            if l == 0:
                c_band = np.tile(np.array(mcolors.to_rgb(C_CRIMSON), dtype=np.float32), (len(u_hi), 1))
            else:
                bmax = float(np.max(np.abs(fld))) + 1e-12
                c_band = DIV_CMAP(0.5 + 0.5 * (fld / bmax))[:, :3].astype(np.float32)
            img_band = render_mesh_rgba(u_hi, f_hi, c_band, R_cell_view, max_r=1.18, px=200, ss=2, wire=False)

            ax_r1 = fig.add_axes([x0, y_row_band, im_w_b, im_h_b])
            ax_r1.imshow(img_band)
            ax_r1.axis("off")
            ax_r1.set_title(f"$l = {l}$", fontsize=8.0, fontweight="bold", color=C_INK, pad=2)

            # Row 2: cumulative reconstruction
            cum_field_hi = cum_field_hi + fld
            r_rec_hi = np.clip(cum_field_hi, 0.18, None)
            v_rec_hi = u_hi * r_rec_hi[:, None]
            # Color gradient from cool cobalt-teal (l=0) -> warm rose-crimson (l=8)
            col_hex = C_CRIMSON if l >= 6 else (C_AMBER if l >= 3 else C_COBALT)
            c_rec = np.tile(np.array(mcolors.to_rgb(col_hex), dtype=np.float32), (len(u_hi), 1))
            img_rec = render_mesh_rgba(v_rec_hi, f_hi, c_rec, R_cell_view, max_r=max_r_cell, px=220, ss=2, wire=False)

            ax_r2 = fig.add_axes([x0, y_row_cum, im_w_b, im_h_b])
            ax_r2.imshow(img_rec)
            ax_r2.axis("off")

            # At L_max = 0, overlay dashed circle showing exact unit equivolumetric sphere (r = 1.00)
            if l == 0:
                px_r_unit = (220 * 0.435) * (1.0 / max_r_cell)
                circ = Circle((110, 110), px_r_unit, fill=False, edgecolor="#FFFFFF", lw=1.2, ls="--", zorder=5)
                ax_r2.add_patch(circ)
                ax_r2.text(
                    0.5, 0.97, r"$r = 1$ (dashed)", transform=ax_r2.transAxes,
                    fontsize=5.8, color=C_INK, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", alpha=0.88, lw=0.5),
                )

            sub_lbl = f"$S_{l} = {S_orig[l]:.3f}$\n$R^2 = {100*cum_r2[l]:.1f}\\%$" if l > 0 else f"$S_0 = {S_orig[0]:.3f}$\n($\\sqrt{{S_0}}={np.sqrt(S_orig[0]):.2f}$)"
            ax_r2.text(0.5, -0.04, sub_lbl, transform=ax_r2.transAxes,
                       fontsize=6.5, color=C_SLATE, ha="center", va="top")
        else:
            # Column 10: Total radial deviation (r_tilde - 1) on sphere (top) & exact 162-vertex mesh (bottom)
            dev_tot = cum_field_hi - 1.0
            dmax = float(np.max(np.abs(dev_tot))) + 1e-12
            c_tot = DIV_CMAP(0.5 + 0.5 * (dev_tot / dmax))[:, :3].astype(np.float32)
            img_tot = render_mesh_rgba(u_hi, f_hi, c_tot, R_cell_view, max_r=1.18, px=200, ss=2, wire=False)
            ax_r1 = fig.add_axes([x0, y_row_band, im_w_b, im_h_b])
            ax_r1.imshow(img_tot)
            ax_r1.axis("off")
            ax_r1.set_title(r"$\tilde{r} - 1$", fontsize=8.0, fontweight="bold", color=C_CRIMSON, pad=2)

            c_full = np.tile(np.array(mcolors.to_rgb(C_CRIMSON), dtype=np.float32), (len(v_tilde), 1))
            img_full = render_mesh_rgba(v_tilde, faces_162, c_full, R_cell_view, max_r=max_r_cell, px=220, ss=2, wire=True)
            ax_r2 = fig.add_axes([x0, y_row_cum, im_w_b, im_h_b])
            ax_r2.imshow(img_full)
            ax_r2.axis("off")
            ax_r2.text(0.5, -0.04, "Exact 162-v\nmesh (100%)", transform=ax_r2.transAxes,
                       fontsize=6.5, fontweight="bold", color=C_CRIMSON, ha="center", va="top")

    # ==================================================================
    # PANEL C (LEFT): ORIENTATION-DEPENDENT |f_{lm}|^2 MIXING UNDER SO(3)
    # ==================================================================
    add_panel_header(
        0.020, 0.225, "c",
        r"3D rotation mixes azimuthal coefficients $|f_{lm}|^2$ within each degree $l$"
    )
    ax_c = fig.add_axes([0.062, 0.052, 0.485, 0.140])

    # Flatten l = 1..6 (48 coefficients) so bars are super crisp and readable (l=0 is constant)
    idx_x = []
    val_orig = []
    val_rot = []
    deg_spans = []
    pos = 0
    for l in range(1, 7):
        start_p = pos
        for m_idx in range(2 * l + 1):
            idx_x.append(pos)
            val_orig.append(f_orig[l][m_idx] ** 2)
            val_rot.append(f_rot[l][m_idx] ** 2)
            pos += 1
        deg_spans.append((l, start_p, pos - 1))
        pos += 0.9  # gap between degrees

    idx_x = np.array(idx_x)
    val_orig = np.array(val_orig)
    val_rot = np.array(val_rot)

    # Shaded alternating degree blocks
    for i_s, (l, s0, s1) in enumerate(deg_spans):
        if i_s % 2 == 0:
            ax_c.axvspan(s0 - 0.55, s1 + 0.55, color="#F1F5F9", zorder=0)
        ax_c.text(0.5 * (s0 + s1), 1.03, f"$l = {l}$", transform=ax_c.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_SLATE)

    w_bar = 0.38
    ax_c.bar(idx_x - w_bar / 2, val_orig, width=w_bar, color=C_CRIMSON, alpha=0.88, label="Original orientation", zorder=3)
    ax_c.bar(idx_x + w_bar / 2, val_rot,  width=w_bar, color=C_COBALT,  alpha=0.85, label=r"3D rotated ($60^\circ, 42^\circ, -35^\circ$)", zorder=3)

    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-6, 1.8)
    ax_c.set_xlim(-0.8, pos - 0.1)
    ax_c.set_xticks([])
    ax_c.set_xlabel(r"Harmonic coefficients $(l, m)$ grouped by degree ($l = 1 \dots 6$, $m = -l \dots +l$)", fontsize=8.0, labelpad=4)
    ax_c.set_ylabel(r"Coefficient power $|f_{lm}|^2$", fontsize=8.0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="y", ls=":", lw=0.5, color="#CBD5E1", zorder=1)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4, loc="upper right")

    # ==================================================================
    # PANEL D (RIGHT): ROTATION-INVARIANT S_l & CUMULATIVE FIDELITY R^2
    # ==================================================================
    add_panel_header(
        0.575, 0.225, "d",
        r"Contracted $S_l$ is $\mathrm{SO}(3)$-invariant & converges by $L_{\max}^* = 8$"
    )
    ax_d = fig.add_axes([0.625, 0.052, 0.305, 0.140])

    ls = np.arange(9)
    ax_d.bar(ls - 0.17, S_orig, width=0.34, color=C_CRIMSON, alpha=0.88, label="Original $S_l$", zorder=3)
    ax_d.bar(ls + 0.17, S_rot,  width=0.34, color=C_COBALT,  alpha=0.85, label="Rotated $S_l$", zorder=3)
    ax_d.set_yscale("log")
    ax_d.set_ylim(2e-5, 12.0)
    ax_d.set_xticks(ls)
    ax_d.set_xticklabels([f"$l={l}$" for l in ls], fontsize=7.2)
    ax_d.set_xlabel(r"Spherical harmonic degree $l$", fontsize=8.0, labelpad=4)
    ax_d.set_ylabel(r"Band energy $S_l$ (log scale)", fontsize=8.0, color=C_INK)
    ax_d.spines["top"].set_visible(False)
    ax_d.grid(axis="y", ls=":", lw=0.5, color="#CBD5E1", zorder=1)

    ax_d2 = ax_d.twinx()
    ax_d2.plot(ls, 100.0 * cum_r2, "-o", color=C_TEAL, lw=1.8, ms=4.5, label=r"Cum. $R^2$ (%)", zorder=5)
    ax_d2.set_ylim(-5, 114)
    ax_d2.set_ylabel(r"Cumulative surface $R^2$ (%)", fontsize=7.8, color=C_TEAL)
    ax_d2.tick_params(axis="y", colors=C_TEAL, labelsize=7.4)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color(C_TEAL)

    ax_d.text(
        0.54, 0.96,
        rf"$\max_l |\Delta S_l| = {max_diff_S:.1e}$",
        transform=ax_d.transAxes, fontsize=7.0, fontweight="bold", color=C_INK,
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                fontsize=6.6, loc="lower right", ncol=1)

    # Save PNG and PDF
    out_png = FIG_DIR / "appendix_figure1.png"
    out_pdf = FIG_DIR / "appendix_figure1.pdf"
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, dpi=300, facecolor="white")
    plt.close(fig)
    gc.collect()
    print(f"Saved: {out_png} and {out_pdf}", flush=True)


if __name__ == "__main__":
    main()
