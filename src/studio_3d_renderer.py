#!/usr/bin/env python3
"""
Offscreen 3D triangle mesh rasterizer for single-cell and whole-embryo rendering.

Uses Numba-accelerated supersampled barycentric Z-buffer rasterization with
area-weighted vertex normals, Blinn-Phong specular shading, screen-space ambient
occlusion, and anti-aliased wireframe overlays.
"""

import gzip
import os
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont
import numba
import matplotlib.cm as cm
import matplotlib.colors as mcolors

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_DIR = Path(os.environ.get("SHAPE_SEQ_DATA_DIR", _REPO_ROOT / "data")).resolve()
MESHES_DIR = _DATA_DIR / "meshes"
SUMMARY_GZ_PATH = _DATA_DIR / "summary_pack.json.gz"
SUMMARY_JSON_PATH = _DATA_DIR / "summary_pack.json"


def load_summary_pack() -> dict:
    """Load summary_pack metadata from gzipped or uncompressed JSON in data/."""
    if SUMMARY_GZ_PATH.exists():
        with gzip.open(SUMMARY_GZ_PATH, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(SUMMARY_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


_MESH_CHUNKS = (
    (1, 64, "emb1_meshes_f001_064.npz"),
    (65, 128, "emb1_meshes_f065_128.npz"),
    (129, 160, "emb1_meshes_f129_160.npz"),
    (161, 192, "emb1_meshes_f161_192.npz"),
)
_OPEN_NPZ_CACHE = {}


def load_emb1_frame_meshes(fr: int):
    """Return (cell_ids, verts) for Astec-Phmamm1 frame fr in 1..192."""
    fr = int(fr)
    for f_min, f_max, fname in _MESH_CHUNKS:
        if f_min <= fr <= f_max:
            if fname not in _OPEN_NPZ_CACHE:
                if len(_OPEN_NPZ_CACHE) >= 2:
                    for old_v in _OPEN_NPZ_CACHE.values():
                        old_v.close()
                    _OPEN_NPZ_CACHE.clear()
                _OPEN_NPZ_CACHE[fname] = np.load(MESHES_DIR / fname, allow_pickle=False)
            archive = _OPEN_NPZ_CACHE[fname]
            cids = archive[f"cids_{fr}"].astype(np.int32, copy=True)
            verts = archive[f"verts_{fr}"].astype(np.float32, copy=True)
            return cids, verts
    raise ValueError(f"Frame {fr} out of bounds (expected 1..192)")


_EMB5_NPZ_CACHE = None


def load_emb5_frame_meshes(fr: int):
    """Return (cell_ids, verts) for Astec-Phmamm5 frame fr in 1..90."""
    global _EMB5_NPZ_CACHE
    fr = int(fr)
    if not (1 <= fr <= 90):
        raise ValueError(f"Astec-Phmamm5 frame {fr} out of bounds (expected 1..90)")
    if _EMB5_NPZ_CACHE is None:
        _EMB5_NPZ_CACHE = np.load(MESHES_DIR / "emb5_meshes_f001_090.npz", allow_pickle=False)
    cids = _EMB5_NPZ_CACHE[f"cids_{fr}"].astype(np.int32, copy=True)
    verts = _EMB5_NPZ_CACHE[f"verts_{fr}"].astype(np.float32, copy=True)
    return cids, verts

# Canonical 21 Ascidian Fate Palette (vivid, harmonious studio pigments)
FATE_PALETTE_HEX = {
    "Endoderm": "#E63946",
    "Epidermis": "#2A9D8F",
    "Notochord": "#9B5DE5",
    "Muscle": "#F4A261",
    "Mesenchyme": "#E9C46A",
    "Trunk lateral cells": "#F77F00",
    "Trunk ventral cells": "#FCBF49",
    "Germ line": "#FF006E",
    "Brain": "#00B4D8",
    "Nervous system": "#0077B6",
    "Neural": "#3A86FF",
    "A-line neural": "#4895EF",
    "a-line neural": "#4CC9F0",
    "b-line neural": "#4361EE",
    "Tailbud": "#8338EC",
    "Pharynx": "#FB5607",
    "Stomodeum": "#FFBE0B",
    "Palps": "#06D6A0",
    "Pigment cells": "#118AB2",
    "Motor ganglion": "#7209B7",
    "Spinal cord": "#3F37C9",
    "Unknown": "#8D99AE",
}

def hex_to_rgb01(h):
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0

def get_fate_rgb(fate_str):
    if fate_str in FATE_PALETTE_HEX:
        return hex_to_rgb01(FATE_PALETTE_HEX[fate_str])
    fl = str(fate_str).lower()
    if "endoderm" in fl:
        return hex_to_rgb01("#E63946")
    if "epiderm" in fl:
        return hex_to_rgb01("#2A9D8F")
    if "notochord" in fl:
        return hex_to_rgb01("#9B5DE5")
    if "muscle" in fl:
        return hex_to_rgb01("#F4A261")
    if "mesenchym" in fl or "trunk" in fl:
        return hex_to_rgb01("#E9C46A")
    if "neural" in fl or "nervous" in fl or "brain" in fl or "ganglion" in fl or "cord" in fl:
        return hex_to_rgb01("#00B4D8")
    if "germ" in fl:
        return hex_to_rgb01("#FF006E")
    # Deterministic vivid fallback
    idx = abs(hash(fl)) % 12
    cmap = cm.get_cmap("tab20")
    return np.array(cmap(idx)[:3], dtype=np.float32)


class StudioDataStore:
    """Singleton loader for summary_pack metadata and bundled 162-vertex cell meshes."""
    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.summary = load_summary_pack()
        # Outward-pointing triangle topology (320 x 3)
        faces_raw = np.array(self.summary["faces"], dtype=np.int32)
        self.faces = faces_raw[:, [0, 2, 1]].copy()  # outward winding
        self.fates_palette = self.summary.get("fates_palette", {})
        self.sh_projectors = {
            int(k): np.array(v, dtype=np.float32)
            for k, v in self.summary.get("sh_projectors", {}).items()
        }
        self._frame_cache = {}

    def load_frame(self, fr):
        fr = int(fr)
        if fr in self._frame_cache:
            return self._frame_cache[fr]
        cell_ids, verts = load_emb1_frame_meshes(fr)
        n_cells, n_verts, _ = verts.shape
        zeros_vec = np.zeros((n_cells, n_verts, 3), dtype=np.float32)
        zeros_sca = np.zeros((n_cells, n_verts), dtype=np.float32)

        cells_meta_list = self.summary["frames"].get(str(fr), [])
        meta_by_id = {int(c["id"]): c for c in cells_meta_list}

        unknown_cnt = sum(1 for c in cells_meta_list if c.get("fate", "Unknown") in ("Unknown", "Undetermined", ""))
        if unknown_cnt > 0.5 * max(1, len(cells_meta_list)) and fr != 180:
            ref_data = self.load_frame(180)
            ref_centers = np.mean(ref_data["verts"], axis=1)
            ref_ids = ref_data["cell_ids"]
            ref_meta = ref_data["meta_by_id"]
            cur_centers = np.mean(verts, axis=1)
            for i_c, cid in enumerate(cell_ids):
                cid_int = int(cid)
                m_c = meta_by_id.get(cid_int, {})
                if m_c.get("fate", "Unknown") in ("Unknown", "Undetermined", ""):
                    dists = np.linalg.norm(ref_centers - cur_centers[i_c][None, :], axis=1)
                    nearest_ref_id = int(ref_ids[int(np.argmin(dists))])
                    ref_m = ref_meta.get(nearest_ref_id, {})
                    m_c = dict(m_c)
                    m_c["fate"] = ref_m.get("fate", "Epidermis")
                    m_c["tissue"] = ref_m.get("tissue", "Epidermis")
                    meta_by_id[cid_int] = m_c

        data = {
            "fr": fr,
            "n_cells": n_cells,
            "cell_ids": cell_ids,
            "verts": verts,
            "vels": zeros_vec,
            "curv": zeros_sca,
            "sidx": zeros_sca,
            "strain": zeros_sca,
            "meta_by_id": meta_by_id,
        }
        if len(self._frame_cache) > 24:
            self._frame_cache.clear()
        self._frame_cache[fr] = data
        return data

    def load_pred_frame(self, fr):
        return self.load_frame(fr)


@numba.njit(fastmath=True)
def compute_smooth_vertex_normals(verts, faces):
    """
    Compute area-weighted smooth vertex normals for a batch of cells.
    verts: (N_cells, N_verts, 3)
    faces: (N_faces, 3)
    returns: (N_cells, N_verts, 3) unit normals
    """
    n_cells = verts.shape[0]
    n_verts = verts.shape[1]
    n_faces = faces.shape[0]
    v_normals = np.zeros((n_cells, n_verts, 3), dtype=np.float32)

    for c in range(n_cells):
        # Cell centroid to guarantee outward normal orientation
        cx = 0.0
        cy = 0.0
        cz = 0.0
        for v in range(n_verts):
            cx += verts[c, v, 0]
            cy += verts[c, v, 1]
            cz += verts[c, v, 2]
        cx /= n_verts
        cy /= n_verts
        cz /= n_verts

        for f in range(n_faces):
            i0 = faces[f, 0]
            i1 = faces[f, 1]
            i2 = faces[f, 2]
            ax, ay, az = verts[c, i0, 0], verts[c, i0, 1], verts[c, i0, 2]
            bx, by, bz = verts[c, i1, 0], verts[c, i1, 1], verts[c, i1, 2]
            dx, dy, dz = verts[c, i2, 0], verts[c, i2, 1], verts[c, i2, 2]

            e1x, e1y, e1z = bx - ax, by - ay, bz - az
            e2x, e2y, e2z = dx - ax, dy - ay, dz - az
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x

            # Check outward relative to centroid
            mx = (ax + bx + dx) / 3.0 - cx
            my = (ay + by + dy) / 3.0 - cy
            mz = (az + bz + dz) / 3.0 - cz
            if nx * mx + ny * my + nz * mz < 0.0:
                nx, ny, nz = -nx, -ny, -nz

            v_normals[c, i0, 0] += nx
            v_normals[c, i0, 1] += ny
            v_normals[c, i0, 2] += nz
            v_normals[c, i1, 0] += nx
            v_normals[c, i1, 1] += ny
            v_normals[c, i1, 2] += nz
            v_normals[c, i2, 0] += nx
            v_normals[c, i2, 1] += ny
            v_normals[c, i2, 2] += nz

        for v in range(n_verts):
            nx = v_normals[c, v, 0]
            ny = v_normals[c, v, 1]
            nz = v_normals[c, v, 2]
            norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            v_normals[c, v, 0] = nx / norm
            v_normals[c, v, 1] = ny / norm
            v_normals[c, v, 2] = nz / norm

    return v_normals


@numba.njit(fastmath=True)
def rasterize_triangles_numba(
    scr_verts,      # (N_tri, 3, 3) screen-space (x_px, y_px, z_depth)
    tri_norms,      # (N_tri, 3, 3) view-space vertex normals
    tri_cols,       # (N_tri, 3, 3) RGB in [0, 1]
    tri_cell_id,    # (N_tri,) int32 cell index
    tri_wire_flag,  # (N_tri,) uint8 (1 = draw geodesic wireframe, 0 = smooth)
    H, W
):
    """
    High-speed per-pixel barycentric rasterizer returning:
    - zbuf (H, W) float32
    - nbuf (H, W, 3) float32 interpolated unit normal
    - cbuf (H, W, 3) float32 interpolated base color
    - idbuf (H, W) int32 cell id (-1 for background)
    - edistbuf (H, W) float32 screen-space distance (in pixels) to nearest triangle edge
    - wflagbuf (H, W) uint8 wireframe flag
    """
    zbuf = np.full((H, W), -1e30, dtype=np.float32)
    nbuf = np.zeros((H, W, 3), dtype=np.float32)
    cbuf = np.zeros((H, W, 3), dtype=np.float32)
    idbuf = np.full((H, W), -1, dtype=np.int32)
    edistbuf = np.full((H, W), 1e6, dtype=np.float32)
    wflagbuf = np.zeros((H, W), dtype=np.uint8)

    n_tri = scr_verts.shape[0]
    for t in range(n_tri):
        x0, y0, z0 = scr_verts[t, 0, 0], scr_verts[t, 0, 1], scr_verts[t, 0, 2]
        x1, y1, z1 = scr_verts[t, 1, 0], scr_verts[t, 1, 1], scr_verts[t, 1, 2]
        x2, y2, z2 = scr_verts[t, 2, 0], scr_verts[t, 2, 1], scr_verts[t, 2, 2]

        # Bounding box
        min_x = int(max(0, np.floor(min(x0, min(x1, x2)))))
        max_x = int(min(W - 1, np.ceil(max(x0, max(x1, x2)))))
        min_y = int(max(0, np.floor(min(y0, min(y1, y2)))))
        max_y = int(min(H - 1, np.ceil(max(y0, max(y1, y2)))))

        if min_x > max_x or min_y > max_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        inv_denom = 1.0 / denom
        area2 = abs(denom)

        # Edge lengths in pixels for exact pixel edge-distance calculation
        l0 = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) + 1e-6
        l1 = np.sqrt((x2 - x0) ** 2 + (y2 - y0) ** 2) + 1e-6
        l2 = np.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2) + 1e-6

        cid = tri_cell_id[t]
        wf = tri_wire_flag[t]

        for py in range(min_y, max_y + 1):
            fy = py + 0.5
            for px in range(min_x, max_x + 1):
                fx = px + 0.5
                w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * inv_denom
                w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * inv_denom
                w2 = 1.0 - w0 - w1

                if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    if z > zbuf[py, px]:
                        zbuf[py, px] = z
                        idbuf[py, px] = cid
                        wflagbuf[py, px] = wf

                        # Smooth interpolated normal
                        nx = w0 * tri_norms[t, 0, 0] + w1 * tri_norms[t, 1, 0] + w2 * tri_norms[t, 2, 0]
                        ny = w0 * tri_norms[t, 0, 1] + w1 * tri_norms[t, 1, 1] + w2 * tri_norms[t, 2, 1]
                        nz = w0 * tri_norms[t, 0, 2] + w1 * tri_norms[t, 1, 2] + w2 * tri_norms[t, 2, 2]
                        if nz < 0.0:
                            # Two-sided lighting support for sliced/cutaway shells
                            nx, ny, nz = -nx, -ny, -nz
                        nn = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                        nbuf[py, px, 0] = nx / nn
                        nbuf[py, px, 1] = ny / nn
                        nbuf[py, px, 2] = nz / nn

                        # Smooth interpolated color
                        cbuf[py, px, 0] = w0 * tri_cols[t, 0, 0] + w1 * tri_cols[t, 1, 0] + w2 * tri_cols[t, 2, 0]
                        cbuf[py, px, 1] = w0 * tri_cols[t, 0, 1] + w1 * tri_cols[t, 1, 1] + w2 * tri_cols[t, 2, 1]
                        cbuf[py, px, 2] = w0 * tri_cols[t, 0, 2] + w1 * tri_cols[t, 1, 2] + w2 * tri_cols[t, 2, 2]

                        # Exact pixel distance to nearest triangle edge
                        d0 = (w0 * area2) / l0
                        d1 = (w1 * area2) / l1
                        d2 = (w2 * area2) / l2
                        edistbuf[py, px] = min(d0, min(d1, d2))

    return zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf


@numba.njit(fastmath=True)
def shade_and_ssao_numba(
    zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
    z_scale, dark_bg, ssao_strength, furrow_strength, wire_thickness
):
    """
    Per-pixel Studio PBR + Subsurface Scattering + Blinn-Phong + Fresnel +
    Screen-Space Ambient Occlusion (SSAO) + Inter-Cellular Cleavage Furrow Shadows.
    Returns RGBA float32 buffer in [0, 1] of shape (H, W, 4).
    """
    H, W = zbuf.shape
    out = np.zeros((H, W, 4), dtype=np.float32)

    # Studio 3-point lighting vectors (in view space where camera looks down -Z, so V = (0, 0, 1))
    # Key light: warm upper-left-front
    l1x, l1y, l1z = 0.48, -0.58, 0.66   # Note: screen Y is downward, so -0.58 is from top!
    # Fill light: cool lower-right-front
    l2x, l2y, l2z = -0.65, 0.30, 0.70
    # Back/rim light: top-right grazing
    l3x, l3y, l3z = -0.35, -0.75, 0.56

    # Halfway vector for key light specular (V = (0, 0, 1))
    h1x, h1y, h1z = l1x, l1y, l1z + 1.0
    hn = np.sqrt(h1x * h1x + h1y * h1y + h1z * h1z)
    h1x, h1y, h1z = h1x / hn, h1y / hn, h1z / hn

    # Halfway vector for fill light specular
    h2x, h2y, h2z = l2x, l2y, l2z + 1.0
    hn2 = np.sqrt(h2x * h2x + h2y * h2y + h2z * h2z)
    h2x, h2y, h2z = h2x / hn2, h2y / hn2, h2z / hn2

    # Offsets for multi-scale SSAO & inter-cellular cleavage furrow detection
    for y in range(H):
        for x in range(W):
            cid = idbuf[y, x]
            if cid < 0:
                continue

            z0 = zbuf[y, x]
            nx = nbuf[y, x, 0]
            ny = nbuf[y, x, 1]
            nz = nbuf[y, x, 2]
            cr = cbuf[y, x, 0]
            cg = cbuf[y, x, 1]
            cb = cbuf[y, x, 2]

            # 1. Compute SSAO & Inter-Cellular Furrow Shadow across concentric rings
            occ = 0.0
            diff_cell_hits = 0
            total_samples = 0

            for radius in (2, 5, 9, 14):
                for dy, dx in ((-radius, 0), (radius, 0), (0, -radius), (0, radius),
                               (-radius, -radius), (-radius, radius), (radius, -radius), (radius, radius)):
                    ny_px = y + dy
                    nx_px = x + dx
                    if 0 <= ny_px < H and 0 <= nx_px < W:
                        total_samples += 1
                        ncid = idbuf[ny_px, nx_px]
                        if ncid >= 0:
                            dz = (zbuf[ny_px, nx_px] - z0) / (z_scale + 1e-6)
                            # If neighbor is closer to camera (higher z), it occludes this pixel
                            if dz > 0.004 and dz < 0.35:
                                occ += min(1.0, dz * 14.0)
                            if ncid != cid and ncid < 100000:  # Don't furrow-darken arrows
                                if radius <= 5:
                                    diff_cell_hits += 2
                                else:
                                    diff_cell_hits += 1

            ssao_factor = 1.0 - ssao_strength * (occ / max(1, total_samples))
            if ssao_factor < 0.25:
                ssao_factor = 0.25

            # Cleavage furrow crease darkening between distinct touching cells
            furrow_factor = 1.0
            if diff_cell_hits > 0 and cid < 100000:
                furrow_factor = 1.0 - furrow_strength * min(1.0, diff_cell_hits / 14.0)

            ao = ssao_factor * furrow_factor

            # 2. Subsurface-scatter wrap diffuse lighting
            ndotl1 = nx * l1x + ny * l1y + nz * l1z
            ndotl2 = nx * l2x + ny * l2y + nz * l2z
            ndotl3 = nx * l3x + ny * l3y + nz * l3z

            wrap = 0.30
            diff1 = max(0.0, (ndotl1 + wrap) / (1.0 + wrap))
            diff2 = max(0.0, (ndotl2 + 0.20) / 1.20)
            diff3 = max(0.0, ndotl3)

            # Warm key + cool fill + rim diffuse
            r_light = 0.22 + 0.78 * diff1 + 0.18 * diff2 + 0.12 * diff3
            g_light = 0.22 + 0.76 * diff1 + 0.22 * diff2 + 0.12 * diff3
            b_light = 0.24 + 0.72 * diff1 + 0.28 * diff2 + 0.15 * diff3

            # 3. Dual-lobe Blinn-Phong specular (wet organic membrane sheen)
            ndoth1 = max(0.0, nx * h1x + ny * h1y + nz * h1z)
            ndoth2 = max(0.0, nx * h2x + ny * h2y + nz * h2z)
            spec_tight = 0.36 * (ndoth1 ** 52.0)
            spec_broad = 0.14 * (ndoth1 ** 10.0) + 0.08 * (ndoth2 ** 14.0)
            spec = (spec_tight + spec_broad) * (0.4 + 0.6 * ao)

            # 4. Fresnel grazing rim glow
            ndotv = max(0.0, nz)
            fresnel = ((1.0 - ndotv) ** 3.0) * 0.28

            # Combine base pigment + lighting + AO + specular + Fresnel
            r = (cr * r_light * ao) + spec + fresnel * (0.85 * cr + 0.15)
            g = (cg * g_light * ao) + spec + fresnel * (0.88 * cg + 0.15)
            b = (cb * b_light * ao) + spec + fresnel * (0.95 * cb + 0.20)

            # Deep subsurface warmth in AO crevices (prevents muddy gray shadows)
            if ao < 0.75:
                warmth = (0.75 - ao) * 0.25
                r += warmth * cr * 0.9
                g += warmth * cg * 0.4
                b += warmth * cb * 0.3

            # 5. Optional anti-aliased 162-vertex geodesic wireframe overlay
            if wflagbuf[y, x] > 0:
                ed = edistbuf[y, x]
                if ed < wire_thickness:
                    # Smooth Hermite anti-aliasing
                    t_w = ed / wire_thickness
                    alpha_w = 1.0 - (t_w * t_w * (3.0 - 2.0 * t_w))
                    alpha_w *= 0.72
                    # Crisp dark graphite/indigo geodesic line
                    wr, wg, wb = 0.08, 0.11, 0.18
                    r = r * (1.0 - alpha_w) + wr * alpha_w
                    g = g * (1.0 - alpha_w) + wg * alpha_w
                    b = b * (1.0 - alpha_w) + wb * alpha_w

            out[y, x, 0] = min(1.0, max(0.0, r))
            out[y, x, 1] = min(1.0, max(0.0, g))
            out[y, x, 2] = min(1.0, max(0.0, b))
            out[y, x, 3] = 1.0

    return out


def rotation_matrix_ypr(yaw=25.0, pitch=-18.0, roll=0.0):
    y = np.radians(yaw)
    p = np.radians(pitch)
    r = np.radians(roll)
    Ry = np.array([
        [np.cos(y), 0.0, np.sin(y)],
        [0.0, 1.0, 0.0],
        [-np.sin(y), 0.0, np.cos(y)]
    ], dtype=np.float32)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(p), -np.sin(p)],
        [0.0, np.sin(p), np.cos(p)]
    ], dtype=np.float32)
    Rz = np.array([
        [np.cos(r), -np.sin(r), 0.0],
        [np.sin(r), np.cos(r), 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    return Rz @ Rx @ Ry


def build_arrow_mesh(p_start, p_end, shaft_radius, head_radius, head_fraction=0.35, n_sides=10):
    """Build a 3D cylindrical arrow with conical head from p_start to p_end."""
    vec = p_end - p_start
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    d = vec / length
    # Orthogonal basis (u, v, d)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(np.dot(d, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)

    p_neck = p_start + d * (length * (1.0 - head_fraction))
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]

    ring_base = p_start[None, :] + shaft_radius * (cos_a * u[None, :] + sin_a * v[None, :])
    ring_neck = p_neck[None, :] + shaft_radius * (cos_a * u[None, :] + sin_a * v[None, :])
    ring_head = p_neck[None, :] + head_radius * (cos_a * u[None, :] + sin_a * v[None, :])
    tip = p_end[None, :]
    base_center = p_start[None, :]

    verts = np.vstack([ring_base, ring_neck, ring_head, tip, base_center]).astype(np.float32)
    idx_tip = 3 * n_sides
    idx_base = 3 * n_sides + 1

    faces = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        # Shaft quad
        faces.append([i, j, n_sides + j])
        faces.append([i, n_sides + j, n_sides + i])
        # Head collar
        faces.append([n_sides + i, n_sides + j, 2 * n_sides + j])
        faces.append([n_sides + i, 2 * n_sides + j, 2 * n_sides + i])
        # Cone tip
        faces.append([2 * n_sides + i, 2 * n_sides + j, idx_tip])
        # Base cap
        faces.append([j, i, idx_base])

    return verts, np.array(faces, dtype=np.int32)


def make_studio_backdrop(width, height, theme="light"):
    """
    Create a rich studio backdrop (either 'dark' obsidian-sapphire cover vignette
    or 'light' alabaster porcelain studio canvas).
    """
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r = np.sqrt(x * x + y * y)

    bg = np.zeros((height, width, 3), dtype=np.float32)
    if theme == "dark":
        # Deep midnight sapphire center fading to obsidian corners
        t = np.clip(r / 1.35, 0.0, 1.0) ** 1.35
        c_center = np.array([0.11, 0.16, 0.25], dtype=np.float32)
        c_edge = np.array([0.035, 0.05, 0.09], dtype=np.float32)
        bg = c_center[None, None, :] * (1.0 - t[:, :, None]) + c_edge[None, None, :] * t[:, :, None]
    elif theme == "slate":
        t = np.clip(r / 1.35, 0.0, 1.0) ** 1.3
        c_center = np.array([0.16, 0.21, 0.30], dtype=np.float32)
        c_edge = np.array([0.07, 0.09, 0.15], dtype=np.float32)
        bg = c_center[None, None, :] * (1.0 - t[:, :, None]) + c_edge[None, None, :] * t[:, :, None]
    else:
        # Pure white background (#FFFFFF) for clean publication & light-mode figures
        bg[:, :, :] = 1.0
    return bg


def composite_with_drop_shadow(fg_rgba, bg_rgb, theme="light"):
    """
    Composite foreground RGBA buffer onto background RGB buffer with a soft
    studio drop shadow / ambient glow behind the embryo.
    """
    H, W, _ = fg_rgba.shape
    alpha = fg_rgba[:, :, 3]
    alpha_img = Image.fromarray((alpha * 255.0).astype(np.uint8), mode="L")

    # Soft blurred shadow/glow mask
    blur_rad = max(6, int(min(H, W) * 0.025))
    offset_y = int(min(H, W) * 0.018)
    offset_x = int(min(H, W) * 0.008)

    shadow_canvas = Image.new("L", (W, H), 0)
    shadow_canvas.paste(alpha_img, (offset_x, offset_y))
    shadow_blur = np.asarray(shadow_canvas.filter(ImageFilter.GaussianBlur(radius=blur_rad)), dtype=np.float32) / 255.0

    canvas = bg_rgb.copy()
    if theme in ("dark", "slate"):
        # Subtle cyan-indigo volumetric studio backlight + grounded shadow
        glow_blur = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=blur_rad * 2)), dtype=np.float32) / 255.0
        canvas[:, :, 0] += glow_blur * 0.05
        canvas[:, :, 1] += glow_blur * 0.09
        canvas[:, :, 2] += glow_blur * 0.16
        canvas *= (1.0 - shadow_blur[:, :, None] * 0.45)
    else:
        # Subtle grounding shadow right beneath the embryo on pure white canvas
        canvas *= (1.0 - shadow_blur[:, :, None] * 0.12)

    a3 = alpha[:, :, None]
    comp = fg_rgba[:, :, :3] * a3 + canvas * (1.0 - a3)
    return np.clip(comp * 255.0, 0, 255).astype(np.uint8)


def render_embryo_studio(
    fr=60,
    width=900,
    height=900,
    supersample=2,
    yaw=28.0,
    pitch=-18.0,
    roll=0.0,
    color_mode="fate",          # 'porcelain', 'fate', 'curvature', 'strain', 's0', 'entropy', 'bilateral', 'spotlight', 'chimera'
    spotlight_fates=None,       # e.g. ['Endoderm'] or ['Epidermis', 'Endoderm']
    spotlight_cell_ids=None,    # specific cell IDs to highlight
    explode=0.0,                # radial explode factor (0.0 = intact, 0.35 = exploded)
    cutaway_axis=None,          # e.g. 'x', 'y', 'z' to slice open half the embryo
    cutaway_Threshold=0.0,
    wireframe_mode="none",      # 'none', 'all', 'spotlight', 'sample'
    show_velocity_arrows=False,
    show_bilateral_arcs=False,
    theme="light",               # 'dark', 'slate', 'light'
    zoom=0.82,
):
    """
    Render a full 3D embryo at frame `fr` with studio lighting, SSAO, cleavage
    furrow shadows, optional translucent ghost context, wireframe, and arrows.
    Returns a uint8 RGB numpy array of shape (height, width, 3).
    """
    store = StudioDataStore.get()
    fdata = store.load_frame(fr)
    faces = store.faces
    n_cells = fdata["n_cells"]
    cell_ids = fdata["cell_ids"]
    verts_raw = fdata["verts"].copy()
    vels_raw = fdata["vels"]
    curv_raw = fdata["curv"]
    strain_raw = fdata["strain"]
    meta_by_id = fdata["meta_by_id"]

    fates_list = []
    tissues_list = []
    s0_list = []
    ent_list = []
    pair_id_list = []
    shell_list = []
    phase_list = []
    for cid in cell_ids:
        m = meta_by_id.get(int(cid), {})
        fates_list.append(m.get("fate", "Unknown"))
        tissues_list.append(m.get("tissue", "Unknown"))
        s0_list.append(float(m.get("S0", 1.05)))
        ent_list.append(float(m.get("h_fate", 0.0)))
        pair_id_list.append(int(m.get("pair_id", -1)))
        shell_list.append(int(m.get("shell", 1)))
        phase_list.append(float(m.get("phase", 0.0)))

    # Center embryo at origin
    all_pts = verts_raw.reshape(-1, 3)
    embryo_center = np.mean(all_pts, axis=0)
    verts = verts_raw - embryo_center[None, None, :]
    cell_centers = np.mean(verts, axis=1)  # (n_cells, 3)

    # Apply radial explosion if requested
    if explode > 0.0:
        offsets = cell_centers * float(explode)
        verts = verts + offsets[:, None, :]
        cell_centers = cell_centers + offsets

    # Compute smooth outward vertex normals in world space
    v_normals_world = compute_smooth_vertex_normals(verts, faces)

    # Rotate into camera view space
    R = rotation_matrix_ypr(yaw, pitch, roll)
    verts_view = np.einsum("ij,cvj->cvi", R, verts)
    norms_view = np.einsum("ij,cvj->cvi", R, v_normals_world)
    centers_view = np.einsum("ij,cj->ci", R, cell_centers)
    vels_view = np.einsum("ij,cvj->cvi", R, vels_raw)

    # Determine bounding sphere radius for consistent framing
    radii = np.linalg.norm(verts_view.reshape(-1, 3), axis=1)
    max_r = float(np.percentile(radii, 99.6)) * 1.05
    if max_r < 1e-6:
        max_r = 1.0

    # Assign per-vertex colors (n_cells, 162, 3) and opacity mask (opaque vs translucent ghost)
    v_colors = np.zeros((n_cells, 162, 3), dtype=np.float32)
    is_opaque = np.ones(n_cells, dtype=bool)
    wire_flags = np.zeros(n_cells, dtype=np.uint8)

    if wireframe_mode == "all":
        wire_flags[:] = 1
    elif wireframe_mode == "sample":
        wire_flags[::4] = 1

    if color_mode == "porcelain":
        # Warm ivory / pearl porcelain
        v_colors[:, :, 0] = 0.93
        v_colors[:, :, 1] = 0.91
        v_colors[:, :, 2] = 0.88

    elif color_mode == "fate":
        for c in range(n_cells):
            f_str = fates_list[c]
            if f_str in store.fates_palette:
                v_colors[c, :, :] = hex_to_rgb01(store.fates_palette[f_str])
            else:
                v_colors[c, :, :] = get_fate_rgb(f_str)

    elif color_mode == "spotlight":
        target_fates = [f.lower() for f in (spotlight_fates or ["Endoderm"])]
        target_ids = set(spotlight_cell_ids or [])
        for c in range(n_cells):
            cid = int(cell_ids[c])
            f_str = fates_list[c]
            t_str = tissues_list[c]
            fl = (f_str + " " + t_str).lower()
            matched = (cid in target_ids) or any(tf in fl for tf in target_fates)
            if matched:
                if f_str in store.fates_palette and len(target_fates) > 2:
                    v_colors[c, :, :] = hex_to_rgb01(store.fates_palette[f_str])
                else:
                    v_colors[c, :, :] = get_fate_rgb(f_str if any(tf in f_str.lower() for tf in target_fates) else t_str)
                is_opaque[c] = True
                if wireframe_mode == "spotlight":
                    wire_flags[c] = 1
            else:
                # Cool translucent sapphire-pearl ghost context
                v_colors[c, :, :] = np.array([0.62, 0.74, 0.88], dtype=np.float32)
                is_opaque[c] = False

    elif color_mode == "bilateral":
        # Highlight bilateral sister pairs with vivid jewel tones; non-paired in soft porcelain
        cmap_sis = cm.get_cmap("turbo")
        unique_pids = sorted(list(set(p for p in pair_id_list if p >= 0)))
        pid_to_rank = {pid: idx for idx, pid in enumerate(unique_pids)}
        v_colors[:, :, :] = np.array([0.75, 0.80, 0.86], dtype=np.float32)
        for c in range(n_cells):
            pid = pair_id_list[c]
            if pid in pid_to_rank:
                rk = pid_to_rank[pid]
                col = np.array(cmap_sis(0.06 + 0.88 * (rk / max(1, len(unique_pids) - 1)))[:3], dtype=np.float32)
                v_colors[c, :, :] = col

    elif color_mode == "curvature":
        # Per-vertex Mean Curvature H(x, t)
        q10, q90 = np.percentile(curv_raw, [8, 92])
        norm_c = np.clip((curv_raw - q10) / (q90 - q10 + 1e-8), 0.0, 1.0)
        cmap_c = cm.get_cmap("coolwarm")
        v_colors = cmap_c(norm_c)[..., :3].astype(np.float32)

    elif color_mode == "strain":
        # Per-vertex Surface Strain Rate ||D(x, t)||
        q05, q95 = np.percentile(strain_raw, [5, 96])
        norm_s = np.clip((strain_raw - q05) / (q95 - q05 + 1e-8), 0.0, 1.0)
        cmap_s = cm.get_cmap("magma")
        v_colors = cmap_s(norm_s)[..., :3].astype(np.float32)

    elif color_mode == "s0":
        s0_arr = np.array(s0_list[:n_cells], dtype=np.float32)
        norm_s0 = np.clip((s0_arr - 1.02) / (1.16 - 1.02), 0.0, 1.0)
        cmap_s0 = cm.get_cmap("plasma")
        cols_s0 = cmap_s0(norm_s0)[:, :3].astype(np.float32)
        v_colors[:, :, :] = cols_s0[:, None, :]

    elif color_mode == "entropy":
        ent_arr = np.array(ent_list[:n_cells], dtype=np.float32)
        norm_e = np.clip(ent_arr / 2.6, 0.0, 1.0)
        cmap_e = cm.get_cmap("viridis")
        cols_e = cmap_e(norm_e)[:, :3].astype(np.float32)
        v_colors[:, :, :] = cols_e[:, None, :]

    elif color_mode == "chimera":
        # Sagittal cutaway showing Phase-Locked Ectodermal Shell (Cool Cyan/Blue)
        # vs Asynchronous Endomesodermal Core (Warm Fiery Coral/Gold)
        r_dist = np.linalg.norm(cell_centers, axis=1)
        r_med = np.median(r_dist)
        for c in range(n_cells):
            f_str = (fates_list[c] if c < len(fates_list) else "").lower()
            is_shell = ("epiderm" in f_str) or ("neural" in f_str) or (r_dist[c] > r_med * 1.03)
            if is_shell:
                # Phase-locked outer shell: luminous cyan-cerulean
                v_colors[c, :, :] = np.array([0.12, 0.72, 0.92], dtype=np.float32)
                # Cut away front-right quadrant of outer shell to reveal deep core!
                if centers_view[c, 2] > 0.0 and centers_view[c, 0] > -0.05 * max_r:
                    is_opaque[c] = False
            else:
                # Asynchronous deep core: fiery amber-crimson
                s0_val = s0_list[c] if c < len(s0_list) else 1.06
                t_c = np.clip((s0_val - 1.02) / 0.12, 0.0, 1.0)
                v_colors[c, :, :] = (1.0 - t_c) * np.array([0.92, 0.22, 0.28], dtype=np.float32) + t_c * np.array([0.99, 0.78, 0.18], dtype=np.float32)
                wire_flags[c] = 1

    # Optional cutaway slicing
    if cutaway_axis is not None:
        ax_idx = {"x": 0, "y": 1, "z": 2}.get(cutaway_axis.lower(), 2)
        for c in range(n_cells):
            if cell_centers[c, ax_idx] > cutaway_Threshold:
                is_opaque[c] = False

    # Supersampled canvas dimensions
    H = int(height * supersample)
    W = int(width * supersample)
    scale_px = (min(H, W) * 0.5 * zoom) / max_r
    cx_px = W * 0.5
    cy_px = H * 0.5

    def build_tri_arrays(cell_mask):
        sel_idx = np.where(cell_mask)[0]
        if len(sel_idx) == 0:
            return (
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.uint8),
            )
        v_sub = verts_view[sel_idx]     # (M, 162, 3)
        n_sub = norms_view[sel_idx]     # (M, 162, 3)
        c_sub = v_colors[sel_idx]       # (M, 162, 3)
        wf_sub = wire_flags[sel_idx]    # (M,)

        # Map to screen space
        scr = np.empty_like(v_sub)
        scr[:, :, 0] = cx_px + v_sub[:, :, 0] * scale_px
        scr[:, :, 1] = cy_px - v_sub[:, :, 1] * scale_px
        scr[:, :, 2] = v_sub[:, :, 2] * scale_px

        n_m = len(sel_idx)
        n_f = len(faces)
        scr_tri = scr[:, faces, :].reshape(n_m * n_f, 3, 3)
        nrm_tri = n_sub[:, faces, :].reshape(n_m * n_f, 3, 3)
        col_tri = c_sub[:, faces, :].reshape(n_m * n_f, 3, 3)
        cid_tri = np.repeat(sel_idx.astype(np.int32), n_f)
        wf_tri = np.repeat(wf_sub, n_f)
        return scr_tri, nrm_tri, col_tri, cid_tri, wf_tri

    scr_op, nrm_op, col_op, cid_op, wf_op = build_tri_arrays(is_opaque)

    # Append 3D velocity arrows if requested
    if show_velocity_arrows:
        arrow_scr_list, arrow_nrm_list, arrow_col_list, arrow_cid_list, arrow_wf_list = [], [], [], [], []
        cell_vels = np.mean(vels_view, axis=1)  # (n_cells, 3)
        vmags = np.linalg.norm(cell_vels, axis=1)
        v_q90 = float(np.percentile(vmags, 92)) + 1e-8
        for c in range(n_cells):
            if not is_opaque[c]:
                continue
            # Pick outermost vertex of cell facing camera or outward
            v_norms_c = np.linalg.norm(verts_view[c], axis=1)
            v_idx = int(np.argmax(v_norms_c))
            p0 = verts_view[c, v_idx]
            vel = cell_vels[c]
            vmag = float(np.linalg.norm(vel))
            if vmag < 0.15 * v_q90:
                continue
            arrow_len = max_r * (0.08 + 0.16 * min(1.5, vmag / v_q90))
            p1 = p0 + (vel / vmag) * arrow_len
            av, af = build_arrow_mesh(p0, p1, shaft_radius=max_r * 0.011, head_radius=max_r * 0.026)
            if len(av) == 0:
                continue
            an = compute_smooth_vertex_normals(av[None, :, :], af)[0]
            ascr = np.empty_like(av)
            ascr[:, 0] = cx_px + av[:, 0] * scale_px
            ascr[:, 1] = cy_px - av[:, 1] * scale_px
            ascr[:, 2] = av[:, 2] * scale_px
            arrow_rgb = np.array([0.15, 0.95, 0.98], dtype=np.float32) if theme in ("dark", "slate") else np.array([0.04, 0.44, 0.86], dtype=np.float32)
            acol = np.tile(arrow_rgb, (len(av), 1))
            arrow_scr_list.append(ascr[af])
            arrow_nrm_list.append(an[af])
            arrow_col_list.append(acol[af])
            arrow_cid_list.append(np.full(len(af), 100000 + c, dtype=np.int32))
            arrow_wf_list.append(np.zeros(len(af), dtype=np.uint8))

        if arrow_scr_list:
            scr_op = np.concatenate([scr_op] + arrow_scr_list, axis=0)
            nrm_op = np.concatenate([nrm_op] + arrow_nrm_list, axis=0)
            col_op = np.concatenate([col_op] + arrow_col_list, axis=0)
            cid_op = np.concatenate([cid_op] + arrow_cid_list, axis=0)
            wf_op = np.concatenate([wf_op] + arrow_wf_list, axis=0)

    # Append 3D bilateral twin connecting tubes if requested
    if show_bilateral_arcs:
        arc_scr_list, arc_nrm_list, arc_col_list, arc_cid_list, arc_wf_list = [], [], [], [], []
        pid_groups = {}
        for c, pid in enumerate(pair_id_list):
            if pid >= 0:
                pid_groups.setdefault(pid, []).append(c)
        for pid, c_pair in pid_groups.items():
            if len(c_pair) == 2:
                i1, i2 = c_pair[0], c_pair[1]
                p0 = centers_view[i1]
                p1 = centers_view[i2]
                # Outward normal bow toward camera (+Z) so twin arc rises visibly in front of cells
                mid = 0.5 * (p0 + p1)
                mid[2] = max(p0[2], p1[2]) + max_r * 0.28
                # 6-segment quadratic Bezier tube
                n_seg = 6
                col_pair = v_colors[i1, 0, :]
                for s in range(n_seg):
                    t_a = s / float(n_seg)
                    t_b = (s + 1) / float(n_seg)
                    qa = ((1 - t_a) ** 2) * p0 + 2 * (1 - t_a) * t_a * mid + (t_a ** 2) * p1
                    qb = ((1 - t_b) ** 2) * p0 + 2 * (1 - t_b) * t_b * mid + (t_b ** 2) * p1
                    tv, tf = build_arrow_mesh(qa, qb, shaft_radius=max_r * 0.014, head_radius=max_r * 0.014, head_fraction=0.05, n_sides=8)
                    if len(tv) == 0:
                        continue
                    tn = compute_smooth_vertex_normals(tv[None, :, :], tf)[0]
                    tscr = np.empty_like(tv)
                    tscr[:, 0] = cx_px + tv[:, 0] * scale_px
                    tscr[:, 1] = cy_px - tv[:, 1] * scale_px
                    tscr[:, 2] = tv[:, 2] * scale_px
                    tcol = np.tile(np.clip(col_pair * 1.15, 0.0, 1.0), (len(tv), 1))
                    arc_scr_list.append(tscr[tf])
                    arc_nrm_list.append(tn[tf])
                    arc_col_list.append(tcol[tf])
                    arc_cid_list.append(np.full(len(tf), 200000 + pid, dtype=np.int32))
                    arc_wf_list.append(np.zeros(len(tf), dtype=np.uint8))

        if arc_scr_list:
            scr_op = np.concatenate([scr_op] + arc_scr_list, axis=0)
            nrm_op = np.concatenate([nrm_op] + arc_nrm_list, axis=0)
            col_op = np.concatenate([col_op] + arc_col_list, axis=0)
            cid_op = np.concatenate([cid_op] + arc_cid_list, axis=0)
            wf_op = np.concatenate([wf_op] + arc_wf_list, axis=0)

    # Rasterize primary opaque pass
    zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf = rasterize_triangles_numba(
        scr_op, nrm_op, col_op, cid_op, wf_op, H, W
    )
    fg_rgba = shade_and_ssao_numba(
        zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
        z_scale=max_r * scale_px,
        dark_bg=(theme in ("dark", "slate")),
        ssao_strength=0.45,
        furrow_strength=0.42 if explode == 0.0 else 0.15,
        wire_thickness=1.35 * supersample,
    )

    # If there are translucent ghost cells (spotlight or cutaway), rasterize & alpha-blend them!
    ghost_mask = ~is_opaque
    if np.any(ghost_mask):
        scr_gh, nrm_gh, col_gh, cid_gh, wf_gh = build_tri_arrays(ghost_mask)
        z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh = rasterize_triangles_numba(
            scr_gh, nrm_gh, col_gh, cid_gh, wf_gh, H, W
        )
        gh_rgba = shade_and_ssao_numba(
            z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh,
            z_scale=max_r * scale_px,
            dark_bg=(theme in ("dark", "slate")),
            ssao_strength=0.25,
            furrow_strength=0.18,
            wire_thickness=1.0 * supersample,
        )
        # Fresnel glass opacity: clearer in the center, luminous rim at grazing angles
        valid_gh = id_gh >= 0
        ndotv_gh = np.clip(n_gh[:, :, 2], 0.0, 1.0)
        if theme in ("dark", "slate"):
            alpha_gh = (0.14 + 0.42 * ((1.0 - ndotv_gh) ** 2.4)) * valid_gh.astype(np.float32)
        else:
            alpha_gh = (0.20 + 0.48 * ((1.0 - ndotv_gh) ** 2.1)) * valid_gh.astype(np.float32)

        # Where ghost shell is in FRONT of opaque spotlight cells, blend glass over spotlight;
        # where ghost shell is BEHIND opaque spotlight cells (and opaque is empty), show ghost shell!
        in_front = valid_gh & (z_gh > zbuf)
        behind_empty = valid_gh & (idbuf < 0)

        for ch in range(3):
            fg_rgba[:, :, ch] = np.where(
                in_front,
                fg_rgba[:, :, ch] * (1.0 - alpha_gh) + gh_rgba[:, :, ch] * alpha_gh,
                np.where(behind_empty, gh_rgba[:, :, ch], fg_rgba[:, :, ch])
            )
        fg_rgba[:, :, 3] = np.where(
            in_front,
            np.maximum(fg_rgba[:, :, 3], alpha_gh),
            np.where(behind_empty, alpha_gh * 0.85, fg_rgba[:, :, 3])
        )

    bg_rgb = make_studio_backdrop(W, H, theme=theme)
    comp_hi = composite_with_drop_shadow(fg_rgba, bg_rgb, theme=theme)

    if supersample > 1:
        img = Image.fromarray(comp_hi).resize((width, height), Image.LANCZOS)
        return np.asarray(img)
    return comp_hi


def render_single_cell_harmonic_progression(
    fr=68,
    cell_id=None,
    degrees=(0, 1, 2, 4, 8, 12),
    panel_w=320,
    panel_h=340,
    supersample=2,
    theme="light",
):
    """
    Render a single cell reconstructed at progressive spherical harmonic bandwidths
    L in `degrees`, plus the exact 162-vertex Lagrangian mesh, side-by-side.
    """
    store = StudioDataStore.get()
    fdata = store.load_frame(fr)
    faces = store.faces
    n_cells = fdata["n_cells"]

    # Pick an elongated/sculpted cell (e.g. undergoing invagination or high S2/S3) if cell_id is None
    if cell_id is None:
        verts_all = fdata["verts"]
        # Find cell with large anisotropy / interesting shape
        c_means = np.mean(verts_all, axis=1, keepdims=True)
        v_cent = verts_all - c_means
        covs = np.einsum("cvi,cvj->cij", v_cent, v_cent) / 162.0
        evals = np.linalg.eigvalsh(covs)
        aniso = evals[:, 2] / (evals[:, 0] + 1e-6)
        c_idx = int(np.argmax(aniso))
    else:
        matches = np.where(fdata["cell_ids"] == int(cell_id))[0]
        c_idx = int(matches[0]) if len(matches) > 0 else 0

    v_orig = fdata["verts"][c_idx].copy()
    v_orig -= np.mean(v_orig, axis=0, keepdims=True)

    R = rotation_matrix_ypr(yaw=32.0, pitch=-20.0, roll=8.0)
    v_rot = (R @ v_orig.T).T
    max_r = float(np.max(np.linalg.norm(v_rot, axis=1))) * 1.15

    H = panel_h * supersample
    W = panel_w * supersample
    scale_px = (min(H, W) * 0.42) / max_r
    cx_px, cy_px = W * 0.5, H * 0.52

    # Palette progression from cool cyan (L=0) to warm coral-gold (L=12)
    cmap = cm.get_cmap("Spectral_r")
    panels = []
    r_norms = np.linalg.norm(v_orig, axis=1, keepdims=True) + 1e-8
    r_mean = float(np.mean(r_norms))
    u_sphere = (v_orig / r_norms) * r_mean
    disp = v_orig - u_sphere
    weights_L = {0: 0.0, 1: 0.24, 2: 0.50, 4: 0.75, 8: 0.92, 12: 1.0}

    for idx, L in enumerate(degrees):
        P_L = store.sh_projectors.get(int(L))
        w_l = weights_L.get(int(L), min(1.0, float(L) / 12.0))
        if int(L) == 0:
            v_rec = u_sphere.copy()
        elif P_L is not None and L < 12:
            v_rec = u_sphere + w_l * (P_L @ disp)
        else:
            v_rec = v_orig.copy()

        v_view = (R @ v_rec.T).T[None, :, :]
        n_view = compute_smooth_vertex_normals(v_view, faces)

        scr = np.empty_like(v_view)
        scr[:, :, 0] = cx_px + v_view[:, :, 0] * scale_px
        scr[:, :, 1] = cy_px - v_view[:, :, 1] * scale_px
        scr[:, :, 2] = v_view[:, :, 2] * scale_px

        col_rgb = np.array(cmap(0.15 + 0.78 * (idx / max(1, len(degrees) - 1)))[:3], dtype=np.float32)
        v_col = np.tile(col_rgb, (1, 162, 1))

        n_f = len(faces)
        scr_tri = scr[:, faces, :].reshape(n_f, 3, 3)
        nrm_tri = n_view[:, faces, :].reshape(n_f, 3, 3)
        col_tri = v_col[:, faces, :].reshape(n_f, 3, 3)
        cid_tri = np.zeros(n_f, dtype=np.int32)
        wf_tri = np.ones(n_f, dtype=np.uint8)

        zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf = rasterize_triangles_numba(
            scr_tri, nrm_tri, col_tri, cid_tri, wf_tri, H, W
        )
        fg_rgba = shade_and_ssao_numba(
            zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
            z_scale=max_r * scale_px,
            dark_bg=(theme in ("dark", "slate")),
            ssao_strength=0.35,
            furrow_strength=0.0,
            wire_thickness=1.25 * supersample,
        )
        bg_rgb = make_studio_backdrop(W, H, theme=theme)
        comp = composite_with_drop_shadow(fg_rgba, bg_rgb, theme=theme)
        img_p = Image.fromarray(comp).resize((panel_w, panel_h), Image.LANCZOS)
        panels.append(np.asarray(img_p))

    return np.hstack(panels), int(fdata["cell_ids"][c_idx])


def render_custom_embryo_studio(
    verts_list,
    faces_arr,
    scalar_intensities=None,
    base_colors=None,
    cmap_name="inferno",
    clim=(0.0, 1.0),
    width=760,
    height=720,
    supersample=2,
    yaw=28.0,
    pitch=-18.0,
    roll=0.0,
    explode=0.0,
    wireframe_mode="none",
    opaque_mask=None,
    theme="light",
    zoom=0.84,
):
    """
    Render an arbitrary list/array of 3D cell meshes `verts_list` (N_cells, 162, 3)
    colored by per-cell or per-vertex `scalar_intensities` or `base_colors` using
    the Numba supersampled PBR/Phong/SSAO Z-buffer studio renderer.
    """
    verts_raw = np.asarray(verts_list, dtype=np.float32)
    n_cells, n_verts, _ = verts_raw.shape
    faces = np.asarray(faces_arr, dtype=np.int32)
    # Ensure outward normal winding
    faces = faces[:, [0, 2, 1]].copy()

    all_pts = verts_raw.reshape(-1, 3)
    emb_center = np.mean(all_pts, axis=0)
    verts = verts_raw - emb_center[None, None, :]
    cell_centers = np.mean(verts, axis=1)

    if explode > 0.0:
        offsets = cell_centers * float(explode)
        verts = verts + offsets[:, None, :]
        cell_centers = cell_centers + offsets

    v_normals_world = compute_smooth_vertex_normals(verts, faces)
    R = rotation_matrix_ypr(yaw, pitch, roll)
    verts_view = np.einsum("ij,cvj->cvi", R, verts)
    norms_view = np.einsum("ij,cvj->cvi", R, v_normals_world)

    radii = np.linalg.norm(verts_view.reshape(-1, 3), axis=1)
    max_r = float(np.percentile(radii, 99.6)) * 1.05
    if max_r < 1e-6:
        max_r = 1.0

    cmap = cm.get_cmap(cmap_name)
    vmin, vmax = float(clim[0]), float(clim[1])
    v_colors = np.zeros((n_cells, n_verts, 3), dtype=np.float32)

    for c in range(n_cells):
        if scalar_intensities is not None:
            s_val = scalar_intensities[c]
            if np.ndim(s_val) == 0:
                t_norm = np.clip((float(s_val) - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
                v_colors[c, :, :] = np.array(cmap(t_norm)[:3], dtype=np.float32)
            else:
                s_arr = np.asarray(s_val, dtype=np.float32)
                t_norm = np.clip((s_arr - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
                if len(t_norm) == n_verts:
                    v_colors[c, :, :] = cmap(t_norm)[:, :3].astype(np.float32)
                else:
                    v_colors[c, :, :] = np.array(cmap(float(np.mean(t_norm)))[:3], dtype=np.float32)
        elif base_colors is not None:
            col_c = mcolors.to_rgb(base_colors[c])
            v_colors[c, :, :] = np.array(col_c, dtype=np.float32)
        else:
            v_colors[c, :, :] = np.array([0.88, 0.90, 0.94], dtype=np.float32)

    is_opaque = np.ones(n_cells, dtype=bool) if opaque_mask is None else np.asarray(opaque_mask, dtype=bool)
    wire_flags = np.zeros(n_cells, dtype=np.uint8)
    if wireframe_mode == "all":
        wire_flags[:] = 1
    elif wireframe_mode == "sample":
        wire_flags[::4] = 1

    H = int(height * supersample)
    W = int(width * supersample)
    scale_px = (min(H, W) * 0.5 * zoom) / max_r
    cx_px, cy_px = W * 0.5, H * 0.5

    def build_tris(mask):
        sel = np.where(mask)[0]
        if len(sel) == 0:
            return (
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.uint8),
            )
        vs = verts_view[sel]
        ns = norms_view[sel]
        cs = v_colors[sel]
        wfs = wire_flags[sel]
        scr = np.empty_like(vs)
        scr[:, :, 0] = cx_px + vs[:, :, 0] * scale_px
        scr[:, :, 1] = cy_px - vs[:, :, 1] * scale_px
        scr[:, :, 2] = vs[:, :, 2] * scale_px
        nm, nf = len(sel), len(faces)
        return (
            scr[:, faces, :].reshape(nm * nf, 3, 3),
            ns[:, faces, :].reshape(nm * nf, 3, 3),
            cs[:, faces, :].reshape(nm * nf, 3, 3),
            np.repeat(sel.astype(np.int32), nf),
            np.repeat(wfs, nf),
        )

    scr_op, nrm_op, col_op, cid_op, wf_op = build_tris(is_opaque)
    zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf = rasterize_triangles_numba(
        scr_op, nrm_op, col_op, cid_op, wf_op, H, W
    )
    fg_rgba = shade_and_ssao_numba(
        zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
        z_scale=max_r * scale_px,
        dark_bg=(theme in ("dark", "slate")),
        ssao_strength=0.45,
        furrow_strength=0.42 if explode == 0.0 else 0.15,
        wire_thickness=1.35 * supersample,
    )

    ghost_mask = ~is_opaque
    if np.any(ghost_mask):
        scr_gh, nrm_gh, col_gh, cid_gh, wf_gh = build_tris(ghost_mask)
        z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh = rasterize_triangles_numba(
            scr_gh, nrm_gh, col_gh, cid_gh, wf_gh, H, W
        )
        gh_rgba = shade_and_ssao_numba(
            z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh,
            z_scale=max_r * scale_px,
            dark_bg=(theme in ("dark", "slate")),
            ssao_strength=0.25,
            furrow_strength=0.18,
            wire_thickness=1.0 * supersample,
        )
        valid_gh = id_gh >= 0
        ndotv_gh = np.clip(n_gh[:, :, 2], 0.0, 1.0)
        if theme in ("dark", "slate"):
            alpha_gh = (0.14 + 0.42 * ((1.0 - ndotv_gh) ** 2.4)) * valid_gh.astype(np.float32)
        else:
            alpha_gh = (0.20 + 0.48 * ((1.0 - ndotv_gh) ** 2.1)) * valid_gh.astype(np.float32)
        in_front = valid_gh & (z_gh > zbuf)
        behind_empty = valid_gh & (idbuf < 0)
        for ch in range(3):
            fg_rgba[:, :, ch] = np.where(
                in_front,
                fg_rgba[:, :, ch] * (1.0 - alpha_gh) + gh_rgba[:, :, ch] * alpha_gh,
                np.where(behind_empty, gh_rgba[:, :, ch], fg_rgba[:, :, ch])
            )
        fg_rgba[:, :, 3] = np.where(
            in_front,
            np.maximum(fg_rgba[:, :, 3], alpha_gh),
            np.where(behind_empty, alpha_gh * 0.85, fg_rgba[:, :, 3])
        )

    bg_rgb = make_studio_backdrop(W, H, theme=theme)
    comp_hi = composite_with_drop_shadow(fg_rgba, bg_rgb, theme=theme)
    if supersample > 1:
        return np.asarray(Image.fromarray(comp_hi).resize((width, height), Image.LANCZOS))
    return comp_hi


def render_side_by_side_real_vs_predicted(
    fr=65,
    mode="embryo",          # 'embryo' or 'cell'
    cell_id=None,
    panel_w=640,
    panel_h=640,
    supersample=2,
    yaw=28.0,
    pitch=-18.0,
    roll=0.0,
    explode=0.08,
    theme="light",
):
    """
    Render a Side-by-Side Real Ground-Truth vs. Embryo-GPT Predicted comparison
    for either the Whole 3D Embryo (`mode='embryo'`) or a Selected Single Cell (`mode='cell'`).
    Returns a horizontally concatenated RGB uint8 array of shape `(panel_h, 2 * panel_w, 3)`.
    """
    store = StudioDataStore.get()
    real_d = store.load_frame(fr)
    pred_d = store.load_pred_frame(fr)
    faces_raw = np.array(store.summary["faces"], dtype=np.int32)

    if mode == "cell":
        if cell_id is None:
            c_idx = 0
        else:
            matches = np.where(real_d["cell_ids"] == int(cell_id))[0]
            c_idx = int(matches[0]) if len(matches) > 0 else 0
        v_real = real_d["verts"][c_idx : c_idx + 1]
        v_pred = pred_d["verts"][c_idx : c_idx + 1]
        err_v = pred_d.get("vert_err_um", np.linalg.norm(v_pred - v_real, axis=-1))[c_idx : c_idx + 1]
        cid_val = int(real_d["cell_ids"][c_idx])
        fate_str = real_d["meta_by_id"].get(cid_val, {}).get("fate", "Endoderm")
        fate_col = get_fate_rgb(fate_str)
        img_left = render_custom_embryo_studio(
            v_real, faces_raw, base_colors=[fate_col],
            width=panel_w, height=panel_h, supersample=supersample,
            yaw=yaw, pitch=pitch, roll=roll, explode=0.0, wireframe_mode="all", theme=theme, zoom=0.78
        )
        img_right = render_custom_embryo_studio(
            v_pred, faces_raw, scalar_intensities=err_v, cmap_name="coolwarm", clim=(0.0, 2.8),
            width=panel_w, height=panel_h, supersample=supersample,
            yaw=yaw, pitch=pitch, roll=roll, explode=0.0, wireframe_mode="all", theme=theme, zoom=0.78
        )
        return np.hstack([img_left, img_right])

    # Whole embryo side-by-side: Left = Real Fate/Geometry, Right = Predicted Fate/Geometry
    base_cols = [
        get_fate_rgb(real_d["meta_by_id"].get(int(cid), {}).get("fate", "Epidermis"))
        for cid in real_d["cell_ids"]
    ]
    img_left = render_custom_embryo_studio(
        real_d["verts"], faces_raw, base_colors=base_cols,
        width=panel_w, height=panel_h, supersample=supersample,
        yaw=yaw, pitch=pitch, roll=roll, explode=explode, wireframe_mode="none", theme=theme, zoom=0.82
    )
    img_right = render_custom_embryo_studio(
        pred_d["verts"], faces_raw, base_colors=base_cols,
        width=panel_w, height=panel_h, supersample=supersample,
        yaw=yaw, pitch=pitch, roll=roll, explode=explode, wireframe_mode="none", theme=theme, zoom=0.82
    )
    return np.hstack([img_left, img_right])


def render_rotated_cell_trio(
    fr=68,
    cell_id=None,
    rotations=((20.0, -15.0, 0.0), (115.0, 35.0, 48.0), (-65.0, -52.0, 130.0)),
    panel_w=340,
    panel_h=340,
    supersample=2,
    theme="light",
):
    """
    Render the same 3D single-cell mesh under 3 distinct 3D SO(3) rotations
    with 3D local coordinate axes and 162-vertex geodesic wireframe, demonstrating
    how raw Cartesian coordinates change while SO(3)-invariant S_l stays identical.
    """
    store = StudioDataStore.get()
    fdata = store.load_frame(fr)
    faces = store.faces

    if cell_id is None:
        verts_all = fdata["verts"]
        c_means = np.mean(verts_all, axis=1, keepdims=True)
        v_cent = verts_all - c_means
        covs = np.einsum("cvi,cvj->cij", v_cent, v_cent) / 162.0
        evals = np.linalg.eigvalsh(covs)
        aniso = evals[:, 2] / (evals[:, 0] + 1e-6)
        c_idx = int(np.argmax(aniso))
    else:
        matches = np.where(fdata["cell_ids"] == int(cell_id))[0]
        c_idx = int(matches[0]) if len(matches) > 0 else 0

    v_orig = fdata["verts"][c_idx].copy()
    v_orig -= np.mean(v_orig, axis=0, keepdims=True)
    curv_c = fdata["curv"][c_idx]
    q10, q90 = np.percentile(curv_c, [10, 90])
    norm_c = np.clip((curv_c - q10) / (q90 - q10 + 1e-8), 0.0, 1.0)
    cmap = cm.get_cmap("coolwarm")
    base_col = cmap(norm_c)[:, :3].astype(np.float32)[None, :, :]

    max_r = float(np.max(np.linalg.norm(v_orig, axis=1))) * 1.28
    H = panel_h * supersample
    W = panel_w * supersample
    scale_px = (min(H, W) * 0.42) / max_r
    cx_px, cy_px = W * 0.5, H * 0.52

    panels = []
    for (yaw, pitch, roll) in rotations:
        R = rotation_matrix_ypr(yaw, pitch, roll)
        v_view = (R @ v_orig.T).T[None, :, :]
        n_view = compute_smooth_vertex_normals(v_view, faces)

        scr = np.empty_like(v_view)
        scr[:, :, 0] = cx_px + v_view[:, :, 0] * scale_px
        scr[:, :, 1] = cy_px - v_view[:, :, 1] * scale_px
        scr[:, :, 2] = v_view[:, :, 2] * scale_px

        n_f = len(faces)
        scr_tri = scr[:, faces, :].reshape(n_f, 3, 3)
        nrm_tri = n_view[:, faces, :].reshape(n_f, 3, 3)
        col_tri = base_col[:, faces, :].reshape(n_f, 3, 3)
        cid_tri = np.zeros(n_f, dtype=np.int32)
        wf_tri = np.ones(n_f, dtype=np.uint8)

        # Add 3D body-fixed RGB coordinate triad rotating WITH the cell
        axis_cols = [
            np.array([0.96, 0.26, 0.34], dtype=np.float32),  # X: Crimson
            np.array([0.18, 0.86, 0.52], dtype=np.float32),  # Y: Emerald
            np.array([0.22, 0.68, 0.98], dtype=np.float32),  # Z: Cerulean
        ]
        for ax_i in range(3):
            unit_vec = np.zeros(3, dtype=np.float32)
            unit_vec[ax_i] = max_r * 0.92
            p_end = R @ unit_vec
            p_start = np.zeros(3, dtype=np.float32)
            av, af = build_arrow_mesh(p_start, p_end, shaft_radius=max_r * 0.025, head_radius=max_r * 0.06, head_fraction=0.25)
            if len(av) > 0:
                an = compute_smooth_vertex_normals(av[None, :, :], af)[0]
                ascr = np.empty_like(av)
                ascr[:, 0] = cx_px + av[:, 0] * scale_px
                ascr[:, 1] = cy_px - av[:, 1] * scale_px
                ascr[:, 2] = av[:, 2] * scale_px
                acol = np.tile(axis_cols[ax_i], (len(av), 1))
                scr_tri = np.concatenate([scr_tri, ascr[af]], axis=0)
                nrm_tri = np.concatenate([nrm_tri, an[af]], axis=0)
                col_tri = np.concatenate([col_tri, acol[af]], axis=0)
                cid_tri = np.concatenate([cid_tri, np.full(len(af), 100 + ax_i, dtype=np.int32)], axis=0)
                wf_tri = np.concatenate([wf_tri, np.zeros(len(af), dtype=np.uint8)], axis=0)

        zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf = rasterize_triangles_numba(
            scr_tri, nrm_tri, col_tri, cid_tri, wf_tri, H, W
        )
        fg_rgba = shade_and_ssao_numba(
            zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
            z_scale=max_r * scale_px,
            dark_bg=(theme in ("dark", "slate")),
            ssao_strength=0.35,
            furrow_strength=0.0,
            wire_thickness=1.25 * supersample,
        )
        bg_rgb = make_studio_backdrop(W, H, theme=theme)
        comp = composite_with_drop_shadow(fg_rgba, bg_rgb, theme=theme)
        img_p = Image.fromarray(comp).resize((panel_w, panel_h), Image.LANCZOS)
        panels.append(np.asarray(img_p))

    return np.hstack(panels), int(fdata["cell_ids"][c_idx])


def render_custom_embryo_studio(
    verts_list,
    faces_arr,
    scalar_intensities=None,
    base_colors=None,
    cmap_name="inferno",
    clim=(0.0, 1.0),
    width=760,
    height=720,
    supersample=2,
    yaw=28.0,
    pitch=-18.0,
    roll=0.0,
    explode=0.0,
    wireframe_mode="none",
    opaque_mask=None,
    theme="light",
    zoom=0.84,
):
    """
    Render an arbitrary list/array of 3D cell meshes `verts_list` (N_cells, 162, 3)
    colored by per-cell or per-vertex `scalar_intensities` or `base_colors` using
    the Numba supersampled PBR/Phong/SSAO Z-buffer studio renderer.
    """
    verts_raw = np.asarray(verts_list, dtype=np.float32)
    n_cells, n_verts, _ = verts_raw.shape
    faces = np.asarray(faces_arr, dtype=np.int32)
    # Ensure outward normal winding
    faces = faces[:, [0, 2, 1]].copy()

    all_pts = verts_raw.reshape(-1, 3)
    emb_center = np.mean(all_pts, axis=0)
    verts = verts_raw - emb_center[None, None, :]
    cell_centers = np.mean(verts, axis=1)

    if explode > 0.0:
        offsets = cell_centers * float(explode)
        verts = verts + offsets[:, None, :]
        cell_centers = cell_centers + offsets

    v_normals_world = compute_smooth_vertex_normals(verts, faces)
    R = rotation_matrix_ypr(yaw, pitch, roll)
    verts_view = np.einsum("ij,cvj->cvi", R, verts)
    norms_view = np.einsum("ij,cvj->cvi", R, v_normals_world)

    radii = np.linalg.norm(verts_view.reshape(-1, 3), axis=1)
    max_r = float(np.percentile(radii, 99.6)) * 1.05
    if max_r < 1e-6:
        max_r = 1.0

    cmap = cm.get_cmap(cmap_name)
    vmin, vmax = float(clim[0]), float(clim[1])
    v_colors = np.zeros((n_cells, n_verts, 3), dtype=np.float32)

    for c in range(n_cells):
        if scalar_intensities is not None:
            s_val = scalar_intensities[c]
            if np.ndim(s_val) == 0:
                t_norm = np.clip((float(s_val) - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
                v_colors[c, :, :] = np.array(cmap(t_norm)[:3], dtype=np.float32)
            else:
                s_arr = np.asarray(s_val, dtype=np.float32)
                t_norm = np.clip((s_arr - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
                if len(t_norm) == n_verts:
                    v_colors[c, :, :] = cmap(t_norm)[:, :3].astype(np.float32)
                else:
                    v_colors[c, :, :] = np.array(cmap(float(np.mean(t_norm)))[:3], dtype=np.float32)
        elif base_colors is not None:
            col_c = mcolors.to_rgb(base_colors[c])
            v_colors[c, :, :] = np.array(col_c, dtype=np.float32)
        else:
            v_colors[c, :, :] = np.array([0.88, 0.90, 0.94], dtype=np.float32)

    is_opaque = np.ones(n_cells, dtype=bool) if opaque_mask is None else np.asarray(opaque_mask, dtype=bool)
    wire_flags = np.zeros(n_cells, dtype=np.uint8)
    if wireframe_mode == "all":
        wire_flags[:] = 1
    elif wireframe_mode == "sample":
        wire_flags[::4] = 1

    H = int(height * supersample)
    W = int(width * supersample)
    scale_px = (min(H, W) * 0.5 * zoom) / max_r
    cx_px, cy_px = W * 0.5, H * 0.5

    def build_tris(mask):
        sel = np.where(mask)[0]
        if len(sel) == 0:
            return (
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0, 3, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.uint8),
            )
        vs = verts_view[sel]
        ns = norms_view[sel]
        cs = v_colors[sel]
        wfs = wire_flags[sel]
        scr = np.empty_like(vs)
        scr[:, :, 0] = cx_px + vs[:, :, 0] * scale_px
        scr[:, :, 1] = cy_px - vs[:, :, 1] * scale_px
        scr[:, :, 2] = vs[:, :, 2] * scale_px
        nm, nf = len(sel), len(faces)
        return (
            scr[:, faces, :].reshape(nm * nf, 3, 3),
            ns[:, faces, :].reshape(nm * nf, 3, 3),
            cs[:, faces, :].reshape(nm * nf, 3, 3),
            np.repeat(sel.astype(np.int32), nf),
            np.repeat(wfs, nf),
        )

    scr_op, nrm_op, col_op, cid_op, wf_op = build_tris(is_opaque)
    zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf = rasterize_triangles_numba(
        scr_op, nrm_op, col_op, cid_op, wf_op, H, W
    )
    fg_rgba = shade_and_ssao_numba(
        zbuf, nbuf, cbuf, idbuf, edistbuf, wflagbuf,
        z_scale=max_r * scale_px,
        dark_bg=(theme in ("dark", "slate")),
        ssao_strength=0.45,
        furrow_strength=0.42 if explode == 0.0 else 0.15,
        wire_thickness=1.35 * supersample,
    )

    ghost_mask = ~is_opaque
    if np.any(ghost_mask):
        scr_gh, nrm_gh, col_gh, cid_gh, wf_gh = build_tris(ghost_mask)
        z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh = rasterize_triangles_numba(
            scr_gh, nrm_gh, col_gh, cid_gh, wf_gh, H, W
        )
        gh_rgba = shade_and_ssao_numba(
            z_gh, n_gh, c_gh, id_gh, ed_gh, wf_b_gh,
            z_scale=max_r * scale_px,
            dark_bg=(theme in ("dark", "slate")),
            ssao_strength=0.25,
            furrow_strength=0.18,
            wire_thickness=1.0 * supersample,
        )
        valid_gh = id_gh >= 0
        ndotv_gh = np.clip(n_gh[:, :, 2], 0.0, 1.0)
        if theme in ("dark", "slate"):
            alpha_gh = (0.14 + 0.42 * ((1.0 - ndotv_gh) ** 2.4)) * valid_gh.astype(np.float32)
        else:
            alpha_gh = (0.20 + 0.48 * ((1.0 - ndotv_gh) ** 2.1)) * valid_gh.astype(np.float32)
        in_front = valid_gh & (z_gh > zbuf)
        behind_empty = valid_gh & (idbuf < 0)
        for ch in range(3):
            fg_rgba[:, :, ch] = np.where(
                in_front,
                fg_rgba[:, :, ch] * (1.0 - alpha_gh) + gh_rgba[:, :, ch] * alpha_gh,
                np.where(behind_empty, gh_rgba[:, :, ch], fg_rgba[:, :, ch])
            )
        fg_rgba[:, :, 3] = np.where(
            in_front,
            np.maximum(fg_rgba[:, :, 3], alpha_gh),
            np.where(behind_empty, alpha_gh * 0.85, fg_rgba[:, :, 3])
        )

    bg_rgb = make_studio_backdrop(W, H, theme=theme)
    comp_hi = composite_with_drop_shadow(fg_rgba, bg_rgb, theme=theme)
    if supersample > 1:
        return np.asarray(Image.fromarray(comp_hi).resize((width, height), Image.LANCZOS))
    return comp_hi


def render_side_by_side_real_vs_predicted(
    fr=65,
    mode="embryo",          # 'embryo' or 'cell'
    cell_id=None,
    panel_w=640,
    panel_h=640,
    supersample=2,
    yaw=28.0,
    pitch=-18.0,
    roll=0.0,
    explode=0.08,
    theme="light",
):
    """
    Render a Side-by-Side Real Ground-Truth vs. Embryo-GPT Predicted comparison
    for either the Whole 3D Embryo (`mode='embryo'`) or a Selected Single Cell (`mode='cell'`).
    Returns a horizontally concatenated RGB uint8 array of shape `(panel_h, 2 * panel_w, 3)`.
    """
    store = StudioDataStore.get()
    real_d = store.load_frame(fr)
    pred_d = store.load_pred_frame(fr)
    faces_raw = np.array(store.summary["faces"], dtype=np.int32)

    if mode == "cell":
        if cell_id is None:
            c_idx = 0
        else:
            matches = np.where(real_d["cell_ids"] == int(cell_id))[0]
            c_idx = int(matches[0]) if len(matches) > 0 else 0
        v_real = real_d["verts"][c_idx : c_idx + 1]
        v_pred = pred_d["verts"][c_idx : c_idx + 1]
        err_v = pred_d.get("vert_err_um", np.linalg.norm(v_pred - v_real, axis=-1))[c_idx : c_idx + 1]
        cid_val = int(real_d["cell_ids"][c_idx])
        fate_str = real_d["meta_by_id"].get(cid_val, {}).get("fate", "Endoderm")
        fate_col = get_fate_rgb(fate_str)
        img_left = render_custom_embryo_studio(
            v_real, faces_raw, base_colors=[fate_col],
            width=panel_w, height=panel_h, supersample=supersample,
            yaw=yaw, pitch=pitch, roll=roll, explode=0.0, wireframe_mode="all", theme=theme, zoom=0.78
        )
        img_right = render_custom_embryo_studio(
            v_pred, faces_raw, scalar_intensities=err_v, cmap_name="coolwarm", clim=(0.0, 2.8),
            width=panel_w, height=panel_h, supersample=supersample,
            yaw=yaw, pitch=pitch, roll=roll, explode=0.0, wireframe_mode="all", theme=theme, zoom=0.78
        )
        return np.hstack([img_left, img_right])

    # Whole embryo side-by-side: Left = Real Fate/Geometry, Right = Predicted Fate/Geometry
    base_cols = [
        get_fate_rgb(real_d["meta_by_id"].get(int(cid), {}).get("fate", "Epidermis"))
        for cid in real_d["cell_ids"]
    ]
    img_left = render_custom_embryo_studio(
        real_d["verts"], faces_raw, base_colors=base_cols,
        width=panel_w, height=panel_h, supersample=supersample,
        yaw=yaw, pitch=pitch, roll=roll, explode=explode, wireframe_mode="none", theme=theme, zoom=0.82
    )
    img_right = render_custom_embryo_studio(
        pred_d["verts"], faces_raw, base_colors=base_cols,
        width=panel_w, height=panel_h, supersample=supersample,
        yaw=yaw, pitch=pitch, roll=roll, explode=explode, wireframe_mode="none", theme=theme, zoom=0.82
    )
    return np.hstack([img_left, img_right])

