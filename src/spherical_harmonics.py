"""
Volume-normalized spherical harmonic descriptors (S_0 .. S_Lmax) on 162-vertex
closed triangulated cell surfaces.

Provides both:
1. Pullback quadrature on the canonical 162-vertex reference icosphere S_2
   (used to construct the S_0..S_20 tables across Astec-Phmamm1 and Astec-Phmamm5).
2. Intrinsic deformed-surface barycentric quadrature directly on each cell mesh
   (used for continuous SO(3) rotation-invariance verification in Figure 2).
"""

import numpy as np
from .paths import sph_harm_y


def real_ylm(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Real orthonormal spherical harmonic Y_l^m(theta, phi) with polar theta in [0, pi]."""
    yc = sph_harm_y(l, abs(m), theta, phi)
    if m < 0:
        return np.sqrt(2.0) * ((-1) ** m) * yc.imag
    if m == 0:
        return yc.real
    return np.sqrt(2.0) * ((-1) ** m) * yc.real


def compute_mesh_areas_and_volumes(verts_batch: np.ndarray, tris: np.ndarray):
    """
    Compute vertex barycentric areas dA, total surface areas A, enclosed
    tetrahedral volumes V, and per-triangle areas for a batch of closed meshes.
    """
    v_c = verts_batch - verts_batch.mean(axis=1, keepdims=True)
    v0 = v_c[:, tris[:, 0], :]
    v1 = v_c[:, tris[:, 1], :]
    v2 = v_c[:, tris[:, 2], :]
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=-1)
    tot_areas = np.sum(tri_areas, axis=-1)
    dA = np.zeros((len(verts_batch), verts_batch.shape[1]), dtype=np.float64)
    for k in range(3):
        np.add.at(dA.T, tris[:, k], (tri_areas / 3.0).T)
    vols = np.abs(np.sum(v0 * np.cross(v1, v2), axis=(-2, -1))) / 6.0
    return dA, tot_areas, vols, tri_areas


class CanonicalSphereHarmonics:
    """
    Spherical harmonic operator parameterized on the canonical 162-vertex
    twice-subdivided icosahedral template S_2.
    """

    def __init__(self, frame1_verts: np.ndarray, tris: np.ndarray, lmax: int = 20):
        self.tris = np.asarray(tris, dtype=np.int32)
        self.lmax = int(lmax)
        v1_cent = frame1_verts - frame1_verts.mean(axis=1, keepdims=True)
        v1_unit = v1_cent / (np.linalg.norm(v1_cent, axis=2, keepdims=True) + 1e-12)
        ref_dirs = v1_unit.mean(axis=0)
        ref_dirs /= np.linalg.norm(ref_dirs, axis=1, keepdims=True)
        dA_ref, A_ref_arr, _, _ = compute_mesh_areas_and_volumes(ref_dirs[None, :, :], self.tris)
        self.ref_dirs = ref_dirs
        self.dA_ref = dA_ref[0]
        self.A_ref = float(A_ref_arr[0])
        self.w_ref = (4.0 * np.pi / self.A_ref) * self.dA_ref

        theta_ref = np.arccos(np.clip(ref_dirs[:, 2], -1.0, 1.0))
        phi_ref = np.mod(np.arctan2(ref_dirs[:, 1], ref_dirs[:, 0]), 2.0 * np.pi)
        self.Y_ref_by_l = [
            np.array([real_ylm(l, m, theta_ref, phi_ref) for m in range(-l, l + 1)], dtype=np.float64)
            for l in range(self.lmax + 1)
        ]

    def compute_batch(self, verts_batch: np.ndarray, lmax: int = None):
        """Return (S_out, P_out, vols, areas) for a batch of meshes (N, 162, 3)."""
        if lmax is None:
            lmax = self.lmax
        _, areas, vols, _ = compute_mesh_areas_and_volumes(verts_batch, self.tris)
        R_eq = (3.0 * vols / (4.0 * np.pi)) ** (1.0 / 3.0)
        v_c = verts_batch - verts_batch.mean(axis=1, keepdims=True)
        r = np.linalg.norm(v_c, axis=-1)
        r_norm = r / (R_eq[:, None] + 1e-12)

        S_out = np.zeros((len(verts_batch), lmax + 1), dtype=np.float64)
        P_out = np.zeros((len(verts_batch), lmax + 1), dtype=np.float64)
        f00_sq = None
        for l in range(lmax + 1):
            Y_l = self.Y_ref_by_l[l]
            f_lm = (r_norm * self.w_ref[None, :]) @ Y_l.T
            if l == 0:
                f00_sq = (f_lm[:, 0] ** 2) + 1e-12
            recon_l = f_lm @ Y_l
            S_out[:, l] = np.sum((recon_l ** 2) * self.dA_ref[None, :], axis=1) / self.A_ref
            P_out[:, l] = (4.0 * np.pi / ((2 * l + 1) * f00_sq)) * np.sum(f_lm ** 2, axis=1)
        return S_out, P_out, vols, areas


def compute_deformed_surface_harmonics(verts_single: np.ndarray, tris: np.ndarray, lmax: int = 20) -> np.ndarray:
    """
    Compute volume-normalized spherical harmonic descriptors S_0..S_{lmax}
    using intrinsic barycentric surface-area quadrature on a single cell mesh.
    """
    dA, areas, vols, _ = compute_mesh_areas_and_volumes(verts_single[None, :, :], tris)
    dA = dA[0]
    A = float(areas[0])
    R_eq = float((3.0 * vols[0] / (4.0 * np.pi)) ** (1.0 / 3.0))
    v_c = verts_single - verts_single.mean(axis=0)
    r = np.linalg.norm(v_c, axis=-1) + 1e-12
    r_tilde = r / R_eq
    th = np.arccos(np.clip(v_c[:, 2] / r, -1.0, 1.0))
    ph = np.mod(np.arctan2(v_c[:, 1], v_c[:, 0]), 2.0 * np.pi)
    w = (4.0 * np.pi / A) * dA

    S_vec = np.zeros(lmax + 1, dtype=np.float64)
    for l in range(lmax + 1):
        Y_l = np.array([real_ylm(l, m, th, ph) for m in range(-l, l + 1)], dtype=np.float64)
        f_lm = (r_tilde * w) @ Y_l.T
        recon_l = f_lm @ Y_l
        S_vec[l] = np.sum((recon_l ** 2) * dA) / A
    return S_vec
