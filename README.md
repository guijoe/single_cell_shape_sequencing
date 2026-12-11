# Single-Cell Shape Sequencing (`Astec-Phmamm1` & `Astec-Phmamm5`)

Analysis and figure-generation code for the manuscript:

> **Different laps on a shared circuit: Single-cell shape sequencing decodes embryonic cell fates**  
> Joel Dokmegang, Patrick Lemaire, Edwin Munro, Madhav Mani, and Emmanuel Faure

---

## Overview

This repository contains the standardized 162-vertex blastomere surface meshes, volume-normalized spherical harmonic tables ($S_0 \dots S_{20}$), quantitative benchmarks, and figure scripts used in the study across two live-imaged *Phallusia mammillata* embryos (`Astec-Phmamm1`, 192 frames, $N = 66,993$ cell states; `Astec-Phmamm5`, 90 frames, $N = 13,677$ cell states).

All data required to verify the spherical harmonic operators, re-run the benchmarks, and regenerate all main and appendix figures are bundled under [`data/`](data/README.md) (every file $\le 36\text{ MB}$; no external paths or Git LFS required).

---

## Installation

Requires Python 3.10+ on Linux, macOS, or Windows.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with Conda:

```bash
conda env create -f environment.yml
conda activate shape-sequencing
```

---

## Quick Verification & Full Reproduction

1. **Verify 3D meshes, volumes, surface areas, spherical harmonics ($S_0 \dots S_8$), and $SO(3)$ rotation invariance (~5 seconds):**
   ```bash
   python reproduce_all.py --verify-only
   ```

2. **Regenerate all 6 main figures and 3 appendix figures:**
   ```bash
   python reproduce_all.py
   ```

3. **Regenerate specific figures only (e.g., Figures 2 and 6, and Appendix 1—figure 3):**
   ```bash
   python reproduce_all.py --figures 2,6,S3
   ```

4. **Recompute the zero-shot cross-embryo fate-decoding benchmark (Table 2) and completed cell-cycle lap control:**
   ```bash
   python reproduce_all.py --benchmarks --figures none
   ```

5. **Rebuild the Wavefront `.obj` cell meshes for both embryos (`Astec-Phmamm1` frames 1–192 and `Astec-Phmamm5` frames 1–90):**
   ```bash
   # Rebuild all 192 + 90 .obj files into ./exported_objs/
   python scripts/build_objs.py

   # Or rebuild specific frames only (e.g. frames 1, 68, 180 of Astec-Phmamm1)
   python scripts/build_objs.py --embryo 1 --frames 1,68,180 --output-dir ./exported_objs
   ```

6. **Recompute the $S_0 \dots S_{20}$ (`cells_rot_inv_rep.csv`) tables from scratch from the 3D meshes (or from `.obj` files):**
   ```bash
   # Recompute cells_rot_inv_rep_emb1.csv & cells_rot_inv_rep_emb5.csv from bundled 3D meshes
   python scripts/build_Sis.py

   # Or recompute directly from a folder of Wavefront .obj files
   python scripts/build_Sis.py --obj-dir ./exported_objs/Astec-Phmamm1 --output ./cells_rot_inv_rep.csv
   ```

---

## Manuscript Figures and Scripts

Each figure script writes both a vector PDF and a high-resolution PNG to `figures/`.

| Manuscript Figure | Output Files | Script | Description |
| :--- | :--- | :--- | :--- |
| **Figure 1** | `figures/figure1.{pdf,png}` | `scripts/figure1_surface_standardization.py` | Variational surface standardization onto a 162-vertex icosahedral template ($\mathcal{S}_2$) and whole-embryo PCA trajectories. |
| **Figure 2** | `figures/figure2.{pdf,png}` | `scripts/figure2_spherical_harmonics.py` | Volume-normalized spherical harmonics ($S_0 \dots S_8$), $SO(3)$ invariance, unsupervised bilateral twin pairing, and alignment-free cross-embryo matching. |
| **Figure 3** | `figures/figure3.{pdf,png}` | `scripts/figure3_neighbor_cages_puzzle.py` | Local 3D neighbor-cage shape determination, sister-cell divergence, and blind 3D embryonic puzzle reconstruction ($t = 0 \dots 32$). |
| **Figure 4** | `figures/figure4.{pdf,png}` | `scripts/figure4_mitotic_circuit.py` | Single-cell oscillations between interphase deformation and mitotic rounding across synchronized cleavage waves. |
| **Figure 5** | `figures/figure5.{pdf,png}` | `scripts/figure5_langevin_circulation.py` | Shape–velocity phase-space flow $(V, F(X,V))$, Langevin drift and noise inference, cytokinesis alignment, and `Astec-Phmamm5` replication. |
| **Figure 6** | `figures/figure6.{pdf,png}` | `scripts/figure6_nested_circuits_decoding.py` | Post-112-cell nested lineage circuits and zero-shot cross-embryo fate decoding (`Astec-Phmamm1` $\to$ `Astec-Phmamm5`) across horizons $H = 1 \dots 48$. |
| **Appendix 1—figure 1** | `figures/appendix_figure1.{pdf,png}` | `scripts/appendix_figure1_harmonics_atlas.py` | Real spherical harmonic basis $Y_l^m(\theta,\varphi)$, band-by-band reconstruction ($l = 0 \dots 8$), and $SO(3)$ order mixing vs. degree invariance. |
| **Appendix 1—figure 2** | `figures/appendix_figure2.{pdf,png}` | `scripts/appendix_figure2_twin_benchmark.py` | Bandwidth sweep ($L_{\max} = 0 \dots 20$) across normalizations, divergences, and 3D vertex baselines for bilateral homolog recovery. |
| **Appendix 1—figure 3** | `figures/appendix_figure3.{pdf,png}` | `scripts/appendix_figure3_emb5_replication.py` | Standalone replication of nested phase-space circuits and gastrula sequence unfolding computed exclusively within `Astec-Phmamm5`. |

---

## Quantitative Benchmark & Verification Scripts

- `scripts/build_objs.py`: Rebuilds the standard per-frame multi-cell Wavefront `.obj` files (`Astec-pm1_intrareg_post_t001.obj` .. `t192.obj` and `Astec-pm5_intrareg_post_t000.obj` .. `t089.obj`, with `g <time>,<cell_id>,0` headers, 162 vertices, and 320 faces per cell) directly from `data/meshes/*.npz` for inspection in MorphoNet, MeshLab, ParaView, or Blender.
- `scripts/build_Sis.py`: Recomputes the standalone `cells_rot_inv_rep` CSV tables (`S0` .. `S20`, `P0` .. `P20`, `fr`, `id` — pre-bundled inside the master Parquet files) directly from the 3D surface meshes or from Wavefront `.obj` files.
- `scripts/verify_harmonics_from_meshes.py`: Recomputes enclosed volumes, surface areas, and spherical harmonic descriptors directly from the 162-vertex 3D meshes and verifies $SO(3)$ invariance.
- `scripts/verify_against_obj.py`: Optional comparison utility to check bundled `.npz` meshes and Parquet centroids against an external `.obj` directory.
- `scripts/compute_zero_shot_decoding.py`: Recomputes Table 2 and Figure 6e,f zero-shot `Astec-Phmamm1 -> Astec-Phmamm5` Random Forest classification across $H \in \{1, \dots, 48\}$.
- `scripts/verify_lap_aggregation_control.py`: Evaluates time-free completed cell-cycle summaries ($1\text{ cell cycle} = 1\text{ sample}$, excluding cell volume, coordinates, and cycle duration) zero-shot on `Astec-Phmamm5`.
- `scripts/solve_embryo_puzzle_t0_32.py`: Runs the three-tier blind 3D embryonic puzzle reconstruction from shuffled, randomly rotated unit-volume cell shapes (`--frames 0` for a single-frame test, or `--frames 0-32` for the full 33-frame sweep).

---

## Raw Imaging Data Availability

Raw multiview light-sheet recordings and ASTEC segmentations for *P. mammillata* (`Astec-Phmamm1` and `Astec-Phmamm5`) are available on [MorphoNet](https://morphonet.org/) (Guignard et al., *Science* 2020; Dokmegang et al., *eLife* 2024).

## License

Released under the [MIT License](LICENSE).
