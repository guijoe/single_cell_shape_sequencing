#!/usr/bin/env python3
"""
Verify that the bundled 3D cell meshes (data/meshes/*.npz, data/emb5_t4_mesh.npz)
and Parquet cell centroids (cx, cy, cz) match original Wavefront .obj files
(Astec-pm1_intrareg_post_t*.obj and Astec-pm5_intrareg_post_t*.obj), or export
any bundled frame back to Wavefront .obj for visual overlay in MorphoNet/MeshLab.

Usage examples:
  # Verify against original HomeoSphere .obj directories:
  python scripts/verify_against_obj.py \
      --emb1-obj-dir /path/to/Astec-Phmamm1-v2/HomeoSphere_OBJ/cells/obj \
      --emb5-obj-dir /path/to/Astec-Phmamm5-v2/HomeoSphere_OBJ/cells/obj

  # Export any bundled Astec-Phmamm1 frame (1..192) back to Wavefront .obj:
  python scripts/verify_against_obj.py --export-frame 68 --export-out frame_068.obj
"""

import argparse
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_DIR, log_stage
from src.studio_3d_renderer import load_emb1_frame_meshes, load_summary_pack


def parse_homeosphere_obj(obj_path: Path) -> dict[int, np.ndarray]:
    """Parse cell groups ('g <t>,<cell_id>,0' followed by 162 'v x y z' lines) from an .obj file."""
    cells = {}
    cur_cid = None
    cur_v = []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("g "):
                if cur_cid is not None:
                    cells[cur_cid] = np.array(cur_v, dtype=np.float32)
                parts = line[2:].strip().split(",")
                cur_cid = int(parts[1])
                cur_v = []
            elif line.startswith("v "):
                toks = line.split()
                cur_v.append((float(toks[1]), float(toks[2]), float(toks[3])))
    if cur_cid is not None:
        cells[cur_cid] = np.array(cur_v, dtype=np.float32)
    return cells


def export_frame_to_obj(fr: int, out_path: Path) -> None:
    """Export bundled Astec-Phmamm1 frame `fr` (1..192) to standard Wavefront .obj."""
    summary = load_summary_pack()
    faces = np.array(summary["faces"], dtype=np.int32)[:, [0, 2, 1]] + 1  # 1-based OBJ indices
    cids, verts = load_emb1_frame_meshes(fr)
    v_offset = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, cid in enumerate(cids):
            f.write(f"g {fr},{int(cid)},0\n")
            for vx, vy, vz in verts[i]:
                f.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
            for a, b, c in faces + v_offset:
                f.write(f"f {a} {b} {c}\n")
            v_offset += verts.shape[1]
    log_stage(f"Exported frame {fr} ({len(cids)} cells, {v_offset} vertices) to {out_path}")


def verify_emb1_dir(obj_dir: Path) -> None:
    df1 = pd.read_parquet(DATA_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "cx", "cy", "cz"])
    obj_files = sorted(obj_dir.glob("*.obj"))
    if not obj_files:
        raise FileNotFoundError(f"No .obj files found in {obj_dir}")

    max_vert_diff = 0.0
    max_cent_diff = 0.0
    total_cells = 0
    total_frames = 0

    for p in obj_files:
        m = re.search(r"_t(\d+)\.obj$", p.name)
        if not m:
            continue
        fr = int(m.group(1))
        if not (1 <= fr <= 192):
            continue
        obj_cells = parse_homeosphere_obj(p)
        cids, verts = load_emb1_frame_meshes(fr)
        if len(cids) != len(obj_cells):
            raise AssertionError(f"Cell count mismatch at frame {fr}: repo={len(cids)} vs obj={len(obj_cells)}")

        sub = df1[df1["fr"] == fr].set_index("id")
        for i, cid in enumerate(cids):
            cid_i = int(cid)
            v_obj = obj_cells[cid_i]
            max_vert_diff = max(max_vert_diff, float(np.max(np.abs(verts[i] - v_obj))))
            if cid_i in sub.index:
                c_parq = sub.loc[cid_i, ["cx", "cy", "cz"]].values.astype(np.float64)
                c_obj = v_obj.astype(np.float64).mean(axis=0)
                max_cent_diff = max(max_cent_diff, float(np.max(np.abs(c_parq - c_obj))))
            total_cells += 1
        total_frames += 1

    print(
        f"  Astec-Phmamm1: verified {total_frames} .obj frames ({total_cells:,d} cell meshes) | "
        f"max |v_repo - v_obj| = {max_vert_diff:.3e} um | "
        f"max |centroid_parquet - centroid_obj| = {max_cent_diff:.3e} um"
    )
    assert max_vert_diff < 1e-4 and max_cent_diff < 1e-3


def verify_emb5_dir(obj_dir: Path) -> None:
    df5 = pd.read_parquet(DATA_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "cx", "cy", "cz"])
    e5_t4 = np.load(DATA_DIR / "emb5_t4_mesh.npz")
    obj_files = sorted(obj_dir.glob("*.obj"))
    if not obj_files:
        raise FileNotFoundError(f"No .obj files found in {obj_dir}")

    max_vert_t4 = 0.0
    max_cent_diff = 0.0
    total_cells = 0
    total_frames = 0

    for p in obj_files:
        m = re.search(r"_t(\d+)\.obj$", p.name)
        if not m:
            continue
        t_idx = int(m.group(1))
        fr = t_idx + 1  # Astec-pm5 .obj files are 0-indexed (t000..t089 -> fr 1..90)
        sub = df5[df5["fr"] == fr]
        if len(sub) == 0:
            continue
        obj_cells = parse_homeosphere_obj(p)
        if len(sub) != len(obj_cells):
            raise AssertionError(f"Emb5 cell count mismatch at frame {fr}: parquet={len(sub)} vs obj={len(obj_cells)}")

        for i, r in enumerate(sub.itertuples(index=False)):
            v_obj = obj_cells[int(r.id)]
            c_obj = v_obj.astype(np.float64).mean(axis=0)
            c_parq = np.array([r.cx, r.cy, r.cz], dtype=np.float64)
            max_cent_diff = max(max_cent_diff, float(np.max(np.abs(c_parq - c_obj))))
            if t_idx == 4:
                max_vert_t4 = max(max_vert_t4, float(np.max(np.abs(e5_t4["vertices"][i] - v_obj))))
            total_cells += 1
        total_frames += 1

    print(
        f"  Astec-Phmamm5: verified {total_frames} .obj frames ({total_cells:,d} cells) | "
        f"t=4 max |v_repo - v_obj| = {max_vert_t4:.3e} um | "
        f"max |centroid_parquet - centroid_obj| = {max_cent_diff:.3e} um"
    )
    assert max_vert_t4 < 1e-4 and max_cent_diff < 1e-3


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify bundled meshes/centroids against original .obj files or export .obj.")
    parser.add_argument("--emb1-obj-dir", type=Path, help="Path to Astec-Phmamm1 HomeoSphere_OBJ/cells/obj directory.")
    parser.add_argument("--emb5-obj-dir", type=Path, help="Path to Astec-Phmamm5 HomeoSphere_OBJ/cells/obj directory.")
    parser.add_argument("--export-frame", type=int, help="Export bundled Astec-Phmamm1 frame (1..192) to Wavefront .obj.")
    parser.add_argument("--export-out", type=Path, default=Path("exported_frame.obj"), help="Output .obj path for --export-frame.")
    args = parser.parse_args()

    if args.export_frame is not None:
        export_frame_to_obj(args.export_frame, args.export_out)

    if args.emb1_obj_dir is not None:
        verify_emb1_dir(args.emb1_obj_dir)

    if args.emb5_obj_dir is not None:
        verify_emb5_dir(args.emb5_obj_dir)

    if args.export_frame is None and args.emb1_obj_dir is None and args.emb5_obj_dir is None:
        parser.print_help()


if __name__ == "__main__":
    main()
