#!/usr/bin/env python3
"""
Rebuild Wavefront .obj mesh files directly from the repository's bundled
compressed mesh archives (data/meshes/*.npz).

Reconstructs the exact per-frame multi-cell .obj format used by HomeoSphere /
MorphoNet (`g <time_idx>,<cell_id>,0`, 162 `v x y z` lines, and 320 `f i j k`
lines per cell):
  - Astec-Phmamm1 (frames 1..192): Astec-pm1_intrareg_post_t001.obj .. t192.obj
  - Astec-Phmamm5 (frames 1..90):  Astec-pm5_intrareg_post_t000.obj .. t089.obj

Usage examples:
  # Rebuild all .obj files for both embryos into ./exported_objs/
  python scripts/build_objs.py

  # Rebuild specific frames of Astec-Phmamm1 (e.g. frames 1, 68, 180)
  python scripts/build_objs.py --embryo 1 --frames 1,68,180 --output-dir ./exported_objs
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import log_stage
from src.studio_3d_renderer import (
    load_emb1_frame_meshes,
    load_emb5_frame_meshes,
    load_summary_pack,
)


def parse_frame_spec(spec: str, min_fr: int, max_fr: int) -> list[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(min_fr, max_fr + 1))
    frames = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-")
            frames.extend(range(int(a_s), int(b_s) + 1))
        else:
            frames.append(int(part))
    for fr in frames:
        if not (min_fr <= fr <= max_fr):
            raise ValueError(f"Frame {fr} out of valid range {min_fr}..{max_fr}")
    return sorted(set(frames))


def fmt_coord(val: float) -> str:
    """Match HomeoSphere Python float rounding (`round(x, 6)`, preserving `.0`)."""
    r = round(val, 6)
    return "0.0" if r == 0.0 else str(r)


def write_frame_obj(out_path: Path, t_header: int, cids: np.ndarray, verts: np.ndarray, base_faces_1idx: np.ndarray) -> None:
    """Write a multi-cell Wavefront .obj frame with exact group headers and face indices."""
    n_verts_per_cell = verts.shape[1]
    chunks = []
    for i, cid in enumerate(cids):
        v_off = i * n_verts_per_cell
        lines = [f"g {t_header},{int(cid)},0"]
        lines.extend(f"v {fmt_coord(float(vx))} {fmt_coord(float(vy))} {fmt_coord(float(vz))}" for vx, vy, vz in verts[i])
        f_shifted = base_faces_1idx + v_off
        lines.extend(f"f {a} {b} {c}" for a, b, c in f_shifted)
        chunks.append("\n".join(lines))
    out_path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Wavefront .obj files from bundled repository meshes.")
    parser.add_argument(
        "--embryo",
        choices=["1", "5", "all"],
        default="all",
        help="Which embryo to export: '1' (Astec-Phmamm1), '5' (Astec-Phmamm5), or 'all' (default).",
    )
    parser.add_argument(
        "--frames",
        type=str,
        default="all",
        help="1-based frame selection, e.g. 'all', '1-33', or '1,68,180' (default: 'all').",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "exported_objs",
        help="Destination directory for generated .obj files (default: ./exported_objs).",
    )
    args = parser.parse_args()

    t0 = time.time()
    summary = load_summary_pack()
    # Match exact 1-based face column permutation (f 1 44 43 ...) of HomeoSphere .obj files
    base_faces_1idx = (np.array(summary["faces"], dtype=np.int32) + 1)[:, [1, 2, 0]].copy()

    if args.embryo in ("1", "all"):
        out1 = args.output_dir / "Astec-Phmamm1"
        out1.mkdir(parents=True, exist_ok=True)
        frames1 = parse_frame_spec(args.frames, 1, 192)
        n_cells1 = 0
        for fr in frames1:
            cids, verts = load_emb1_frame_meshes(fr)
            write_frame_obj(out1 / f"Astec-pm1_intrareg_post_t{fr:03d}.obj", fr, cids, verts, base_faces_1idx)
            n_cells1 += len(cids)
        log_stage(f"Exported {len(frames1)} Astec-Phmamm1 .obj files ({n_cells1:,d} cells) -> {out1}")

    if args.embryo in ("5", "all"):
        out5 = args.output_dir / "Astec-Phmamm5"
        out5.mkdir(parents=True, exist_ok=True)
        frames5 = parse_frame_spec(args.frames, 1, 90)
        n_cells5 = 0
        for fr in frames5:
            t_idx = fr - 1  # HomeoSphere Astec-pm5 .obj files are 0-indexed (t000..t089)
            cids, verts = load_emb5_frame_meshes(fr)
            write_frame_obj(out5 / f"Astec-pm5_intrareg_post_t{t_idx:03d}.obj", t_idx, cids, verts, base_faces_1idx)
            n_cells5 += len(cids)
        log_stage(f"Exported {len(frames5)} Astec-Phmamm5 .obj files ({n_cells5:,d} cells) -> {out5}")

    print(f"Completed .obj export in {time.time() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
