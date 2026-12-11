#!/usr/bin/env python3
"""
Master verification and figure reproduction script for:
"Different laps on a shared circuit: Single-cell shape sequencing decodes embryonic cell fates"

Usage examples:
  python reproduce_all.py                       # Verify meshes/harmonics and build all 9 manuscript figures
  python reproduce_all.py --verify-only         # Run fast 3D mesh and spherical harmonic verification only
  python reproduce_all.py --figures 1,2,6,S3    # Build selected figures (1..6, S1..S3)
  python reproduce_all.py --benchmarks          # Re-run zero-shot cross-embryo and lap-summary benchmarks
  python reproduce_all.py --include-puzzle      # Also re-run full t=0..32 3D jigsaw puzzle benchmark
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[0]
SCRIPTS_DIR = REPO_ROOT / "scripts"
FIGURES_DIR = REPO_ROOT / "figures"

FIGURE_REGISTRY = [
    ("1", "Figure 1", "figure1_surface_standardization.py", "figure1.pdf"),
    ("2", "Figure 2", "figure2_spherical_harmonics.py", "figure2.pdf"),
    ("3", "Figure 3", "figure3_neighbor_cages_puzzle.py", "figure3.pdf"),
    ("4", "Figure 4", "figure4_mitotic_circuit.py", "figure4.pdf"),
    ("5", "Figure 5", "figure5_langevin_circulation.py", "figure5.pdf"),
    ("6", "Figure 6", "figure6_nested_circuits_decoding.py", "figure6.pdf"),
    ("S1", "Appendix 1-figure 1", "appendix_figure1_harmonics_atlas.py", "appendix_figure1.pdf"),
    ("S2", "Appendix 1-figure 2", "appendix_figure2_twin_benchmark.py", "appendix_figure2.pdf"),
    ("S3", "Appendix 1-figure 3", "appendix_figure3_emb5_replication.py", "appendix_figure3.pdf"),
]


def run_step(label: str, cmd: list[str]) -> float:
    print(f"\n{'=' * 78}\n[RUN] {label}\n      {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    dt = time.time() - t0
    print(f"[DONE] {label} ({dt:.1f} s)", flush=True)
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce verification checks, benchmarks, and figures.")
    parser.add_argument("--verify-only", action="store_true", help="Run mesh and spherical harmonic verification only.")
    parser.add_argument(
        "--figures",
        type=str,
        default="all",
        help="Comma-separated figure keys (1,2,3,4,5,6,S1,S2,S3), 'all', or 'none'.",
    )
    parser.add_argument("--benchmarks", action="store_true", help="Re-run zero-shot decoding and lap-summary benchmarks.")
    parser.add_argument("--include-puzzle", action="store_true", help="Re-run full t=0..32 3D embryonic puzzle solver.")
    args = parser.parse_args()

    t_all = time.time()
    py = sys.executable

    run_step(
        "Verify 3D blastomere meshes and spherical harmonic quadrature",
        [py, str(SCRIPTS_DIR / "verify_harmonics_from_meshes.py")],
    )

    if args.verify_only:
        return

    if args.benchmarks:
        run_step(
            "Zero-shot cross-embryo decoding benchmark (Table 2 & Figure 6e,f)",
            [py, str(SCRIPTS_DIR / "compute_zero_shot_decoding.py")],
        )
        run_step(
            "Completed cell-cycle lap summary control (1 cell = 1 lap)",
            [py, str(SCRIPTS_DIR / "verify_lap_aggregation_control.py")],
        )

    if args.include_puzzle:
        run_step(
            "Blind 3D embryonic puzzle reconstruction (t = 0..32)",
            [py, str(SCRIPTS_DIR / "solve_embryo_puzzle_t0_32.py")],
        )

    fig_arg = args.figures.strip().upper()
    if fig_arg != "NONE":
        if fig_arg == "ALL":
            selected = FIGURE_REGISTRY
        else:
            wanted = {tok.strip().upper() for tok in fig_arg.split(",") if tok.strip()}
            selected = [row for row in FIGURE_REGISTRY if row[0].upper() in wanted]
            missing = wanted - {row[0].upper() for row in selected}
            if missing:
                raise SystemExit(f"Unknown figure keys: {sorted(missing)} (valid: 1..6, S1..S3)")

        for _, label, script_name, pdf_name in selected:
            run_step(f"Build {label}", [py, str(SCRIPTS_DIR / script_name)])
            out_pdf = FIGURES_DIR / pdf_name
            if not out_pdf.exists() or out_pdf.stat().st_size == 0:
                raise RuntimeError(f"Expected output {out_pdf} was not generated.")

    print(f"\n{'=' * 78}\nAll requested tasks completed in {time.time() - t_all:.1f} s.\n{'=' * 78}", flush=True)


if __name__ == "__main__":
    main()
