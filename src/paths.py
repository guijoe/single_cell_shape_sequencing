"""
Cross-platform path configuration, SciPy spherical harmonic compatibility,
and lightweight memory/stage logging utilities.
"""

import gc
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SHAPE_SEQ_DATA_DIR", REPO_ROOT / "data")).resolve()
MESHES_DIR = DATA_DIR / "meshes"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
FIGURES_DIR = Path(os.environ.get("SHAPE_SEQ_FIGURES_DIR", REPO_ROOT / "figures")).resolve()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

try:
    from scipy.special import sph_harm_y
except ImportError:
    from scipy.special import sph_harm as _sph_harm

    def sph_harm_y(n, m, theta, phi):
        """Compatibility wrapper matching scipy.special.sph_harm_y(n, m, theta, phi)."""
        return _sph_harm(m, n, phi, theta)


_PEAK_RSS_MB = 0.0


def get_rss_mb() -> float:
    """Return current resident set size in MiB across Linux, macOS, and Windows."""
    statm = Path("/proc/self/statm")
    if statm.exists():
        try:
            page_bytes = os.sysconf("SC_PAGE_SIZE")
            pages = int(statm.read_text().split()[1])
            return (pages * page_bytes) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(rss) / (1024.0 * 1024.0)
        return float(rss) / 1024.0
    except Exception:
        return 0.0


def log_stage(msg: str) -> None:
    """Force garbage collection and print a timestamped/memory-annotated progress line."""
    global _PEAK_RSS_MB
    gc.collect()
    rss = get_rss_mb()
    if rss > _PEAK_RSS_MB:
        _PEAK_RSS_MB = rss
    if rss > 0:
        print(f"[RSS {rss:6.0f} MB | peak {_PEAK_RSS_MB:6.0f} MB] {msg}", flush=True)
    else:
        print(f"[INFO] {msg}", flush=True)
