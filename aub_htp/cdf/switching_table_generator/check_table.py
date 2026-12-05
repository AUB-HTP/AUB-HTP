"""
Stage 3 of 3: check the table the package actually ships.

Evaluates aub_htp.cdf.generate_alpha_stable_cdf, the public wrapper with
clipping and monotone repair, on both signs of x for every swept cell, and
compares it with the mpmath reference stored by sweep.py. The swept cells
include the guard rows (alpha = 0.99 and 1.01), which are not in the table,
so for them this is a check between rows. Comparisons:
    x > 0 :  F(x; alpha, beta)  against F_ref of cell (alpha, beta)
    x < 0 :  F(x; alpha, beta) = S(-x; alpha, -beta), against S_ref of cell (alpha, -beta)

Run from the repository root, after select_table.py --write-package-data:
    python aub_htp/cdf/switching_table_generator/check_table.py [--max-abs 1e-9]
Exits non-zero if any cell is worse than --max-abs.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep  # noqa: E402
from select_table import load_cells  # noqa: E402

from aub_htp.cdf import generate_alpha_stable_cdf  # noqa: E402
from aub_htp.cdf.cdf import describe_intervals  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=sweep.DEFAULT_CACHE)
    ap.add_argument("--max-abs", type=float, default=1e-9)
    ap.add_argument("--allow-stale", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    cells = load_cells(args.cache, args.allow_stale)
    xs = sweep.XS[1:]
    t0, results = time.time(), []
    for (a, b), cell in cells.items():
        mirror = cells[(a, float(np.round(-b, 3)) + 0.0)]
        e_pos = np.abs(generate_alpha_stable_cdf(xs, a, b) - cell["F_ref"][1:])
        e_neg = np.abs(generate_alpha_stable_cdf(-xs, a, b) - mirror["S_ref"][1:])
        results.append((max(e_pos.max(), e_neg.max()), a, b))

    results.sort(reverse=True)
    v = np.array([r[0] for r in results])
    print(f"{len(v)} cells x {2 * len(xs)} points in {time.time() - t0:.0f}s")
    print(f"per-cell max abs error of the shipped cdf: median {np.median(v):.1e}  "
          f"p99 {np.quantile(v, .99):.1e}  max {v.max():.1e}")
    for e, a, b in results[:5]:
        print(f"  alpha={a} beta={b:+}  {e:.1e}   {describe_intervals(a, b)}")
    bad = [r for r in results if r[0] > args.max_abs]
    if bad:
        print(f"FAIL: {len(bad)} cells above {args.max_abs:g}")
        sys.exit(1)
    print(f"OK: every cell within {args.max_abs:g}")


if __name__ == "__main__":
    main()
