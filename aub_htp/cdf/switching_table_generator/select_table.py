"""
Stage 2 of 3: choose the method for each x interval of each (alpha, beta)
cell from the sweep cache, validate the choice, and export the table.

Error of method m at a point (both F_ref and S_ref from the reference):
    slack = 2 ulp(F_ref)                 no double result can do better
    err_m = max(|F_m - F_ref| - slack, 0) / max(min(F_ref, S_ref), slack)
i.e. the relative error of whichever of F and 1 - F is small, so both tails
count, and a method that returns the correctly rounded value scores 0.

A method is acceptable at a point if err_m <= max(ACCEPT_REL, FACTOR * best).

The table is read with nearest-neighbour lookup, so an alpha between two grid
rows uses the plan of the nearer row. To keep such alphas accurate, a method
counts as acceptable for a row only if it is also acceptable, at the same
point and beta, on the swept alphas directly above and below (at or beyond
the edge of every alpha the row serves). Those include the guard rows
sweep.GUARD_ALPHAS = 0.99 and 1.01, which are swept but not exported: they
are the neighbours of the 0.98, 1.0 and 1.02 rows. The alpha = 1 row is
never used as a neighbour: at alpha = 1 exactly Zolotarev uses a separate
equation and refuses beta = 0, the Skorohod series handles only beta = 0 and
the Taylor series refuses alpha = 1, so its errors do not represent the
alphas near 1. Where no method passes, the row's own test is used.
Where Zolotarev refuses the row's exact parameters (alpha = 1, beta = 0, the
Cauchy case), the row's own test judges it by what cdf.py returns in its
place, the refill by Skorohod, which is exact there; the neighbours judge it
as Zolotarev.
Only alpha is covered: betas between rows can still differ from the grid,
by up to 1e-12 in the checks made.
Without this, cuts to the Skorohod series near alpha = 1, where the series
slows down quickly as alpha approaches 1, came slightly too early for alphas
between rows (errors up to 5e-12 instead of ~1e-15).
--no-neighbours turns it off.

Segmentation, by dynamic programming over the selection points (x > 0):
minimise SWITCH * (number of switches) + total measured run time, subject to
the chosen method being acceptable at every point, and with the unbounded
last interval given to the Skorohod series whenever it is acceptable at the
largest x (it is the only method exact as x -> infinity).

Cuts are the geometric midpoints between selection points. The sweep
evaluated every method there too, so the off-grid error and the jump at each
cut are measured, not assumed.

Run from the repository root, after sweep.py:
    python aub_htp/cdf/switching_table_generator/select_table.py
        [--candidates ZST] [--write-package-data]
"""

import argparse
import glob
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep  # noqa: E402

PACKAGE_DATA = sweep.REPO_ROOT / "aub_htp" / "cdf" / "data"
TABLE_FILES = ("switching_interpolator_boundaries.npz", "switching_interpolator_methods.npz")

METHODS = sweep.METHODS
CODES = {m: k for k, m in enumerate(METHODS)}
ACCEPT_REL = 1e-13
FACTOR = 10.0
SWITCH = 1e6
TAIL_PENALTY = 2e6
REFILL_ORDER = ("Z", "S", "I")      # as generate_cdf_positive_side in cdf.py
REL_REPORT_FLOOR = 1e-10            # report relative error only where min(F, S) >= this


def load_cells(cache, allow_stale):
    src_hash = sweep.method_source_hash()
    cells, stale = {}, []
    for p in sorted(glob.glob(str(Path(cache) / "a*_b*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        d = dict(np.load(p))
        if (str(d.get("method_hash")) != src_hash
                or int(d.get("reference_version", -1)) != sweep.R.REFERENCE_VERSION):
            stale.append(Path(p).name)
        cells[(float(d["alpha"]), float(d["beta"]))] = d
    expected = {(float(a), float(b)) for a in sweep.SWEEP_ALPHAS for b in sweep.BETAS}
    missing = sorted(expected - set(cells))
    if missing:
        sys.exit(f"{len(missing)} cells missing from {cache} (e.g. {missing[:3]}): run sweep.py")
    if stale and not allow_stale:
        sys.exit(f"{len(stale)} cells were computed with other method code or reference "
                 f"(e.g. {stale[:3]}): run sweep.py, or pass --allow-stale")
    return {k: cells[k] for k in sorted(expected)}


def errors(cell, idx, candidates):
    F_ref, S_ref = cell["F_ref"][idx], cell["S_ref"][idx]
    slack = 2.0 * np.spacing(np.abs(F_ref))
    denom = np.maximum(np.minimum(F_ref, S_ref), slack)
    E = np.full((len(METHODS), len(idx)), np.inf)
    for i, m in enumerate(METHODS):
        if m not in candidates:
            continue
        e = np.maximum(np.abs(cell[f"F_{m}"][idx] - F_ref) - slack, 0.0) / denom
        E[i] = np.where(np.isfinite(e), e, np.inf)
    return E


def acceptable(E):
    best = np.min(E, axis=0)
    ok = E <= np.maximum(ACCEPT_REL, FACTOR * best)
    ok[:, ~np.isfinite(best)] = True        # nothing works there: no constraint
    return ok


def robust(ok_by_cell, alphas, own=None):
    """AND each cell's acceptability with that of the swept alphas directly
    above and below it (same beta). own[cell], if given, replaces the cell's
    own test. Where no method passes, the cell's own test alone is used."""
    own = own or {}
    out = {}
    for (a, b), ok in ok_by_cell.items():
        ok = own.get((a, b), ok)
        i = int(np.searchsorted(alphas, a))
        both = ok.copy()
        for k in (i - 1, i + 1):
            # the methods treat alpha = 1 exactly as a separate case, so its
            # errors say nothing about the alphas near 1 that other rows serve
            if 0 <= k < len(alphas) and alphas[k] != 1.0:
                both &= ok_by_cell[(float(alphas[k]), b)]
        none = ~both.any(axis=0)
        both[:, none] = ok[:, none]
        out[(a, b)] = both
    return out


def delegated(cell, sel, candidates):
    """Acceptability with Zolotarev judged by what cdf.py returns in its place,
    for parameters where it refuses outright (alpha = 1, beta = 0): cdf.py
    refills such points with the next method in REFILL_ORDER."""
    c = dict(cell)
    c["F_Z"] = with_refill(cell, CODES["Z"], np.arange(len(cell["xs"])))
    return acceptable(errors(c, sel, candidates))


def segment(ok, cost):
    """Fewest switches, then least run time, with every point acceptable."""
    M, N = ok.shape
    node = np.where(ok, cost[:, None], np.inf)
    D = node[:, 0].copy()
    back = np.zeros((M, N), dtype=int)
    for j in range(1, N):
        switch, arg = D.min() + SWITCH, int(np.argmin(D))
        stay = D <= switch
        back[:, j] = np.where(stay, np.arange(M), arg)
        D = np.where(stay, D, switch) + node[:, j]
    s = CODES["S"]
    if ok[s, -1]:
        D = D + np.where(np.arange(M) == s, 0.0, TAIL_PENALTY)
    labels = np.empty(N, dtype=int)
    labels[-1] = int(np.argmin(D))
    for j in range(N - 1, 0, -1):
        labels[j - 1] = back[labels[j], j]
    return labels


def to_intervals(labels, xs_cut):
    out, start = [], 0
    for j in range(1, len(labels) + 1):
        if j == len(labels) or labels[j] != labels[start]:
            lo = -np.inf if start == 0 else float(xs_cut[start - 1])
            hi = np.inf if j == len(labels) else float(xs_cut[j - 1])
            out.append((lo, hi, int(labels[start])))
            start = j
    return out


def with_refill(cell, code, idx):
    F = cell[f"F_{METHODS[code]}"][idx].copy()
    for m in REFILL_ORDER:
        miss = ~np.isfinite(F)
        F[miss] = cell[f"F_{m}"][idx][miss]
    return F


def piecewise(cell, intervals, idx):
    xs = cell["xs"][idx]
    F = np.full(xs.shape, np.nan)
    for lo, hi, code in intervals:
        mask = (xs > lo) & (xs <= hi)
        F[mask] = with_refill(cell, code, idx)[mask]
    return F


def scored(cell, F, idx):
    F_ref, S_ref = cell["F_ref"][idx], cell["S_ref"][idx]
    slack = 2.0 * np.spacing(np.abs(F_ref))
    abs_err = np.abs(F - F_ref)
    rel_err = np.maximum(abs_err - slack, 0.0) / np.maximum(np.minimum(F_ref, S_ref), slack)
    rel_err = np.where(np.minimum(F_ref, S_ref) >= REL_REPORT_FLOOR, rel_err, 0.0)
    return abs_err, rel_err


def export(table, out_dir):
    alphas = np.array(sorted({a for a, _ in table}))
    betas = np.array(sorted({b for _, b in table}))
    width = max(len(v) for v in table.values())
    bounds = np.full((len(alphas), len(betas), width), np.inf)
    codes = np.full((len(alphas), len(betas), width), -1.0)
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for k, (_, hi, c) in enumerate(table[(float(a), float(b))]):
                bounds[i, j, k] = hi
                codes[i, j, k] = c
    for name, values in zip(TABLE_FILES, (bounds, codes)):
        np.savez_compressed(Path(out_dir) / name, grid_0=alphas, grid_1=betas, values=values,
                            method="nearest", bounds_error=False, fill_value=np.nan,
                            fill_value_is_none=True)
    return alphas.size, betas.size, width


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=sweep.DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--candidates", default="ZST",
                    help="methods allowed in the table (default ZST; add I for numerical "
                         "integration, which cdf.py would then have to evaluate again)")
    ap.add_argument("--write-package-data", action="store_true",
                    help=f"also copy the table into {PACKAGE_DATA}")
    ap.add_argument("--allow-stale", action="store_true")
    ap.add_argument("--no-neighbours", action="store_true",
                    help="judge each alpha row on its own (accurate on the grid, "
                         "less so for alphas between rows near alpha = 1)")
    args = ap.parse_args()

    candidates = tuple(args.candidates.upper())
    swept = load_cells(args.cache, args.allow_stale)          # table rows and guard rows
    rows_in_table = {float(a) for a in sweep.ALPHAS}
    cells = {k: c for k, c in swept.items() if k[0] in rows_in_table}
    xs = sweep.XS
    sel = np.arange(1, len(xs), 2)      # selection points
    cut = np.arange(2, len(xs), 2)      # their geometric midpoints
    val = np.arange(1, len(xs))         # every x > 0

    cost = np.array([np.median([c[f"t_{m}"] for c in cells.values()
                                if np.isfinite(c[f"F_{m}"]).any()] or [1.0])
                     for m in METHODS]) * 1e3

    ok_by_cell = {k: acceptable(errors(c, sel, candidates)) for k, c in swept.items()}
    if not args.no_neighbours:
        own = {k: delegated(c, sel, candidates) for k, c in swept.items()
               if not np.isfinite(c["F_Z"]).any()}
        ok_by_cell = robust(ok_by_cell, np.array(sorted({a for a, _ in swept})), own)

    table, rows, report = {}, [], []
    for (a, b), cell in cells.items():
        labels = segment(ok_by_cell[(a, b)], cost)
        intervals = to_intervals(labels, xs[cut])
        table[(a, b)] = intervals

        F = piecewise(cell, intervals, val)
        abs_err, rel_err = scored(cell, F, val)
        on_grid = np.isin(val, sel)
        jumps = []
        for k in range(len(intervals) - 1):
            j = np.nonzero(xs == intervals[k][1])[0]
            jumps.append(abs(with_refill(cell, intervals[k][2], j)[0]
                             - with_refill(cell, intervals[k + 1][2], j)[0]))
        report.append(dict(
            alpha=a, beta=b, n=len(intervals),
            desc=" ".join(f"{METHODS[c]}<={hi:.4g}" for _, hi, c in intervals),
            max_abs=float(abs_err.max()),
            max_rel_grid=float(rel_err[on_grid].max()),
            max_rel_off=float(rel_err[~on_grid].max()),
            max_jump=float(max(jumps, default=0.0)),
            ref_qerr=float(np.max(np.where(cell["S_ref"] > 1e-15, cell["qerr"], 0.0))),
        ))
        for lo, hi, code in intervals:
            m = (xs[val] > lo) & (xs[val] <= hi)
            rows.append((a, b, lo, hi, METHODS[code], float(abs_err[m].max()),
                         float(rel_err[m].max()), float(np.median(rel_err[m]))))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "switching_table.csv", "w") as f:
        f.write("alpha,beta,x_lo,x_hi,method,max_abs_err,max_rel_err,median_rel_err\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in rows)
    with open(args.out / "cell_report.csv", "w") as f:
        f.write(",".join(report[0]) + "\n")
        f.writelines(",".join(str(v) for v in r.values()) + "\n" for r in report)
    shape = export(table, args.out)

    def q(key):
        v = np.array([r[key] for r in report])
        return f"median {np.median(v):.1e}  p99 {np.quantile(v, .99):.1e}  max {v.max():.1e}"

    lines = [
        f"candidates {''.join(candidates)}; method source {sweep.method_source_hash()}; "
        f"reference v{sweep.R.REFERENCE_VERSION}; "
        f"alpha neighbours {'off' if args.no_neighbours else 'on'}",
        f"table {shape[0]} alphas x {shape[1]} betas x {shape[2]} intervals",
        f"median ms per point: " + ", ".join(f"{m} {c:.3g}" for m, c in zip(METHODS, cost)),
        f"intervals per cell: {dict(sorted(Counter(r['n'] for r in report).items()))}",
        f"intervals per method: {dict(Counter(r[4] for r in rows))}",
        f"per-cell max abs error, all x > 0  : {q('max_abs')}",
        f"per-cell max rel error, selection x: {q('max_rel_grid')}",
        f"per-cell max rel error, off-grid x : {q('max_rel_off')}",
        f"per-cell max jump at a cut         : {q('max_jump')}",
        f"reference quad error (rel, S>1e-15): {q('ref_qerr')}",
        "worst cells by abs error:",
    ] + [f"  alpha={r['alpha']:.3f} beta={r['beta']:+.2f}  abs {r['max_abs']:.1e}  "
         f"jump {r['max_jump']:.1e}  {r['desc']}"
         for r in sorted(report, key=lambda r: -r["max_abs"])[:8]]
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"written to {args.out}")

    if args.write_package_data:
        for name in TABLE_FILES:
            shutil.copy2(args.out / name, PACKAGE_DATA / name)
        print(f"copied the table into {PACKAGE_DATA}; now run check_table.py and the tests")


if __name__ == "__main__":
    main()
