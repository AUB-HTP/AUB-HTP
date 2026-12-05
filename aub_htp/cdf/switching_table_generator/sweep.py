"""
Stage 1 of 3: evaluate the reference and every CDF method on the grid.

For each (alpha, beta) cell this stores, in cache/<cell>.npz:
- the mpmath reference (reference.py) on XS: survival S, cdf F, and the
  quad error estimate,
- each method's cdf on XS (nan where it refuses or fails) and its time per
  point.

Re-running only redoes what is out of date:
- the reference is recomputed when reference.REFERENCE_VERSION changes,
- the method curves are recomputed when the source of the methods changes
  (hash of aub_htp/cdf/*.py except cdf.py, and of aub_htp/pdf/, which the
  numerical method integrates). After improving a method, a re-run therefore
  takes 10 to 20 minutes instead of the 5 to 8 hours the reference costs
  (about 30 CPU-hours; with 4 to 6 workers).

Run from the repository root:
    python aub_htp/cdf/switching_table_generator/sweep.py [--workers N]

Then select_table.py, then check_table.py; see README.md.
"""

import argparse
import hashlib
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for path in (str(REPO_ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

import reference as R  # noqa: E402

DEFAULT_CACHE = HERE / "cache"

# Grid. alpha is finer below 0.6, where switch points move fastest, and
# around 1, where the formulas change; the table is read with
# nearest-neighbour lookup, so every alpha uses the closest row.
ALPHAS = np.round(np.unique(np.concatenate([
    np.arange(0.10, 0.60, 0.05),
    np.arange(0.60, 1.95, 0.10),
    [1.90, 1.95, 2.00],
    [0.95, 0.98, 1.02, 1.05],
])), 3)
BETAS = np.round(np.linspace(-1.0, 1.0, 21), 3)

# Guard rows: swept like the others but not written into the table.
# select_table.py checks the rows beside them against them, so that the alphas
# between 0.98 and 1.02 that those rows serve stay accurate (see its docstring).
GUARD_ALPHAS = np.array([0.99, 1.01])
SWEEP_ALPHAS = np.unique(np.concatenate([ALPHAS, GUARD_ALPHAS]))

# x grid: 0, then 401 log-spaced points on [1e-6, 1e4]. The odd entries of
# the log-spaced part (201 points) are where methods are selected; the even
# ones are their geometric midpoints, where cuts are placed and where the
# selection is validated off-grid.
XS = np.concatenate([[0.0], np.logspace(-6, 4, 401)])

METHODS = ("Z", "I", "S", "T")      # table codes 0, 1, 2, 3


def method_source_hash():
    """Hash of the code the method curves depend on."""
    cdf_dir = REPO_ROOT / "aub_htp" / "cdf"
    pdf_dir = REPO_ROOT / "aub_htp" / "pdf"
    files = sorted(p for p in cdf_dir.glob("*.py") if p.name != "cdf.py")
    files += sorted(p for p in pdf_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(REPO_ROOT).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def cell_path(cache, alpha, beta):
    return Path(cache) / f"a{alpha:.3f}_b{beta:+.3f}.npz"


def method_functions():
    from aub_htp.cdf.zolotarev import generate_cdf as Z
    from aub_htp.cdf.numerical import generate_cdf as I
    from aub_htp.cdf.skorohod import generate_cdf as S
    from aub_htp.cdf.taylor import generate_cdf as T
    return {"Z": Z, "I": I, "S": S, "T": T}


def evaluate_method(fn, xs, alpha, beta, vectorized):
    """cdf per point; nan where the method raises or returns a non-finite value."""
    out = np.full(xs.shape, np.nan)
    if vectorized:
        try:
            out[:] = np.asarray(fn(xs, alpha, beta), dtype=float)
        except Exception:
            pass
    else:
        for i, x in enumerate(xs):
            try:
                out[i] = float(np.asarray(fn(np.array([x]), alpha, beta), dtype=float)[0])
            except NotImplementedError:
                break               # refused for these parameters: whole curve is nan
            except Exception:
                pass
    return np.where(np.isfinite(out), out, np.nan)


def run_cell(job):
    try:
        return _run_cell(*job)
    except Exception as exc:        # keep the pool alive; a re-run retries the cell
        return job[0], job[1], 0.0, f"ERROR {type(exc).__name__}: {exc}"[:200]


def _run_cell(alpha, beta, cache, src_hash):
    warnings.filterwarnings("ignore")
    path = cell_path(cache, alpha, beta)
    old = dict(np.load(path)) if path.exists() else {}
    same_grid = "xs" in old and np.array_equal(old["xs"], XS)

    need_ref = not same_grid or int(old.get("reference_version", -1)) != R.REFERENCE_VERSION
    need_methods = not same_grid or str(old.get("method_hash", "")) != src_hash
    if not (need_ref or need_methods):
        return alpha, beta, 0.0, "up to date"

    t0 = time.time()
    out = {"alpha": alpha, "beta": beta, "xs": XS}
    if need_ref:
        S_ref, F_ref, qerr = R.reference(XS, alpha, beta)
        out.update(S_ref=S_ref, F_ref=F_ref, qerr=qerr,
                   reference_version=R.REFERENCE_VERSION,
                   t_ref=(time.time() - t0) / len(XS))
    else:
        out.update({k: old[k] for k in ("S_ref", "F_ref", "qerr", "reference_version", "t_ref")})

    if need_methods:
        fns = method_functions()
        for m in METHODS:
            t = time.time()
            out[f"F_{m}"] = evaluate_method(fns[m], XS, alpha, beta, vectorized=(m == "S"))
            out[f"t_{m}"] = (time.time() - t) / len(XS)
        out["method_hash"] = src_hash
    else:
        out.update({k: old[k] for k in old if k.startswith(("F_", "t_")) or k == "method_hash"})

    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)

    what = "+".join(w for w, need in (("reference", need_ref), ("methods", need_methods)) if need)
    flagged = int(np.sum((out["qerr"] > 1e-20) & (out["S_ref"] > 1e-15)))
    note = f"  ({flagged} reference points with quad error > 1e-20)" if flagged else ""
    return alpha, beta, time.time() - t0, f"{what}{note}"


def lower_priority():
    """Run below normal priority so the machine stays usable; workers inherit it."""
    try:
        if sys.platform == "win32":
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x4000
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="worker processes (default: half the CPUs; each needs ~150 MB)")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--alphas", type=float, nargs="*", help="only these grid alphas")
    ap.add_argument("--betas", type=float, nargs="*", help="only these grid betas")
    ap.add_argument("--normal-priority", action="store_true", help="do not lower the priority")
    args = ap.parse_args()

    if not args.normal_priority:
        lower_priority()
    args.cache.mkdir(parents=True, exist_ok=True)
    for stale in args.cache.glob("*.tmp.npz"):
        stale.unlink()

    src_hash = method_source_hash()
    cells = [(float(a), float(b)) for a in SWEEP_ALPHAS for b in BETAS
             if (not args.alphas or np.isclose(args.alphas, a).any())
             and (not args.betas or np.isclose(args.betas, b).any())]
    cells.sort(key=lambda ab: abs(ab[0] - 1.0))     # alpha near 1 first
    jobs = [(a, b, str(args.cache), src_hash) for a, b in cells]

    print(f"{len(jobs)} cells, {len(XS)} x each, {args.workers} workers, "
          f"reference v{R.REFERENCE_VERSION}, method source {src_hash}", flush=True)
    t0, errors = time.time(), 0
    with Pool(args.workers) as pool:
        for k, (a, b, dt, status) in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            errors += status.startswith("ERROR")
            print(f"[{k:4d}/{len(jobs)}] alpha={a:5.3f} beta={b:+.2f}  {status}  "
                  f"{dt:6.1f}s  elapsed {time.time() - t0:6.0f}s", flush=True)
    print(f"sweep complete: {errors} errors" + ("; re-run to retry them" if errors else ""), flush=True)


if __name__ == "__main__":
    main()
