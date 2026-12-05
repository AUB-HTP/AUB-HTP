# Switching table generator

`generate_alpha_stable_cdf` (`aub_htp/cdf/cdf.py`) picks, for each
(alpha, beta), which method evaluates the CDF on which range of x > 0.
That choice is stored in `aub_htp/cdf/data/switching_interpolator_boundaries.npz`
and `switching_interpolator_methods.npz`. This folder holds the code that
produces those two files, so the table can be rebuilt after a method changes.

It is not part of the installed package: `pyproject.toml` excludes this
folder from the wheel, which ships only the `.npz` files it produces.

## When to regenerate

After changing `zolotarev.py`, `skorohod.py` or `taylor.py`, or after adding a
method. Changes to the PDF only matter if numerical integration
(`numerical.py`, which integrates the PDF) is allowed back into the table; by
default it is not, see below.

## How to regenerate

From the repository root, with the dev dependencies installed (`mpmath` is
needed here only):

```
python aub_htp/cdf/switching_table_generator/sweep.py            # 1. reference + methods on the grid
python aub_htp/cdf/switching_table_generator/select_table.py --write-package-data   # 2. choose, export
python aub_htp/cdf/switching_table_generator/check_table.py      # 3. check the shipped cdf
pytest tests
```

1. `sweep.py` evaluates the mpmath reference and every method on the grid and
   stores one file per (alpha, beta) in `cache/` (git-ignored). It runs below
   normal priority, with half the CPUs by default (`--workers N`; each worker
   needs about 150 MB). It can be stopped and restarted: finished cells are
   kept.
   - First run: the reference dominates. It costs about 30 CPU-hours, which
     is 5 to 8 hours with 4 to 6 workers. A few cells take close to an hour
     each.
   - Later runs redo only what is out of date. The method curves are redone
     when the method source changes (a hash of `aub_htp/cdf/*.py` except
     `cdf.py`, and of `aub_htp/pdf/`), which takes 10 to 20 minutes. The
     reference is redone only when `REFERENCE_VERSION` in `reference.py`
     changes.
2. `select_table.py` chooses the methods, writes `out/` (git-ignored) with the
   two `.npz` files, `switching_table.csv` (every interval, with its errors),
   `cell_report.csv` (one line per cell) and `summary.txt`, and with
   `--write-package-data` copies the `.npz` files into `aub_htp/cdf/data/`.
   It refuses to run on a cache computed with other method code unless given
   `--allow-stale`.
3. `check_table.py` evaluates the public `generate_alpha_stable_cdf` (with its
   reflection for x < 0, clipping and monotone repair) on both signs of x for
   every swept cell, guard rows included, against the reference, and fails if
   any cell is worse than `--max-abs` (default 1e-9).

`validate_reference.py` checks the reference itself against forms that do not
share its formula (Lévy closed form, the convergent Skorohod and Taylor
series, Gil-Pelaez inversion) and checks that the sweep's 30 digits are
enough. It takes about 3 minutes. Run it after changing `reference.py`.

If a method's return value or refusal convention changes, also check
`generate_cdf_positive_side` in `cdf.py`: it fills points a method returns as
non-finite with Zolotarev, then Skorohod, then numerical integration, and
`select_table.py` (`REFILL_ORDER`) scores the table the same way.

## Decisions

**Reference.** The reference is the Zolotarev integral evaluated by mpmath at
30 digits (`reference.py`). It is written so that nothing cancels: it computes
the survival function directly, splits the integral at points where the
integrand changes scale, and uses closed forms at alpha = 2 and for the Cauchy
case. SciPy is not used as the reference because it is not accurate enough
here:
- it snaps x to the mode when they are close (`piecewise_x_tol_near_zeta`),
- its `sf` underflows in the alpha > 1 tail,
- it returns 1.0 at alpha = 1, beta = 0.2, x ≈ 1585, where the true value is
  0.99976.

**Error measure.** At each point the error of a method is the relative error
of whichever of F and 1 - F is smaller, so the left and right tails both
count. Two units in the last place of F are forgiven, because no double can do
better.

**Choice of methods.** A method is acceptable at a point if its error is at
most 1e-13, or at most 10 times the best method's error. Among the choices
that are acceptable everywhere, the selection uses as few switches as
possible, then the least run time. The last interval, up to infinity, goes to
the Skorohod series whenever it is acceptable at the largest x, because it is
the only method that is exact as x → ∞. Otherwise the last interval is
Zolotarev: on the alpha = 1 row, where the Skorohod series has no form for
beta ≠ 0, and at beta = -1 with alpha < 1, where F = 1 for every x > 0.
Cuts are placed halfway (on a log scale) between grid points, and the error
is also measured there.

**Alphas between rows.** The table is read with nearest-neighbour lookup, so
an alpha between two rows uses the nearer row's plan. A method therefore
counts as acceptable for a row only if it is also acceptable on the swept
alphas directly above and below, which lie at or beyond the edge of every
alpha the row serves. Without this rule, cuts to the Skorohod series near
alpha = 1 came slightly too early for alphas between rows: errors up to
5e-12, where the rows themselves were near 1e-15. The series converges more
slowly as alpha approaches 1, which is why.
- The alpha = 1 row is never used as a neighbour. At alpha = 1 exactly,
  Zolotarev uses a separate equation and refuses beta = 0, the Skorohod
  series handles only beta = 0, and the Taylor series refuses alpha = 1.
  That row's errors therefore say nothing about the alphas near 1.
- The guard rows 0.99 and 1.01 are swept but not written into the table.
  They act as the neighbours of the 0.98, 1.0 and 1.02 rows.
- At alpha = 1, beta = 0 (Cauchy), Zolotarev refuses and `cdf.py` refills
  its points with the Skorohod series, which is exact there. That row's own
  test therefore judges Zolotarev by the refilled values, so the row can
  choose Zolotarev, which suits the alphas next to 1 it also serves.
- Only alpha is covered. A beta between two rows still uses the nearer
  row's cuts. Extending the rule to beta broke some cells into many short
  intervals, and the errors it would remove are at most about 1e-12.
- `--no-neighbours` turns the rule off.

**Numerical integration is not offered** (`--candidates ZST`). It costs
about 8 times as much as Zolotarev (median over cells). On the current grid,
another method is acceptable wherever it is, except at 53 of 126,630 points.
At those points the true value is below 1e-300, and Zolotarev is within 5e-33
of it. `cdf.py` evaluates code 1 with Zolotarev so that older tables still
work. To try it again, run `select_table.py --candidates ZIST`, and
switch code 1 back to `numerical.py` in `cdf.py`.

**Grid.** alpha is spaced 0.05 apart from 0.10 to 0.55, then 0.1 apart from
0.6 to 1.9, plus 1.95 and 2.0, with extra rows at 0.95, 0.98, 1.02 and 1.05
around alpha = 1, where the formulas change. The sweep also covers the guard
rows 0.99 and 1.01 (see above), 32 alphas in all. beta runs from -1 to 1 in
steps of 0.1. x is 0 plus 401 log-spaced points on [1e-6, 1e4]: 201
selection points and the 200 midpoints between them. The table is read with
nearest-neighbour lookup in (alpha, beta).

## Results for the current table

`results/` holds `summary.txt`, `switching_table.csv`, `cell_report.csv` and
`validate_reference.txt` for the table now in `aub_htp/cdf/data/`. In short:
- 591 cells use two intervals (Zolotarev in the body, Skorohod in the tail),
  36 use one, and three (alpha 1.05 to 1.2, beta = -0.8) start with Taylor
  near the origin.
- Per-cell maximum absolute error on the grid: median 4e-16, 99th percentile
  2e-14, maximum 1.2e-12.
- The maximum is at alpha = 1.4, beta = ±0.9, at a single validation point
  x ≈ 0.17 where Zolotarev's integral is off by 1.2e-12. The selection
  points around it are within 1e-13.
- Jumps at cuts are at most 3e-15.
- Between grid rows:
  - `check_table.py` also checks the guard rows, alpha = 0.99 and 1.01 at
    every beta, which the table does not contain. Their worst error is
    2.2e-13.
  - A spot check of 56 pairs between rows (alpha, beta or both), on both
    signs of x, found at most 9.3e-13, at (0.99, 0.45). That pair lies
    between beta rows, which the neighbour rule does not cover.
  - On the same pairs, the previous table under the current `cdf.py`
    reached 5.6e-13, at (1.005, 0), where this table gives 2e-16.
  - Within about 0.001 of alpha = 1 with beta ≠ 0, for example
    (0.9995, 0.045), the Skorohod tail can be off by about 1e-12 at
    x ≈ 50. The previous table gives the same values there.
- Beyond x = 1e4 nothing is checked; the last interval simply continues.
  On the alpha = 1 row, where Zolotarev is the only method, the absolute
  error stays below 1e-13 up to x = 1e8. The relative error of the small
  tail value grows, though: up to 8e-12 at x = 1e4, 5e-9 at 1e6, and 8e-6
  to 6e-5 at 1e8. Zolotarev computes F close to 1 there, and the tail value
  1 - F loses digits to the subtraction.
  That is a limit of the methods at alpha = 1, not of the table, and the
  previous table behaves the same.
