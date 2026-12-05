"""
Check reference.py against forms that do not share its formula.

1. Levy closed form (alpha = 1/2, beta = 1).
2. Skorohod tail series, convergent for alpha < 1, summed at 200 digits.
3. Taylor series at the origin, convergent for alpha > 1, summed at 200 digits.
4. Gil-Pelaez inversion of the characteristic function, integrated panel by
   panel over its oscillation period, including the alpha = 1 tail point
   where an earlier version of the reference was off by 0.4% (its
   breakpoints were too coarse near the end of the interval).
5. The reference at the sweep's precision (reference.DPS) against itself at
   45 digits.

Checks 1-4 test the formula: the reference runs at 45 digits there (good to
about 1e-29 at worst), so a disagreement above the tolerance means a mistake
in the formula or its breakpoints. Check 5 tests that the precision the sweep
uses is enough: the table needs about 1e-16, the tolerance is 1e-18.
Each check runs only where the comparison form is well conditioned.
Takes a few minutes. Run from the repository root:
    python aub_htp/cdf/switching_table_generator/validate_reference.py
Exits non-zero if any check fails.
"""

import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as R  # noqa: E402


HIGH = 45                       # digits for the formula checks


def rel(a, b):
    with mp.workdps(60):
        a, b = mp.mpf(a), mp.mpf(b)
        return float(abs(a - b) / abs(b)) if b != 0 else float(abs(a - b))


def skorohod_series(x, alpha, beta, dps=200):
    with mp.workdps(dps):
        a, b, x = mp.mpf(alpha), mp.mpf(beta), mp.mpf(x)
        t = mp.tan(mp.pi * a / 2)
        psi, fac = mp.pi * a / 2 + mp.atan(b * t), mp.sqrt(1 + b * b * t * t)
        s = mp.mpf(0)
        for n in range(1, 20000):
            mag = mp.gamma(n * a + 1) / mp.factorial(n) * fac ** n * x ** (-a * n)
            s += (-1) ** (n - 1) * mag * mp.sin(n * psi) / (mp.pi * a * n)
            if n > 20 and mag < mp.mpf(10) ** -45 * abs(s):
                return s
        return mp.nan


def taylor_series(x, alpha, beta, dps=200):
    with mp.workdps(dps):
        a, b, x = mp.mpf(alpha), mp.mpf(beta), mp.mpf(x)
        th0 = mp.atan(b * mp.tan(mp.pi * a / 2)) / a
        F, ca = mp.mpf(1) / 2 - th0 / mp.pi, mp.cos(a * th0)
        for k in range(20000):
            mag = mp.gamma((k + 1) / a) * ca ** ((k + 1) / a) / (mp.pi * a) * x ** (k + 1) / mp.factorial(k + 1)
            F += mag * mp.re((1, -1j, -1, 1j)[k % 4] * mp.exp(1j * (k + 1) * th0))   # exact (-i)^k
            if k > 10 and mag < mp.mpf(10) ** -45:
                return 1 - F
        return mp.nan


def gil_pelaez_sf(x, alpha, beta, dps=35):
    """S(x) = 1/2 + (1/pi) int_0^inf Im[exp(-itx) phi(t)] / t dt, S1 standard form."""
    with mp.workdps(dps):
        a, b, x = mp.mpf(alpha), mp.mpf(beta), mp.mpf(x)
        if alpha == 1:
            log_phi = lambda t: -t * (1 + 1j * b * (2 / mp.pi) * mp.log(t))
        else:
            log_phi = lambda t: -t ** a * (1 - 1j * b * mp.tan(mp.pi * a / 2))
        f = lambda t: mp.im(mp.exp(-1j * t * x + log_phi(t))) / t
        t_max = (mp.mpf(dps + 5) * mp.log(10)) ** (1 / a)          # |phi| < 10^-(dps+5) beyond
        period = 2 * mp.pi / x
        nodes = [mp.mpf(0)] + [period * k for k in range(1, int(t_max / period) + 1)] + [t_max]
        return mp.mpf(1) / 2 + mp.quad(f, nodes) / mp.pi


CHECKS = []


def check(name, tol):
    def wrap(fn):
        CHECKS.append((name, tol, fn))
        return fn
    return wrap


@check("Levy closed form, alpha=0.5 beta=1", 1e-25)
def _():
    for x in (1e-4, 1e-2, 0.3, 1, 10, 1e3, 1e4):
        with mp.workdps(60):
            exact = mp.erf(1 / mp.sqrt(2 * mp.mpf(x)))
        yield rel(R.sf(x, 0.5, 1.0, HIGH)[0], exact)


@check("Skorohod convergent series, alpha < 1", 1e-25)
def _():
    for a, b in ((0.1, 0.0), (0.3, -0.8), (0.5, 0.5), (0.8, -0.5), (0.9, 0.9), (0.95, -0.3), (0.2, -0.95)):
        for x in (1e-3, 0.1, 1, 10, 1e4):
            if (a >= 0.8 and x < 10) or (a > 0.5 and x < 0.1):
                continue    # the series needs too many terms there
            yield rel(R.sf(x, a, b, HIGH)[0], skorohod_series(x, a, b))


@check("Taylor convergent series, alpha > 1", 1e-25)
def _():
    for a, b in ((1.1, 0.3), (1.5, -0.7), (1.8, 0.8), (1.99, 0.5), (1.3, -1.0), (1.05, 1.0)):
        for x in (1e-6, 1e-3, 0.1, 1, 3):
            yield rel(R.sf(x, a, b, HIGH)[0], taylor_series(x, a, b))


@check("Gil-Pelaez inversion (incl. alpha=1 tail)", 1e-19)   # limited by the inversion
def _():
    for a, b, x in ((0.5, 0.5, 10.0), (1.5, 0.5, 10.0), (1.5, -0.7, 1.0),
                    (1.0, 0.5, 1.0), (1.0, -0.5, 3.0), (1.0, 0.2, 10 ** 3.2)):
        yield rel(R.sf(x, a, b, HIGH)[0], gil_pelaez_sf(x, a, b))


@check(f"sweep precision, {R.DPS} vs {HIGH} digits", 1e-18)
def _():
    for a, b in ((1.0, 0.5), (1.0, -0.5), (1.0, 1.0), (1.0, -0.1), (0.98, 0.3), (1.02, -0.9),
                 (0.1, 1.0), (1.95, -1.0), (1.05, -0.5), (0.2, -0.95), (1.99, 0.5), (0.3, -0.8)):
        for x in (1e-6, 1e-3, 0.1, 1, 3, 30, 1e3, 1e4):
            low, high = R.sf(x, a, b, R.DPS)[0], R.sf(x, a, b, HIGH)[0]
            if high > mp.mpf(10) ** -300:       # skip survivals below double range
                yield rel(low, high)


def main():
    failed = 0
    for name, tol, fn in CHECKS:
        t0 = time.time()
        values = list(fn())
        worst = max(values)
        ok = worst <= tol
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:45s} worst rel diff {worst:.1e} "
              f"(tol {tol:.0e}, {len(values)} points, {time.time() - t0:.0f}s)", flush=True)
    print("all checks passed" if not failed else f"{failed} checks failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
