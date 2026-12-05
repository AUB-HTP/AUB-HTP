"""
High-precision reference for the alpha-stable survival S(x) = P(X > x), x >= 0,
in the package's standard form (S1, gamma = 1, delta = 0), computed with mpmath.

It replaces scipy.stats.levy_stable as the benchmark: scipy snaps x to the
origin within 0.005 * alpha**(1/alpha), disagrees with the convergent Taylor
series near the origin even with snapping off, its sf() underflows to 0 in the
alpha > 1 tail, and at alpha = 1, beta = 0.2, x = 1585 it returns exactly 1
where the cdf is 0.99976.

Accuracy: at the sweep's 30 digits the worst relative error measured is
about 1e-19 (against the same integral at 45 digits), a thousand times finer
than double precision. The quad error estimate is returned with every value,
so the sweep can flag points where it is not small. validate_reference.py
checks the formula against the Levy closed form, the convergent Skorohod
(alpha < 1) and Taylor (alpha > 1) series in high precision, and an
independent Gil-Pelaez inversion of the characteristic function, and checks
the 30 digits against 45.

Formulas (Zolotarev 4.5.2-4.5.4, the same ones the package integrates in
double precision), written so that no case subtracts nearly equal numbers:

  alpha != 1, theta0 = arctan(beta tan(pi alpha / 2)) / alpha,
      g(theta) = x^(alpha/(alpha-1)) V(theta) on (-theta0, pi/2)
      alpha < 1:  S = (1/pi) int -expm1(-g)      (= 1/2 + theta0/pi - I/pi)
      alpha > 1:  S = (1/pi) int exp(-g)
  alpha = 1, beta > 0:
      g(theta) = exp(-pi x / (2 beta)) V1(theta) on (-pi/2, pi/2)
      S = (1/pi) int -expm1(-g)                  (= 1 - F)
  alpha = 1, beta < 0:  S(x; beta) = F(-x; -beta) = (1/pi) int exp(-g(-x, -beta))
  closed forms: alpha = 2 (N(0, 2)), alpha = 1 with beta = 0 (Cauchy).
"""

import numpy as np
import mpmath as mp

# Bump REFERENCE_VERSION whenever the computation below changes: the sweep
# recomputes cached reference values whose version differs.
REFERENCE_VERSION = 2
DPS = 30
LEVELS = (-40.0, -10.0, -3.0, 0.0, 2.0, 4.0)   # log g levels used as breakpoints
GRID = 4000


def _breakpoints(log_g_np, lo, hi):
    """
    Approximate theta where log g crosses LEVELS, from a dense double grid.
    The grid is uniform plus geometric towards both ends (down to 1e-15 of the
    width): near alpha = 1 and in the tails the integrand falls from 1 to 0
    within ~1e-4 of an end, finer than any uniform grid of this size.
    """
    w = hi - lo
    d = w * np.geomspace(1e-15, 0.5, GRID // 2)
    t = np.unique(np.concatenate([np.linspace(lo, hi, GRID + 2)[1:-1], lo + d, hi - d]))
    t = t[(t > lo) & (t < hi)]
    with np.errstate(all="ignore"):
        v = log_g_np(t)
    pts = []
    for level in LEVELS:
        d = v - level
        ok = np.isfinite(d)
        idx = np.nonzero(ok[:-1] & ok[1:] & (np.sign(d[:-1]) != np.sign(d[1:])))[0]
        for i in idx:
            # linear interpolation inside the bracket
            t0, t1, d0, d1 = t[i], t[i + 1], d[i], d[i + 1]
            pts.append(t0 - d0 * (t1 - t0) / (d1 - d0))
    pts = sorted(p for p in set(pts) if lo < p < hi)
    return pts


def _integrate(h, lo, hi, pts):
    nodes = [lo] + [mp.mpf(p) for p in pts] + [hi]
    val, err = mp.quad(h, nodes, error=True, maxdegree=10)
    return val, err


def sf(x, alpha, beta, dps=DPS):
    """Survival P(X > x) for x >= 0, as an mpf. Returns (S, quad_error_estimate)."""
    with mp.workdps(dps):
        a = mp.mpf(float(alpha))
        b = mp.mpf(float(beta))
        xm = mp.mpf(float(x))
        pi = mp.pi

        if alpha == 2:
            return mp.erfc(xm / 2) / 2, mp.mpf(0)

        if alpha == 1 and beta == 0:
            return (mp.mpf(1) / 2 if x == 0 else mp.atan(1 / xm) / pi), mp.mpf(0)

        if alpha == 1:
            if beta > 0:
                bb, xx, h_kind = b, xm, "expm1"
            else:
                bb, xx, h_kind = -b, -xm, "exp"
            bf, xf = float(bb), float(xx)

            def log_g(t):
                return (-pi * xx / (2 * bb) + mp.log(2 / pi)
                        + mp.log((pi / 2 + bb * t) / mp.cos(t))
                        + (pi / 2 + bb * t) * mp.tan(t) / bb)

            def log_g_np(t):
                return (-np.pi * xf / (2 * bf) + np.log(2 / np.pi)
                        + np.log((np.pi / 2 + bf * t) / np.cos(t))
                        + (np.pi / 2 + bf * t) * np.tan(t) / bf)

            lo, hi = -pi / 2, pi / 2
            lo_f, hi_f = -np.pi / 2, np.pi / 2
        else:
            theta0 = mp.atan(b * mp.tan(pi * a / 2)) / a
            if x == 0:
                if alpha < 1:
                    return mp.mpf(1) / 2 + theta0 / pi, mp.mpf(0)
                return mp.mpf(1) / 2 + theta0 / pi, mp.mpf(0)
            expo = a / (a - 1)
            c = mp.log(mp.cos(a * theta0)) / (a - 1)
            lx = mp.log(xm)

            def log_g(t):
                return (expo * lx + c
                        + mp.log(mp.cos(a * theta0 + (a - 1) * t) / mp.cos(t))
                        + expo * mp.log(mp.cos(t) / mp.sin(a * (t + theta0))))

            af, th0f = float(alpha), float(theta0)
            ef, cf, lxf = af / (af - 1), np.log(np.cos(af * th0f)) / (af - 1), np.log(float(x))

            def log_g_np(t):
                return (ef * lxf + cf
                        + np.log(np.cos(af * th0f + (af - 1) * t) / np.cos(t))
                        + ef * np.log(np.cos(t) / np.sin(af * (t + th0f))))

            lo, hi = -theta0, pi / 2
            lo_f, hi_f = float(lo), float(hi)
            h_kind = "expm1" if alpha < 1 else "exp"
            if hi - lo <= mp.mpf(10) ** (-dps + 2):
                return mp.mpf(0), mp.mpf(0)   # alpha < 1, beta = -1: no mass on x > 0

        def h_raw(t):
            try:
                lg = log_g(t)
            except (ValueError, ZeroDivisionError):
                return None
            if isinstance(lg, mp.mpc) or not mp.isfinite(lg):
                if lg == mp.inf:
                    return mp.mpf(0) if h_kind == "exp" else mp.mpf(1)
                if lg == -mp.inf:
                    return mp.mpf(1) if h_kind == "exp" else mp.mpf(0)
                return None
            if lg > 700:      # exp(-g) and -expm1(-g) both settle
                return mp.mpf(0) if h_kind == "exp" else mp.mpf(1)
            g = mp.exp(lg)
            return mp.exp(-g) if h_kind == "exp" else -mp.expm1(-g)

        # Limits at the two ends, used where rounding at a node within about
        # 10^-dps of an end makes a log argument non-positive. Those nodes
        # carry negligible weight; the value only has to be bounded.
        width = hi - lo
        h_lo = h_raw(lo + width * mp.mpf(10) ** (-dps // 2))
        h_hi = h_raw(hi - width * mp.mpf(10) ** (-dps // 2))
        h_lo = mp.mpf(0) if h_lo is None else h_lo
        h_hi = mp.mpf(0) if h_hi is None else h_hi
        mid = (lo + hi) / 2

        def h(t):
            v = h_raw(t)
            if v is None:
                return h_lo if t < mid else h_hi
            return v

        pts = _breakpoints(log_g_np, lo_f, hi_f)
        val, err = _integrate(h, lo, hi, pts)
        return val / pi, err / pi


def reference(xs, alpha, beta, dps=DPS):
    """
    Arrays over a grid of x >= 0:
      S    : survival as a double (no underflow until 1e-308)
      F    : correctly rounded double of 1 - S
      qerr : quad error estimate relative to S
    """
    S = np.empty(len(xs))
    F = np.empty(len(xs))
    qerr = np.empty(len(xs))
    for i, x in enumerate(xs):
        s, e = sf(x, alpha, beta, dps)
        with mp.workdps(dps):
            S[i] = float(s)
            F[i] = float(1 - s)
            qerr[i] = float(e / s) if s != 0 else 0.0
    return S, F, qerr
