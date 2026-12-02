"""
Independent reference for the alpha-stable cdf (S1, standard form), for tests.

It inverts the characteristic function with the Gil-Pelaez formula

    F(x) = 1/2 - (1/pi) int_0^inf Im[exp(-itx) phi(t)] / t dt,

so it shares no code with the four cdf methods in aub_htp.cdf. Write
exp(-itx) phi(t) = m(t) exp(i (psi(t) - x t)), with m(t) = exp(-t^alpha) and

    psi(t) = beta tan(pi alpha / 2) t^alpha      alpha != 1
    psi(t) = -(2/pi) beta t log t                alpha = 1

- Where exp(-itx) completes few periods before m(t) has decayed, the integral
  is taken directly in u = t^alpha, where the integrand decays like exp(-u).
- Otherwise the tail is taken with quad's Fourier mode (QAWF), which is built
  for oscillating integrals but is inaccurate at low frequency.
- Any IntegrationWarning raises instead of returning a value, so a test never
  compares against a bad reference.
- Validated in gil_pelaez_reference_test.py against closed forms to 1e-13.
  Against the Zolotarev cdf it agrees to 5e-12 on 1976 points with
  0.3 <= alpha <= 2 and |x| up to 1e5, none of which raise (1e-13 for
  alpha < 1). Below alpha = 0.3 it is not reliable, so it refuses it.
- Its error is larger near the origin when alpha is close to 1 and
  |beta| = 1: 2.4e-11 at alpha = 1.05, x = 1e-6, where the Taylor and
  Zolotarev cdfs both match F(0) + f(0) x to rounding.
- Beyond |x| = 1e5 it is not reliable either: at 1e6 and 1e7 quad warns, and
  at 1e8 it returned 1.002 without a warning. So it refuses |x| > 1e5, and
  raises for any result outside [0, 1].
"""

import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

GIL_PELAEZ_MIN_ALPHA = 0.3
GIL_PELAEZ_MAX_ABS_X = 1e5
GIL_PELAEZ_EPSABS = 1e-12

# m(t) = exp(-t^alpha) is below exp(-40) beyond t = 40^(1/alpha).
DECAY_EXPONENT = 40.0

# Up to this many periods of exp(-itx) over that range, integrate directly.
MAX_DIRECT_PERIODS = 100


def gil_pelaez_cdf(x, alpha, beta):
    """
    F(x; alpha, beta) in S1 standard form, by Gil-Pelaez inversion.
    - Raises ValueError for alpha < 0.3 or |x| > 1e5, outside the validated
      range.
    - Raises IntegrationWarning (as an error) if quad cannot reach its
      tolerance, and ArithmeticError for a result outside [0, 1].
    """
    if alpha < GIL_PELAEZ_MIN_ALPHA:
        raise ValueError(
            f"Gil-Pelaez reference is not reliable for alpha < {GIL_PELAEZ_MIN_ALPHA}"
        )
    if abs(x) > GIL_PELAEZ_MAX_ABS_X:
        raise ValueError(
            f"Gil-Pelaez reference is not reliable for |x| > {GIL_PELAEZ_MAX_ABS_X:g}"
        )

    value = _gil_pelaez_integral(x, alpha, beta)

    # Rounding can leave a value just outside [0, 1]; anything further out
    # means the integration failed.
    if not (-1e-12 <= value <= 1 + 1e-12):
        raise ArithmeticError(f"Gil-Pelaez reference returned {value}, outside [0, 1]")

    return value


def _gil_pelaez_integral(x, alpha, beta):
    """The inversion integral itself, without the range checks."""
    if alpha == 1:
        c = 2.0 / np.pi * beta
        psi = lambda t: -c * t * np.log(t)
    else:
        k = beta * np.tan(np.pi * alpha / 2)
        psi = lambda t: k * t ** alpha

    m = lambda t: np.exp(-t ** alpha)

    support = DECAY_EXPONENT ** (1.0 / alpha)
    periods = abs(x) * support / (2 * np.pi)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)

        if periods <= MAX_DIRECT_PERIODS:
            def integrand_in_u(u):
                if u == 0:
                    return 0.0
                t = u ** (1.0 / alpha)
                return np.exp(-u) * np.sin(psi(t) - x * t) / (alpha * u)

            # The break at u = 1 separates the integrable singularity at 0,
            # which quad otherwise mistakes for divergence.
            value, _ = quad(integrand_in_u, 0.0, DECAY_EXPONENT, points=[1.0],
                            epsabs=GIL_PELAEZ_EPSABS, epsrel=0, limit=1000)
            return 0.5 - value / np.pi

        # Up to one period directly, then the Fourier mode for the rest, using
        # sin(psi - xt) = sin(psi) cos(xt) - cos(psi) sin(xt).
        head = min(1.0, 2 * np.pi / abs(x))
        if alpha < 1:
            # In t the integrand behaves like t^(alpha - 1) at 0, which at
            # alpha = 0.3 is steep enough that quad's success depends on the
            # platform. In u = t^alpha it tends to a constant instead.
            def head_integrand(u):
                if u == 0:
                    return 0.0
                t = u ** (1.0 / alpha)
                return np.exp(-u) * np.sin(psi(t) - x * t) / (alpha * u)

            head_value, _ = quad(head_integrand, 0.0, head ** alpha,
                                 epsabs=GIL_PELAEZ_EPSABS, epsrel=0, limit=1000)
        else:
            integrand = lambda t: m(t) * np.sin(psi(t) - x * t) / t if t > 0 else 0.0
            head_value, _ = quad(integrand, 0.0, head,
                                 epsabs=GIL_PELAEZ_EPSABS, epsrel=0, limit=1000)

        with_cos = lambda t: m(t) * np.sin(psi(t)) / t
        with_sin = lambda t: m(t) * np.cos(psi(t)) / t
        cos_part, _ = quad(with_cos, head, np.inf, weight="cos", wvar=abs(x),
                           epsabs=GIL_PELAEZ_EPSABS, limlst=200, limit=1000)
        sin_part, _ = quad(with_sin, head, np.inf, weight="sin", wvar=abs(x),
                           epsabs=GIL_PELAEZ_EPSABS, limlst=200, limit=1000)
        tail_value = cos_part - np.sign(x) * sin_part

    return 0.5 - (head_value + tail_value) / np.pi
