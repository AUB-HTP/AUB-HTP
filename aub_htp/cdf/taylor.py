"""
Taylor series of the alpha-stable cdf at the origin (S1, standard form).

- F(x) = F(0) + sum_k f^(k)(0) x^(k+1) / (k+1)!, with F(0) = 1/2 - theta0/pi.
- alpha > 1: converges for every x, but is only accurate while its terms stay
  small; beyond that it returns nan (from |x| of about 5.75 at alpha = 2).
- alpha < 1: only asymptotic, so usable for very small x; returns nan where
  it does not converge.
- Raises NotImplementedError for alpha = 1.
- The Zolotarev cdf uses it for alpha > 1 and 0 < x < TAYLOR_MAX_X.
"""

import numpy as np
from scipy.special import gammaln

from aub_htp.pdf.zolotarev import theta0_stable


# Below this x the Zolotarev cdf uses the series at the origin for alpha > 1.
TAYLOR_MAX_X = 1e-2

# Largest term times machine epsilon above which the sum is rejected. The
# rounding error measured 25-60 times this, so accepted values are good to
# about 1e-12.
TAYLOR_CANCELLATION_TOL = 1e-14

# (-i)^k for k mod 4, exactly: (-1j) ** k in floating point picks up a real
# part of order 1e-15 from k = 101 on, e.g. (-1j) ** 101 = 4.4e-15 - 1j.
POWERS_OF_MINUS_I = (1, -1j, -1, 1j)


def taylor_cdf_near_zero(x, alpha, theta0, max_terms=200, tol=1e-17):
    """
    Taylor series of the cdf at the origin, for alpha != 1 and small x > 0.

        F(x) = F(0) + sum_k f^(k)(0) x^(k+1) / (k+1)!
        F(0) = 1/2 - theta0/pi
        f^(k)(0) = Gamma((k+1)/alpha) cos(alpha theta0)^((k+1)/alpha)
                   Re[(-i)^k e^{i(k+1) theta0}] / (pi alpha)

    - f^(k)(0) comes from differentiating the inverse Fourier transform of the
      characteristic function k times at x = 0.
    - Convergent for every x when alpha > 1. For alpha < 1 it is only
      asymptotic, so it is usable for very small x only.
    - Near x = 0 the Zolotarev integral loses F(x) - F(0), which is of size
      f(0) x, against quad's tolerance; the series computes it directly.
    - Terms are computed in log space. Convergence is judged on the term
      magnitude without the Re[...] factor: odd terms vanish exactly when
      beta = 0.
    - Returns None if the series has not converged within max_terms, so the
      caller can fall back to another method.
    - Also returns None if it converged through cancellation: at larger x the
      terms grow far above the sum before they fall, and rounding of order
      eps times the largest term is left in the result. At alpha = 2, x = 10
      the terms reach 3e8 and the sum is off by 4.5e-6.
    """
    total = 0.5 - theta0 / np.pi
    log_scale = np.log(np.cos(alpha * theta0)) / alpha + np.log(x)
    largest_magnitude = 0.0

    for k in range(max_terms):
        log_magnitude = (
            gammaln((k + 1) / alpha) - np.log(alpha)
            + (k + 1) * log_scale - gammaln(k + 2)
        )
        magnitude = np.exp(log_magnitude) / np.pi
        largest_magnitude = max(largest_magnitude, magnitude)
        total += magnitude * np.real(POWERS_OF_MINUS_I[k % 4] * np.exp(1j * (k + 1) * theta0))

        if magnitude < tol * abs(total):
            if largest_magnitude * np.finfo(float).eps > TAYLOR_CANCELLATION_TOL:
                return None
            return total

    return None


def generate_cdf_one_point(x, alpha, beta):
    """
    Taylor cdf at one point.

    - x < 0 uses the reflection identity F(x; alpha, beta) = 1 - F(-x; alpha, -beta).
    - Raises NotImplementedError for alpha = 1, where theta0 is not defined by
      the alpha != 1 formula.
    - Returns nan where the series does not converge within max_terms, or
      converges only through cancellation.
    """
    if alpha == 1:
        raise NotImplementedError("Taylor cdf: alpha = 1 is not implemented.")

    if x < 0:
        return 1.0 - generate_cdf_one_point(-x, alpha, -beta)

    theta0 = theta0_stable(alpha, beta)
    if x == 0:
        return 0.5 - theta0 / np.pi

    value = taylor_cdf_near_zero(x, alpha, theta0)
    return np.nan if value is None else value


def generate_cdf(X, alpha, beta):
    """
    Vectorized wrapper. Accepts a scalar or an array, and returns an array of
    the same shape (a scalar becomes shape (1,)).
    """
    X = np.atleast_1d(np.asarray(X, dtype=float))
    return np.array(
        [generate_cdf_one_point(x, alpha, beta) for x in X.ravel()]
    ).reshape(X.shape)
