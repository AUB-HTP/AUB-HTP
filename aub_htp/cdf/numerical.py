"""
Alpha-stable cdf by numerical integration of the pdf wrapper.

- F(x) = F(0) + int_0^x f(t) dt, with quad over the interpolated pdf from
  aub_htp.pdf.
- Valid for every 0 < alpha <= 2 and -1 <= beta <= 1, in standard form
  (gamma = 1, delta = 0). Pass standardized x, as the wrapper in cdf.py
  does. Raises nothing for unsupported parameters.
- Accuracy is limited by the interpolated pdf rather than by quad. Against
  the Gil-Pelaez reference, the error measured up to 1.4e-4 for alpha != 1
  (worst in the tails near alpha = 1, e.g. alpha = 0.95, x = 5) and 4e-5
  for alpha = 1.
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import quad

from aub_htp.cdf.zolotarev import generate_cdf_one_point as zolotarev_cdf_one_point
from aub_htp.pdf import generate_alpha_stable_pdf
from aub_htp.pdf.zolotarev import theta0_stable

# Absolute tolerance for quad over the interpolated pdf.
NUMERICAL_EPSABS = 1e-8


@lru_cache(maxsize=None)
def cdf_at_zero(alpha, beta):
    """
    F(0) in standard form (gamma = 1, delta = 0). Cached on (alpha, beta),
    since it is the same for every x.
    - alpha != 1: the closed form 1/2 - theta0/pi.
    - alpha = 1, beta = 0 (Cauchy): 1/2 by symmetry.
    - alpha = 1, beta != 0: no closed form, so the Zolotarev integral at x = 0,
      computed with quad.
    """
    if alpha != 1:
        return 0.5 - theta0_stable(alpha, beta) / np.pi
    if beta == 0:
        return 0.5
    return zolotarev_cdf_one_point(0.0, 1.0, beta)


def generate_cdf_one_point(x, alpha, beta):
    """
    Numerically compute the CDF by integrating the AUB HTP PDF.

        F(x) = ∫_{-∞}^{x} f(t) dt
    """

    pdf = lambda t: generate_alpha_stable_pdf(np.array([t]), alpha, beta)[0]

    # Mass left of the origin, from cdf_at_zero. Integrating the interpolated
    # pdf over (-inf, 0] instead is off by up to ~6e-5 for alpha != 1 and
    # ~6e-3 for alpha = 1, and differently for beta and -beta, so the
    # assembled cdf jumped at x = 0.
    mass_left_of_origin = cdf_at_zero(alpha, beta)

    # F(x) = F(0) + int_0^x f(t) dt, which for x < 0 subtracts int_x^0 f(t) dt.
    value, _ = quad(pdf, 0, x, epsabs=NUMERICAL_EPSABS)

    return mass_left_of_origin + value


def generate_cdf(X, alpha, beta):
    """
    Vectorized wrapper for the numerical CDF. Accepts a scalar or an array,
    and returns an array of the same shape (a scalar becomes shape (1,)).
    """

    X = np.atleast_1d(np.asarray(X, dtype=float))

    return np.array(
        [generate_cdf_one_point(x, alpha, beta) for x in X.ravel()]
    ).reshape(X.shape)