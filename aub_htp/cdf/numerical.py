"""
Alpha-stable cdf by numerical integration of the pdf wrapper.

- F(x) = F(0) + int_0^x f(t) dt, with quad over the interpolated pdf from
  aub_htp.pdf.
- Valid for every 0 < alpha <= 2 and -1 <= beta <= 1, in any location and
  scale (gamma, delta). Raises nothing for unsupported parameters.
- In standard form (gamma = 1, delta = 0) F(0) is exact; otherwise it is
  integrated from -inf as well.
- Accuracy is limited by the interpolated pdf rather than by quad. Against
  the Zolotarev cdf, the error measured up to about 5e-5 for alpha != 1
  (worst in the far tail for alpha < 1) and 3e-5 for alpha = 1.
"""

import numpy as np
from scipy.integrate import quad

from aub_htp.cdf.zolotarev import generate_cdf_one_point as zolotarev_cdf_one_point
from aub_htp.pdf import generate_alpha_stable_pdf
from aub_htp.pdf.zolotarev import theta0_stable


def exact_cdf_at_zero(alpha, beta):
    """
    F(0) in standard form (gamma = 1, delta = 0).
    - alpha != 1: the closed form 1/2 - theta0/pi.
    - alpha = 1, beta = 0 (Cauchy): 1/2 by symmetry.
    - alpha = 1, beta != 0: no closed form, so the Zolotarev integral at x = 0,
      which is accurate to rounding there.
    """
    if alpha != 1:
        return 0.5 - theta0_stable(alpha, beta) / np.pi
    if beta == 0:
        return 0.5
    return zolotarev_cdf_one_point(0.0, 1.0, beta)


def generate_cdf_one_point(x, alpha, beta, gamma=1.0, delta=0.0, epsabs=1e-8):
    """
    Numerically compute the CDF by integrating the AUB HTP PDF.

        F(x) = ∫_{-∞}^{x} f(t) dt
    """

    pdf = lambda t: generate_alpha_stable_pdf(np.array([t]), alpha, beta, gamma, delta)[0]

    # Mass left of the origin. In standard form (gamma = 1, delta = 0) it is
    # known exactly. Integrating the interpolated pdf over (-inf, 0] instead
    # is off by up to ~6e-5 for alpha != 1 and ~6e-3 for alpha = 1, and
    # differently for beta and -beta, so the assembled cdf jumped at x = 0.
    if gamma == 1 and delta == 0:
        cdf_at_zero = exact_cdf_at_zero(alpha, beta)
    else:
        cdf_at_zero, _ = quad(pdf, -np.inf, 0, epsabs=epsabs)

    # F(x) = F(0) + int_0^x f(t) dt, which for x < 0 subtracts int_x^0 f(t) dt.
    value, _ = quad(pdf, 0, x, epsabs=epsabs)

    return cdf_at_zero + value


def generate_cdf(X, alpha, beta, gamma=1.0, delta=0.0, epsabs=1e-8):
    """
    Vectorized wrapper for the numerical CDF. Accepts a scalar or an array,
    and returns an array of the same shape (a scalar becomes shape (1,)).
    """

    X = np.atleast_1d(np.asarray(X, dtype=float))

    return np.array(
        [generate_cdf_one_point(x, alpha, beta, gamma, delta, epsabs) for x in X.ravel()]
    ).reshape(X.shape)