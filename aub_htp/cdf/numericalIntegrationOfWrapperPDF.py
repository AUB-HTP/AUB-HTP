import numpy as np
from scipy.integrate import quad

from aub_htp.pdf import generate_alpha_stable_pdf
from aub_htp.pdf.zolotarev import theta0_stable


def generate_cdf_one_point(x, alpha, beta, gamma=1.0, delta=0.0, epsabs=1e-8):
    """
    Numerically compute the CDF by integrating the AUB HTP PDF.

        F(x) = ∫_{-∞}^{x} f(t) dt
    """

    pdf = lambda t: generate_alpha_stable_pdf(np.array([t]), alpha, beta, gamma, delta)[0]

    # Mass left of the origin. For alpha != 1 in standard form (gamma = 1,
    # delta = 0) it is known exactly, F(0) = 1/2 - theta0/pi. Integrating the
    # interpolated pdf over (-inf, 0] instead is off by up to ~6e-5, and
    # differently for beta and -beta, so the assembled cdf jumped at x = 0.
    if alpha != 1 and gamma == 1 and delta == 0:
        cdf_at_zero = 0.5 - theta0_stable(alpha, beta) / np.pi
    else:
        cdf_at_zero, _ = quad(pdf, -np.inf, 0, epsabs=epsabs)

    # F(x) = F(0) + int_0^x f(t) dt, which for x < 0 subtracts int_x^0 f(t) dt.
    value, _ = quad(pdf, 0, x, epsabs=epsabs)

    return cdf_at_zero + value


def generate_cdf(X, alpha, beta, gamma=1.0, delta=0.0, epsabs=1e-8):
    """
    Vectorized wrapper for the numerical CDF.
    """

    X = np.asarray(X, dtype=float)

    return np.array([generate_cdf_one_point(x, alpha, beta, gamma, delta, epsabs) for x in X])