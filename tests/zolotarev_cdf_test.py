# tests/zolotarev_cdf_test.py

import numpy as np
import pytest
from scipy.special import gamma, gammaln, ndtr

from cdf_reference import gil_pelaez_cdf
from aub_htp.cdf import zolotarev
from aub_htp.cdf.taylor import taylor_cdf_near_zero
from aub_htp.cdf.zolotarev import generate_cdf, generate_cdf_one_point
from aub_htp.pdf.zolotarev import theta0_stable


def taylor_cdf_at_zero(x, alpha, beta, terms=60):
    """
    Taylor series of the S1 cdf at x = 0, built from the pdf derivatives:

        F(x) = F(0) + sum_k f^(k)(0) x^(k+1) / (k+1)!
        F(0) = 1/2 - theta0/pi
        f^(k)(0) = Gamma((k+1)/alpha) cos(alpha theta0)^((k+1)/alpha)
                   Re[(-i)^k e^{i(k+1) theta0}] / (pi alpha)

    Convergent for alpha > 1, so exact to rounding for small x > 0.
    """
    theta0 = theta0_stable(alpha, beta)
    total = 0.5 - theta0 / np.pi
    for k in range(terms):
        log_magnitude = (
            gammaln((k + 1) / alpha) - np.log(alpha)
            + (k + 1) / alpha * np.log(np.cos(alpha * theta0))
            + (k + 1) * np.log(x) - gammaln(k + 2)
        )
        phase = np.real((1, -1j, -1, 1j)[k % 4] * np.exp(1j * (k + 1) * theta0))   # exact (-i)^k
        total += np.exp(log_magnitude) * phase / np.pi
    return total


@pytest.mark.parametrize(
    # Reference values are from scipy.stats.levy_stable.cdf(x, alpha, beta)

    "alpha,beta,x,expected",
    [
        # Incorrect additive constant in the original alpha < 1 branch.
        # Reference: levy_stable.cdf(1.0, 0.5, 0.5)
        (0.5, 0.5, 1.0, 0.5399839777834092),

        # Incorrect exponential factor in the original alpha = 1 branch.
        # Reference: levy_stable.cdf(x, 1.0, 0.5)
        (1.0, 0.5, 0.0, 0.4375114838590879),
        (1.0, 0.5, 1.0, 0.6635450982516822),

        # Zero raised to a negative power in the original implementation.
        # Reference: closed form F(0) = 1/2 - theta0/pi
        (0.5, 0.5, 0.0, 0.20483276469913347),

        # Overflow in the original alpha = 1 kernel.
        # Reference: levy_stable.cdf(10.0, 1.0, 0.01)
        (1.0, 0.01, 10.0, 0.9679210693916145),
    ],
)
def test_pointwise_values(alpha, beta, x, expected):
    actual = generate_cdf_one_point(x, alpha, beta)

    assert np.isfinite(actual)
    assert actual == pytest.approx(expected, abs=1e-8)


def test_gaussian_near_zero():
    # S1(alpha=2, scale=1) is Normal(0, variance=2).
    x = 1e-4
    expected = ndtr(x / np.sqrt(2))

    assert generate_cdf_one_point(x, 2.0, 0.0) == pytest.approx(
        expected, abs=1e-12
    )


def test_cauchy_not_implemented():
    # alpha = 1, beta = 0 is handled by the other methods; the switching
    # table must never route it to Zolotarev.
    with pytest.raises(NotImplementedError):
        generate_cdf_one_point(0.0, 1.0, 0.0)



def test_one_sided_support():
    assert generate_cdf_one_point(1.0, 0.5, -1.0) == 1.0
    assert generate_cdf_one_point(-1.0, 0.5, 1.0) == 0.0


@pytest.mark.parametrize("alpha,beta", [(0.5, 0.5), (1.0, 0.5), (1.8, 0.8)])
def test_reflection(alpha, beta):
    positive = generate_cdf_one_point(1.0, alpha, beta)
    reflected = generate_cdf_one_point(-1.0, alpha, -beta)

    assert positive + reflected == pytest.approx(1.0, abs=1e-12)


# Inputs where the CDF came back NaN or raised OverflowError instead of a
# probability.
NAN_CASES = [
    # alpha < 1, small x: x ** (alpha / (alpha - 1)) overflows.
    (0.99, 0.0, 1e-8),
    (0.99, 0.5, 1e-4),

    # alpha < 1, huge x: NaN.
    (0.99, -0.5, 1e5),
    (0.99, -0.5, 1e8),

    # alpha > 1, huge x: x ** (alpha / (alpha - 1)) overflows.
    (1.01, 0.5, 1e5),
    (1.01, 0.0, 1e8),
    (1.01, -1.0, 1e5),

    # alpha = 1: the log-space kernel must stay finite for extreme x / beta.
    (1.0, 0.01, 1e3),
    (1.0, 0.5, -1e3),
    (1.0, 1.0, 1e5),
]


@pytest.mark.parametrize("alpha,beta,x", NAN_CASES)
def test_finite_probability(alpha, beta, x):
    actual = generate_cdf_one_point(x, alpha, beta)

    assert np.isfinite(actual)
    assert -1e-8 <= actual <= 1 + 1e-8


@pytest.mark.parametrize("alpha,beta,x", NAN_CASES)
def test_finite_probability_vectorized(alpha, beta, x):
    # generate_cdf passes np.float64 values, which overflow to inf instead of
    # raising OverflowError.
    actual = generate_cdf([x], alpha, beta)

    assert np.all(np.isfinite(actual))
    assert np.all((actual >= -1e-8) & (actual <= 1 + 1e-8))

@pytest.mark.parametrize(
    # Reference values are from scipy.stats.levy_stable.cdf(x, alpha, beta).
    # alpha stays away from 1: levy_stable.cdf is flat in x at alpha = 0.99
    # and 1.01. Every value below agrees with this implementation to 1e-11.

    "alpha,beta,x,expected",
    [
        # alpha < 1
        (0.3, 0.5, -2.0, 0.120808304614762),
        (0.3, -0.7, 0.5, 0.9089782995185993),
        (0.3, 0.0, 5.0, 0.7946366433555807),
        (0.5, 0.5, -0.5, 0.1416617160843262),
        (0.5, -0.9, 2.0, 0.9822659063232718),
        (0.5, 1.0, 0.2, 0.02534731867746834),
        (0.8, 0.0, 1.0, 0.744140237907118),
        (0.8, 0.5, -3.0, 0.04590991393116284),
        (0.8, -0.7, 0.3, 0.956892773573848),
        (0.8, 0.0, 50.0, 0.984748872480256),

        # alpha > 1
        (1.3, 0.0, -1.0, 0.24548475760060118),
        (1.3, 0.5, 2.0, 0.8912732599053111),
        (1.3, -1.0, 0.5, 0.29268931390905273),
        (1.5, 0.8, -2.0, 0.1383998211603702),
        (1.5, 0.0, 4.0, 0.9694245437885906),
        (1.5, -0.3, 0.1, 0.46585815853186174),
        (1.5, 0.0, -30.0, 0.001225830277318929),
        (1.7, 0.5, -1.0, 0.27378568247588264),
        (1.7, 0.0, 0.5, 0.638497071881589),
        (1.7, -0.9, 3.0, 0.9814812056424024),
        (1.9, 0.5, 1.0, 0.766615015713188),
        (1.9, 0.0, -2.0, 0.08296397263312405),
        (1.9, 1.0, 0.3, 0.6084079199026384),
    ],
)
def test_scipy_values(alpha, beta, x, expected):
    actual = generate_cdf_one_point(x, alpha, beta)

    assert np.isfinite(actual)
    assert actual == pytest.approx(expected, abs=1e-8)


# levy_stable.cdf returns exactly F(0) for |x| below about 5e-3, so near zero
# the reference is the Taylor series at 0 instead.
@pytest.mark.parametrize("alpha", [1.3, 1.5, 1.9])
@pytest.mark.parametrize("beta", [-0.9, 0.0, 0.5])
@pytest.mark.parametrize("x", [1e-8, 1e-6, 3e-5, 1e-4])
def test_near_zero_matches_taylor(alpha, beta, x):
    actual = generate_cdf_one_point(x, alpha, beta)

    assert actual == pytest.approx(taylor_cdf_at_zero(x, alpha, beta), abs=1e-12)


@pytest.mark.parametrize("alpha,beta", [(1.3, 0.0), (1.5, 0.5), (1.9, -0.9)])
def test_slope_at_zero_equals_pdf_at_zero(alpha, beta):
    # F' = f, and f(0) has the closed form
    # Gamma(1 + 1/alpha) cos(alpha theta0)^(1/alpha) cos(theta0) / pi.
    theta0 = theta0_stable(alpha, beta)
    pdf_at_zero = (
        gamma(1 + 1 / alpha)
        * np.cos(alpha * theta0) ** (1 / alpha)
        * np.cos(theta0)
        / np.pi
    )

    h = 1e-6
    slope = (
        generate_cdf_one_point(h, alpha, beta)
        - generate_cdf_one_point(-h, alpha, beta)
    ) / (2 * h)

    assert slope == pytest.approx(pdf_at_zero, rel=1e-6)


@pytest.mark.parametrize("alpha", [1.05, 1.3, 1.5, 1.9])
@pytest.mark.parametrize("beta", [-0.9, 0.0, 0.5])
@pytest.mark.parametrize("x", [1e-4, 1e-3, 5e-3, 9.9e-3])
def test_integral_matches_series_below_switch(monkeypatch, alpha, beta, x):
    # Below TAYLOR_MAX_X both the integral and the series are valid, so with
    # the series switched off the integral must reproduce it. Otherwise the
    # cdf jumps at x = TAYLOR_MAX_X, where one hands over to the other.
    monkeypatch.setattr(zolotarev, "TAYLOR_MAX_X", 0.0)
    series = taylor_cdf_near_zero(x, alpha, theta0_stable(alpha, beta))

    assert generate_cdf_one_point(x, alpha, beta) == pytest.approx(series, abs=1e-13)


# Every (alpha, beta, x) on this grid except Cauchy, which this method does
# not implement.
GIL_PELAEZ_GRID = [
    (alpha, beta, x)
    for alpha in [0.4, 0.5, 0.8, 0.99, 1.0, 1.01, 1.3, 1.5, 1.9, 2.0]
    for beta in [-1.0, -0.5, 0.0, 0.5, 1.0]
    for x in [-20.0, -2.0, -0.3, 1e-3, 0.5, 5.0, 20.0]
    if not (alpha == 1 and beta == 0)
]


@pytest.mark.parametrize("alpha,beta,x", GIL_PELAEZ_GRID)
def test_matches_gil_pelaez(alpha, beta, x):
    # The Gil-Pelaez reference shares no code with this method, and unlike
    # levy_stable.cdf it is reliable at alpha = 0.99 and 1.01, near the origin
    # and for alpha = 1 with every beta. Largest difference measured: 5e-13.
    expected = gil_pelaez_cdf(x, alpha, beta)
    assert generate_cdf_one_point(x, alpha, beta) == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("beta", [-0.01, 1e-3, -1e-4])
@pytest.mark.parametrize("x", [-3.0, 0.0, 1.0])
def test_alpha_one_small_beta_matches_gil_pelaez(beta, x):
    # levy_stable.cdf is wrong here, for |beta| below about 1e-3.
    expected = gil_pelaez_cdf(x, 1.0, beta)
    assert generate_cdf_one_point(x, 1.0, beta) == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("x", [-8.0, -3.0, -0.5, 1.0, 4.0, 8.0])
def test_gaussian_away_from_zero(x):
    # S1(alpha=2, scale=1) is Normal(0, variance=2).
    expected = ndtr(x / np.sqrt(2))
    assert generate_cdf_one_point(x, 2.0, 0.0) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("alpha", [0.5, 0.8, 0.95])
@pytest.mark.parametrize("beta", [-0.5, 0.9])
@pytest.mark.parametrize("x", [1e-8, -1e-8])
def test_near_zero_below_alpha_one(alpha, beta, x):
    # For alpha < 1 there is no series fallback near the origin, so check the
    # integral against F(0) + f(0) x, which is exact to O(x^2) here.
    theta0 = theta0_stable(alpha, beta)
    pdf_at_zero = (
        gamma(1 + 1 / alpha)
        * np.cos(alpha * theta0) ** (1 / alpha)
        * np.cos(theta0)
        / np.pi
    )
    expected = 0.5 - theta0 / np.pi + pdf_at_zero * x

    assert generate_cdf_one_point(x, alpha, beta) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("alpha,beta,x", [(0.99, -0.5, 1e8), (1.01, 0.0, 1e8)])
def test_far_tail_matches_leading_term(alpha, beta, x):
    # Two of NAN_CASES lie beyond the Gil-Pelaez range. There the tail is
    # P(X > x) = C (1 + beta) x^-alpha with C = Gamma(alpha) sin(pi alpha/2)/pi,
    # up to a relative correction of order x^-alpha.
    tail = gamma(alpha) * np.sin(np.pi * alpha / 2) / np.pi * (1 + beta) * x ** -alpha
    assert generate_cdf_one_point(x, alpha, beta) == pytest.approx(1 - tail, abs=1e-14)


def test_scalar_input_and_shape():
    # generate_cdf accepts a scalar and keeps the shape of an array.
    assert generate_cdf(0.5, 1.5, 0.0).shape == (1,)

    X = np.array([[-1.0, 0.0], [0.5, 2.0]])
    expected = [[generate_cdf_one_point(x, 1.5, 0.0) for x in row] for row in X]
    np.testing.assert_array_equal(generate_cdf(X, 1.5, 0.0), expected)
