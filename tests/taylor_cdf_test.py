"""
Unit tests for the Taylor-series cdf at the origin.

Covered here:
- the value at the origin, F(0) = 1/2 - theta0/pi
- agreement with SciPy away from the origin for alpha > 1, where the series
  converges for every x
- agreement with the Gil-Pelaez reference for alpha < 1, where the series is
  only asymptotic, and for alpha > 1 up to where cancellation sets in
- the reflection identity used for x < 0
- NotImplementedError at alpha = 1
- nan where the series does not converge, or converges only through
  cancellation
- the vectorized wrapper, including scalar input and array shape
"""

import numpy as np
import pytest
from scipy.special import ndtr

from cdf_reference import gil_pelaez_cdf
from aub_htp.cdf.taylor import generate_cdf, generate_cdf_one_point
from aub_htp.pdf.zolotarev import theta0_stable


class TestTaylorCdfValues:
    """The series reproduces known values of the cdf."""

    @pytest.mark.parametrize("alpha,beta", [(1.3, 0.5), (0.7, -0.5), (1.9, 0.0)])
    def test_value_at_origin(self, alpha, beta):
        expected = 0.5 - theta0_stable(alpha, beta) / np.pi
        assert generate_cdf_one_point(0.0, alpha, beta) == expected

    @pytest.mark.parametrize(
        # levy_stable.cdf (S1), SciPy 1.18.0. It is only trustworthy away from
        # the origin: below |x| of about 5e-3 it returns exactly F(0).
        "alpha,beta,x,expected",
        [
            (1.3, 0.5, 0.5, 0.7696042348820364),
            (1.5, 0.0, -0.5, 0.3605957735187284),
            (1.9, -0.9, 2.0, 0.9178865066561908),
            (1.05, 0.3, 0.5, 0.9102479621852427),
        ],
    )
    def test_scipy_values(self, alpha, beta, x, expected):
        assert generate_cdf_one_point(x, alpha, beta) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize(
        # alpha < 1: the series is only asymptotic, but where it returns a
        # value it is accurate. How far out it does so grows with alpha: from
        # about x = 1e-4 at alpha = 0.4 to past 0.1 at alpha = 0.7.
        "alpha,beta,x",
        [
            (0.4, -1.0, 1e-3),
            (0.4, 0.5, 1e-4),
            (0.5, 0.0, 3e-3),
            (0.5, 1.0, -1e-2),
            (0.7, 1.0, 0.1),
            (0.7, 0.5, -0.1),
            (0.9, -1.0, 0.1),
            (0.9, 0.0, -1e-6),
            (0.99, 0.5, 0.1),
            (0.99, 1.0, -1e-8),
        ],
    )
    def test_matches_gil_pelaez_below_alpha_one(self, alpha, beta, x):
        # Largest difference measured on these points: 2e-14.
        actual = generate_cdf_one_point(x, alpha, beta)

        assert np.isfinite(actual)
        assert actual == pytest.approx(gil_pelaez_cdf(x, alpha, beta), abs=1e-11)

    @pytest.mark.parametrize(
        # alpha > 1, up to the larger |x| where cancellation sets in.
        "alpha,beta,x",
        [
            (1.05, 0.5, -0.5),
            (1.05, 1.0, 1.0),
            (1.2, -1.0, 2.0),
            (1.2, 0.0, -1e-3),
            (1.5, 1.0, -2.0),
            (1.5, -0.5, 3.0),
            (1.8, 0.0, 5.0),
            (1.8, -1.0, -3.0),
            (1.95, 1.0, 4.0),
            (1.95, -0.5, -1e-6),
        ],
    )
    def test_matches_gil_pelaez_above_alpha_one(self, alpha, beta, x):
        # Largest difference measured on these points: 3e-13.
        actual = generate_cdf_one_point(x, alpha, beta)

        assert np.isfinite(actual)
        assert actual == pytest.approx(gil_pelaez_cdf(x, alpha, beta), abs=1e-11)


class TestTaylorCdfStructure:
    """Reflection, unsupported parameters, nan cases and the vectorized wrapper."""

    @pytest.mark.parametrize("alpha,beta", [(1.3, 0.5), (1.9, -0.9), (0.7, 0.5)])
    @pytest.mark.parametrize("x", [1e-6, 1e-3])
    def test_reflection(self, alpha, beta, x):
        left = generate_cdf_one_point(-x, alpha, beta)
        right = generate_cdf_one_point(x, alpha, -beta)
        assert left == pytest.approx(1.0 - right, abs=1e-15)

    @pytest.mark.parametrize("beta", [0.0, 0.5])
    def test_alpha_one_not_implemented(self, beta):
        with pytest.raises(NotImplementedError):
            generate_cdf_one_point(0.1, 1.0, beta)

    @pytest.mark.parametrize("alpha,beta,x", [(0.5, 0.9, 0.1), (0.7, 0.5, 1.0)])
    def test_no_convergence_is_nan(self, alpha, beta, x):
        # For alpha < 1 the series is only asymptotic, so it diverges at
        # moderate x and must return nan instead of a wrong number.
        assert np.isnan(generate_cdf_one_point(x, alpha, beta))

    @pytest.mark.parametrize("x", [1.0, 3.0, 5.0])
    def test_gaussian_before_cancellation(self, x):
        # alpha = 2 is Normal(0, variance 2). Up to x = 5 the terms stay small
        # enough that the sum is still accurate.
        expected = ndtr(x / np.sqrt(2))
        assert generate_cdf_one_point(x, 2.0, 0.0) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("alpha,beta,x", [(2.0, 0.0, 10.0), (2.0, 0.0, -10.0)])
    def test_cancellation_is_nan(self, alpha, beta, x):
        # The series converges here, but only after its terms reach 3e8, so
        # rounding leaves an error of 4.5e-6. It must return nan instead.
        assert np.isnan(generate_cdf_one_point(x, alpha, beta))

    def test_vectorized_matches_one_point(self):
        X = np.array([-0.5, -1e-4, 0.0, 1e-4, 0.5])
        expected = [generate_cdf_one_point(x, 1.5, 0.5) for x in X]
        np.testing.assert_array_equal(generate_cdf(X, 1.5, 0.5), expected)

    def test_scalar_input_and_shape(self):
        assert generate_cdf(0.5, 1.5, 0.5).shape == (1,)

        X = np.array([[-0.5, 0.0], [1e-4, 0.5]])
        expected = [[generate_cdf_one_point(x, 1.5, 0.5) for x in row] for row in X]
        np.testing.assert_array_equal(generate_cdf(X, 1.5, 0.5), expected)
