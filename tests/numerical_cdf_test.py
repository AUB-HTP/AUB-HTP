"""
Unit tests for the numerical-integration cdf method.

The method integrates the pdf wrapper, F(x) = int_{-inf}^{x} f(t) dt.

Covered here:
- the mass left of the origin, which has the closed form F(0) = 1/2 - theta0/pi
  for alpha != 1, and comes from the Zolotarev integral for alpha = 1
- the Cauchy closed form, which checks the alpha = 1 path end to end
- scalar input and array shape in the vectorized wrapper
"""

import pytest
import numpy as np

from aub_htp.cdf.numerical import generate_cdf, generate_cdf_one_point
from aub_htp.pdf.zolotarev import theta0_stable


class TestNumericalCdfOrigin:
    """The integral up to the origin must reproduce the exact F(0)."""

    @pytest.mark.parametrize(
        "alpha,beta", [(0.70, 0.50), (0.70, -0.50), (0.50, 0.90), (1.30, 0.50)]
    )
    def test_mass_left_of_origin(self, alpha, beta):
        """
        Just right of the origin the cdf equals F(0) to within eps f(0). An
        error here shifts every x > 0 by the same amount, and differs between
        beta and -beta, so the assembled cdf jumps at the origin.
        """
        expected = 0.5 - theta0_stable(alpha, beta) / np.pi
        assert generate_cdf_one_point(1e-12, alpha, beta) == pytest.approx(expected, abs=1e-9)

    @pytest.mark.parametrize(
        # levy_stable.cdf(0, 1, beta), which agrees with the Zolotarev
        # integral to 1e-16 here; beta = 0 is 1/2 by symmetry, and -beta
        # follows from F(0; -beta) = 1 - F(0; beta).
        "beta,expected",
        [
            (0.0, 0.5),
            (0.5, 0.43751148385908784),
            (-0.5, 1 - 0.43751148385908784),
            (1.0, 0.3652387015123748),
        ],
    )
    def test_mass_left_of_origin_alpha_one(self, beta, expected):
        """alpha = 1 has no closed form for F(0) when beta != 0."""
        assert generate_cdf_one_point(1e-12, 1.0, beta) == pytest.approx(expected, abs=1e-9)


class TestNumericalCdfAlphaOne:
    """With the exact F(0), what is left is the error of integrating the pdf."""

    @pytest.mark.parametrize("x", [-5.0, -1.0, 1.0, 5.0])
    def test_cauchy_closed_form(self, x):
        """
        F(x) = 1/2 + arctan(x)/pi. The error was 3.4e-3 with F(0) from
        integrating the pdf, and is 2.3e-5 at |x| = 5 now.
        """
        expected = 0.5 + np.arctan(x) / np.pi
        assert generate_cdf_one_point(x, 1.0, 0.0) == pytest.approx(expected, abs=5e-5)


class TestNumericalCdfInterface:
    """generate_cdf accepts a scalar and keeps the shape of an array."""

    def test_scalar_input_and_shape(self):
        assert generate_cdf(0.5, 1.5, 0.0).shape == (1,)

        X = np.array([[-1.0, 0.0], [0.5, 2.0]])
        expected = [[generate_cdf_one_point(x, 1.5, 0.0) for x in row] for row in X]
        np.testing.assert_array_equal(generate_cdf(X, 1.5, 0.0), expected)
