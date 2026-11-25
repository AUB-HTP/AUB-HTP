"""
Unit tests for the numerical-integration cdf method.

The method integrates the pdf wrapper, F(x) = int_{-inf}^{x} f(t) dt.

Covered here:
- the mass left of the origin, which has the closed form F(0) = 1/2 - theta0/pi
"""

import pytest
import numpy as np

from aub_htp.cdf.numericalIntegrationOfWrapperPDF import generate_cdf_one_point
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
