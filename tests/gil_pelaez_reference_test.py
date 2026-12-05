"""
Tests for the Gil-Pelaez reference in cdf_reference.py.

The reference is only useful if it is independent of the cdf methods, so it
is checked here against closed forms alone:
- alpha = 2: Normal with variance 2
- alpha = 1, beta = 0: Cauchy
- alpha = 1/2, beta = +-1: Levy
- x = 0: F(0) = 1/2 - theta0/pi, for alpha != 1
Covered as well: it refuses alpha < 0.3 and |x| > 1e5, and an integration
warning or a result outside [0, 1] raises instead of returning a value.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning
from scipy.special import erfc, ndtr

import cdf_reference
from cdf_reference import gil_pelaez_cdf
from aub_htp.pdf.zolotarev import theta0_stable

# The largest difference from the closed forms below measured 3e-14.
TOLERANCE = 1e-13


class TestGilPelaezClosedForms:

    @pytest.mark.parametrize("x", [-6.0, -2.0, -0.5, -1e-4, 0.3, 1.0, 3.0, 8.0])
    def test_normal(self, x):
        # S1 with alpha = 2 is Normal(0, variance 2).
        expected = ndtr(x / np.sqrt(2))
        assert gil_pelaez_cdf(x, 2.0, 0.0) == pytest.approx(expected, abs=TOLERANCE)

    @pytest.mark.parametrize("x", [-1e3, -20.0, -1.0, -1e-5, 0.01, 1.0, 5.0, 100.0, 1e4])
    def test_cauchy(self, x):
        expected = 0.5 + np.arctan(x) / np.pi
        assert gil_pelaez_cdf(x, 1.0, 0.0) == pytest.approx(expected, abs=TOLERANCE)

    @pytest.mark.parametrize("x", [-3.0, 1e-3, 0.01, 0.1, 1.0, 50.0, 1e3])
    def test_levy(self, x):
        # S1 with alpha = 1/2, beta = 1 is the Levy distribution with scale 1:
        # F(x) = erfc(sqrt(1 / (2x))) for x > 0, and 0 for x <= 0.
        expected = erfc(np.sqrt(1 / (2 * x))) if x > 0 else 0.0
        assert gil_pelaez_cdf(x, 0.5, 1.0) == pytest.approx(expected, abs=TOLERANCE)

    @pytest.mark.parametrize("x", [-1e3, -0.1, 2.0])
    def test_levy_mirrored(self, x):
        # beta = -1 mirrors it: F(x) = 1 - erfc(sqrt(1 / (-2x))) for x < 0.
        expected = 1 - erfc(np.sqrt(1 / (-2 * x))) if x < 0 else 1.0
        assert gil_pelaez_cdf(x, 0.5, -1.0) == pytest.approx(expected, abs=TOLERANCE)

    @pytest.mark.parametrize("alpha", [0.3, 0.8, 0.99, 1.01, 1.5, 1.9])
    @pytest.mark.parametrize("beta", [-1.0, 0.5])
    def test_value_at_origin(self, alpha, beta):
        expected = 0.5 - theta0_stable(alpha, beta) / np.pi
        assert gil_pelaez_cdf(0.0, alpha, beta) == pytest.approx(expected, abs=TOLERANCE)


class TestGilPelaezGuards:

    def test_refuses_small_alpha(self):
        with pytest.raises(ValueError):
            gil_pelaez_cdf(1.0, 0.2, 0.0)

    @pytest.mark.parametrize("x", [-1e6, 1e8])
    def test_refuses_large_x(self, x):
        # At x = 1e8 the integral returned 1.002 without any warning.
        with pytest.raises(ValueError):
            gil_pelaez_cdf(x, 1.5, 0.0)

    def test_result_outside_unit_interval_raises(self, monkeypatch):
        monkeypatch.setattr(
            cdf_reference, "_gil_pelaez_integral", lambda x, alpha, beta: 1.002
        )

        with pytest.raises(ArithmeticError):
            gil_pelaez_cdf(1.0, 1.5, 0.0)

    def test_integration_warning_raises(self, monkeypatch):
        def warning_quad(*args, **kwargs):
            warnings.warn("roundoff error", IntegrationWarning)
            return 0.0, 0.0

        monkeypatch.setattr(cdf_reference, "quad", warning_quad)

        with pytest.raises(IntegrationWarning):
            gil_pelaez_cdf(1.0, 1.5, 0.0)
