"""
Unit tests for the Skorohod tail-series cdf.

Covered here:
- NotImplementedError at alpha = 1 with beta != 0, whatever the x
"""

import numpy as np
import pytest

from aub_htp.cdf.skorohod import generate_cdf, skorohod_tail_series_sf


class TestSkorohodCdfUnsupported:
    """alpha = 1 has a closed form only for Cauchy (beta = 0)."""

    @pytest.mark.parametrize("beta", [-0.5, 0.5, 1.0])
    @pytest.mark.parametrize("x", [-2.0, 0.0, 2.0])
    def test_alpha_one_skewed_not_implemented(self, beta, x):
        with pytest.raises(NotImplementedError):
            generate_cdf(np.array([x]), 1.0, beta)

    def test_survival_function_not_implemented(self):
        with pytest.raises(NotImplementedError):
            skorohod_tail_series_sf(np.array([2.0]), 1.0, 0.5)

    def test_cauchy_is_supported(self):
        x = np.array([2.0, 10.0])
        expected = 0.5 + np.arctan(x) / np.pi
        np.testing.assert_allclose(generate_cdf(x, 1.0, 0.0), expected, atol=1e-15)
