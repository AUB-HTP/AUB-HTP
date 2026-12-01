"""
Unit tests for the Skorohod tail-series cdf.

Covered here:
- NotImplementedError at alpha = 1 with beta != 0, whatever the x
- the one-point function and scalar input in the vectorized wrapper
"""

import numpy as np
import pytest

from aub_htp.cdf.skorohod import (
    generate_cdf,
    generate_cdf_one_point,
    skorohod_tail_series_sf,
)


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


class TestSkorohodCdfInterface:
    """Same interface as the other methods."""

    # Points where the tail series is accurate at alpha = 1.5, beta = 0.5;
    # at |x| = 5 it still returns nan.
    @pytest.mark.parametrize("x", [-20.0, 10.0, 20.0])
    def test_one_point_matches_vectorized(self, x):
        assert generate_cdf_one_point(x, 1.5, 0.5) == generate_cdf(np.array([x]), 1.5, 0.5)[0]

    def test_one_point_at_origin_is_nan(self):
        assert np.isnan(generate_cdf_one_point(0.0, 1.5, 0.5))

    def test_scalar_input_and_shape(self):
        assert generate_cdf(10.0, 1.5, 0.5).shape == (1,)

        X = np.array([[-20.0, -10.0], [10.0, 20.0]])
        expected = [[generate_cdf_one_point(x, 1.5, 0.5) for x in row] for row in X]
        np.testing.assert_array_equal(generate_cdf(X, 1.5, 0.5), expected)
