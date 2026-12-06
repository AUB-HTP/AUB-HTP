"""
Unit tests for aub_htp._validation.

Covered here:
- _settle_alpha with its default tolerance (np.isclose), as used by the
  statistics and machine-learning code
- _settle_alpha with an explicit tolerance, as used by the cdf
- invalid alpha
"""

import numpy as np
import pytest

from aub_htp._validation import _settle_alpha


class TestSettleAlphaDefault:

    @pytest.mark.parametrize("alpha,expected", [(0.99999, 1.0), (1.00001, 1.0), (1.99998, 2.0)])
    def test_close_values_are_settled(self, alpha, expected):
        assert _settle_alpha(alpha) == expected

    @pytest.mark.parametrize("alpha", [0.5, 0.9999, 1.5, 1.9999])
    def test_other_values_are_kept(self, alpha):
        assert _settle_alpha(alpha) == alpha


class TestSettleAlphaTolerance:

    @pytest.mark.parametrize(
        "alpha,expected",
        [(np.nextafter(1.0, 0.0), 1.0), (1 + 1e-13, 1.0), (2 - 1e-13, 2.0)],
    )
    def test_within_tolerance_is_settled(self, alpha, expected):
        assert _settle_alpha(alpha, tolerance=1e-12) == expected

    @pytest.mark.parametrize("alpha", [0.99999, 1.00001, 1.99998])
    def test_outside_tolerance_is_kept(self, alpha):
        assert _settle_alpha(alpha, tolerance=1e-12) == alpha


class TestSettleAlphaInvalid:

    @pytest.mark.parametrize("alpha", [0.0, -1.0, 2.5, np.nan, "1.5", True, None])
    def test_invalid_alpha_raises(self, alpha):
        with pytest.raises(ValueError):
            _settle_alpha(alpha)

    def test_returns_a_float(self):
        assert type(_settle_alpha(np.float64(1.5))) is float
