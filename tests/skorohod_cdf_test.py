"""
Unit tests for the Skorohod tail-series cdf.

Covered here:
- tail values against the Zolotarev cdf, for alpha < 1, alpha near 1,
  alpha > 1 and alpha = 2, on both sides, up to |x| = 1e8, and the same
  points against the Gil-Pelaez reference up to |x| = 1e5
- nan where the series is not accurate: near the origin, and on the empty
  side of a totally skewed alpha < 1 distribution
- the reflection identity, and a non-decreasing result inside [0, 1]
- NotImplementedError at alpha = 1 with beta != 0, whatever the x
- the one-point function and scalar input in the vectorized wrapper
"""

import numpy as np
import pytest

from cdf_reference import GIL_PELAEZ_MAX_ABS_X, gil_pelaez_cdf
from aub_htp.cdf.skorohod import (
    generate_cdf,
    generate_cdf_one_point,
    skorohod_tail_series_sf,
)
from aub_htp.cdf.zolotarev import generate_cdf_one_point as zolotarev_cdf


# Points where the series returns a value. The largest difference from both
# the Zolotarev cdf and the Gil-Pelaez reference is 3e-11, at alpha = 0.8,
# beta = 1, x = 2, so that error is the series' own; most are at rounding
# level.
VALUE_POINTS = [
    # alpha < 1; the first is the docstring's own example
    (0.3, -0.8, 0.05),
    (0.3, 0.5, -0.0125),
    (0.5, 0.0, 0.2),
    (0.5, 1.0, 5.0),
    (0.5, -1.0, -5.0),
    (0.8, 0.5, 1.0),
    (0.8, 1.0, 2.0),
    (0.8, -0.8, -20.0),
    # alpha near 1, where tan(pi alpha / 2) is large
    (0.99, 0.0, 2.0),
    (0.99, 0.5, 50.0),
    (1.01, 0.0, -2.0),
    (1.01, -0.8, 100.0),
    # alpha > 1, where the series is only asymptotic
    (1.3, 0.0, 5.0),
    (1.3, -1.0, -10.0),
    (1.5, 0.5, 10.0),
    (1.5, 1.0, -100.0),
    (1.8, 0.5, 10.0),
    (1.8, -1.0, -1e3),
    (1.95, 0.0, 10.0),
    (2.0, 0.0, 20.0),
    # far tail
    (0.5, 0.5, 1e8),
    (1.5, 0.0, -1e5),
]


class TestSkorohodCdfValues:
    """Where the series returns a value, it matches both references."""

    @pytest.mark.parametrize("alpha,beta,x", VALUE_POINTS)
    def test_matches_zolotarev(self, alpha, beta, x):
        actual = generate_cdf_one_point(x, alpha, beta)

        assert np.isfinite(actual)
        assert actual == pytest.approx(zolotarev_cdf(x, alpha, beta), abs=1e-10)

    @pytest.mark.parametrize(
        # The Gil-Pelaez reference shares no code with either method. It
        # covers |x| <= 1e5, so the point at x = 1e8 is left to Zolotarev.
        "alpha,beta,x",
        [point for point in VALUE_POINTS if abs(point[2]) <= GIL_PELAEZ_MAX_ABS_X],
    )
    def test_matches_gil_pelaez(self, alpha, beta, x):
        actual = generate_cdf_one_point(x, alpha, beta)

        assert np.isfinite(actual)
        assert actual == pytest.approx(gil_pelaez_cdf(x, alpha, beta), abs=1e-10)


class TestSkorohodCdfNan:
    """nan marks a point the series cannot give accurately."""

    @pytest.mark.parametrize(
        # Too close to the origin for the series at this alpha: the smallest
        # term is not small relative to the sum. The first is the docstring's
        # example, where the series would read 0.322 against a true 0.085.
        "alpha,beta,x",
        [
            (0.3, -0.8, 0.0125),
            (0.5, 0.0, 0.05),
            (0.99, 0.5, 10.0),
            (1.5, 0.5, 5.0),
            (1.8, 0.0, 5.0),
            (2.0, 0.0, 10.0),
        ],
    )
    def test_near_origin_is_nan(self, alpha, beta, x):
        assert np.isnan(generate_cdf_one_point(x, alpha, beta))
        assert np.isnan(generate_cdf_one_point(-x, alpha, -beta))

    @pytest.mark.parametrize(
        # A totally skewed alpha < 1 distribution has no mass on one side, so
        # the cdf there is exactly 0 or 1. Every term of the series vanishes,
        # and it returns nan; the wrapper refills these points.
        "alpha,beta,x",
        [(0.3, -1.0, 5.0), (0.5, 1.0, -5.0), (0.8, 1.0, -100.0)],
    )
    def test_empty_side_of_totally_skewed_is_nan(self, alpha, beta, x):
        assert np.isnan(generate_cdf_one_point(x, alpha, beta))


class TestSkorohodCdfStructure:
    """Reflection, range and monotonicity."""

    @pytest.mark.parametrize("alpha,beta", [(0.5, 0.5), (1.5, -0.5), (1.8, 1.0)])
    @pytest.mark.parametrize("x", [20.0, 1e3])
    def test_reflection(self, alpha, beta, x):
        left = generate_cdf_one_point(-x, alpha, beta)
        right = generate_cdf_one_point(x, alpha, -beta)
        assert left == pytest.approx(1.0 - right, abs=1e-15)

    @pytest.mark.parametrize(
        "alpha,beta", [(0.5, 0.5), (0.8, 1.0), (1.5, -0.5), (1.8, 0.0)]
    )
    def test_non_decreasing_within_unit_interval(self, alpha, beta):
        X = np.geomspace(0.05, 1e6, 60)
        X = np.concatenate([-X[::-1], X])

        values = generate_cdf(X, alpha, beta)
        finite = values[np.isfinite(values)]

        assert finite.size > 0
        assert np.all((finite >= 0.0) & (finite <= 1.0))
        assert np.all(np.diff(finite) >= 0.0)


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
