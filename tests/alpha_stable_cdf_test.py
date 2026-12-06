"""
Unit tests for the hybrid alpha-stable CDF wrapper.

The wrapper dispatches each x by a switching table built by an offline
method-selection search for each (alpha, beta, x):

- 'Z' Zolotarev integral form
- 'S' Skorohod tail series with optimal truncation, in the tail
- 'I' numerical integration of the pdf wrapper: the table still selects it,
  but those intervals are evaluated with Zolotarev, and it is only the last
  resort when refilling (see generate_cdf_positive_side)

Covered here:
- dimension handling (scalar, 1D, list, empty)
- the distribution-function properties: range, monotonicity, limits, centre
- the exact identities: symmetry at beta=0, beta-reflection
- tail decay exponent, which should recover -alpha
- agreement with scipy where scipy is itself reliable
- the switching table loads and covers the positive axis
- invalid alpha or beta: ValueError from the core, nan from the frontend
"""

import importlib

import pytest
import numpy as np
from scipy.stats import levy_stable

from cdf_reference import gil_pelaez_cdf
from aub_htp import alpha_stable
from aub_htp.cdf import generate_alpha_stable_cdf
from aub_htp.cdf.cdf import describe_intervals, generate_switching_intervals
from aub_htp.pdf.zolotarev import theta0_stable

# The module itself, for monkeypatching. Imported by name because the package
# re-exports a function from it.
cdf_module = importlib.import_module("aub_htp.cdf.cdf")


# (alpha, beta) pairs spanning both sides of alpha = 1 and a range of skew.
CONFIGURATIONS = [
    (0.20, 0.50),
    (0.35, -0.80),
    (0.50, 0.50),
    (0.80, -0.50),
    (1.20, 0.50),
    (1.50, 0.00),
    (1.80, 0.80),
]

# Worst observed disagreement with scipy in the tests below is 4.6e-6, at
# alpha = 1.8, beta = 0.8, x = -100. That error is scipy's own: the Gil-Pelaez
# reference agrees with this cdf there to 3e-16. Everywhere else the two agree
# to 3e-15.
SCIPY_TOLERANCE = 1e-5


class TestCdfDimensions:
    """Test dimension handling."""

    def test_scalar_x(self):
        """Scalar x -> scalar output."""
        result = generate_alpha_stable_cdf(0.0, 1.5, 0.0)
        assert np.isscalar(result) or np.asarray(result).shape == ()

    def test_1d_x(self):
        """1D x array -> 1D output with same length."""
        x = np.linspace(-2, 2, 10)
        result = generate_alpha_stable_cdf(x, 1.5, 0.0)
        assert result.shape == (10,)

    def test_list_x(self):
        """List x (auto-converted) -> 1D output."""
        result = generate_alpha_stable_cdf([-1.0, 0.0, 1.0], 1.5, 0.0)
        assert result.shape == (3,)

    def test_single_element_x(self):
        """1D x with a single element -> shape (1,)."""
        result = generate_alpha_stable_cdf(np.array([0.0]), 1.5, 0.0)
        assert result.shape == (1,)

    def test_empty_x(self):
        """Empty x array -> empty output."""
        result = generate_alpha_stable_cdf(np.array([]), 1.5, 0.0)
        assert result.shape == (0,)

    def test_output_dtype_is_float(self):
        """Output dtype should be floating point."""
        result = generate_alpha_stable_cdf(np.linspace(-1, 1, 5), 1.5, 0.0)
        assert np.issubdtype(result.dtype, np.floating)


class TestCdfRange:
    """The CDF must stay inside [0, 1] and be finite."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_within_unit_interval(self, alpha, beta):
        """0 <= F(x) <= 1 across a wide grid."""
        x = np.linspace(-100, 100, 300)
        F = generate_alpha_stable_cdf(x, alpha, beta)
        assert np.all(F >= 0.0) and np.all(F <= 1.0)

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_finite(self, alpha, beta):
        """No nan or inf leaks out of the method dispatch."""
        x = np.linspace(-100, 100, 300)
        F = generate_alpha_stable_cdf(x, alpha, beta)
        assert np.all(np.isfinite(F))


class TestCdfMonotonicity:
    """A CDF is non-decreasing."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_non_decreasing(self, alpha, beta):
        """F is non-decreasing across the switching points."""
        x = np.linspace(-100, 100, 300)
        F = generate_alpha_stable_cdf(x, alpha, beta)
        assert np.all(np.diff(F) >= -1e-10)

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_non_decreasing_without_repair(self, alpha, beta):
        """
        The raw hybrid is already monotone, so the repair is not doing the work.

        This is the check that keeps enforce_monotone honest: with the repair
        switched off, a genuine discontinuity at a switch point would show up
        here as a negative difference.
        """
        x = np.linspace(-100, 100, 300)
        F = generate_alpha_stable_cdf(
            x, alpha, beta, clip=False, enforce_monotone=False
        )
        assert np.all(np.diff(F) >= -1e-10)


class TestCdfLimits:
    """F -> 0 and F -> 1 in the tails."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_limits(self, alpha, beta):
        """
        F(-L) ~ 0 and F(L) ~ 1 at an alpha-appropriate probe point.

        The probe has to scale with alpha: a stable tail decays like x**-alpha,
        so at alpha=0.2 the true tail mass at x=1e6 is still 0.042 and a fixed
        probe would be asserting a wrong value rather than a limit. 10**(8/alpha)
        puts the residual tail mass near 1e-8 for every alpha.
        """
        limit = 10.0 ** (8.0 / alpha)
        F = generate_alpha_stable_cdf(np.array([-limit, limit]), alpha, beta)
        assert F[0] < 1e-5
        assert F[1] > 1 - 1e-5


class TestCdfCentre:
    """Known value at the centre of the symmetric case."""

    @pytest.mark.parametrize("alpha", [0.5, 1.2, 1.5, 1.8])
    def test_symmetric_centre_is_one_half(self, alpha):
        """F(0) = 1/2 exactly when beta = 0."""
        F = generate_alpha_stable_cdf(np.array([0.0]), alpha, 0.0)
        assert abs(F[0] - 0.5) < 1e-8


class TestCdfIdentities:
    """Exact identities the wrapper is built to preserve."""

    @pytest.mark.parametrize("alpha", [0.5, 0.8, 1.2, 1.5, 1.8])
    def test_symmetry_at_zero_skew(self, alpha):
        """F(-x) = 1 - F(x) when beta = 0."""
        x = np.linspace(0, 20, 121)
        F_positive = generate_alpha_stable_cdf(x, alpha, 0.0)
        F_negative = generate_alpha_stable_cdf(-x, alpha, 0.0)
        assert np.max(np.abs(F_negative - (1.0 - F_positive))) < 1e-6

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_beta_reflection(self, alpha, beta):
        """
        F(x; alpha, beta) = 1 - F(-x; alpha, -beta).

        The wrapper evaluates only x >= 0 and reflects, so this should hold to
        machine precision rather than approximately.
        """
        x = np.linspace(-20, 20, 121)
        F1 = generate_alpha_stable_cdf(x, alpha, beta)
        F2 = generate_alpha_stable_cdf(-x, alpha, -beta)
        assert np.max(np.abs(F1 - (1.0 - F2))) < 1e-6


class TestCdfTail:
    """The tail must decay with the right power."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_tail_exponent(self, alpha, beta):
        """
        1 - F(x) ~ x**-alpha, so the log-log slope recovers -alpha.

        This is the check that fails if the tail method saturates to 1.0: the
        survival function collapses and the fitted slope runs away.
        """
        x = np.logspace(2, 6, 120)
        survival = np.maximum(1.0 - generate_alpha_stable_cdf(x, alpha, beta), 1e-300)
        slope = np.polyfit(np.log(x), np.log(survival), 1)[0]
        assert abs(slope + alpha) < 0.1


class TestCdfAgainstScipy:
    """Agreement with scipy over the range where scipy is itself reliable."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_matches_scipy(self, alpha, beta):
        """|ours - scipy| stays within tolerance on a log-spaced grid."""
        x = np.concatenate([
            -np.logspace(-2, 2, 40)[::-1],
            [0.0],
            np.logspace(-2, 2, 40),
        ])
        ours = generate_alpha_stable_cdf(x, alpha, beta)
        reference = levy_stable.cdf(x, alpha, beta)
        assert np.max(np.abs(ours - reference)) < SCIPY_TOLERANCE

    def test_gaussian_limit(self):
        """alpha = 2 is the normal law with scale sqrt(2)."""
        from scipy.stats import norm

        x = np.linspace(-10, 10, 121)
        ours = generate_alpha_stable_cdf(x, 2.0, 0.0)
        assert np.max(np.abs(ours - norm.cdf(x, scale=np.sqrt(2)))) < 1e-6

    def test_cauchy_limit(self):
        """alpha = 1, beta = 0 is the Cauchy law."""
        from scipy.stats import cauchy

        x = np.linspace(-10, 10, 121)
        ours = generate_alpha_stable_cdf(x, 1.0, 0.0)
        assert np.max(np.abs(ours - cauchy.cdf(x))) < 1e-6


class TestCdfLocationScale:
    """gamma and delta shift and scale the argument, not the value."""

    @pytest.mark.parametrize("alpha,beta", [(0.8, -0.5), (1.5, 0.0), (1.8, 0.8)])
    def test_matches_scipy_with_location_and_scale(self, alpha, beta):
        """F(x; gamma, delta) equals scipy's loc/scale form."""
        x = np.linspace(-20, 20, 61)
        ours = generate_alpha_stable_cdf(x, alpha, beta, 2.0, 1.0)
        reference = levy_stable.cdf(x, alpha, beta, loc=1.0, scale=2.0)
        assert np.max(np.abs(ours - reference)) < SCIPY_TOLERANCE


class TestSwitchingTable:
    """The tabulated method selection must load and cover the axis."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_intervals_cover_positive_axis(self, alpha, beta):
        """Intervals are contiguous, ordered, and reach +inf."""
        intervals = generate_switching_intervals(alpha, beta)
        assert len(intervals) >= 1
        assert intervals[-1][1] == np.inf
        for (_, previous_hi, _), (next_lo, _, _) in zip(intervals, intervals[1:]):
            assert previous_hi == next_lo

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_methods_are_known(self, alpha, beta):
        """Every interval names one of the three implemented methods."""
        for _, _, method in generate_switching_intervals(alpha, beta):
            assert method in (0, 1, 2)

    def test_tail_interval_uses_series(self):
        """The unbounded interval is always the asymptotic tail series."""
        for alpha, beta in CONFIGURATIONS:
            assert generate_switching_intervals(alpha, beta)[-1][2] == 2

    def test_describe_is_readable(self):
        """describe_intervals returns a non-empty summary string."""
        assert "->" in describe_intervals(1.5, 0.0)


# (0.70, 0.50) and (0.50, 0.90) are added because the cdf used to jump at
# their switching boundaries, where the numerical method handed over to the
# Skorohod series while off by up to ~1e-6.
CONTINUITY_CASES = CONFIGURATIONS + [(0.70, 0.50), (0.50, 0.90)]


class TestCdfContinuity:
    """The cdf is continuous, so it must not jump where the methods hand over."""

    @pytest.mark.parametrize("alpha,beta", CONTINUITY_CASES)
    def test_no_jump_at_origin_or_switch_points(self, alpha, beta):
        """
        F(c + eps) - F(c - eps) is about 2 eps f(c), far below 1e-8, at the
        origin and at every switching boundary on both sides of it. The
        negative side reflects with beta -> -beta, so its boundaries come from
        the -beta table.
        """
        eps = 1e-12
        cuts = [0.0]
        cuts += [hi for _, hi, _ in generate_switching_intervals(alpha, beta) if np.isfinite(hi)]
        cuts += [-hi for _, hi, _ in generate_switching_intervals(alpha, -beta) if np.isfinite(hi)]

        for cut in cuts:
            jump = (generate_alpha_stable_cdf(cut + eps, alpha, beta)
                    - generate_alpha_stable_cdf(cut - eps, alpha, beta))
            assert abs(jump) < 1e-8, f"jump of {jump:.1e} at x = {cut:+.4g}"


class TestCdfAlphaOne:
    """alpha = 1 has its own Zolotarev formula and was missing from CONFIGURATIONS."""

    @pytest.mark.parametrize(
        # Fixed Zolotarev and levy_stable.cdf agree on these to 5e-16.
        "beta,x,expected",
        [
            (0.5, 1.0, 0.6635450982516818),
            (0.5, -1.0, 0.16544377720976566),
            (-0.5, 0.5, 0.7135914767049377),
            (1.0, 2.0, 0.7041078620442087),
        ],
    )
    def test_values(self, beta, x, expected):
        assert generate_alpha_stable_cdf(x, 1.0, beta) == pytest.approx(expected, abs=1e-10)


class TestCdfNearAlphaOne:
    """
    Close to alpha = 1 the switching table selects numerical integration over
    a wide body, out to x = 116 at alpha = 0.999, where the interpolated pdf is
    badly wrong. Evaluated that way the cdf was off by up to 0.99; those
    intervals now use Zolotarev.
    """

    def test_reported_example(self):
        # Reported on the PR: this returned 1.0 after clipping. Zolotarev,
        # which main fell back to here, gives 0.99950106...; the Gil-Pelaez
        # reference cannot evaluate alpha = 0.999 with beta != 0.
        assert generate_alpha_stable_cdf(1.0, 0.999, -0.5) == pytest.approx(
            0.9995010610641754, abs=1e-12
        )

    @pytest.mark.parametrize("alpha", [0.97, 0.98, 0.99, 0.995, 1.005, 1.01, 1.03])
    @pytest.mark.parametrize("beta", [-1.0, -0.5, 0.1, 0.5, 1.0])
    def test_matches_gil_pelaez(self, alpha, beta):
        # Largest difference measured on this grid: 4e-14.
        x = np.array([-10.0, -1.0, 0.3, 1.0, 10.0])
        expected = [gil_pelaez_cdf(value, alpha, beta) for value in x]

        np.testing.assert_allclose(
            generate_alpha_stable_cdf(x, alpha, beta), expected, rtol=0, atol=1e-11
        )


class TestCdfAlphaSettling:
    """
    generate_alpha_stable_cdf settles alpha once, so every method sees exactly
    1 for it, but only within ALPHA_SETTLE_TOLERANCE: with beta != 0 the S1
    cdf jumps at alpha = 1.
    """

    @pytest.mark.parametrize(
        "alpha", [np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0), 1 - 1e-13, 1 + 1e-13]
    )
    @pytest.mark.parametrize("beta", [-1.0, 0.0, 0.5])
    def test_noise_around_one_is_settled(self, alpha, beta):
        x = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
        np.testing.assert_array_equal(
            generate_alpha_stable_cdf(x, alpha, beta),
            generate_alpha_stable_cdf(x, 1.0, beta),
        )

    def test_alpha_near_one_is_not_settled(self):
        # Settled to 1, this would return F(0) = 0.4375 instead of 5e-6.
        alpha, beta = 0.99999, 0.5
        expected = 0.5 - theta0_stable(alpha, beta) / np.pi
        assert generate_alpha_stable_cdf(0.0, alpha, beta) == pytest.approx(
            expected, abs=1e-12
        )


class TestCdfBetaSettling:
    """
    generate_alpha_stable_cdf settles beta once, so every method agrees on
    when alpha = 1 is the Cauchy case, and the cached cdf_at_zero always gets
    a float.
    """

    @pytest.mark.parametrize("beta", [1e-13, -1e-13, 5e-324])
    def test_noise_around_zero_is_settled(self, beta):
        x = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
        np.testing.assert_array_equal(
            generate_alpha_stable_cdf(x, 1.0, beta),
            generate_alpha_stable_cdf(x, 1.0, 0.0),
        )

    @pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (1.0, 0.5), (1.5, -0.5)])
    def test_array_parameters_are_accepted(self, alpha, beta):
        # alpha = 1, beta = 0 reaches the cached cdf_at_zero at x = 0, which
        # raised TypeError for an array beta.
        x = np.array([-3.0, 0.0, 3.0])
        np.testing.assert_array_equal(
            generate_alpha_stable_cdf(x, np.array(alpha), np.array(beta)),
            generate_alpha_stable_cdf(x, alpha, beta),
        )


class TestCdfParameterValidation:
    """Out-of-domain parameters are rejected."""

    @pytest.mark.parametrize("alpha", [-0.5, 0.0, 2.5])
    def test_invalid_alpha_raises(self, alpha):
        """alpha must satisfy 0 < alpha <= 2."""
        with pytest.raises(ValueError):
            generate_alpha_stable_cdf(np.array([0.0]), alpha, 0.0)

    @pytest.mark.parametrize("beta", [-1.5, 1.5])
    def test_invalid_beta_raises(self, beta):
        """beta must satisfy -1 <= beta <= 1."""
        with pytest.raises(ValueError):
            generate_alpha_stable_cdf(np.array([0.0]), 1.5, beta)


class TestCdfUnsupportedMethod:
    """
    A method raises NotImplementedError for parameters it does not support,
    and the wrapper then falls back to another method. Any other exception
    is a bug and must reach the caller.
    """

    X = np.array([0.1, 1.0, 5.0])

    @staticmethod
    def route_everything_to(monkeypatch, method):
        monkeypatch.setattr(
            cdf_module, "generate_switching_intervals",
            lambda alpha, beta: [(-np.inf, np.inf, method)],
        )

    def test_other_errors_propagate(self, monkeypatch):
        def broken(X, alpha, beta):
            raise RuntimeError("bug inside a method")

        self.route_everything_to(monkeypatch, 0)
        monkeypatch.setattr(cdf_module, "generate_cdf_zolotarev", broken)

        with pytest.raises(RuntimeError):
            generate_alpha_stable_cdf(self.X, 1.5, 0.0)


@pytest.fixture(autouse=True)
def _restore_parameterization():
    """
    alpha_stable is a module-level singleton and with_parametrization mutates it,
    so a test that switches to S0 would otherwise leak into every test after it.
    """
    yield
    alpha_stable.parameterization = "S1"


class TestFrontendCdfDimensions:
    """alpha_stable.cdf follows the same broadcasting conventions as .pdf."""

    def test_scalar_x(self):
        """Scalar x -> scalar output."""
        result = alpha_stable.cdf(0.0, alpha=1.5, beta=0.0)
        assert np.isscalar(result) or np.asarray(result).shape == ()

    def test_1d_x(self):
        """1D x -> 1D output of the same length."""
        assert alpha_stable.cdf(np.linspace(-2, 2, 10), 1.5, 0.0).shape == (10,)

    def test_list_x(self):
        """List x is accepted."""
        assert alpha_stable.cdf([-1.0, 0.0, 1.0], 1.5, 0.0).shape == (3,)

    def test_empty_x(self):
        """Empty x -> empty output."""
        assert alpha_stable.cdf(np.array([]), 1.5, 0.0).shape == (0,)

    def test_array_alpha(self):
        """Array alpha broadcasts."""
        assert alpha_stable.cdf(0.0, alpha=np.array([1.2, 1.5, 1.8]), beta=0.0).shape == (3,)

    def test_array_beta(self):
        """Array beta broadcasts."""
        assert alpha_stable.cdf(0.0, alpha=1.5, beta=np.array([-0.5, 0.0, 0.5])).shape == (3,)

    def test_array_loc_scale(self):
        """Array loc and scale broadcast."""
        result = alpha_stable.cdf(
            np.array([0.0, 1.0]), 1.5, 0.0,
            loc=np.array([0.0, 1.0]), scale=np.array([1.0, 2.0]),
        )
        assert result.shape == (2,)


class TestFrontendCdfValues:
    """The frontend must agree with the wrapper it delegates to."""

    @pytest.mark.parametrize("alpha,beta", CONFIGURATIONS)
    def test_matches_wrapper_at_unit_scale(self, alpha, beta):
        """With loc=0, scale=1 the frontend equals generate_alpha_stable_cdf."""
        x = np.linspace(-20, 20, 41)
        assert np.max(np.abs(
            alpha_stable.cdf(x, alpha, beta) - generate_alpha_stable_cdf(x, alpha, beta)
        )) < 1e-12

    @pytest.mark.parametrize("alpha,beta", [(0.8, -0.5), (1.5, 0.0), (1.8, 0.8)])
    def test_matches_scipy_with_loc_scale(self, alpha, beta):
        """loc/scale behave as scipy's do."""
        x = np.linspace(-20, 20, 41)
        ours = alpha_stable.cdf(x, alpha, beta, loc=1.0, scale=2.0)
        reference = levy_stable.cdf(x, alpha, beta, loc=1.0, scale=2.0)
        assert np.max(np.abs(ours - reference)) < SCIPY_TOLERANCE

    def test_survival_is_one_minus_cdf(self):
        """sf now routes through _cdf and must stay consistent with it."""
        x = np.linspace(-10, 10, 21)
        assert np.max(np.abs(
            alpha_stable.sf(x, 1.5, 0.0) - (1.0 - alpha_stable.cdf(x, 1.5, 0.0))
        )) < 1e-12

    @pytest.mark.parametrize("q", [0.1, 0.25, 0.5, 0.75, 0.9])
    def test_quantile_round_trip(self, q):
        """ppf is inverted from _cdf, so cdf(ppf(q)) must return q."""
        assert abs(alpha_stable.cdf(alpha_stable.ppf(q, 1.5, 0.0), 1.5, 0.0) - q) < 1e-6


class TestFrontendCdfInvalidParameters:
    """
    The core raises ValueError for invalid alpha or beta (see
    TestCdfParameterValidation), while the SciPy frontend returns nan, as
    every rv_continuous does when _argcheck rejects its parameters.
    """

    @pytest.mark.parametrize(
        "alpha,beta",
        [(2.5, 0.0), (0.0, 0.0), (-0.5, 0.0), (1.5, 1.5), (1.5, -2.0), (np.nan, 0.0)],
    )
    def test_invalid_parameters_give_nan(self, alpha, beta):
        assert np.isnan(alpha_stable.cdf(0.3, alpha, beta))
        assert np.isnan(alpha_stable.sf(0.3, alpha, beta))
        assert np.isnan(alpha_stable.ppf(0.5, alpha, beta))

    def test_only_the_invalid_entry_is_nan(self):
        values = alpha_stable.cdf(0.3, np.array([1.5, 2.5, 0.8]), 0.0)

        assert np.isnan(values[1])
        assert np.all(np.isfinite(values[[0, 2]]))

    @pytest.mark.parametrize("alpha,beta", [(2.0, 0.0), (0.5, 1.0), (0.5, -1.0)])
    def test_boundary_parameters_are_accepted(self, alpha, beta):
        assert np.isfinite(alpha_stable.cdf(0.3, alpha, beta))


class TestFrontendCdfParameterization:
    """S0 and S1 must be handled the way .pdf handles them."""

    @pytest.mark.parametrize("alpha,beta", [(1.5, 0.5), (0.5, 0.5), (1.8, -0.8)])
    def test_s0_is_s1_shifted(self, alpha, beta):
        """
        For alpha != 1 the two conventions differ by beta*tan(pi*alpha/2):
        F_S0(x) = F_S1(x + beta*tan(pi*alpha/2)).
        """
        x = np.linspace(-10, 10, 21)
        shift = beta * np.tan(np.pi * alpha / 2.0)

        s0 = alpha_stable.with_parametrization("S0").cdf(x, alpha, beta)
        s1 = alpha_stable.with_parametrization("S1").cdf(x + shift, alpha, beta)

        assert np.max(np.abs(s0 - s1)) < 1e-12

    @pytest.mark.parametrize("alpha", [0.5, 1.5, 1.8])
    def test_conventions_agree_at_zero_skew(self, alpha):
        """At beta = 0 there is no shift, so S0 and S1 coincide."""
        x = np.linspace(-10, 10, 21)
        s0 = alpha_stable.with_parametrization("S0").cdf(x, alpha, 0.0)
        s1 = alpha_stable.with_parametrization("S1").cdf(x, alpha, 0.0)
        assert np.max(np.abs(s0 - s1)) < 1e-12

    @pytest.mark.parametrize("parameterization", ["S0", "S1"])
    @pytest.mark.parametrize(
        "alpha,beta",
        [(np.nextafter(1.0, 0.0), 0.5), (1 - 1e-13, 0.5), (1 + 1e-13, -0.5), (1.0, 1e-13)],
    )
    def test_parameters_settled_before_the_shift(self, parameterization, alpha, beta):
        """
        alpha and beta are settled before the S0/S1 shift is computed, as the
        cdf settles them, so the shift and the cdf use the same values. At
        alpha = 1 - 1e-13 the S0 shift used tan(pi*alpha/2), about 6e12, and
        the cdf returned 1.
        """
        x = np.linspace(-5, 5, 11)
        dist = alpha_stable.with_parametrization(parameterization)
        try:
            near = dist.cdf(x, alpha, beta, loc=0.3, scale=2.0)
            settled = dist.cdf(x, 1.0, 0.0 if abs(beta) < 1e-12 else beta, loc=0.3, scale=2.0)
        finally:
            alpha_stable.with_parametrization("S1")
        np.testing.assert_array_equal(near, settled)

    def test_invalid_parameterization_raises(self):
        """Only S0 and S1 are accepted."""
        with pytest.raises(ValueError):
            alpha_stable.with_parametrization("S2")
