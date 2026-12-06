"""
Input validation shared across the package.
"""

import numpy as np


def _settle_alpha(alpha: float, tolerance: float | None = None) -> float:
    """
    Check alpha and return it as a float, set to exactly 1 or 2 when close to them.

    - tolerance None: close means np.isclose (about 1e-5). That suits the
      symmetric and isotropic code, whose results change smoothly with alpha
      at 1 and 2.
    - tolerance given: close means within that distance. The cdf passes a
      tight one: with beta != 0 the S1 cdf jumps at alpha = 1, so only
      floating-point noise may be settled there.
    """
    # float() would turn "1.5" into 1.5 and True into 1.0.
    if isinstance(alpha, (str, bytes, bool, np.bool_)):
        raise ValueError(f"alpha must be in (0, 2], got {alpha!r}.")
    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise ValueError(f"alpha must be in (0, 2], got {alpha!r}.") from None
    if not (0 < alpha <= 2):
        raise ValueError(f"alpha must be in (0, 2], got {alpha!r}.")

    if tolerance is None:
        is_close = lambda target: np.isclose(alpha, target)
    else:
        is_close = lambda target: abs(alpha - target) <= tolerance

    if is_close(1):
        return 1.0
    if is_close(2):
        return 2.0
    return alpha


def _settle_beta(beta: float, tolerance: float) -> float:
    """
    Check beta and return it as a float, set to exactly 0 when within
    tolerance of it.

    The cdf methods branch on beta == 0 (the Cauchy case at alpha = 1), so
    settling makes them agree on which values count as 0. The cdf is
    continuous in beta, so a tight tolerance barely changes the result.
    """
    # float() would turn "0.5" into 0.5 and True into 1.0.
    if isinstance(beta, (str, bytes, bool, np.bool_)):
        raise ValueError(f"beta must be in [-1, 1], got {beta!r}.")
    try:
        beta = float(beta)
    except (TypeError, ValueError):
        raise ValueError(f"beta must be in [-1, 1], got {beta!r}.") from None
    if not (-1 <= beta <= 1):
        raise ValueError(f"beta must be in [-1, 1], got {beta!r}.")

    if abs(beta) <= tolerance:
        return 0.0
    return beta
