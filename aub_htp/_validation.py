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
