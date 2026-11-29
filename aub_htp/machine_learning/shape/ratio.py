from typing import Literal
import numpy as np
from .utils import warn_pairs_without_samples

RatioEquationLiteral = Literal[1, 2, 3]


def estimate_correlation_ratio(
    data: np.ndarray,
    small_sigma: np.ndarray,
    *,
    equation: RatioEquationLiteral = 1,
) -> np.ndarray:
    """
    Estimate correlation matrix R using the ratio trick:

        z_ij = X_i / X_j  (assuming centered data; rows with X_i = 0, X_j = 0 or an infinite ratio are left out)
        Fit Cauchy(z_ij) → (μ_ij, γ_ij)
        Convert to ρ_ij with the selected equation (see compute_correlation_element).

    A pair with fewer than 2 ratios gets ρ_ij = 0, with a warning.

    small_sigma holds σ_i = √Σ_ii for each feature. Only equations 2 and 3 use it.

    Returns
    -------
    correlation_matrix: (d, d) correlation matrix.
    """
    _, d = data.shape
    small_sigma = np.asarray(small_sigma, dtype=float).reshape(-1)
    correlation_matrix = np.eye(d, dtype=float)
    has_pair_without_samples = False

    # Full pairwise computation
    for i in range(d):
        num_i = data[:, i]
        for j in range(i + 1, d):
            den_j = data[:, j]
            mask = (num_i != 0) & (den_j != 0)
            with np.errstate(over="ignore"):
                z = num_i[mask] / den_j[mask]
            # A ratio that overflows to inf would make the Cauchy fit nan.
            z = z[np.isfinite(z)]
            # rho_ij stays 0 if there are too few ratios to fit.
            if z.size < 2:
                has_pair_without_samples = True
                continue
            mu_ij, gam_ij = fit_cauchy_1d(z)
            rho = compute_correlation_element(mu_ij, gam_ij, small_sigma[i], small_sigma[j], equation)
            correlation_matrix[i, j] = correlation_matrix[j, i] = float(np.clip(rho, -1.0, 1.0))

    if has_pair_without_samples:
        warn_pairs_without_samples()

    # Symmetrize & normalize
    correlation_matrix = 0.5 * (correlation_matrix + correlation_matrix.T)
    np.fill_diagonal(correlation_matrix, 1.0)
    return correlation_matrix


def fit_cauchy_1d(data: np.ndarray) -> tuple[float, float]:
    """
    Fit a Cauchy(μ, γ) to 1-D data in O(n), with no optimizer.

    Start from μ = median and γ = half the interquartile range, then take one
    Fisher scoring step on the Cauchy log-likelihood. With u_k = (z_k − μ) / γ
    and w_k = 1 / (1 + u_k²), using the old μ and γ on both right sides:

        μ ← μ + (4γ / n) Σ u_k w_k
        γ ← γ (3 − (4 / n) Σ w_k)

    The step is skipped if γ = 0, since u_k is then undefined.
    The old γ is kept if the new one is ≤ 0. The new μ is kept in that case.

    Returns (μ̂, γ̂).
    """
    data = np.asarray(data, dtype=float)
    lower_quartile, mu, upper_quartile = np.percentile(data, [25.0, 50.0, 75.0])
    gamma = 0.5 * (upper_quartile - lower_quartile)
    if gamma == 0:
        return float(mu), float(gamma)

    scaled_residuals = (data - mu) / gamma
    weights = 1.0 / (1.0 + scaled_residuals ** 2)
    new_mu = mu + 4.0 * gamma * np.mean(scaled_residuals * weights)
    new_gamma = gamma * (3.0 - 4.0 * np.mean(weights))
    if new_gamma <= 0:
        new_gamma = gamma
    return float(new_mu), float(new_gamma)


def compute_correlation_element(
    mu_ij: float,
    gamma_ij: float,
    sigma_i: float,
    sigma_j: float,
    equation: RatioEquationLiteral,
) -> float:
    """
    Compute correlation ρ_ij from the Cauchy fit of z_ij = X_i / X_j, which has

        μ_ij = ρ_ij σ_i / σ_j,    γ_ij = (σ_i / σ_j) √(1 − ρ_ij²)

    using one of:

      (1)  ρ_ij = μ_ij / √(μ_ij² + γ_ij²)
      (2)  ρ_ij = sgn(μ_ij) √(1 − (σ_j² / σ_i²) γ_ij²)
      (3)  ρ_ij = μ_ij σ_j / σ_i
    """
    mu = float(mu_ij)
    gam = float(max(gamma_ij, np.finfo(float).eps))
    # Only the ratio of the sigmas matters, so it has no scale. sigma_i = 0 gives nan.
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_ratio = float(np.float64(sigma_j) / np.float64(sigma_i))

    if equation == 1:
        rho = mu / np.hypot(mu, gam)
    elif equation == 2:
        term = 1.0 - (sigma_ratio * gam) ** 2
        rho = np.sign(mu) * np.sqrt(np.maximum(term, 0.0))
    elif equation == 3:
        rho = mu * sigma_ratio
    else:
        raise ValueError(f"equation must be 1, 2 or 3, got {equation!r}.")

    return float(np.clip(rho, -1.0, 1.0))
