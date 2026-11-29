import numpy as np


def sample_sub_gaussian(n_samples, alpha, shape_matrix, location, seed):
    """Rows are location + sqrt(A) G, with G ~ N(0, shape_matrix) and
    A ~ S(alpha/2, 1, cos(pi alpha/4)^(2/alpha), 0), sampled with Kanter's formula."""
    rng = np.random.default_rng(seed)
    n_features = shape_matrix.shape[0]
    G = rng.multivariate_normal(np.zeros(n_features), shape_matrix, size=n_samples)
    if alpha == 2.0:
        A = np.ones(n_samples)
    else:
        a = alpha / 2.0
        U = rng.uniform(0.0, np.pi, n_samples)
        E = rng.exponential(1.0, n_samples)
        A = (
            np.sin(a * U) / np.sin(U) ** (1.0 / a)
            * (np.sin((1.0 - a) * U) / E) ** ((1.0 - a) / a)
        )
    return location + np.sqrt(A)[:, None] * G


def make_shape_matrix(sigma, correlation_matrix):
    sigma = np.asarray(sigma, dtype=float)
    return sigma[:, None] * np.asarray(correlation_matrix, dtype=float) * sigma[None, :]
