from numbers import Integral
import numpy as np
from aub_htp.statistics.statistics import _settle_alpha
from .shape import AlphaStableShape, MethodLiteral, check_method
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, validate_data


class AlphaStablePCA(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """
    Principal component analysis for alpha-stable distributed data.

    For alpha < 2 the variance is infinite, so the covariance matrix cannot be
    used. The components are instead the eigenvectors of the shape matrix
    estimated by `AlphaStableShape`, sorted by decreasing eigenvalue. The data
    is centered at the alpha-location of each feature, not at its mean.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of components to keep, from 1 to n_features.
        None keeps all n_features components.
    alpha : float, default=1.0
        Stability parameter of the data, in (0, 2].
    shape_estimation_method : {"ratio-1", "ratio-2", "ratio-3", "log-difference", \
"sheppard", "tyler"}, default="ratio-1"
        Method `AlphaStableShape` uses to estimate the shape matrix.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        Principal components, one per row, sorted by decreasing
        `explained_variance_`. They are orthonormal. Each one is flipped so
        its largest-magnitude entry is positive.
    n_components_ : int
        Number of components kept.
    explained_variance_ : ndarray of shape (n_components_,)
        Eigenvalues of `shape_` for the kept components, largest first,
        clipped at 0. See the notes.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        `explained_variance_` divided by the sum of all n_features clipped
        eigenvalues of `shape_`. All zeros if every feature is constant.
    shape_ : ndarray of shape (n_features, n_features)
        Estimated shape matrix.
    location_ : ndarray of shape (n_features,)
        Estimated location of each feature.
    n_features_in_ : int
        Number of features seen during `fit`.

    Notes
    -----
    For alpha < 2 the variance is infinite, so `explained_variance_` and
    `explained_variance_ratio_` are not variances. For elliptical data, each
    entry of `explained_variance_` measures the spread of the data along its
    component: it is 2 gamma^2, with gamma the scale of the data projected on
    that component. This holds only for elliptical data.

    Examples
    --------
    Elliptical alpha-stable data with shape matrix diag(9, 1, 0.25):

    >>> import numpy as np
    >>> import aub_htp as ht
    >>> from aub_htp.random import EllipticSampler
    >>> from aub_htp.machine_learning import AlphaStablePCA
    >>> sampler = EllipticSampler(number_of_dimensions=3, alpha=1.0, sigma=np.diag([9.0, 1.0, 0.25]))
    >>> X = ht.multivariate_alpha_stable.rvs(
    ...     alpha=1.0, spectral_measure_sampler=sampler, size=500, random_state=0
    ... )
    >>> pca = AlphaStablePCA(n_components=2, alpha=1.0).fit(X)
    >>> pca.transform(X).shape
    (500, 2)
    """

    components_ : np.ndarray
    n_components_: int
    explained_variance_: np.ndarray
    explained_variance_ratio_: np.ndarray
    shape_: np.ndarray
    location_: np.ndarray

    def __init__(self,
        n_components: int | None = None,
        alpha: float = 1.0,
        *,
        shape_estimation_method: MethodLiteral = "ratio-1",
    ):
        self.n_components = n_components
        self.alpha = alpha
        self.shape_estimation_method = shape_estimation_method

    def fit(self, X, y=None):
        """Estimate the shape matrix of X and keep its leading eigenvectors."""
        X = validate_data(self, X, ensure_min_samples=2)
        X = np.asarray(X, dtype=float)
        _, n_features = X.shape

        alpha = _settle_alpha(self.alpha)
        check_method(self.shape_estimation_method, "shape_estimation_method")
        n_components = self.n_components
        if n_components is None:
            n_components = n_features
        elif (
            not isinstance(n_components, Integral)
            or isinstance(n_components, bool)
            or not (1 <= n_components <= n_features)
        ):
            raise ValueError(
                f"n_components must be None or an integer in [1, {n_features}], got {n_components!r}."
            )

        shape_estimator = AlphaStableShape(alpha=alpha, method=self.shape_estimation_method).fit(X)
        eigenvalues, eigenvectors = np.linalg.eigh(shape_estimator.shape_)
        # eigh returns ascending eigenvalues: put the largest first.
        order = np.argsort(eigenvalues)[::-1]
        components = eigenvectors[:, order].T
        # repair_correlation_matrix lets eigenvalues down to -d eps through.
        eigenvalues = np.maximum(eigenvalues[order], 0.0)

        # v and -v are both eigenvectors, and eigh can return either.
        # Flip each component so its largest-magnitude entry is positive.
        largest = np.argmax(np.abs(components), axis=1)
        components = components * np.sign(components[np.arange(n_features), largest])[:, None]

        self.location_ = shape_estimator.location_
        self.shape_ = shape_estimator.shape_
        self.components_ = components[:n_components]
        self.n_components_ = int(n_components)
        self.explained_variance_ = eigenvalues[:n_components]
        total = eigenvalues.sum()
        if total > 0:
            self.explained_variance_ratio_ = self.explained_variance_ / total
        else:
            # Every feature is constant.
            self.explained_variance_ratio_ = np.zeros(n_components)
        return self

    def transform(self, X):
        """Project X on the components: (X - location_) components_^T."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        X = np.asarray(X, dtype=float)
        return (X - self.location_) @ self.components_.T

    def inverse_transform(self, Z):
        """Map scores back to the feature space: Z components_ + location_."""
        check_is_fitted(self)
        Z = check_array(Z)
        if Z.shape[1] != self.n_components_:
            raise ValueError(
                f"Z has {Z.shape[1]} columns, but AlphaStablePCA has {self.n_components_} components."
            )
        return Z @ self.components_ + self.location_

    @property
    def _n_features_out(self):
        """Number of output features, read by get_feature_names_out."""
        return self.n_components_
