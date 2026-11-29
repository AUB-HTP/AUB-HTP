from numbers import Integral
import numpy as np
from aub_htp.statistics.statistics import _settle_alpha
from .shape import AlphaStableShape, MethodLiteral, check_method
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class AlphaStablePCA(TransformerMixin, BaseEstimator):
    components_ : np.ndarray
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
        components = eigenvectors[:, np.argsort(eigenvalues)[::-1]].T

        # v and -v are both eigenvectors, and eigh can return either.
        # Flip each component so its largest-magnitude entry is positive.
        largest = np.argmax(np.abs(components), axis=1)
        components = components * np.sign(components[np.arange(n_features), largest])[:, None]

        self.location_ = shape_estimator.location_
        self.shape_ = shape_estimator.shape_
        self.components_ = components[:n_components]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        X = np.asarray(X, dtype=float)
        return (X - self.location_) @ self.components_.T
