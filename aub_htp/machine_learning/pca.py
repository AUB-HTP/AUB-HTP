import numpy as np
from .shape import AlphaStableShape, MethodLiteral
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import validate_data


class AlphaStablePCA(TransformerMixin, BaseEstimator):
    components_ : np.ndarray
    shape_: np.ndarray
    location_: np.ndarray

    def __init__(self,
        n_components: int = None,
        alpha: float = 1.0,
        *,
        shape_estimation_method: MethodLiteral = "ratio-1",
    ):
        self.n_components = n_components
        self.alpha = alpha
        self.shape_estimation_method = shape_estimation_method

    def fit(self, X, y=None):
        X = validate_data(self, X)
        X = np.asarray(X, dtype=float)

        shape_estimator = AlphaStableShape(alpha=self.alpha, method=self.shape_estimation_method).fit(X)
        eigenvalues, eigenvectors = np.linalg.eigh(shape_estimator.shape_)
        # eigh returns ascending eigenvalues: put the largest first.
        eigenvectors = eigenvectors[:, np.argsort(eigenvalues)[::-1]]

        self.location_ = shape_estimator.location_
        self.shape_ = shape_estimator.shape_
        self.components_ = eigenvectors.T[:self.n_components, :]
        return self

    def transform(self, X):
        X = validate_data(self, X)
        X = np.asarray(X, dtype=float)
        return X @ self.components_.T
