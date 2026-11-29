import numpy as np
import pytest

from aub_htp.machine_learning import AlphaStablePCA
from helpers import sample_sub_gaussian

METHODS = ["ratio-1", "ratio-2", "ratio-3", "log-difference", "sheppard", "tyler"]
ALPHAS = [1.0, 1.5, 2.0]

N_SAMPLES = 4000
N_FEATURES = 3
LOCATION = np.array([3.0, -1.0, 0.5])

# The known shape matrix is Q diag(EIGENVALUES) Q^T: the columns of Q are its
# eigenvectors, and the eigenvalues are distinct, so each one is known up to sign.
EIGENVALUES = np.array([9.0, 2.0, 0.25])
EIGENVECTORS = np.array([
    [2.0, -2.0, 1.0],
    [1.0, 2.0, 2.0],
    [2.0, 1.0, -2.0],
]) / 3.0
SHAPE_MATRIX = (EIGENVECTORS * EIGENVALUES) @ EIGENVECTORS.T


def sample(alpha, seed=0):
    return sample_sub_gaussian(N_SAMPLES, alpha, SHAPE_MATRIX, LOCATION, seed)


class TestAlphaStablePCAComponents:

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_components_match_the_known_eigenvectors_up_to_sign(self, method, alpha):
        """Row k of components_ should be +- the eigenvector of the k-th largest eigenvalue."""
        pca = AlphaStablePCA(alpha=alpha, shape_estimation_method=method).fit(sample(alpha))

        # |cos| of the angle between each component and its eigenvector.
        cosines = np.abs(np.sum(pca.components_ * EIGENVECTORS.T, axis=1))
        assert np.all(cosines > 0.98)

    @pytest.mark.parametrize("method", METHODS)
    def test_components_are_orthonormal(self, method):
        pca = AlphaStablePCA(alpha=1.0, shape_estimation_method=method).fit(sample(1.0))

        gram = pca.components_ @ pca.components_.T
        assert np.allclose(gram, np.eye(N_FEATURES), rtol=0.0, atol=1e-12)

    @pytest.mark.parametrize("n_components", [None, 1, 2, 3])
    def test_components_shape(self, n_components):
        """n_components=None keeps all d components."""
        pca = AlphaStablePCA(n_components=n_components).fit(sample(1.0))

        expected = N_FEATURES if n_components is None else n_components
        assert pca.components_.shape == (expected, N_FEATURES)

    def test_fewer_components_are_the_first_rows_of_all_components(self):
        X = sample(1.0)
        all_components = AlphaStablePCA().fit(X).components_
        two_components = AlphaStablePCA(n_components=2).fit(X).components_

        assert np.array_equal(two_components, all_components[:2])


class TestAlphaStablePCAOutput:

    def test_fit_returns_self(self):
        pca = AlphaStablePCA()
        assert pca.fit(sample(1.0)) is pca

    def test_shape_and_location_have_the_right_shape(self):
        pca = AlphaStablePCA().fit(sample(1.0))

        assert pca.shape_.shape == (N_FEATURES, N_FEATURES)
        assert pca.location_.shape == (N_FEATURES,)

    def test_recovers_location(self):
        pca = AlphaStablePCA().fit(sample(1.0))
        sigma = np.sqrt(np.diag(SHAPE_MATRIX))
        assert np.all(np.abs(pca.location_ - LOCATION) < 0.15 * sigma)

    @pytest.mark.parametrize("n_components", [None, 2])
    def test_transform_output_shape(self, n_components):
        X = sample(1.0)
        Z = AlphaStablePCA(n_components=n_components).fit(X).transform(X)

        expected = N_FEATURES if n_components is None else n_components
        assert Z.shape == (N_SAMPLES, expected)

    def test_fit_transform_is_fit_then_transform(self):
        X = sample(1.0)
        Z = AlphaStablePCA().fit_transform(X)
        assert np.array_equal(Z, AlphaStablePCA().fit(X).transform(X))


class TestAlphaStablePCARemovals:

    def test_has_no_score(self):
        """score was never implemented, so it was removed."""
        assert not hasattr(AlphaStablePCA(), "score")

    def test_has_no_power(self):
        """power_ was unused, so it was removed."""
        assert not hasattr(AlphaStablePCA().fit(sample(1.0)), "power_")

    def test_rejects_one_dimensional_input(self):
        with pytest.raises(ValueError):
            AlphaStablePCA().fit(sample(1.0)[:, 0])
