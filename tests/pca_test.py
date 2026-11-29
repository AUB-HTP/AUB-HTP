import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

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


class TestAlphaStablePCASigns:

    @pytest.mark.parametrize("method", METHODS)
    def test_largest_magnitude_entry_of_each_component_is_positive(self, method):
        pca = AlphaStablePCA(alpha=1.0, shape_estimation_method=method).fit(sample(1.0))

        largest = np.argmax(np.abs(pca.components_), axis=1)
        assert np.all(pca.components_[np.arange(N_FEATURES), largest] > 0)

    def test_components_do_not_depend_on_the_signs_eigh_returns(self, monkeypatch):
        """Flipping the eigenvectors eigh returns should give the same components."""
        X = sample(1.0)
        components = AlphaStablePCA().fit(X).components_

        eigh = np.linalg.eigh

        def eigh_with_flipped_signs(matrix):
            eigenvalues, eigenvectors = eigh(matrix)
            return eigenvalues, -eigenvectors

        monkeypatch.setattr(np.linalg, "eigh", eigh_with_flipped_signs)
        components_of_flipped = AlphaStablePCA().fit(X).components_

        assert np.array_equal(components_of_flipped, components)


class TestAlphaStablePCATransform:

    @pytest.mark.parametrize("n_components", [None, 2])
    def test_transform_centers_then_projects(self, n_components):
        """transform returns (X - location) C^T."""
        X = sample(1.0)
        pca = AlphaStablePCA(n_components=n_components).fit(X)

        expected = (X - pca.location_) @ pca.components_.T
        assert np.allclose(pca.transform(X), expected, rtol=1e-12, atol=1e-12)

    def test_location_is_transformed_to_zero(self):
        pca = AlphaStablePCA().fit(sample(1.0))
        assert np.array_equal(pca.transform(pca.location_[None, :]), np.zeros((1, N_FEATURES)))

    def test_transformed_data_is_centered_at_zero(self):
        """The median of each score is small next to the scale of that score."""
        X = sample(1.0)
        Z = AlphaStablePCA().fit(X).transform(X)

        assert np.all(np.abs(np.median(Z, axis=0)) < 0.15 * np.sqrt(EIGENVALUES))

    def test_transform_before_fit_raises_not_fitted_error(self):
        with pytest.raises(NotFittedError):
            AlphaStablePCA().transform(sample(1.0))

    def test_transform_rejects_a_different_number_of_features(self):
        X = sample(1.0)
        pca = AlphaStablePCA().fit(X)

        with pytest.raises(ValueError, match="features"):
            pca.transform(X[:, :2])
        # The failed call should not overwrite what fit saw.
        assert pca.n_features_in_ == N_FEATURES


class TestAlphaStablePCAValidation:

    @pytest.mark.parametrize("n_components", [0, -1, N_FEATURES + 1, 1.5, 2.0, "2", True])
    def test_rejects_bad_n_components(self, n_components):
        with pytest.raises(ValueError, match="n_components"):
            AlphaStablePCA(n_components=n_components).fit(sample(1.0))

    def test_accepts_a_numpy_integer_n_components(self):
        pca = AlphaStablePCA(n_components=np.int64(2)).fit(sample(1.0))
        assert pca.components_.shape == (2, N_FEATURES)

    def test_one_sample_error_names_alpha_stable_pca(self):
        with pytest.raises(ValueError, match="AlphaStablePCA"):
            AlphaStablePCA().fit(np.array([[1.0, 2.0, 3.0]]))

    def test_bad_method_error_names_shape_estimation_method(self):
        with pytest.raises(ValueError, match="shape_estimation_method must be one of"):
            AlphaStablePCA(shape_estimation_method="unknown").fit(sample(1.0))

    @pytest.mark.parametrize("alpha", [0.0, -1.0, 2.5])
    def test_rejects_alpha_outside_range(self, alpha):
        with pytest.raises(ValueError, match="alpha must be in"):
            AlphaStablePCA(alpha=alpha).fit(sample(1.0))


@parametrize_with_checks([AlphaStablePCA(shape_estimation_method=method) for method in METHODS])
def test_scikit_learn_checks(estimator, check):
    check(estimator)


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
