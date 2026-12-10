import numpy as np
import pytest
from sklearn.datasets import make_blobs

from mdance.cluster.equal import ExtendedQuality, compute_scores


@pytest.fixture(scope='module')
def blobs():
    """
    Generate blobs.
    """
    data, true_labels = make_blobs(n_samples=1000, centers=7, n_features=2, random_state=0)
    return data, true_labels


def test_equal(blobs):
    """
    Test the eQual algorithm.
    """
    data, true_labels = blobs
    eQ = ExtendedQuality(data=data, threshold=0.8, 
                         metric='MSD', N_atoms=1, 
                         seed_method='comp_sim', n_seeds=3, 
                         check_sim=True, reject_lowd=True, 
                         sim_threshold=2)
    clusters = eQ.run()
    top_pops = eQ.calculate_populations(clusters)
    ch, db = compute_scores(clusters)
    assert np.allclose(ch, 1565.3279046137613, atol=1e-6)
    assert np.allclose(db, 0.9568400160972921, atol=1e-6)
    assert top_pops == [0.8, 28, '0.570000', '0.086000', 
                        '0.081000', '0.066000', '0.060000', 
                        '0.055000', '0.048000', '0.047000', 
                        '0.046000', '0.042000', '0.039000']


def test_equal_preserves_data_for_labels_and_best_frames():
    """
    Test that run() preserves self.data so labels() and find_best_frames_indices() work.
    """
    data, _ = make_blobs(n_samples=60, centers=3, n_features=2, random_state=0)
    eQ = ExtendedQuality(
        data=data,
        threshold=1.5,
        metric='MSD',
        N_atoms=1,
        seed_method='greedy',
        n_seeds=3,
        check_sim=False,
        reject_lowd=True,
        min_samples=2,
    )
    clusters = eQ.run()

    assert len(eQ.data) == len(data)
    assert np.array_equal(eQ.data, data)

    labels = eQ.labels(clusters, sieve=2)
    expected_count = sum(len(v) for v in clusters.values())
    assert labels.shape == (expected_count, 2)
    assert np.all(labels[:, 0] % 2 == 0)
    assert set(labels[:, 1]) == set(clusters.keys())

    best_frames = eQ.calculate_best_frames(clusters, n_structures=2)
    best_indices = eQ.find_best_frames_indices(best_frames, sieve=2)
    assert best_indices.shape == (sum(len(v) for v in best_frames), 2)
    assert np.all(best_indices[:, 0] % 2 == 0)
