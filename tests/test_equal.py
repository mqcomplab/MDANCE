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


from mdance.tools.bts import extended_comparison


class _ReferenceEQ(ExtendedQuality):
    """The original one-pair-at-a-time eQual, kept to check the fast version."""

    def grow_clusters(self):
        seed_clusters = {}
        iteration = 0
        orig_data = self.data
        try:
            while len(self.data) > 2 and len(self.data) > self.n_seeds:
                all_seeds = self._choose_seed_method()
                candidate_cluster = []
                for seed in all_seeds:
                    current_cluster = []
                    for candidate in self.data:
                        value = extended_comparison(np.array([seed, candidate]), data_type='full',
                                                    metric=self.metric, N_atoms=self.N_atoms)
                        if value <= self.threshold:
                            current_cluster.append(candidate)
                    candidate_cluster.append(current_cluster)
                max_len = max(len(c) for c in candidate_cluster)
                max_clusters = [c for c in candidate_cluster if len(c) == max_len]
                if len(max_clusters) == 1:
                    winner = max_clusters[0]
                else:
                    sim_threshold = 9999
                    index = 0
                    for i, c in enumerate(max_clusters):
                        sim = extended_comparison(np.array(c), data_type='full',
                                                  metric=self.metric, N_atoms=self.N_atoms)
                        if sim < sim_threshold:
                            sim_threshold = sim
                            index = i
                    winner = max_clusters[index]
                seed_clusters[iteration] = winner
                for i in winner:
                    self.data = self.data[~np.all(self.data == i, axis=1)]
                if not self.check_sim or self._check_sim(winner):
                    seed_clusters = self._low_density_termination(seed_clusters, winner, iteration)
                    iteration += 1
                else:
                    seed_clusters[iteration] = []
                    break
        finally:
            self.data = orig_data
        return seed_clusters

    def labels(self, clusters, sieve):
        out = []
        for i, frame in enumerate(self.data):
            for k, v in clusters.items():
                if any((frame == x).all() for x in v):
                    out.append((i * sieve, k))
                    break
        return np.array(out)

    def find_best_frames_indices(self, best_frames, sieve):
        out = []
        for i, frame in enumerate(self.data):
            for k, v in enumerate(best_frames):
                if any((frame == x).all() for x in v):
                    out.append((i * sieve, k))
                    break
        out = np.array(out)
        return out[out[:, 1].argsort()]


def _assert_same_clusters(a, b):
    assert list(a.keys()) == list(b.keys())
    for k in a:
        assert np.array_equal(np.array(a[k]), np.array(b[k]))


@pytest.mark.parametrize('seed_method', ['greedy', 'medoid', 'comp_sim', 'vanilla'])
@pytest.mark.parametrize('check_sim', [True, False])
def test_equal_matches_reference(blobs, seed_method, check_sim):
    """
    The fast eQual gives the same clusters, labels and best frames as the original.
    """
    data, _ = blobs
    kw = dict(data=data[:400], threshold=0.8, metric='MSD', N_atoms=1,
              seed_method=seed_method, n_seeds=3, check_sim=check_sim,
              reject_lowd=True, sim_threshold=2, min_samples=3)
    fast, ref = ExtendedQuality(**kw), _ReferenceEQ(**kw)
    c_fast, c_ref = fast.run(), ref.run()
    _assert_same_clusters(c_fast, c_ref)
    assert np.array_equal(fast.labels(c_fast, sieve=3), ref.labels(c_ref, sieve=3))
    if c_ref:
        best = ref.calculate_best_frames(c_ref, n_structures=3)
        assert np.array_equal(fast.find_best_frames_indices(best, sieve=3),
                              ref.find_best_frames_indices(best, sieve=3))


def test_equal_matches_reference_ties():
    """
    Grid data gives seed clusters of equal size, which exercises the tie-break.
    """
    g = np.arange(6, dtype=float)
    data = np.array([(x, y) for x in g for y in g])
    kw = dict(data=data, threshold=0.5, metric='MSD', N_atoms=1,
              seed_method='medoid', n_seeds=4, check_sim=False, reject_lowd=False)
    _assert_same_clusters(ExtendedQuality(**kw).run(), _ReferenceEQ(**kw).run())


def test_labels_skip_unclustered_and_keep_first_cluster():
    """
    Frames in no cluster are left out; a frame in two clusters gets the first.
    """
    data = np.array([[0., 0.], [1., 1.], [2., 2.], [-0., 0.]])
    eQ = ExtendedQuality(data=data, threshold=1, metric='MSD', N_atoms=1, reject_lowd=False)
    clusters = {0: [np.array([1., 1.])], 1: [np.array([0., 0.]), np.array([1., 1.])]}
    assert np.array_equal(eQ.labels(clusters, sieve=1), [[0, 1], [1, 0], [3, 1]])


def test_seed_masks_match_reference_at_threshold_boundary(blobs):
    """
    Objects exactly at the threshold land on the same side as with the original
    arithmetic, even with large coordinates where rounding errors are largest.
    """
    data, _ = blobs
    data = data[:300] + 1e4
    seed = data[[0]]
    exact = np.array([extended_comparison(np.array([seed[0], x]), data_type='full',
                                          metric='MSD', N_atoms=1) for x in data])
    for threshold in exact[1:60]:
        eQ = ExtendedQuality(data=data, threshold=threshold, metric='MSD', N_atoms=1,
                             reject_lowd=False)
        assert np.array_equal(eQ._seed_masks(seed)[0], exact <= threshold)


@pytest.mark.parametrize('data_dtype, seed_dtype', [(np.float32, np.float32), (np.float32, np.float64),
                                                     (np.float64, np.float32), (np.int64, np.float64)])
def test_seed_masks_match_reference_mixed_dtypes(data_dtype, seed_dtype):
    """
    The threshold check matches the original arithmetic for any data and seed dtypes.
    """
    rng = np.random.default_rng(0)
    data = (rng.normal(size=(200, 3)) * 10 + 1e3).astype(data_dtype)
    seeds = (data[:2] + rng.normal(size=(2, 3))).astype(seed_dtype)
    exact = np.array([[extended_comparison(np.array([s, x]), data_type='full', metric='MSD', N_atoms=7)
                       for x in data] for s in seeds])
    for threshold in exact[0, :40]:
        eQ = ExtendedQuality(data=data, threshold=threshold, metric='MSD', N_atoms=7, reject_lowd=False)
        assert np.array_equal(eQ._seed_masks(seeds), exact <= threshold)


def test_equal_stops_when_no_seed_captures_objects(blobs):
    """
    mini_batch_kmeans seeds are cluster centers, not frames, so they can
    capture nothing; run() must then stop instead of looping forever.
    """
    import signal

    def _timeout(signum, frame):
        raise TimeoutError('eQual did not terminate')

    data, _ = blobs
    eQ = ExtendedQuality(data=data[:400], threshold=0.8, metric='MSD', N_atoms=1,
                         seed_method='mini_batch_kmeans', n_seeds=3,
                         check_sim=False, reject_lowd=True, min_samples=3)
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(20)
    try:
        clusters = eQ.run()
    finally:
        signal.alarm(0)
    assert all(len(v) > 0 for v in clusters.values())


def test_best_frames_with_clusters_smaller_than_n_structures():
    """
    Clusters with fewer members than n_structures keep all their members.
    """
    data = np.array([[0., 0.], [0.1, 0.], [0., 0.1], [5., 5.], [5.1, 5.]])
    eQ = ExtendedQuality(data=data, threshold=1, metric='MSD', N_atoms=1, reject_lowd=False)
    clusters = {0: list(data[:3]), 1: list(data[3:])}
    best_frames = eQ.calculate_best_frames(clusters, n_structures=3)
    assert [len(v) for v in best_frames] == [3, 2]
    best_indices = eQ.find_best_frames_indices(best_frames, sieve=1)
    assert best_indices.tolist() == [[0, 0], [1, 0], [2, 0], [3, 1], [4, 1]]
