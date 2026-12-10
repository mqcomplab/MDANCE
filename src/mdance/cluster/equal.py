import warnings

import numpy as np
from sklearn.cluster import kmeans_plusplus, MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

from mdance.tools.bts import calculate_comp_sim
from mdance.tools.bts import calculate_medoid
from mdance.tools.bts import diversity_selection
from mdance.tools.bts import extended_comparison


class ExtendedQuality:
    """
    Extended quality clustering algorithm is an extension of the radial 
    threshold algorithm. It grows clusters from seeds and can rejects low density 
    clusters.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_features)
        A feature array.
    metric : str, default='MSD'
        The metric to when calculating distance between *n* objects in an array. 
        It must be an options allowed by :func:`mdance.tools.bts.extended_comparison`.
    N_atoms : int
        Number of atoms in the system used for normalization. 
        ``N_atoms=1`` for non-Molecular Dynamics datasets.
    threshold : float
        The distance between the seed of the subcluster and a new sample 
        should be lesser than the threshold. 
    n_seeds : {float, int}
        Number of seeds to be used per iteration. Default is 1.
        float: Real number between (0, 1). Indicates the % of the total data.
        int: Number of seeds.
    seed_method : {'comp_sim', 'greedy', 'medoid', 'mini_batch_kmeans', 'vanilla'}
        Method used to select the initial seeds.
    check_sim : bool, default False
        If True, validates the proposed cluster against a similarity threshold 
        to ensure it meets acceptable criteria.
    reject_lowd : bool, default False
        If True, will reject low density clusters if they are below the minimum cluster size.
    percentage : int, default=10
        Percentage of the dataset to be used for the initial selection 
        of the initial centers. (``**kwargs``)
    sim_threshold : float
        The largest similarity value that is acceptable for the proposed 
        cluster. (``**kwargs``)
    min_samples : {float, int}, default=10
        Minimum number of data points required in a cluster. (``**kwargs``)
        float: Real number between (0, 1). Indicates the % of the total data.
        int: Number of data points.
    """
    def __init__(self, data, threshold, metric, N_atoms, seed_method='greedy',
                 n_seeds=1, check_sim=False, reject_lowd=True, **kwargs):
        self.data = data
        self.threshold = threshold
        self.metric = metric
        self.N_atoms = N_atoms
        self.seed_method = seed_method
        self.n_seeds = n_seeds
        self.check_sim = check_sim
        self.reject_lowd = reject_lowd
        
        self.n_objects = len(self.data)
        
        # Alignment was removed; reject it instead of silently ignoring it
        if kwargs.get('align_method') is not None:
            raise ValueError("align_method is no longer supported. "
                             "Align the trajectory before clustering.")

        # Percentage criteria
        if self.seed_method == 'comp_sim':
            self.percentage = kwargs.get('percentage', 10)
            self.percentage = self._check_percentage()
        
        # Number of seeds criteria
        self.n_seeds = self._check_n_seeds()

        # sim_threshold criteria
        if self.check_sim:
            self.sim_threshold = kwargs.get('sim_threshold')
            self.sim_threshold = self._check_sim_threshold()

        # Minimum cluster size criteria
        if self.reject_lowd:
            self.min_samples = kwargs.get('min_samples', 10)
            self.min_samples = self._check_min_samples()
    

    def _check_percentage(self):
        """
        Checks the ``percentage`` attribute.
        
        Raises
        ------
        ValueError
            If ``percentage`` is not an integer or not ``[0, 100]``.
        
        Returns
        -------
        int
            Percentage of the dataset to be used for the initial selection
        """
        if not 0 <= self.percentage <= 100 or not isinstance(self.percentage, int):
            raise ValueError("percentage must be an integer [0, 100].")
        return self.percentage
    

    def _check_n_seeds(self):
        """
        Checks the ``n_seeds`` attribute.
        
        Raises
        ------
        ValueError
            If ``n_seeds`` is not an integer or not less than the number of objects.
        
        Returns
        -------
        int
            Number of seeds to be used.
        """
        if 0 < self.n_seeds < 1:
            self.n_seeds = int(self.n_objects * self.n_seeds)
        elif isinstance(self.n_seeds, int):
            if self.n_seeds >= self.n_objects:
                raise ValueError(f"n_seeds, {self.n_seeds} must be less than the n_objects, {self.n_objects}.")
            self.n_seeds = self.n_seeds
        return self.n_seeds
    

    def _check_sim_threshold(self):
        """
        Checks the ``sim_threshold`` attribute.
        
        Raises
        ------
        ValueError
            If ``sim_threshold`` is not specified when ``check_sim`` is True.
        
        Returns
        -------
        float
            Threshold for the similarity of the proposed cluster.
        """
        if not self.sim_threshold:
            raise ValueError("sim_threshold must be specified if check_msd is True.")
        self.sim_threshold = self.sim_threshold
        return self.sim_threshold
    

    def _check_min_samples(self):
        """
        Checks the ``min_samples`` attribute.
        
        Raises
        ------
        ValueError
            If ``min_samples`` is not specified when ``reject_lowd`` is True.
        ValueError
            If ``min_samples`` is not an integer or not less than the number of objects.
        
        Returns
        -------
        int
            Minimum number of data points in a cluster.
        """
        if not self.min_samples:
            raise ValueError("min_samples must be specified if reject_lowd is True.")
        elif 0 < self.min_samples < 1:
            self.min_samples = int(self.n_objects * self.min_samples)
        elif isinstance(self.min_samples, int):
            if self.min_samples > self.n_objects:
                raise ValueError(f"min_samples, {self.min_samples} must be less than the n_objects, {self.n_objects}.")
            self.min_samples = self.min_samples
        return self.min_samples
    

    def run(self):
        """
        Run the ExtendedQuality algorithm.

        Returns
        -------
        dict
            Key: iteration number, value: numpy.ndarray of the cluster members.
        """
        cluster_dict = self.grow_clusters()
        non_empty_clusters = {k: v for k, v in cluster_dict.items() if v}
        sorted_clusters = {k: v for k, v in sorted(non_empty_clusters.items(), 
                                                   key=lambda item: len(item[1]), 
                                                   reverse=True)}
        renumbered_clusters = {}
        for i, v in enumerate(sorted_clusters.values()):
            renumbered_clusters[i] = v
        if not renumbered_clusters:
            warnings.warn(f"threshold {self.threshold}. All clusters are empty. sim_threshold may be too low.")
        return renumbered_clusters
    

    def comp_sim_seeds(self):
        """
        Selects the inital centers based on the diversity in the high density 
        region of the data using the *n*-ary similarity.
        
        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
        
        Notes
        -----
        A complementary similarity is calculated for each point in the dataset.
        Next, the top n% of the points are selected for diversity selection.
        The first ``n_seeds`` number of points are selected as the seeds.
        """
        n_max = int(self.percentage * self.n_objects / 100)
        comp_sim = calculate_comp_sim(self.data, self.metric, self.N_atoms)
        sorted_indices = np.argsort(comp_sim)  
        top_comp_sim_indices = sorted_indices[-n_max:]
        top_cc_data = self.data[top_comp_sim_indices]
        medoids_indices = diversity_selection(top_cc_data, 100, self.metric, 
                                              self.N_atoms, 'comp_sim', 'medoid')
        seeds = top_cc_data[medoids_indices]
        return seeds
    

    def greedy_seeds(self):
        """
        Select the initial centers using the greedy *k*-means++ algorithm. 
        (Arthur and Vassilvitskii, 2007).
        
        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
        """
        centers, indices = kmeans_plusplus(self.data, n_clusters=self.n_seeds, 
                                           random_state=42)
        seeds = self.data[indices]
        return seeds


    def find_medoids(self):
        """
        Finds the seeds by selecting the medoids using the complementary similarity.

        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
            
        Notes
        -----
        A complementary similarity is calculated for each point in the dataset.
        Then, the first ``n_seeds`` number of points are selected as the seeds.
        """
        comp_sim = calculate_comp_sim(self.data, self.metric, self.N_atoms)
        sorted_indices = np.argsort(comp_sim)  
        medoid_indices = sorted_indices[-self.n_seeds:]
        seeds = self.data[medoid_indices]
        return seeds
    

    def mini_batch_kmeans_seeds(self):
        """
        Select the initial centers using the mini-batch *k*-means algorithm.
        
        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
        """
        mbk = MiniBatchKMeans(n_clusters=self.n_seeds, random_state=42)
        mbk.fit(self.data)
        seeds = mbk.cluster_centers_
        return seeds
    

    def vanilla_seeds(self):
        """
        Select the initial centers using the vanilla *k*-means++ algorithm.
        
        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
        """
        centers, indices = kmeans_plusplus(self.data, n_clusters=self.n_seeds, 
                                           random_state=42, n_local_trials=1)
        seeds = self.data[indices]
        return seeds


    def _choose_seed_method(self):
        """
        Chooses the seed method based on the ``seed_method`` attribute.
        
        Raises
        ------
        ValueError
            If ``seed_method`` is not one of the following: 
            [``comp_sim``, ``greedy``, ``medoid``, ``mini_batch_kmeans``, ``vanilla``].
        
        Returns
        -------
        numpy.ndarray
            (n_seeds, n_features) array of the initial seeds.
        """
        if self.seed_method == 'comp_sim':
            seeds = self.comp_sim_seeds()
        elif self.seed_method == 'greedy':
            seeds = self.greedy_seeds()
        elif self.seed_method == 'medoid':
            seeds = self.find_medoids()
        elif self.seed_method == 'mini_batch_kmeans':
            seeds = self.mini_batch_kmeans_seeds()
        elif self.seed_method == 'vanilla':
            seeds = self.vanilla_seeds()
        else:
            raise ValueError(f"Invalid seed method. Must be one of the following: ['comp_sim', 'greedy', 'medoid', 'mini_batch_kmeans', 'vanilla'].")
        return seeds


    def grow_clusters(self):
        """
        The heart of the ``ExtendedQuality`` algorithm. 
        
        Returns
        -------
        dict
            Key: iteration number, value: numpy.ndarray of the cluster members.
        
        Notes
        -----
        1. Initial seeds are selected using the method in ``seed_method`` attribute.
        2. Each seed proposes a cluster by adding available objects within the radial threshold.
        3. The winner seed cluster is the most dense cluster. If there are multiple, 
            the one with the lowest similarity is chosen.
        4. Objects in the winner seed cluster are removed from the data.
        5. If ``check_sim`` is True, clusters above the similarity threshold are rejected.
        6. if ``reject_lowd`` is True, clusters below the ``min_samples`` are rejected.
        7. Repeat steps 1-6 until there are less than 2 objects left in the data because
            it is not possible to determine seeds with 2 or less objects.
        """
        seed_clusters = {}
        iteration = 0
        orig_data = self.data
        try:
            while len(self.data) > 2 and len(self.data) > self.n_seeds:
                # Select the initial seeds
                all_seeds = self._choose_seed_method()
                
                # Propose clusters for each seed
                masks = self._seed_masks(all_seeds)
                sizes = masks.sum(axis=1)
                
                # Stop if no seed captured any object; nothing would be removed
                # and the loop would never end
                if sizes.max() == 0:
                    break
                
                # Find the winner cluster
                max_indices = np.flatnonzero(sizes == sizes.max())
                if len(max_indices) == 1:
                    winner_index = max_indices[0]
                else:
                    sim_threshold = 9999
                    winner_index = max_indices[0]
                    for i in max_indices:
                        cluster = self.data[masks[i]] if sizes[i] else np.array([])
                        sim = extended_comparison(cluster, data_type='full',
                                                  metric=self.metric, N_atoms=self.N_atoms)
                        if sim < sim_threshold:
                            sim_threshold = sim
                            winner_index = i
                winner_mask = masks[winner_index]
                winner = list(self.data[winner_mask])
                seed_clusters[iteration] = winner
                
                # Remove winner cluster from the working dataset
                self.data = self.data[~winner_mask]
                
                # Check similarity and reject low density clusters
                if not self.check_sim or self._check_sim(winner):
                    seed_clusters = self._low_density_termination(seed_clusters, winner, iteration)
                    iteration += 1
                else:
                    seed_clusters[iteration] = []
                    break
        finally:
            self.data = orig_data
        return seed_clusters
    
    def _seed_masks(self, seeds):
        """
        Finds the objects within the radial threshold of each seed.

        Parameters
        ----------
        seeds : numpy.ndarray
            Seeds of shape (n_seeds, n_features).

        Returns
        -------
        numpy.ndarray
            Boolean array of shape (n_seeds, n_objects). Row *s* marks the
            objects whose distance to seed *s* is at most ``threshold``.

        Notes
        -----
        For ``MSD``, the value of :func:`mdance.tools.bts.extended_comparison`
        on the two-object array ``[seed, object]`` is rewritten as
        ``(|seed|² + |object|² - 2 seed·object) / (2 N_atoms)``, which takes one
        matrix-vector product per seed. Objects whose value is within rounding
        error of ``threshold`` are recomputed with the arithmetic of
        :func:`mdance.tools.bts.extended_comparison`, so results match it exactly.
        The rounding error of both forms is below ``8 (n_features + 4) eps``
        times ``(|seed|² + |object|²) / (2 N_atoms)``; the margin used is four
        times that. Non-float data is always recomputed. Other metrics are
        compared one pair at a time.
        """
        n_objects = len(self.data)
        masks = np.zeros((len(seeds), n_objects), dtype=bool)
        if self.metric == 'MSD':
            dtypes = (self.data.dtype, seeds.dtype)
            all_float = all(np.issubdtype(d, np.floating) for d in dtypes)
            if all_float:
                eps = max(np.finfo(d).eps for d in dtypes)
                margin = 32 * (self.data.shape[1] + 4) * eps
            sq_norms = np.einsum('ij,ij->i', self.data, self.data)
        for s, seed in enumerate(seeds):
            if self.metric == 'MSD':
                scale = (seed @ seed + sq_norms) / (2 * self.N_atoms)
                msd = scale - (self.data @ seed) / self.N_atoms
                masks[s] = msd <= self.threshold

                if all_float:
                    near = np.flatnonzero(np.abs(msd - self.threshold) <= margin * scale)
                else:
                    near = np.arange(n_objects)
                if len(near):
                    dtype = np.result_type(seed, self.data)
                    pair_seed = seed.astype(dtype, copy=False)
                    block = self.data[near].astype(dtype, copy=False)
                    c_sum = pair_seed + block
                    sq_sum = pair_seed ** 2 + block ** 2
                    exact = np.sum(2 * (2 * sq_sum - c_sum ** 2), axis=1) / 4 / self.N_atoms
                    masks[s, near] = exact <= self.threshold
            else:
                for i, candidate in enumerate(self.data):
                    value = extended_comparison(np.array([seed, candidate]), data_type='full',
                                                metric=self.metric, N_atoms=self.N_atoms)
                    masks[s, i] = value <= self.threshold
        return masks


    def _check_sim(self, current_cluster):
        """
        Checks the similarity of the proposed cluster.
        
        Parameters
        ----------
        current_cluster : list
            List of points in the current cluster.
        
        Returns
        -------
        bool
            True if the similarity value is less than the ``sim_threshold``, False otherwise.
        """
        sim = extended_comparison(np.array(current_cluster), data_type='full',
                                  metric=self.metric, N_atoms=self.N_atoms)
        if sim <= self.sim_threshold:
            return True
        else:
            return False


    def _low_density_termination(self, seed_clusters, winner, iteration):
        """
        Removes low density clusters if it is below the minimum cluster size.
        
        Parameters
        ----------
        seed_clusters : dict
            Winner clusters from all previous iterations are stored in this dictionary.
        winner : list
            Winner cluster from current iteration that is to be checked for rejection.
        iteration : int
            Iteration number.
        
        Returns
        -------
        dict
            Updated seed_clusters dictionary.
            Key: iteration number, value: numpy.ndarray of the cluster members.
        """
        if self.reject_lowd:
            if len(winner) >= self.min_samples: 
                seed_clusters[iteration] = winner   
            else:
                seed_clusters[iteration] = []
        else:
            seed_clusters[iteration] = winner
        return seed_clusters
    

    def calculate_populations(self, clusters):
        """
        Calculate the populations of the clusters.

        Returns
        -------
        dict
            Key: cluster number, value: cluster population.
        """
        each_top10_frac = []
        top10_total_items = 0
        for i, v in enumerate(clusters.values()):
            if i < 10:
                each_top10_frac.append('%.6f' % (len(v) / self.n_objects))
                top10_total_items += len(v)
        top10_fraction = '%.6f' % (top10_total_items / self.n_objects)
        pop_list = [self.threshold, len(clusters), top10_fraction] + each_top10_frac
        return pop_list 
    

    def calculate_best_frames(self, clusters, n_structures=10, sorted_by='frame'):
        """
        Extract the best n structures for each cluster.

        Parameters
        ----------
        clusters : dict
            Dictionary of the clusters and their corresponding indices.
        n_structures : int, default=10
            Number of structures to be extracted for each cluster.
        sorted_by : {'frame', 'similarity'}, default='frame'
            Sort the best structures by frame number or similarity value.
        
        Returns
        -------
        list of list of numpy.ndarray
            Best frames of each cluster. A cluster with fewer than
            ``n_structures`` members keeps all of them, so lengths can differ.
        """
        best_frames = []
        for v in clusters.values():
            medoid_index = calculate_medoid(np.array(v), metric=self.metric, N_atoms=self.N_atoms)
            medoid = v[medoid_index]
            msd_to_medoid = []
            for i, frame in enumerate(v):
                msd_to_medoid.append((i, extended_comparison(np.array([frame, medoid]), data_type='full', 
                                                             metric=self.metric, N_atoms=self.N_atoms)))
            msd_to_medoid = np.array(msd_to_medoid)
            if sorted_by == 'frame':
                sorted_indices = np.argsort(msd_to_medoid[:, 0])
            elif sorted_by == 'similarity':
                sorted_indices = np.argsort(msd_to_medoid[:, 1])
            best_n_structures = [v[idx] for idx in sorted_indices[:n_structures]]
            best_frames.append(best_n_structures)
        return best_frames
    

    def find_best_frames_indices(self, best_frames, sieve):
        """
        Find the indices of the best frames.

        Parameters
        ----------
        best_frames : list of list of numpy.ndarray
            Best frames of each cluster, as returned by ``calculate_best_frames``.
        sieve : int
            The sieve value used to select the frames.
        
        Returns
        -------
        numpy.ndarray
            Array of the best frames indices.
        """
        best_frames_indices = self._match_frames(enumerate(best_frames), sieve)
        best_frames_indices = best_frames_indices[best_frames_indices[:, 1].argsort()]
        return best_frames_indices
    

    def labels(self, clusters, sieve):
        """
        Assigns labels to the clusters.

        Parameters
        ----------
        clusters : dict
            Dictionary of the clusters and their corresponding indices.
        
        Returns
        -------
        numpy.ndarray
            Array of the cluster labels.
        """
        frame_vs_cluster = self._match_frames(clusters.items(), sieve)
        return frame_vs_cluster

    def _match_frames(self, groups, sieve):
        """
        Pairs each frame in ``self.data`` with the first group that contains it.

        Parameters
        ----------
        groups : iterable of (key, frames)
            Groups in priority order, e.g. ``clusters.items()``.
        sieve : int
            The sieve value used to select the frames.

        Returns
        -------
        numpy.ndarray
            Array of ``(frame index * sieve, group key)`` rows, in frame order.
            Frames found in no group are left out.

        Notes
        -----
        A frame matches a member when ``(frame == member).all()``. When every
        member is an array with the dtype and shape of the frames, and the dtype
        is a plain float, integer or bool, this is done with a lookup table:
        such values are equal exactly when their bytes are, once -0.0 is turned
        into 0.0 and frames with NaN (never equal) are skipped. Otherwise every
        frame is compared with every member.
        """
        groups = [(k, list(v)) for k, v in groups]
        dtype, shape = self.data.dtype, self.data.shape[1:]
        use_lookup = dtype.kind in 'biuf' and dtype.itemsize <= 8 and all(
            isinstance(x, np.ndarray) and x.dtype == dtype and x.shape == shape
            for _, v in groups for x in v)
        matches = []
        if not use_lookup:
            for i, frame in enumerate(self.data):
                for k, v in groups:
                    if any((frame == x).all() for x in v):
                        matches.append((i * sieve, k))
                        break
            return np.array(matches)

        is_float = dtype.kind == 'f'
        def key(frame):
            if is_float:
                if np.isnan(frame).any():
                    return None
                return (frame + 0.0).tobytes()
            return frame.tobytes()

        first_group = {}
        for k, v in groups:
            for x in v:
                x_key = key(x)
                if x_key is not None:
                    first_group.setdefault(x_key, k)
        for i, frame in enumerate(self.data):
            frame_key = key(frame)
            if frame_key is not None and frame_key in first_group:
                matches.append((i * sieve, first_group[frame_key]))
        return np.array(matches)


def compute_scores(results):
    """
    Compute the Calinski-Harabasz (CH) and Davies-Bouldin (DB) scores for the clusters.

    Parameters
    ----------
    results : dict
        Dictionary of the clusters and their members (frames), as returned by
        ``ExtendedQuality.run``.
        
    Returns
    -------
    tuple
        A tuple of the CH and DB scores in that order.
        
    Notes
    -----
    Labels are assigned based on number of clusters. If there is only one cluster, 
        the CH and DB scores cannot be calculated and None is returned.
        
    Example
    ----
    >>> from mdance.cluster.equal import compute_scores
    >>> results = {0: [[1, 2], [1, 4], [1, 0]],
    ...            1: [[4, 2], [4, 4], [4, 0]]}
    >>> ch, db = compute_scores(results)
    >>> print(ch, db)
    3.375 0.8888888888888888
    """
    data = np.array([frame for cluster in results.values() for frame in cluster])
    labels = []
    count = 0
    for v in results.values():
        labels.extend([count] * len(v))
        count += 1
    labels = np.array(labels)
    if len(np.unique(labels)) == 1 or data.shape[0] == 0:
        return None, None
    else:
        ch_score = calinski_harabasz_score(data, labels)
        db_score = davies_bouldin_score(data, labels)
        return ch_score, db_score