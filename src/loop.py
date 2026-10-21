"""Recursive training loop: fit a GMM, sample from it, refit on the samples, repeat.

All randomness comes from one numpy Generator. Every GaussianMixture fit and
every sample call gets a fresh integer seed drawn from it, because
GaussianMixture.sample reuses the estimator's random_state and would otherwise
return the same samples on every call.
"""

import numpy as np
import ot
from sklearn.mixture import GaussianMixture

from src.data import assign_true_cluster, rare_share, sample_real
from src.strategies import no_prevention

GMM_KWARGS = {"covariance_type": "full"}  # identical in every generation
SAVE_GENERATIONS = (0, 10, 50, 100)
N_EVAL = 10_000
N_WASSERSTEIN = 2_000


def _new_seed(rng):
    """Integer seed for a scikit-learn random_state."""
    return int(rng.integers(2**31 - 1))


def fit_gmm(x, n_components, rng):
    """Fit a new GaussianMixture with the fixed settings and a fresh seed."""
    return GaussianMixture(n_components=n_components, random_state=_new_seed(rng), **GMM_KWARGS).fit(x)


def sample_gmm(gmm, n, rng):
    """Draw n shuffled samples from a fitted GMM with a fresh seed.

    GaussianMixture.sample returns points grouped by component, so they are shuffled.
    """
    gmm.random_state = _new_seed(rng)
    x, _ = gmm.sample(n)
    return x[rng.permutation(n)]


def wasserstein2(a, b):
    """Exact Wasserstein-2 distance between two uniform empirical distributions (POT emd2)."""
    cost = ot.dist(a, b)  # squared Euclidean
    return float(np.sqrt(ot.emd2(ot.unif(len(a)), ot.unif(len(b)), cost, numItermax=1_000_000)))


def subsample(x, n, rng):
    """Random subsample of n rows without replacement (all rows if n >= len(x))."""
    return x if n >= len(x) else x[rng.choice(len(x), size=n, replace=False)]


def run_loop(x_train, x_test, config, n_generations, n_samples, rng,
             strategy=no_prevention, real_sampler=None, save_generations=SAVE_GENERATIONS,
             n_eval=N_EVAL, n_wasserstein=N_WASSERSTEIN, progress=None):
    """Run recursive training for generations 0..n_generations.

    Generation g fits a new GMM on its training set (the real training set for g=0)
    and is evaluated on n_eval samples labelled with the TRUE mixture posterior.
    The next training set is strategy(n_samples synthetic samples, real_sampler, rng)
    (see src/strategies.py); real_sampler (a RealSampler or None) supplies fresh real data.
    Returns (metrics, saved, noise_floors):
      metrics: list of dicts, one per generation (shares, Wasserstein distance and
               real_samples_used: real points used up to and including that generation),
      saved: {g: training set of generation g} for the requested generations
             (clamped to n_generations if it is smaller),
      noise_floors: distance a perfect model would still get, from real data only:
        "train": real training set (n_train points) vs the test subsample,
        "fresh": n_wasserstein fresh true samples vs the test subsample, which
                 matches the sample sizes of the per-generation distance.
    """
    K = config.n_components
    save_at = {min(g, n_generations) for g in save_generations}
    test_sub = subsample(x_test, n_wasserstein, rng)  # fixed reference for all generations
    x_fresh, _ = sample_real(n_wasserstein, rng, config)
    noise_floors = {"train": wasserstein2(subsample(x_train, n_wasserstein, rng), test_sub),
                    "fresh": wasserstein2(x_fresh, test_sub)}

    metrics, saved = [], {}
    train = x_train
    for g in range(n_generations + 1):
        if g in save_at:
            saved[g] = train
        gmm = fit_gmm(train, K, rng)

        x_eval = sample_gmm(gmm, n_eval, rng)
        rare, typical, per_cluster = rare_share(assign_true_cluster(x_eval, config), config)
        row = {"generation": g}
        row.update({f"share_{k}": float(per_cluster[k]) for k in range(K)})
        row.update({"rare_share": rare, "typical_share": typical,
                    "wasserstein2": wasserstein2(x_eval[:n_wasserstein], test_sub),
                    "real_samples_used": len(x_train) + (real_sampler.n_drawn if real_sampler else 0)})
        metrics.append(row)
        if progress:
            progress(row)

        if g < n_generations:
            train = strategy(sample_gmm(gmm, n_samples, rng), real_sampler, rng)
    return metrics, saved, noise_floors
