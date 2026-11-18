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
from src.quality import QUALITY_COLUMNS, quality_metrics

# Identical in every generation. n_init=50: with fewer random starts the generation-0 fit often
# merged the 1% cluster into a neighbour (one-off check scripts/check_gen0_coverage.py,
# removed in the cleanup; see git history).
GMM_KWARGS = {"covariance_type": "full", "n_init": 50}
SAVE_GENERATIONS = (0, 10, 50, 100)
# Extra logs that a strategy reports per generation but the loop writes as running totals.
CUMULATIVE_EXTRAS = ("detector_real_used",)
N_EVAL = 10_000
N_WASSERSTEIN = 2_000


def _new_seed(rng):
    """Integer seed for a scikit-learn random_state."""
    return int(rng.integers(2**31 - 1))


def fit_gmm(x, n_components, rng, **overrides):
    """Fit a new GaussianMixture with the fixed settings (GMM_KWARGS, optionally overridden) and a fresh seed."""
    kwargs = {**GMM_KWARGS, **overrides}
    return GaussianMixture(n_components=n_components, random_state=_new_seed(rng), **kwargs).fit(x)


def sample_gmm(gmm, n, rng):
    """Draw n shuffled samples from a fitted GMM with a fresh seed.

    GaussianMixture.sample returns points grouped by component, so they are shuffled.
    """
    gmm.random_state = _new_seed(rng)
    x, _ = gmm.sample(n)
    return x[rng.permutation(n)]


def next_training_set(gmm, synthetic, real, rng):
    """Build the next generation's training set. No prevention: the synthetic samples only.

    Same signature as the strategies in src/strategies.py, which return (training set, number of
    real samples) or (training set, number of real samples, dict of extra logs); a strategy that
    returns only an array counts as using no real data.
    """
    return synthetic


def wasserstein2(a, b):
    """Exact Wasserstein-2 distance between two uniform empirical distributions (POT emd2)."""
    cost = ot.dist(a, b)  # squared Euclidean
    return float(np.sqrt(ot.emd2(ot.unif(len(a)), ot.unif(len(b)), cost, numItermax=1_000_000)))


def subsample(x, n, rng):
    """Random subsample of n rows without replacement (all rows if n >= len(x))."""
    return x if n >= len(x) else x[rng.choice(len(x), size=n, replace=False)]


def _unpack(out):
    """(training set, n_real, extra logs) from any of the strategy return forms."""
    if not isinstance(out, tuple):
        return out, 0, {}
    return out[0], out[1], (out[2] if len(out) > 2 else {})


def run_loop(
    x_train,
    x_test,
    config,
    n_generations,
    n_samples,
    rng,
    real=None,
    build_training_set=next_training_set,
    save_generations=SAVE_GENERATIONS,
    n_eval=N_EVAL,
    n_wasserstein=N_WASSERSTEIN,
    w2_every=1,
    quality_every=0,
    progress=None,
):
    """Run recursive training for generations 0..n_generations.

    Generation g fits a new GMM on its training set (the real training set for g=0)
    and is evaluated on n_eval samples labelled with the TRUE mixture (points more than
    3 true std from their most likely cluster count as off-distribution). The next
    training set is build_training_set(gmm, synthetic, real, rng) (see src/strategies.py);
    real is a src.strategies.RealData, needed by every strategy that uses real data.
    Returns (metrics, saved, noise_floors):
      metrics: list of dicts, one per generation (shares, Wasserstein distance and
               real_samples_used = real points in the training sets of generations 0..g,
               counting the n_train real points of generation 0). The Wasserstein distance
               is computed only every w2_every generations and at the last one (NaN otherwise).
               With quality_every > 0, also the quality metrics of src/quality.py (true_loglik,
               density, coverage, total_variance) of the first n_wasserstein evaluation samples vs
               the test subsample, every quality_every generations and at the last one (NaN
               otherwise); with quality_every = 0 (default) these columns are not written.
               Extra logs returned by the strategy describe how generation g's training set
               was built, so they go in row g (NaN in row 0; CUMULATIVE_EXTRAS are summed
               over generations and start at 0),
      saved: {g: training set of generation g} for the requested generations
             (clamped to n_generations if it is smaller),
      noise_floors: distance a perfect model would still get, from real data only:
        "train": real training set (n_train points) vs the test subsample,
        "fresh": n_wasserstein fresh true samples vs the test subsample, which
                 matches the sample sizes of the per-generation distance.
        With quality_every > 0, also "fresh_<metric>": the quality metrics of the same fresh
        true samples vs the test subsample. No extra random numbers are drawn for them.
    """
    K = config.n_components
    save_at = {min(g, n_generations) for g in save_generations}
    test_sub = subsample(x_test, n_wasserstein, rng)  # fixed reference for all generations
    x_fresh, _ = sample_real(n_wasserstein, rng, config)
    noise_floors = {
        "train": wasserstein2(subsample(x_train, n_wasserstein, rng), test_sub),
        "fresh": wasserstein2(x_fresh, test_sub),
    }
    if quality_every:
        noise_floors.update({f"fresh_{k}": v for k, v in quality_metrics(x_fresh, test_sub, config).items()})

    metrics, saved = [], {}
    train = x_train
    real_used = len(x_train)
    extra, totals = {}, {}
    for g in range(n_generations + 1):
        if g in save_at:
            saved[g] = train
        gmm = fit_gmm(train, K, rng)

        x_eval = sample_gmm(gmm, n_eval, rng)
        rare, typical, per_cluster, off = rare_share(assign_true_cluster(x_eval, config), config)
        row = {"generation": g}
        row.update({f"share_{k}": float(per_cluster[k]) for k in range(K)})
        w2 = wasserstein2(x_eval[:n_wasserstein], test_sub) if g % w2_every == 0 or g == n_generations else np.nan
        row.update(
            {
                "rare_share": rare,
                "typical_share": typical,
                "off_distribution_share": off,
                "wasserstein2": w2,
                "real_samples_used": real_used,
            }
        )
        if quality_every:
            row.update(
                quality_metrics(x_eval[:n_wasserstein], test_sub, config)
                if g % quality_every == 0 or g == n_generations
                else dict.fromkeys(QUALITY_COLUMNS, np.nan)
            )
        row.update(extra)
        metrics.append(row)
        if progress:
            progress(row)

        if g < n_generations:
            out = build_training_set(gmm, sample_gmm(gmm, n_samples, rng), real, rng)
            train, n_real, extra = _unpack(out)
            real_used += n_real
            extra = dict(extra)
            for key in CUMULATIVE_EXTRAS:
                if key in extra:
                    totals[key] = totals.get(key, 0) + extra[key]
                    extra[key] = totals[key]

    # Same columns in every row: extra logs missing from a row (e.g. row 0) are NaN, totals start at 0.
    keys = list(dict.fromkeys(k for row in metrics for k in row))
    for row in metrics:
        for k in keys:
            row.setdefault(k, 0 if k in CUMULATIVE_EXTRAS else np.nan)
    return metrics, saved, noise_floors
