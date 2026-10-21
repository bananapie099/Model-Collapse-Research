"""Strategies that build the next generation's training set in the recursive loop.

Every strategy has the signature

    build_training_set(gmm, synthetic, real, rng) -> (training set, number of real samples in it[, extra logs])

    gmm       the fitted model of the current generation (for strategies that score samples,
              e.g. quality filtering or verification with gmm.score_samples),
    synthetic its n samples (shuffled),
    real      a RealData: real.fresh(m) draws m NEW points from the true mixture,
              real.original is the original training set (x_train),
    rng       the loop's numpy Generator.

The loop adds up the real-sample counts and logs them as real_samples_used in metrics.csv.
The optional third return value is a dict of extra per-generation logs (e.g. detector accuracy),
written as extra metrics.csv columns.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from src.data import OFF_DISTRIBUTION, assign_true_cluster, sample_real, true_log_density
from src.loop import _new_seed, fit_gmm, sample_gmm

# Spawn keys of SeedSequence(seed): 0 and 1 are the dataset's train and test streams
# (scripts/make_dataset.py), 2 is the loop (scripts/run_no_prevention.py), 3 is fresh real
# data for training sets, 4 is fresh labelled real data for training a detector, 5 is the
# quality filter's extra model samples and 6 is fitting the quality filter's reference GMM.
REAL_SPAWN_KEY = (3,)
DETECTOR_SPAWN_KEY = (4,)
FILTER_SPAWN_KEY = (5,)
REFERENCE_SPAWN_KEY = (6,)


class RealData:
    """Access to real data for a strategy.

    original: the original training set, used for generation 0 and by "reuse" strategies.
    fresh(m): m new points from the true mixture, from its own random stream, so drawing
              fresh data never changes the loop's other random numbers.
    fresh_labelled(m): the same, also returning each point's true cluster.
    for_detector(m): m new points from a second stream, for training a real-vs-synthetic
              detector; they never enter a training set.
    """

    def __init__(self, original, config, rng, detector_rng=None):
        self.original = original
        self.config = config
        self.rng = rng
        self.detector_rng = detector_rng

    @classmethod
    def from_seed(cls, original, config, seed):
        """RealData whose streams are SeedSequence(seed, spawn_key=REAL_SPAWN_KEY / DETECTOR_SPAWN_KEY)."""
        def stream(key):
            return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
        return cls(original, config, stream(REAL_SPAWN_KEY), stream(DETECTOR_SPAWN_KEY))

    def fresh_labelled(self, m):
        """m new points from the true mixture and their true clusters."""
        return sample_real(m, self.rng, self.config)

    def fresh(self, m):
        """m new points from the true mixture (labels are dropped)."""
        return self.fresh_labelled(m)[0]

    def for_detector(self, m):
        """m new points from the true mixture on the detector stream."""
        return sample_real(m, self.detector_rng, self.config)[0]


def no_prevention(gmm, synthetic, real, rng):
    """Lower bound: train only on the model's own samples."""
    return synthetic, 0


def fresh_real(gmm, synthetic, real, rng):
    """Upper bound: train on len(synthetic) new real samples every generation."""
    n = len(synthetic)
    return real.fresh(n), n


def _split(n, frac):
    """(number of synthetic, number of real) points for a real fraction frac of n."""
    if not 0 <= frac <= 1:
        raise ValueError(f"frac must be in [0, 1], got {frac}")
    m = int(np.floor(frac * n + 0.5))  # nearest integer, halves round up
    return n - m, m


def real_data_injection(x):
    """Strategy: (1 - x) * n synthetic samples + x * n FRESH real samples each generation; the size n stays the same.

    Uses the first (1 - x) * n synthetic samples plus x * n new draws from real.fresh, shuffled together with the
    fresh-data stream (real.rng). The loop `rng` is not used, so the loop's random stream is identical for every x,
    and x = 0 returns `synthetic` unchanged (exactly the no-prevention run).
    """
    def build(gmm, synthetic, real, rng):
        n_syn, m = _split(len(synthetic), x)
        if m == 0:
            return synthetic, 0
        mixed = np.concatenate([synthetic[:n_syn], real.fresh(m)])
        return mixed[real.rng.permutation(len(mixed))], m
    build.__name__ = f"real_data_injection_{x:g}"
    return build


def real_reuse_injection(frac):
    """Strategy: like real_data_injection, but the real part is drawn (without replacement, a new
    subset each generation) from the original training set instead of new real data (not shuffled)."""
    def build(gmm, synthetic, real, rng):
        n_syn, m = _split(len(synthetic), frac)
        idx = rng.choice(len(real.original), size=m, replace=m > len(real.original))
        return np.concatenate([synthetic[:n_syn], real.original[idx]]), m
    build.__name__ = f"real_reuse_injection_{frac:g}"
    return build


# ---------------------------------------------------------------------------------------------
# Data provenance filtering
# ---------------------------------------------------------------------------------------------

LOW_DENSITY_QUANTILE = 0.1  # "low density" = the lowest 10% of the true distribution
LOW_DENSITY_FACTOR = 3.0    # real points there are wrongly flagged 3x as often as elsewhere
_DENSITY_SAMPLES = 200_000


def low_density_threshold(config, q=LOW_DENSITY_QUANTILE):
    """log-density below which a point is in the lowest q of the true distribution.

    Estimated from 200,000 true samples drawn with a fixed seed, so it depends only on the config.
    """
    x, _ = sample_real(_DENSITY_SAMPLES, np.random.default_rng(12345), config)
    return float(np.quantile(true_log_density(x, config), q))


def symmetric_detector(acc):
    """Simulated detector: every point is classified correctly with probability acc, wherever it lies."""
    def detect(points, is_real, gmm, real, rng):
        correct = rng.random(len(points)) < acc
        return np.where(correct, is_real, ~is_real), {}
    return detect


def density_biased_detector(acc, q=LOW_DENSITY_QUANTILE, factor=LOW_DENSITY_FACTOR):
    """Simulated detector that wrongly removes real points from low-density regions more often.

    Synthetic points: flagged correctly with probability acc. Real points: wrongly flagged as
    synthetic with probability e_low if they are in the lowest q of the true density, else e_high,
    with e_low = factor * e_high and q * e_low + (1 - q) * e_high = 1 - acc, so the overall error on
    real data is still 1 - acc. With acc = 0.95, q = 0.1, factor = 3: e_high = 4.2%, e_low = 12.5%.
    The density threshold is computed from real.config on the first call and cached.
    """
    e_high = (1 - acc) / (q * factor + 1 - q)
    e_low = factor * e_high
    if e_low > 1:
        raise ValueError(f"acc={acc} too low for factor={factor}: error {e_low:.2f} > 1")
    thresholds = {}

    def detect(points, is_real, gmm, real, rng):
        config = real.config
        key = config.weights.tobytes()
        if key not in thresholds:
            thresholds[key] = low_density_threshold(config, q)
        low = true_log_density(points, config) < thresholds[key]
        error = np.where(is_real, np.where(low, e_low, e_high), 1 - acc)
        wrong = rng.random(len(points)) < error
        return np.where(wrong, ~is_real, is_real), {}
    return detect


def trained_detector(n_train=1_000, hidden=(32, 32), max_iter=500):
    """Detector trained every generation: an MLP on n_train labelled fresh real points (real.for_detector,
    never used for model training) vs n_train new samples from the current model. A point is labelled
    real if P(real) > 0.5. The real points are logged as detector_real_used."""
    def detect(points, is_real, gmm, real, rng):
        x = np.concatenate([real.for_detector(n_train), sample_gmm(gmm, n_train, rng)])
        y = np.r_[np.ones(n_train), np.zeros(n_train)]
        clf = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=_new_seed(rng))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(x, y)
        p_real = clf.predict_proba(points)[:, list(clf.classes_).index(1.0)]
        return p_real > 0.5, {"detector_real_used": n_train}
    return detect


DETECTORS = {"symmetric": symmetric_detector, "biased": density_biased_detector, "trained": trained_detector}


def provenance_filter(detector="symmetric", acc=0.95, r=0.5, n_pool=1_500):
    """Strategy: train only on web data that a detector judges to be real.

    detector: "symmetric" (simulated, accuracy acc everywhere), "biased" (simulated, accuracy acc
    overall but more errors on rare real data, see density_biased_detector), "trained" (an MLP trained
    every generation; acc is ignored), or a function detect(points, is_real, gmm, real, rng) ->
    (judged real, extra logs).

    Each generation:
      1. web pool = 2 * n_pool points: round(2 * n_pool * r) fresh real points and the rest synthetic
         samples from the current model (r = 0.5: n_pool of each),
      2. detect(points, is_real, gmm, real, rng) labels every pool point real (True) or synthetic,
      3. the next training set is n = len(synthetic) points drawn without replacement from the points
         labelled real (all of them if fewer survive; train_size logs the size).
    Extra logs: train_size, train_real_share, pool_real, pool_synthetic, det_acc (all pool points),
    det_acc_real (real points labelled real), det_acc_synthetic (synthetic points labelled synthetic),
    retain_real_k (share of the real pool points of true cluster k that are labelled real, NaN if the
    pool has none), and whatever the detector adds (detector_real_used for a trained detector).
    """
    if not 0 <= r <= 1:
        raise ValueError(f"r must be in [0, 1], got {r}")
    if callable(detector):
        detect, name = detector, "provenance_custom"
    elif detector == "trained":
        detect, name = trained_detector(), "provenance_trained"
    else:
        detect, name = DETECTORS[detector](acc), f"provenance_{detector}_acc{acc:g}"

    def build(gmm, synthetic, real, rng):
        n = len(synthetic)
        n_real_pool = int(round(2 * n_pool * r))
        n_syn_pool = 2 * n_pool - n_real_pool
        syn = synthetic[:n_syn_pool]
        if len(syn) < n_syn_pool:
            syn = np.concatenate([syn, sample_gmm(gmm, n_syn_pool - len(syn), rng)])
        x_real, y_real = real.fresh_labelled(n_real_pool)
        points = np.concatenate([x_real, syn])
        is_real = np.r_[np.ones(n_real_pool, bool), np.zeros(n_syn_pool, bool)]

        judged_real, extra = detect(points, is_real, gmm, real, rng)
        keep = np.flatnonzero(judged_real)
        if len(keep) > n:
            keep = rng.choice(keep, size=n, replace=False)
        n_real = int(is_real[keep].sum())

        log = {"train_size": len(keep), "train_real_share": n_real / max(len(keep), 1),
               "pool_real": n_real_pool, "pool_synthetic": n_syn_pool,
               "det_acc": float(np.mean(judged_real == is_real)),
               "det_acc_real": float(judged_real[is_real].mean()) if n_real_pool else np.nan,
               "det_acc_synthetic": float((~judged_real[~is_real]).mean()) if n_syn_pool else np.nan}
        kept_real = judged_real[:n_real_pool]
        for k in range(real.config.n_components):
            in_k = y_real == k
            log[f"retain_real_{k}"] = float(kept_real[in_k].mean()) if in_k.any() else np.nan
        log.update(extra)
        return points[keep], n_real, log
    build.__name__ = name
    return build


# ---------------------------------------------------------------------------------------------
# Quality filtering
# ---------------------------------------------------------------------------------------------

SCORERS = ("self", "reference")


def quality_filter(scorer="self", keep=0.5, real_frac=0.0, seed=None, x_train=None, config=None):
    """Strategy: cherry-pick the model's highest-scoring samples (Alemohammad et al. 2024).

    scorer: "self" scores with the current model (gmm.score_samples), "reference" with a reference GMM
    fitted once on x_train (fit_gmm, stream SeedSequence(seed, spawn_key=REFERENCE_SPAWN_KEY)) and never
    refitted. keep: share of the candidates kept. Create one strategy per seed: it holds per-seed state
    (the filter stream SeedSequence(seed, spawn_key=FILTER_SPAWN_KEY) and the reference GMM).

    Each generation, with n = len(synthetic):
      1. keep = 1 and real_frac = 0: return synthetic unchanged (no prevention),
      2. candidates = synthetic + ceil(n / keep) - n extra model samples drawn with the filter stream,
      3. score every candidate,
      4. keep the n_syn highest-scoring candidates (n_syn, m = _split(n, real_frac)), in candidate order;
         if m > 0, add m fresh real points and shuffle with real.rng, as real_data_injection does.
    The loop `rng` is never used, so the loop stream is identical to no prevention.
    Extra logs: keep, real_frac, n_candidates, filter_retention_k (share of the candidates of true cluster k
    that were kept, 3-std rule, NaN if none), filter_retention_off (the same for off-distribution
    candidates) and train_comp_k (share of the training set in true cluster k).
    """
    if scorer not in SCORERS:
        raise ValueError(f"scorer must be one of {SCORERS}, got {scorer!r}")
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    _split(1, real_frac)  # checks real_frac
    if seed is None:
        raise ValueError("quality_filter needs the seed for its random streams")
    filter_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=FILTER_SPAWN_KEY))
    reference = None
    if scorer == "reference":
        if x_train is None or config is None:
            raise ValueError("the reference scorer needs x_train and config")
        reference_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=REFERENCE_SPAWN_KEY))
        reference = fit_gmm(x_train, config.n_components, reference_rng)

    def build(gmm, synthetic, real, rng):
        n = len(synthetic)
        n_syn, m = _split(n, real_frac)
        if keep == 1.0 and m == 0:
            return synthetic, 0
        n_extra = int(np.ceil(round(n / keep, 9))) - n  # round first: 1000 / 0.1 is 10000.000000000002
        candidates = synthetic if n_extra == 0 else np.concatenate([synthetic, sample_gmm(gmm, n_extra, filter_rng)])
        scores = (gmm if reference is None else reference).score_samples(candidates)
        kept = np.zeros(len(candidates), bool)
        kept[np.argsort(-scores, kind="stable")[:n_syn]] = True
        train = candidates[kept]
        if m > 0:
            train = np.concatenate([train, real.fresh(m)])
            train = train[real.rng.permutation(len(train))]

        K = real.config.n_components
        labels = assign_true_cluster(candidates, real.config)
        train_labels = assign_true_cluster(train, real.config)
        log = {"keep": keep, "real_frac": real_frac, "n_candidates": len(candidates)}
        for k in [*range(K), OFF_DISTRIBUTION]:
            in_k = labels == k
            name = "off" if k == OFF_DISTRIBUTION else k
            log[f"filter_retention_{name}"] = float(kept[in_k].mean()) if in_k.any() else np.nan
        log.update({f"train_comp_{k}": float(np.mean(train_labels == k)) for k in range(K)})
        return train, m, log
    build.__name__ = f"quality_{scorer}_keep{keep:g}" + (f"_real{real_frac:g}" if real_frac else "")
    return build
