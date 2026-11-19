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
from scipy.spatial import cKDTree
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from src.data import OFF_DISTRIBUTION, assign_true_cluster, covered_clusters, sample_real, true_log_density
from src.loop import _new_seed, fit_gmm, sample_gmm

# Spawn keys of SeedSequence(seed): 0 and 1 are the dataset's train and test streams
# (scripts/make_dataset.py), 2 is the loop (scripts/run_no_prevention.py), 3 is fresh real
# data for training sets, 4 is fresh labelled real data for training a detector, 5 is the
# quality filter's extra model samples, 6 is fitting the quality filter's reference GMM, 7 is the verifiers of
# multi-agent verification (subsets, bootstrap samples, fits), 8 is its extra candidates, 10 is drawing the
# retrieval memory bank and 11 is every random number of retrieval anchoring.
REAL_SPAWN_KEY = (3,)
DETECTOR_SPAWN_KEY = (4,)
FILTER_SPAWN_KEY = (5,)
REFERENCE_SPAWN_KEY = (6,)
VERIFIER_SPAWN_KEY = (7,)
CANDIDATE_SPAWN_KEY = (8,)
BANK_SPAWN_KEY = (10,)
RETRIEVAL_SPAWN_KEY = (11,)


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


def real_reuse_injection(frac, pool=None):
    """Strategy: like real_data_injection, but the real part is drawn (without replacement, a new
    subset each generation) from the original training set instead of new real data (not shuffled).
    pool: draw from these points instead of real.original (e.g. a retrieval memory bank); None (default)
    is the original training set."""

    def build(gmm, synthetic, real, rng):
        source = real.original if pool is None else pool
        n_syn, m = _split(len(synthetic), frac)
        idx = rng.choice(len(source), size=m, replace=m > len(source))
        return np.concatenate([synthetic[:n_syn], source[idx]]), m

    build.__name__ = f"real_reuse_injection_{frac:g}" + ("" if pool is None else f"_pool{len(pool)}")
    if pool is not None:
        build.pool = pool
    return build


# ---------------------------------------------------------------------------------------------
# Data provenance filtering
# ---------------------------------------------------------------------------------------------

LOW_DENSITY_QUANTILE = 0.1  # "low density" = the lowest 10% of the true distribution
LOW_DENSITY_FACTOR = 3.0  # real points there are wrongly flagged 3x as often as elsewhere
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

        log = {
            "train_size": len(keep),
            "train_real_share": n_real / max(len(keep), 1),
            "pool_real": n_real_pool,
            "pool_synthetic": n_syn_pool,
            "det_acc": float(np.mean(judged_real == is_real)),
            "det_acc_real": float(judged_real[is_real].mean()) if n_real_pool else np.nan,
            "det_acc_synthetic": float((~judged_real[~is_real]).mean()) if n_syn_pool else np.nan,
        }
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


# ---------------------------------------------------------------------------------------------
# Retrieval anchoring (RAG-style memory bank)
# ---------------------------------------------------------------------------------------------

RETRIEVAL_MODES = ("uniform", "query")


def memory_bank(x_train, m, seed):
    """The m bank points of a seed: the first m of one permutation of x_train (stream BANK_SPAWN_KEY), i.e. m points
    without replacement; a smaller bank is a subset of a larger one for the same seed."""
    if not 0 < m <= len(x_train):
        raise ValueError(f"m must be in [1, {len(x_train)}], got {m}")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=BANK_SPAWN_KEY))
    return x_train[rng.permutation(len(x_train))[:m]]


def _component_noise(gmm, k, s, rng):
    """eps_i ~ N(0, s^2 * Sigma_{k_i}) for every point, Sigma_k = covariance of component k of the current GMM."""
    z = rng.standard_normal((len(k), gmm.means_.shape[1]))
    if s == 0:
        return np.zeros_like(z)
    chol = np.linalg.cholesky(gmm.covariances_)  # (K, d, d), covariance_type="full"
    return s * np.einsum("nij,nj->ni", chol[k], z)


def retrieval_anchor(mode="uniform", m=500, frac=0.25, s=0.5, alpha=0.5, seed=None, x_train=None, config=None):
    """Strategy: anchor part of every training set to a fixed memory bank of real points (retrieval anchoring).

    The bank is memory_bank(x_train, m, seed), fixed for the whole run; no new real data is used after generation 0.
    Create one strategy per seed (it holds the bank and the retrieval stream SeedSequence(seed, RETRIEVAL_SPAWN_KEY)).

    Each generation, with n = len(synthetic), n_anchor = round(frac * n) (halves up, as in _split), n_plain = n - n_anchor:
      plain    = the first n_plain synthetic samples,
      "uniform": b = n_anchor bank points drawn uniformly with replacement, k = gmm.predict(b),
                 anchored = b + eps,
      "query":   x = n_anchor new model samples (retrieval stream), r = nearest bank point to each x (Euclidean),
                 k = gmm.predict(r), anchored = (1 - alpha) * x + alpha * r + eps,
      with eps ~ N(0, s^2 * Sigma_k) and Sigma_k the current GMM covariance of component k.
      The training set is plain + anchored, shuffled with the retrieval stream. frac = 0 returns synthetic unchanged.
    The loop `rng` is never used, so the loop stream is identical to no prevention. n_real = 0 (the bank is reused).
    Extra logs: anchored_comp_k / retrieved_comp_k (share of the anchored points / retrieved bank points in true
    cluster k, 3-std rule), n_distinct_bank (distinct bank points retrieved), train_comp_k (training set) and
    reused_real_bank = m. bank_counts (bank points per true cluster) is an attribute of the returned function.
    """
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {mode!r}")
    if s < 0 or not 0 <= alpha <= 1:
        raise ValueError(f"need s >= 0 and alpha in [0, 1], got s={s}, alpha={alpha}")
    _split(1, frac)  # checks frac
    if seed is None or x_train is None or config is None:
        raise ValueError("retrieval_anchor needs seed, x_train and config")
    bank = memory_bank(x_train, m, seed)
    bank_labels = assign_true_cluster(bank, config)
    retrieval_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=RETRIEVAL_SPAWN_KEY))
    K = config.n_components
    tree = None

    def build(gmm, synthetic, real, rng):
        nonlocal tree
        n = len(synthetic)
        n_plain, n_anchor = _split(n, frac)
        if n_anchor == 0:
            return synthetic, 0
        if mode == "uniform":
            idx = retrieval_rng.integers(m, size=n_anchor)
            k = gmm.predict(bank[idx])
            anchored = bank[idx] + _component_noise(gmm, k, s, retrieval_rng)
        else:
            if tree is None:
                tree = cKDTree(bank)
            x = sample_gmm(gmm, n_anchor, retrieval_rng)
            idx = tree.query(x)[1]
            k = gmm.predict(bank[idx])
            anchored = (1 - alpha) * x + alpha * bank[idx] + _component_noise(gmm, k, s, retrieval_rng)
        train = np.concatenate([synthetic[:n_plain], anchored])
        train = train[retrieval_rng.permutation(n)]

        anchored_labels = assign_true_cluster(anchored, config)
        train_labels = assign_true_cluster(train, config)
        log = {"n_anchor": n_anchor, "n_distinct_bank": len(np.unique(idx)), "reused_real_bank": m}
        log.update({f"anchored_comp_{c}": float(np.mean(anchored_labels == c)) for c in range(K)})
        log.update({f"retrieved_comp_{c}": float(np.mean(bank_labels[idx] == c)) for c in range(K)})
        log.update({f"train_comp_{c}": float(np.mean(train_labels == c)) for c in range(K)})
        return train, 0, log

    build.__name__ = (
        f"retrieval_{mode}_m{m}_frac{frac:g}" + (f"_alpha{alpha:g}" if mode == "query" else "") + f"_s{s:g}"
    )
    build.bank = bank
    build.bank_counts = [int(np.sum(bank_labels == c)) for c in range(K)]
    return build


# ---------------------------------------------------------------------------------------------
# Multi-agent verification
# ---------------------------------------------------------------------------------------------

VERIFIER_TYPES = ("fixed", "peer")
RULES = ("all", "majority", "any")


def agreement(votes, rule):
    """One decision per candidate from a (K, n) boolean array of votes (votes[j, i]: verifier j accepts candidate i):
    "all" = every verifier accepts, "majority" = more than K / 2 accept, "any" = at least one accepts."""
    votes = np.asarray(votes, bool)
    count = votes.sum(axis=0)
    if rule == "all":
        return count == votes.shape[0]
    if rule == "majority":
        return 2 * count > votes.shape[0]
    if rule == "any":
        return count >= 1
    raise ValueError(f"rule must be one of {RULES}, got {rule!r}")


def _fit_verifier(x, q, n_components, rng, n_init=None):
    """(GMM fitted on x with the fixed settings, threshold tau = q quantile of the log-likelihoods of x under it)."""
    gmm = fit_gmm(x, n_components, rng, **({"n_init": n_init} if n_init else {}))
    return gmm, float(np.quantile(gmm.score_samples(x), q))


def multi_agent_verification(
    verifier="fixed",
    k=3,
    rule="majority",
    q=0.05,
    real_frac=0.0,
    max_factor=50,
    verifier_n_init=None,
    seed=None,
    x_train=None,
    config=None,
):
    """Strategy: train only on model samples that a committee of k GMM verifiers accepts.

    Verifier j accepts a candidate if its log-likelihood under verifier j is at least tau_j, the q quantile of the
    log-likelihoods of verifier j's own training points; agreement(votes, rule) combines the k votes (all, majority,
    any). Verifiers use the main model's settings (fit_gmm), or n_init = verifier_n_init if given.
      "fixed": fitted once on k disjoint random parts of x_train (one permutation, np.array_split) and never changed,
      "peer":  refitted every generation, each on a bootstrap resample (size n) of one pool of n new samples from
               the current model; tau_j is recomputed every generation.
    Create one strategy per seed: it holds the verifier stream SeedSequence(seed, spawn_key=VERIFIER_SPAWN_KEY)
    (parts, pools, resamples, fits) and the candidate stream SeedSequence(seed, spawn_key=CANDIDATE_SPAWN_KEY).

    Each generation, with n = len(synthetic) and (n_syn, m) = _split(n, real_frac):
      1. candidates come in batches of n: first the loop's synthetic samples, then new model samples from the
         candidate stream, until n_syn are accepted or max_factor * n candidates have been drawn,
      2. the training set is the first n_syn accepted candidates in the order drawn (fewer if the cap is reached);
         if m > 0, m fresh real points are added and shuffled with real.rng, as in real_data_injection.
    The loop `rng` is never used, so the loop stream (and generation 0) is identical to no prevention.
    Extra logs: train_size, n_candidates, cap_reached (1 if fewer than n_syn were accepted), accept_rate (share of
    all drawn candidates accepted), accept_rate_k / accept_rate_off (the same per true cluster, 3-std rule, NaN if
    none), verifier_accept_j (share accepted by verifier j alone), train_comp_k, real_frac and reused_real_verifiers
    (original points the verifiers were trained on: len(x_train) for fixed, 0 for peer). For fixed verifiers,
    verifier_counts (points per true cluster in each part) and verifier_covers (per verifier, covered_clusters of
    its fitted means) are attributes of the returned function.
    """
    if verifier not in VERIFIER_TYPES:
        raise ValueError(f"verifier must be one of {VERIFIER_TYPES}, got {verifier!r}")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if k < 1 or not 0 <= q < 1 or max_factor < 1:
        raise ValueError(f"need k >= 1, q in [0, 1) and max_factor >= 1, got k={k}, q={q}, max_factor={max_factor}")
    _split(1, real_frac)  # checks real_frac
    if seed is None or config is None or (verifier == "fixed" and x_train is None):
        raise ValueError("multi_agent_verification needs seed and config (and x_train for fixed verifiers)")
    verifier_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=VERIFIER_SPAWN_KEY))
    candidate_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=CANDIDATE_SPAWN_KEY))
    K = config.n_components

    def build(gmm, synthetic, real, rng):
        n = len(synthetic)
        n_syn, m = _split(n, real_frac)
        if verifier == "peer":
            pool = sample_gmm(gmm, n, verifier_rng)
            build.verifiers = [
                _fit_verifier(pool[verifier_rng.integers(n, size=n)], q, K, verifier_rng, verifier_n_init)
                for _ in range(k)
            ]
        batches, votes, n_accepted, batch = [], [], 0, synthetic
        while True:
            v = np.array([g.score_samples(batch) >= tau for g, tau in build.verifiers])
            batches.append(batch)
            votes.append(v)
            n_accepted += int(agreement(v, rule).sum())
            drawn = sum(len(b) for b in batches)
            if n_accepted >= n_syn or drawn >= max_factor * n:
                break
            batch = sample_gmm(gmm, min(n, max_factor * n - drawn), candidate_rng)
        candidates, votes = np.concatenate(batches), np.concatenate(votes, axis=1)
        accepted = agreement(votes, rule)
        train = candidates[np.flatnonzero(accepted)[:n_syn]]
        cap_reached = len(train) < n_syn
        if m > 0:
            train = np.concatenate([train, real.fresh(m)])
            train = train[real.rng.permutation(len(train))]

        labels = assign_true_cluster(candidates, config)
        train_labels = assign_true_cluster(train, config)
        log = {
            "train_size": len(train),
            "n_candidates": len(candidates),
            "cap_reached": int(cap_reached),
            "accept_rate": float(accepted.mean()),
            "real_frac": real_frac,
            "reused_real_verifiers": len(x_train) if verifier == "fixed" else 0,
        }
        for c in [*range(K), OFF_DISTRIBUTION]:
            in_c = labels == c
            log[f"accept_rate_{'off' if c == OFF_DISTRIBUTION else c}"] = (
                float(accepted[in_c].mean()) if in_c.any() else np.nan
            )
        log.update({f"verifier_accept_{j}": float(votes[j].mean()) for j in range(k)})
        log.update({f"train_comp_{c}": float(np.mean(train_labels == c)) if len(train) else np.nan for c in range(K)})
        return train, m, log

    build.verifiers = []
    if verifier == "fixed":
        parts = np.array_split(verifier_rng.permutation(len(x_train)), k)
        build.verifiers = [_fit_verifier(x_train[p], q, K, verifier_rng, verifier_n_init) for p in parts]
        part_labels = assign_true_cluster(x_train, config)
        build.parts = parts
        build.verifier_counts = [[int(np.sum(part_labels[p] == c)) for c in range(K)] for p in parts]
        build.verifier_covers = [[bool(b) for b in covered_clusters(g.means_, config)] for g, _ in build.verifiers]
    build.__name__ = f"verification_{verifier}_k{k}_{rule}_q{q:g}" + (f"_real{real_frac:g}" if real_frac else "")
    return build
