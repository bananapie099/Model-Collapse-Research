"""Strategies that build the next generation's training set in the recursive loop.

Every strategy has the signature

    build_training_set(gmm, synthetic, real, rng) -> (training set, number of real samples in it)

    gmm       the fitted model of the current generation (for strategies that score samples,
              e.g. quality filtering or verification with gmm.score_samples),
    synthetic its n samples (shuffled),
    real      a RealData: real.fresh(m) draws m NEW points from the true mixture,
              real.original is the original training set (x_train),
    rng       the loop's numpy Generator.

The loop adds up the real-sample counts and logs them as real_samples_used in metrics.csv.
"""

import numpy as np

from src.data import sample_real

# Spawn key of the fresh real-data stream: keys 0 and 1 are the dataset's train and test
# streams (scripts/make_dataset.py), key 2 is the loop's stream (scripts/run_no_prevention.py).
REAL_SPAWN_KEY = (3,)


class RealData:
    """Access to real data for a strategy.

    original: the original training set, used for generation 0 and by "reuse" strategies.
    fresh(m): m new points from the true mixture, from its own random stream, so drawing
              fresh data never changes the loop's other random numbers.
    """

    def __init__(self, original, config, rng):
        self.original = original
        self.config = config
        self.rng = rng

    @classmethod
    def from_seed(cls, original, config, seed):
        """RealData whose fresh stream is SeedSequence(seed, spawn_key=REAL_SPAWN_KEY)."""
        return cls(original, config, np.random.default_rng(np.random.SeedSequence(seed, spawn_key=REAL_SPAWN_KEY)))

    def fresh(self, m):
        """m new points from the true mixture (labels are dropped)."""
        return sample_real(m, self.rng, self.config)[0]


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
    m = int(round(frac * n))
    return n - m, m


def real_injection(frac):
    """Strategy: (1 - frac) * n synthetic samples + frac * n NEW real samples each generation."""
    def build(gmm, synthetic, real, rng):
        n_syn, m = _split(len(synthetic), frac)
        return np.concatenate([synthetic[:n_syn], real.fresh(m)]), m
    build.__name__ = f"real_injection_{frac:g}"
    return build


def real_reuse_injection(frac):
    """Strategy: like real_injection, but the real part is drawn (without replacement, a new
    subset each generation) from the original training set instead of new real data."""
    def build(gmm, synthetic, real, rng):
        n_syn, m = _split(len(synthetic), frac)
        idx = rng.choice(len(real.original), size=m, replace=m > len(real.original))
        return np.concatenate([synthetic[:n_syn], real.original[idx]]), m
    build.__name__ = f"real_reuse_injection_{frac:g}"
    return build
