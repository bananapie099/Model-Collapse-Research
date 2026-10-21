"""Prevention strategies: how the next generation's training set is built.

Every strategy has the signature strategy(synthetic, real_sampler, rng) -> training set, where
`synthetic` holds n shuffled samples from the previous model, `real_sampler` draws fresh points from the
true distribution, and `rng` is the loop's Generator. Strategies with parameters are bound with
functools.partial, e.g. partial(real_data_injection, x=0.1).
"""

import numpy as np

from src.data import sample_real


class RealSampler:
    """Draws fresh points from the true mixture with its own Generator and counts how many it has drawn.

    Each call returns new samples, so real points are never reused. The stream is separate from the
    dataset's train and test streams, so the held-out test set is never touched.
    """

    def __init__(self, config, rng):
        self.config = config
        self.rng = rng
        self.n_drawn = 0

    def __call__(self, m):
        """Return m fresh points of shape (m, 2)."""
        x, _ = sample_real(m, self.rng, self.config)
        self.n_drawn += m
        return x


def n_real(x, n):
    """Number of real samples x * n, rounded to the nearest integer (halves round up)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"x must be in [0, 1], got {x}")
    return int(np.floor(x * n + 0.5))


def no_prevention(synthetic, real_sampler, rng):
    """No prevention: train on the previous model's samples only."""
    return synthetic


def real_data_injection(synthetic, real_sampler, rng, x):
    """Replace a fraction x of the training set with fresh real samples; the size n stays the same.

    Uses the first (1 - x) * n synthetic samples plus x * n new draws from `real_sampler`, shuffled with the
    sampler's own Generator. The loop `rng` is not used, so the loop's random stream is identical for every x
    and x = 0 returns `synthetic` unchanged (exactly the no-prevention run).
    """
    n = len(synthetic)
    m = n_real(x, n)
    if m == 0:
        return synthetic
    mixed = np.concatenate([synthetic[:n - m], real_sampler(m)])
    return mixed[real_sampler.rng.permutation(n)]


next_training_set = no_prevention  # previous name, from src/loop.py
