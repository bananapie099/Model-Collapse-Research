"""Ground truth 2D Gaussian mixture used as the first model-collapse testbed.

The true distribution is a mixture of 6 isotropic Gaussians whose means lie on
a circle of radius 5, 60 degrees apart. The three lowest-weight components are
the "rare" clusters, placed alternately with the "typical" ones.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_normal

DEFAULT_WEIGHTS = (0.39, 0.30, 0.20, 0.07, 0.03, 0.01)
RADIUS = 5.0
VARIANCE = 0.5
N_RARE = 3


@dataclass(frozen=True)
class GMMConfig:
    """Parameters of the true mixture.

    means: (K, 2), covs: (K, 2, 2), weights: (K,) summing to 1,
    rare_idx: indices of the rare components.
    """

    means: np.ndarray
    covs: np.ndarray
    weights: np.ndarray
    rare_idx: tuple

    @property
    def n_components(self):
        return len(self.weights)

    @property
    def typical_idx(self):
        return tuple(k for k in range(self.n_components) if k not in self.rare_idx)

    def to_dict(self):
        """Arrays suitable for saving with np.savez."""
        return {
            "means": self.means,
            "covs": self.covs,
            "weights": self.weights,
            "rare_idx": np.asarray(self.rare_idx, dtype=int),
        }

    @classmethod
    def from_dict(cls, d):
        """Rebuild a config from to_dict() output (e.g. a loaded .npz file)."""
        return cls(
            means=np.asarray(d["means"], dtype=float),
            covs=np.asarray(d["covs"], dtype=float),
            weights=np.asarray(d["weights"], dtype=float),
            rare_idx=tuple(int(k) for k in d["rare_idx"]),
        )


def with_rarest_weight(weights, rarest):
    """Set the smallest weight to `rarest` and rescale the others to sum to 1 - rarest.

    e.g. with_rarest_weight(DEFAULT_WEIGHTS, 0.005) makes the rarest cluster 0.5%.
    """
    w = np.asarray(weights, dtype=float)
    k = int(np.argmin(w))
    others = np.arange(len(w)) != k
    out = w.copy()
    out[others] = w[others] / w[others].sum() * (1.0 - rarest)
    out[k] = rarest
    return out


def make_config(weights=DEFAULT_WEIGHTS, radius=RADIUS, variance=VARIANCE, n_rare=N_RARE):
    """Build the true mixture config.

    The K means are spaced 2*pi/K apart on the circle. Going around the circle,
    typical and rare components alternate (each group in index order), so no
    two rare components are adjacent. With the default weights the order is
    0, 3, 1, 4, 2, 5. Rescaling the weights without changing which components
    are rare keeps the geometry fixed.
    """
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError(f"weights must be non-negative and sum to 1, got {w}")
    K = len(w)
    rare_idx = tuple(sorted(int(k) for k in np.argsort(w, kind="stable")[:n_rare]))
    typical = [k for k in range(K) if k not in rare_idx]
    if len(rare_idx) > len(typical):
        raise ValueError("cannot keep rare clusters apart: more rare than typical components")
    order = [k for pair in zip(typical, rare_idx) for k in pair] + typical[len(rare_idx) :]
    slot = np.empty(K, dtype=int)
    slot[order] = np.arange(K)
    angles = 2 * np.pi * slot / K
    means = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    covs = np.tile(variance * np.eye(2), (K, 1, 1))
    return GMMConfig(means=means, covs=covs, weights=w, rare_idx=rare_idx)


def sample_real(n, rng, config=None):
    """Draw n points from the true mixture.

    Cluster counts come from a multinomial with the mixture weights; each point
    is then drawn from its Gaussian and the result is shuffled.
    Returns (points of shape (n, 2), labels of shape (n,)).
    """
    config = config or make_config()
    counts = rng.multinomial(n, config.weights)
    labels = np.repeat(np.arange(config.n_components), counts)
    points = np.empty((n, 2))
    start = 0
    for k, c in enumerate(counts):
        points[start : start + c] = rng.multivariate_normal(config.means[k], config.covs[k], size=c)
        start += c
    perm = rng.permutation(n)
    return points[perm], labels[perm]


def true_log_posterior(points, config=None):
    """Log p(component | x) under the true mixture, shape (n, K)."""
    config = config or make_config()
    points = np.atleast_2d(points)
    log_joint = np.column_stack(
        [
            np.log(config.weights[k]) + multivariate_normal.logpdf(points, config.means[k], config.covs[k])
            for k in range(config.n_components)
        ]
    )
    log_norm = np.logaddexp.reduce(log_joint, axis=1, keepdims=True)
    return log_joint - log_norm


def true_log_density(points, config):
    """log p(x) under the true mixture."""
    return np.logaddexp.reduce(
        np.column_stack(
            [
                np.log(config.weights[k]) + multivariate_normal.logpdf(points, config.means[k], config.covs[k])
                for k in range(config.n_components)
            ]
        ),
        axis=1,
    )


MAX_STD = 3.0
OFF_DISTRIBUTION = -1


def mahalanobis(points, mean, cov):
    """Mahalanobis distance of each point to `mean` under covariance `cov`, shape (n,)."""
    diff = np.atleast_2d(points) - mean
    return np.sqrt(np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff))


def assign_true_cluster(points, config=None, max_std=MAX_STD):
    """Assign any points (real or model generated) to their most likely true component.

    Uses only the true mixture, never a fitted model. A point keeps its most likely
    component k only if its Mahalanobis distance to mean k (true covariance of k) is
    <= max_std; otherwise it is labelled OFF_DISTRIBUTION (-1). max_std=None gives
    the old behaviour: every point gets a component, however far away it is.
    Note: even exact samples from the true mixture lie beyond 3 std with probability
    exp(-4.5) ~ 1.1% (2D), so a perfect model has ~1.1% off-distribution points.
    """
    config = config or make_config()
    points = np.atleast_2d(points)
    labels = np.argmax(true_log_posterior(points, config), axis=1)
    if max_std is None:
        return labels
    for k in range(config.n_components):
        mask = labels == k
        far = mahalanobis(points[mask], config.means[k], config.covs[k]) > max_std
        labels[np.flatnonzero(mask)[far]] = OFF_DISTRIBUTION
    return labels


def covered_clusters(fitted_means, config=None, max_std=MAX_STD):
    """Boolean (K,): true component k is matched if some fitted mean lies within max_std
    (Mahalanobis distance under the true covariance of k) of true mean k."""
    config = config or make_config()
    return np.array(
        [
            np.any(mahalanobis(fitted_means, config.means[k], config.covs[k]) <= max_std)
            for k in range(config.n_components)
        ]
    )


def rare_share(labels, config=None):
    """Return (combined rare share, combined typical share, share per cluster of shape (K,),
    off-distribution share).

    Labels equal to OFF_DISTRIBUTION (-1) are not counted for any cluster but stay in the
    denominator, so shares are fractions of ALL points and rare + typical + off = 1.
    """
    config = config or make_config()
    labels = np.asarray(labels, dtype=int)
    if labels.size == 0:
        return np.nan, np.nan, np.full(config.n_components, np.nan), np.nan
    on = labels[labels != OFF_DISTRIBUTION]
    per_cluster = np.bincount(on, minlength=config.n_components) / labels.size
    rare = float(per_cluster[list(config.rare_idx)].sum())
    typical = float(per_cluster[list(config.typical_idx)].sum())
    off = 1.0 - on.size / labels.size
    return rare, typical, per_cluster, off
