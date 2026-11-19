"""Sample-quality metrics (Experiment 4, SQ3), computed from samples and real data only.

true_loglik     mean log-density of the samples under the TRUE mixture (higher = samples sit in likely regions),
density         Naeem et al. (2020): how many real-sample k-NN balls contain each sample, divided by k, averaged
                (about 1 for a perfect model; above 1 when samples crowd into dense regions),
coverage        Naeem et al. (2020): share of real samples whose k-NN ball contains at least one sample (diversity),
total_variance  trace of the sample covariance (spread of the samples).
"""

import contextlib
import io

import numpy as np
from prdc import compute_prdc

from src.data import true_log_density

NEAREST_K = 5
QUALITY_COLUMNS = ("true_loglik", "density", "coverage", "total_variance")


def density_coverage(real, fake, k=NEAREST_K):
    """(density, coverage) of fake samples with respect to real samples, k nearest neighbours (prdc package)."""
    with contextlib.redirect_stdout(io.StringIO()):  # compute_prdc prints the sample sizes on every call
        out = compute_prdc(real, fake, k)
    return float(out["density"]), float(out["coverage"])


def quality_metrics(samples, reference, config, k=NEAREST_K):
    """{column: value} for QUALITY_COLUMNS; reference is the real data that density and coverage compare to."""
    density, coverage = density_coverage(reference, samples, k)
    return {
        "true_loglik": float(np.mean(true_log_density(samples, config))),
        "density": density,
        "coverage": coverage,
        "total_variance": float(np.trace(np.cov(samples, rowvar=False))),
    }
