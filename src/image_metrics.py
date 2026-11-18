"""Metrics of generated images, all computed with the evaluation classifier (src/classifier.py).

class shares     each image gets the classifier's most likely class, or OFF_DISTRIBUTION (-1) if its highest class
                 probability is below the threshold; shares are fractions of ALL images (rare + typical + off = 1),
                 as rare_share in src/data.py,
fid              Frechet distance between Gaussians fitted to classifier penultimate-layer features (not Inception),
density/coverage Naeem et al. (2020), prdc package, k = 5, on the same features, equal sample sizes,
mean_confidence  mean highest class probability of the images (a quality measure).
"""

import numpy as np
from scipy import linalg

from src.classifier import predict
from src.quality import NEAREST_K, density_coverage

OFF_DISTRIBUTION = -1


def label_images(probs, threshold):
    """Most likely class of each image, or OFF_DISTRIBUTION if its highest probability is below threshold."""
    labels = probs.argmax(1)
    labels[probs.max(1) < threshold] = OFF_DISTRIBUTION
    return labels


def class_shares(labels, config):
    """(combined rare share, combined typical share, share per class (K,), off-distribution share)."""
    labels = np.asarray(labels, dtype=int)
    K = config.n_components
    if labels.size == 0:
        return np.nan, np.nan, np.full(K, np.nan), np.nan
    on = labels[labels != OFF_DISTRIBUTION]
    per_class = np.bincount(on, minlength=K) / labels.size
    return (
        float(per_class[list(config.rare_idx)].sum()),
        float(per_class[list(config.typical_idx)].sum()),
        per_class,
        1.0 - on.size / labels.size,
    )


def gaussian_stats(feats):
    """Mean vector and covariance matrix of a (n, d) feature array, for FID."""
    return feats.mean(0), np.cov(feats, rowvar=False)


def fid(feats_a, feats_b=None, stats_b=None):
    """Frechet distance between Gaussians fitted to two feature sets (or feats_a and precomputed (mu, cov) stats_b)."""
    mu1, s1 = gaussian_stats(feats_a)
    mu2, s2 = stats_b if stats_b is not None else gaussian_stats(feats_b)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():  # numerical safety, as in the reference FID code
        eps = 1e-6 * np.eye(len(s1))
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = np.real(covmean)
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


class Reference:
    """Real held-out test images in classifier feature space, computed once per run."""

    def __init__(self, clf, test_images):
        _, self.feats = predict(clf, test_images)
        self.stats = gaussian_stats(self.feats)


def feature_metrics(feats, ref, k=NEAREST_K):
    """{fid, density, coverage} of image features vs the reference. Density and coverage use equal sizes: the first
    len(ref.feats) images (or all reference points vs all images if there are fewer images)."""
    m = min(len(feats), len(ref.feats))
    density, coverage = density_coverage(ref.feats[:m], feats[:m], k)
    return {"fid": fid(feats, stats_b=ref.stats), "density": density, "coverage": coverage}


def evaluate(images, clf, threshold, ref, config):
    """Every per-generation metric of a set of images; also returns the labels (for the rare-class grids)."""
    probs, feats = predict(clf, images)
    labels = label_images(probs, threshold)
    rare, typical, per_class, off = class_shares(labels, config)
    row = {f"share_{c}": float(per_class[c]) for c in range(config.n_components)}
    row.update({f"norm_share_{c}": float(per_class[c] / config.weights[c]) for c in range(config.n_components)})
    row.update({"rare_share": rare, "typical_share": typical, "off_distribution_share": off})
    row.update(feature_metrics(feats, ref))
    row["mean_confidence"] = float(probs.max(1).mean())
    return row, labels
