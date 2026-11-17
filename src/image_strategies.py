"""Strategies of the Fashion-MNIST testbed that need more than src/strategies.py (images, torch, own state).

Same interface as src/strategies.py:

    build_training_set(model, synthetic, real, rng) -> (training set, number of real images in it, extra logs)

model is the current VAE, synthetic its n new images (drawn by the loop with loop_rng), real an FMNISTRealData and rng
the loop stream. The strategies here never draw from rng: they have their own streams (src/fmnist_data.SPAWN_KEYS),
so the loop stream, and therefore every VAE seed and generation 0, is the same as with no prevention.
"""

import time

import numpy as np

from src.classifier import CLASSIFIER_SETTINGS, predict, train_classifier
from src.fmnist_data import DETECTOR_SPAWN_KEY, FILTER_SPAWN_KEY, class_counts, stream, to_float
from src.image_metrics import OFF_DISTRIBUTION, label_images
from src.vae import sample_vae

# The detector: the evaluation CNN's architecture (src/classifier.FashionCNN) with 2 outputs (0 synthetic, 1 real),
# trained from scratch every generation with these fixed settings. "epochs" was chosen in the pilot and then frozen.
DETECTOR_SETTINGS = {**CLASSIFIER_SETTINGS, "epochs": 5, "n_outputs": 2}
N_DETECTOR = 5_000  # real images (reserved once per seed) and VAE images (new every generation) per class label


def _new_seed(rng):
    return int(rng.integers(2**31 - 1))


def _quiet(*args, **kwargs):
    pass


def select(p_real, judged_real, n, rng):
    """(indices of the next training set, indices of the top-up images): n pool images drawn without replacement
    from those judged real; if fewer than n are judged real, all of them plus the n - (number judged real) highest
    P(real) images among the others (ties: lower index first), shuffled. rng: the filter stream."""
    survivors = np.flatnonzero(judged_real)
    if len(survivors) >= n:
        return rng.choice(survivors, size=n, replace=False), np.zeros(0, dtype=np.int64)
    rest = np.flatnonzero(~judged_real)
    top = rest[np.argsort(-p_real[rest], kind="stable")[:n - len(survivors)]]
    keep = np.concatenate([survivors, top])
    return keep[rng.permutation(len(keep))], top


class ProvenanceTrained:
    """Strategy: provenance filtering with a trained real-vs-synthetic detector (image version of Experiment 2's
    provenance_filter("trained")).

    Each generation, with n = len(synthetic):
      1. web pool: round(2 n r) fresh real images (real.fresh_labelled, true class proportions) and 2 n - round(2 n r)
         VAE images (the loop's synthetic images; if more are needed, extra VAE images from the filter stream),
      2. a new detector (DETECTOR_SETTINGS, torch seed from the detector stream) is trained on the n_detector reserved
         real images (label 1) and n_detector NEW VAE images from the detector stream (label 0), and labels every pool
         image real if P(real) > 0.5,
      3. the next training set is n images drawn without replacement (filter stream) from the pool images labelled
         real. If fewer survive, all of them are kept and the rest is topped up with the highest-P(real) images among
         those labelled synthetic (logged: topped_up, topped_up_synthetic). The set is shuffled with the filter stream.

    Reserved detector set: on the first call, n_detector real images with the true class proportions are drawn from
    the fresh pool with the detector stream and removed from it (real.exclude), so they never enter a web pool or a
    training set; the same images train the detector in every generation. The first call happens after generation 0
    (and after the noise floors), so generation 0 is identical to no prevention.

    Random streams: SeedSequence(seed, spawn_key=(4,)) for the reserved set, the detector torch seeds and its VAE
    images; (5,) for the filter. get_state() / set_state() save and restore both streams and the reserved indices
    (used by the loop's checkpoints).

    clf, threshold: the evaluation classifier and its off distribution threshold, used ONLY to report which classes
    the removed synthetic images belong to (removed_synthetic_k); never for the decision.
    """

    def __init__(self, seed, clf=None, threshold=None, r=0.5, n_detector=N_DETECTOR, settings=None, dev=None):
        if not 0 <= r <= 1:
            raise ValueError(f"r must be in [0, 1], got {r}")
        self.seed, self.r, self.n_detector = seed, r, n_detector
        self.clf, self.threshold = clf, threshold
        self.settings = {**DETECTOR_SETTINGS, **(settings or {})}
        self.dev = dev
        self.det_rng = stream(seed, DETECTOR_SPAWN_KEY)
        self.filter_rng = stream(seed, FILTER_SPAWN_KEY)
        self.reserved = None  # indices into real.pool_images, set on the first call
        self._x_reserved = None
        self.__name__ = f"provenance_trained_r{r:g}"

    # -------------------------------------------------------------------------------- state (checkpoints)

    def get_state(self):
        return {"det_rng": self.det_rng.bit_generator.state, "filter_rng": self.filter_rng.bit_generator.state,
                "reserved": None if self.reserved is None else self.reserved.copy()}

    def set_state(self, state):
        self.det_rng.bit_generator.state = state["det_rng"]
        self.filter_rng.bit_generator.state = state["filter_rng"]
        self.reserved = None if state["reserved"] is None else np.asarray(state["reserved"])
        self._x_reserved = None

    # -------------------------------------------------------------------------------- detector

    def reserve(self, real):
        """Draw the detector's real images once (true proportions, detector stream) and remove them from the pool."""
        counts = class_counts(self.n_detector, real.weights)
        idx = [self.det_rng.choice(real.pool[k], size=c, replace=False) for k, c in enumerate(counts)]
        self.reserved = np.concatenate(idx)
        real.exclude(self.reserved)

    def reserved_images(self, real):
        if self._x_reserved is None:
            self._x_reserved = to_float(real.pool_images[self.reserved])
        return self._x_reserved

    def train_detector(self, model, real):
        """(detector, torch seed, log): a new FashionCNN with 2 outputs on the reserved real images and new VAE images."""
        x_real = self.reserved_images(real)
        x_syn = sample_vae(model, self.n_detector, self.det_rng)
        seed = _new_seed(self.det_rng)
        x = np.concatenate([x_real, x_syn])
        y = np.r_[np.ones(len(x_real), np.int64), np.zeros(len(x_syn), np.int64)]
        t0 = time.time()
        det = train_classifier(x, y, self.dev or next(model.parameters()).device, seed=seed, settings=self.settings,
                               log=_quiet)
        return det, seed, {"det_train_time_s": time.time() - t0, "det_final_loss": float(det.final_loss)}

    # -------------------------------------------------------------------------------- strategy

    def __call__(self, model, synthetic, real, rng=None):
        t0 = time.time()
        if self.reserved is None:
            self.reserve(real)
        n = len(synthetic)
        n_real_pool = int(round(2 * n * self.r))
        n_syn_pool = 2 * n - n_real_pool
        syn = synthetic[:n_syn_pool]
        if len(syn) < n_syn_pool:
            syn = np.concatenate([syn, sample_vae(model, n_syn_pool - len(syn), self.filter_rng)])
        x_real, y_real = real.fresh_labelled(n_real_pool)
        points = np.concatenate([x_real, syn]).astype(np.float32, copy=False)
        is_real = np.r_[np.ones(n_real_pool, bool), np.zeros(n_syn_pool, bool)]

        det, det_seed, det_log = self.train_detector(model, real)
        p_real = predict(det, points)[0][:, 1]
        del det
        judged_real = p_real > 0.5

        keep, top = select(p_real, judged_real, n, self.filter_rng)
        n_real = int(is_real[keep].sum())

        log = {"r": self.r, "pool_real": n_real_pool, "pool_synthetic": n_syn_pool,
               "survivors": int(judged_real.sum()), "train_size": len(keep),
               "train_real_share": n_real / max(len(keep), 1),
               "topped_up": len(top), "topped_up_synthetic": int((~is_real[top]).sum()),
               "det_acc": float(np.mean(judged_real == is_real)),
               "det_acc_real": float(judged_real[is_real].mean()) if n_real_pool else np.nan,
               "det_acc_synthetic": float((~judged_real[~is_real]).mean()) if n_syn_pool else np.nan,
               "p_real_mean_real": float(p_real[is_real].mean()) if n_real_pool else np.nan,
               "p_real_mean_synthetic": float(p_real[~is_real].mean()) if n_syn_pool else np.nan}
        kept_real = judged_real[:n_real_pool]
        for k in range(len(real.weights)):
            in_k = y_real == k
            log[f"retain_real_{k}"] = float(kept_real[in_k].mean()) if in_k.any() else np.nan
        removed = ~judged_real[n_real_pool:]
        if self.clf is not None:  # reporting only: classes of the synthetic pool images by the evaluation classifier
            labels = label_images(predict(self.clf, syn)[0], self.threshold)
            for k in [*range(len(real.weights)), OFF_DISTRIBUTION]:
                in_k = labels == k
                name = "off" if k == OFF_DISTRIBUTION else k
                log[f"pool_synthetic_share_{name}"] = float(in_k.mean())
                log[f"removed_synthetic_{name}"] = float(removed[in_k].mean()) if in_k.any() else np.nan
        log.update({"detector_real_used": len(self.reserved), "detector_seed": det_seed,
                    "fresh_drawn": getattr(real, "n_drawn", np.nan), **det_log,
                    "strategy_time_s": time.time() - t0})
        return points[keep], n_real, log


def provenance_trained(seed, clf=None, threshold=None, r=0.5, **kwargs):
    """A new ProvenanceTrained strategy for one seed (build one per seed: it holds the seed's streams and state)."""
    return ProvenanceTrained(seed, clf, threshold, r, **kwargs)
