"""Strategies of the Fashion-MNIST testbed that need more than src/strategies.py (images, torch, own state).

Same interface as src/strategies.py:

    build_training_set(model, synthetic, real, rng) -> (training set, number of real images in it, extra logs)

model is the current VAE, synthetic its n new images (drawn by the loop with loop_rng), real an FMNISTRealData and rng
the loop stream. The strategies here never draw from rng: they have their own streams (src/fmnist_data.SPAWN_KEYS),
so the loop stream, and therefore every VAE seed and generation 0, is the same as with no prevention.
"""

import json
import time
from pathlib import Path

import numpy as np

from src.classifier import CLASSIFIER_SETTINGS, FashionCNN, predict, train_classifier
from src.fmnist_data import (
    CANDIDATE_SPAWN_KEY,
    DETECTOR_SPAWN_KEY,
    FILTER_SPAWN_KEY,
    RETRIEVAL_SPAWN_KEY,
    SCORER_SPAWN_KEY,
    class_counts,
    stream,
    to_float,
    to_uint8,
)
from src.image_metrics import OFF_DISTRIBUTION, label_images
from src.strategies import _split
from src.vae import sample_vae

# The detector: the evaluation CNN's architecture (src/classifier.FashionCNN) with 2 outputs (0 synthetic, 1 real),
# trained from scratch every generation with these fixed settings. "epochs" was chosen in the pilot and then frozen.
DETECTOR_SETTINGS = {**CLASSIFIER_SETTINGS, "epochs": 5, "n_outputs": 2}
N_DETECTOR = 5_000  # real images (reserved once per seed) and VAE images (new every generation) per class label


def _new_seed(rng):
    """A fresh integer seed drawn from rng (for torch)."""
    return int(rng.integers(2**31 - 1))


def _quiet(*args, **kwargs):
    """Progress callback that prints nothing."""
    pass


def select(p_real, judged_real, n, rng):
    """(indices of the next training set, indices of the top-up images): n pool images drawn without replacement
    from those judged real; if fewer than n are judged real, all of them plus the n - (number judged real) highest
    P(real) images among the others (ties: lower index first), shuffled. rng: the filter stream."""
    survivors = np.flatnonzero(judged_real)
    if len(survivors) >= n:
        return rng.choice(survivors, size=n, replace=False), np.zeros(0, dtype=np.int64)
    rest = np.flatnonzero(~judged_real)
    top = rest[np.argsort(-p_real[rest], kind="stable")[: n - len(survivors)]]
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
        return {
            "det_rng": self.det_rng.bit_generator.state,
            "filter_rng": self.filter_rng.bit_generator.state,
            "reserved": None if self.reserved is None else self.reserved.copy(),
        }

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
        det = train_classifier(
            x, y, self.dev or next(model.parameters()).device, seed=seed, settings=self.settings, log=_quiet
        )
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

        log = {
            "r": self.r,
            "pool_real": n_real_pool,
            "pool_synthetic": n_syn_pool,
            "survivors": int(judged_real.sum()),
            "train_size": len(keep),
            "train_real_share": n_real / max(len(keep), 1),
            "topped_up": len(top),
            "topped_up_synthetic": int((~is_real[top]).sum()),
            "det_acc": float(np.mean(judged_real == is_real)),
            "det_acc_real": float(judged_real[is_real].mean()) if n_real_pool else np.nan,
            "det_acc_synthetic": float((~judged_real[~is_real]).mean()) if n_syn_pool else np.nan,
            "p_real_mean_real": float(p_real[is_real].mean()) if n_real_pool else np.nan,
            "p_real_mean_synthetic": float(p_real[~is_real].mean()) if n_syn_pool else np.nan,
        }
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
        log.update(
            {
                "detector_real_used": len(self.reserved),
                "detector_seed": det_seed,
                "fresh_drawn": getattr(real, "n_drawn", np.nan),
                **det_log,
                "strategy_time_s": time.time() - t0,
            }
        )
        return points[keep], n_real, log


def provenance_trained(seed, clf=None, threshold=None, r=0.5, **kwargs):
    """A new ProvenanceTrained strategy for one seed (build one per seed: it holds the seed's streams and state)."""
    return ProvenanceTrained(seed, clf, threshold, r, **kwargs)


# ------------------------------------------------------------------------------------------------ quality filtering


def top_scores(scores, n):
    """Boolean mask of the n highest scores (ties: lower index first), and the score threshold (the n-th highest)."""
    order = np.argsort(-scores, kind="stable")
    kept = np.zeros(len(scores), bool)
    kept[order[:n]] = True
    return kept, float(scores[order[n - 1]])


def _corr(a, b):
    """Pearson and Spearman correlation of two 1-D arrays, as floats."""
    from scipy.stats import spearmanr

    return float(np.corrcoef(a, b)[0, 1]), float(spearmanr(a, b).statistic)


class QualityConfidence:
    """Strategy: quality filtering with a classifier confidence score (image version of Experiment 4's
    quality_filter; condition quality_conf_keep{keep}).

    Each generation, with n = len(synthetic):
      1. candidates: the loop's n VAE images plus ceil(n / keep) - n extra VAE images drawn with the candidate stream,
      2. score: the scorer's highest class probability (confidence) of every candidate,
      3. the next training set is the n highest-scoring candidates, in candidate order. No real data is added.

    Scorer: a FashionCNN with the evaluation classifier's settings (CLASSIFIER_SETTINGS), trained on the same full,
    balanced official training split, with its own torch seed from SeedSequence(seed, spawn_key=(6,)). It is never the
    evaluation classifier. It is trained once per seed, on the first call (after generation 0, before generation 1's
    training set is built), and saved to scorer_path (scorer.pt and scorer.json with its seed and test accuracy); if
    that file exists for the same seed, it is loaded instead (resumed runs).

    Random streams: SeedSequence(seed, spawn_key=(6,)) gives the scorer's torch seed (one draw), (8,) the latents of
    the extra candidates. The loop stream is never used. get_state() / set_state() save and restore the candidate
    stream (used by the loop's checkpoints).

    clf, threshold: the evaluation classifier and its off distribution threshold, used ONLY to report the classes of
    the candidates (kept_k, score_mean_k, ...) and the correlation of the two confidences; never for the decision.
    data: (x_train uint8, y_train, x_test uint8, y_test) of the official splits, default load_fashion_mnist().
    """

    def __init__(self, seed, clf=None, threshold=None, keep=0.5, scorer_path=None, data=None, settings=None, dev=None):
        if not 0 < keep <= 1:
            raise ValueError(f"keep must be in (0, 1], got {keep}")
        self.seed, self.keep = seed, keep
        self.clf, self.threshold = clf, threshold
        self.scorer_path = None if scorer_path is None else Path(scorer_path)
        self._data = data
        self.settings = {**CLASSIFIER_SETTINGS, **(settings or {})}
        self.dev = dev
        self.scorer_seed = _new_seed(stream(seed, SCORER_SPAWN_KEY))
        self.cand_rng = stream(seed, CANDIDATE_SPAWN_KEY)
        self.scorer, self.scorer_info = None, None
        self.__name__ = f"quality_conf_keep{keep:g}"

    # -------------------------------------------------------------------------------- state (checkpoints)

    def get_state(self):
        return {"cand_rng": self.cand_rng.bit_generator.state, "scorer_seed": self.scorer_seed}

    def set_state(self, state):
        if state["scorer_seed"] != self.scorer_seed:
            raise ValueError("checkpoint scorer seed does not match this seed")
        self.cand_rng.bit_generator.state = state["cand_rng"]

    # -------------------------------------------------------------------------------- scorer

    def data(self):
        if self._data is None:
            from src.fmnist_data import load_fashion_mnist

            self._data = load_fashion_mnist()
        return self._data

    def _json_path(self):
        return self.scorer_path.with_suffix(".json")

    def load_scorer(self, dev):
        """The saved scorer of this seed, or None (no file, or a file of another seed)."""
        import torch

        if self.scorer_path is None or not self.scorer_path.exists() or not self._json_path().exists():
            return None
        info = json.loads(self._json_path().read_text())
        if info.get("seed") != self.scorer_seed:
            return None
        model = FashionCNN(self.settings["dropout"])
        model.load_state_dict(torch.load(self.scorer_path, map_location=dev))
        self.scorer, self.scorer_info = model.to(dev).eval(), {**info, "loaded": True}
        return self.scorer

    def train_scorer(self, dev):
        """Train the scorer on the official train split, test it on the official test split, save it."""
        import torch

        xtr, ytr, xte, yte = self.data()
        t0 = time.time()
        model = train_classifier(to_float(xtr), ytr, dev, seed=self.scorer_seed, settings=self.settings, log=_quiet)
        train_time = time.time() - t0
        pred = predict(model, to_float(xte))[0].argmax(1)
        yte = np.asarray(yte)
        per_class = [float(np.mean(pred[yte == k] == k)) for k in range(10)]
        info = {
            "seed": self.scorer_seed,
            "spawn_key": list(SCORER_SPAWN_KEY),
            "settings": self.settings,
            "n_train": int(len(xtr)),
            "test_accuracy": float(np.mean(pred == yte)),
            "per_class_accuracy": per_class,
            "train_time_s": train_time,
            "final_loss": float(model.final_loss),
        }
        if self.scorer_path is not None:
            self.scorer_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.scorer_path)
            self._json_path().write_text(json.dumps(info, indent=1) + "\n")
        self.scorer, self.scorer_info = model, {**info, "loaded": False}
        return model

    def get_scorer(self, dev):
        return self.scorer or self.load_scorer(dev) or self.train_scorer(dev)

    # -------------------------------------------------------------------------------- strategy

    def __call__(self, model, synthetic, real=None, rng=None):
        t0 = time.time()
        dev = self.dev or next(model.parameters()).device
        trained_now = self.scorer is None and self.load_scorer(dev) is None
        scorer = self.get_scorer(dev)
        t_scorer = time.time() - t0 if trained_now else 0.0

        n = len(synthetic)
        n_extra = int(np.ceil(round(n / self.keep, 9))) - n  # round first, as the 2D quality_filter
        t1 = time.time()
        extra = sample_vae(model, n_extra, self.cand_rng) if n_extra else synthetic[:0]
        t_sample = time.time() - t1
        candidates = np.concatenate([synthetic, extra]).astype(np.float32, copy=False)

        t2 = time.time()
        probs = predict(scorer, candidates)[0]
        scores = probs.max(1)
        t_score = time.time() - t2
        kept, score_threshold = top_scores(scores, n)

        log = {
            "keep": self.keep,
            "n_candidates": len(candidates),
            "train_size": int(kept.sum()),
            "score_threshold": score_threshold,
            "score_mean_kept": float(scores[kept].mean()),
            "score_mean_dropped": float(scores[~kept].mean()) if (~kept).any() else np.nan,
            "score_mean_all": float(scores.mean()),
            "scorer_test_accuracy": self.scorer_info["test_accuracy"],
            "scorer_seed": self.scorer_seed,
        }
        if self.clf is not None:  # reporting only: classes by the evaluation classifier
            eval_probs = predict(self.clf, candidates)[0]
            eval_conf = eval_probs.max(1)
            labels = label_images(eval_probs, self.threshold)
            for k in [*range(10), OFF_DISTRIBUTION]:
                in_k = labels == k
                name = "off" if k == OFF_DISTRIBUTION else k
                log[f"cand_share_{name}"] = float(in_k.mean())
                log[f"kept_{name}"] = float(kept[in_k].mean()) if in_k.any() else np.nan
                log[f"score_mean_{name}"] = float(scores[in_k].mean()) if in_k.any() else np.nan
                log[f"train_share_{name}"] = float(np.mean(labels[kept] == k))
            # How independent is the judge: the two confidences on the loop's n images (generation g's VAE images).
            pearson, spearman = _corr(scores[:n], eval_conf[:n])
            log.update(
                {
                    "scorer_eval_corr": pearson,
                    "scorer_eval_spearman": spearman,
                    "scorer_eval_label_agreement": float(np.mean(probs[:n].argmax(1) == eval_probs[:n].argmax(1))),
                    "eval_conf_mean_kept": float(eval_conf[kept].mean()),
                    "eval_conf_mean_dropped": float(eval_conf[~kept].mean()) if (~kept).any() else np.nan,
                }
            )
        log.update(
            {
                "scorer_train_time_s": t_scorer,
                "sample_time_s": t_sample,
                "score_time_s": t_score,
                "strategy_time_s": time.time() - t0,
            }
        )
        return candidates[kept], 0, log


def quality_confidence(seed, clf=None, threshold=None, keep=0.5, **kwargs):
    """A new QualityConfidence strategy for one seed (build one per seed: it holds the seed's streams and scorer)."""
    return QualityConfidence(seed, clf, threshold, keep, **kwargs)


# ------------------------------------------------------------------------------------------------ retrieval anchoring

PAIR_GENERATIONS = (1, 5, 10, 20)  # generations whose anchored images are kept next to their bank images
N_PAIRS = 16  # per rare class and generation


def anchor_images(model, x, s, rng, batch=2_000):
    """Encode x with the current VAE (mu, sigma = exp(0.5 logvar)), draw z = mu + s * sigma * eps with eps ~ N(0, I)
    from the numpy Generator rng (always drawn, also for s = 0), and decode z to mean pixel values (as sample_vae).
    Returns float32 (n, 1, 28, 28) in [0, 1]."""
    import torch

    eps = rng.standard_normal((len(x), model.latent_dim)).astype(np.float32)
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            mu, logvar = model.encode(torch.as_tensor(np.asarray(x[i : i + batch], np.float32), device=dev))
            z = mu + s * torch.exp(0.5 * logvar) * torch.as_tensor(eps[i : i + batch], device=dev)
            out.append(model.decode(z).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1, 28, 28), np.float32)


class _BankStrategy:
    """Common part of RetrievalAnchor and RealReuse: the bank (the generation-0 training set real.original with its
    true labels), the retrieval stream SeedSequence(seed, spawn_key=(11,)), the generation counter and the logs."""

    def __init__(self, seed, bank_labels, clf=None, threshold=None, frac=0.25):
        _split(1, frac)  # checks frac
        if bank_labels is None:
            raise ValueError("needs the true labels of the generation-0 training set (bank_labels)")
        self.seed, self.frac = seed, frac
        self.bank_labels = np.asarray(bank_labels)
        self.clf, self.threshold = clf, threshold
        self.retrieval_rng = stream(seed, RETRIEVAL_SPAWN_KEY)
        self.generation = 0  # the generation whose training set the last call built

    def get_state(self):
        return {"retrieval_rng": self.retrieval_rng.bit_generator.state, "generation": self.generation}

    def set_state(self, state):
        self.retrieval_rng.bit_generator.state = state["retrieval_rng"]
        self.generation = state["generation"]

    def _bank(self, real):
        bank = real.original
        if len(bank) != len(self.bank_labels):
            raise ValueError(f"bank has {len(bank)} images but {len(self.bank_labels)} labels")
        return bank

    def _labels(self, x):
        return label_images(predict(self.clf, x)[0], self.threshold)

    def _common_log(self, idx, n_bank, train):
        K = 10
        retrieved = self.bank_labels[idx]
        log = {
            "frac": self.frac,
            "n_anchor": len(idx),
            "train_size": len(train),
            "n_bank": n_bank,
            "n_distinct_bank": int(len(np.unique(idx))),
            "reused_real": len(idx),
            "new_real": 0,
        }
        log.update({f"retrieved_{k}": float(np.mean(retrieved == k)) if len(idx) else np.nan for k in range(K)})
        if self.clf is not None:  # classes of the training set by the evaluation classifier (reporting only)
            labels = self._labels(train)
            for k in [*range(K), OFF_DISTRIBUTION]:
                log[f"train_{'off' if k == OFF_DISTRIBUTION else k}"] = float(np.mean(labels == k))
        return log


class RetrievalAnchor(_BankStrategy):
    """Strategy: retrieval anchoring with the whole generation-0 training set as a fixed memory bank (image version
    of Experiment 6's retrieval_anchor("uniform"); condition retrieval_uniform_m{m}_frac{frac}_s{s}).

    Each generation, with n = len(synthetic), (n_plain, n_anchor) = _split(n, frac) (halves round up):
      1. plain = the first n_plain of the loop's VAE images,
      2. n_anchor bank images drawn uniformly with replacement (retrieval stream),
      3. anchored = anchor_images(current VAE, retrieved, s, retrieval stream): encoded, z = mu + s sigma eps, decoded,
      4. the training set is plain + anchored, shuffled with the retrieval stream.
    No new real data: the n_anchor bank images are counted as reused real images (n_real = reused_real = n_anchor,
    new_real = 0), although they enter the training set only after passing through the VAE.

    Random streams: SeedSequence(seed, spawn_key=(11,)) for the retrieved indices, the latent noise and the shuffle,
    in this order. The loop stream is never used, so generation 0 and every VAE seed are the same as with no
    prevention. get_state() / set_state() save and restore it, the generation counter and the kept pairs.

    clf, threshold: the evaluation classifier and its off distribution threshold, used ONLY for the logs (anchored_k,
    anchored_off, anchor_fidelity_k, train_k); never for the training set.
    pairs: {generation: {"bank_idx", "anchored" (uint8), "anchored_label", "true_label"}} for PAIR_GENERATIONS, the
    first N_PAIRS retrieved images of each rare class (rare: given by rare_idx) with their anchored images.
    """

    def __init__(self, seed, bank_labels, clf=None, threshold=None, frac=0.25, s=0.5, rare_idx=(1, 8, 9)):
        super().__init__(seed, bank_labels, clf, threshold, frac)
        if s < 0:
            raise ValueError(f"s must be >= 0, got {s}")
        self.s = s
        self.rare_idx = tuple(rare_idx)
        self.pairs = {}
        self.__name__ = f"retrieval_uniform_m{len(self.bank_labels)}_frac{frac:g}_s{s:g}"

    def get_state(self):
        return {**super().get_state(), "pairs": self.pairs}

    def set_state(self, state):
        super().set_state(state)
        self.pairs = dict(state.get("pairs", {}))

    def __call__(self, model, synthetic, real, rng=None):
        t0 = time.time()
        self.generation += 1
        bank = self._bank(real)
        n = len(synthetic)
        n_plain, n_anchor = _split(n, self.frac)
        idx = self.retrieval_rng.integers(len(bank), size=n_anchor)
        t1 = time.time()
        anchored = anchor_images(model, bank[idx], self.s, self.retrieval_rng)
        t_anchor = time.time() - t1
        train = np.concatenate([synthetic[:n_plain], anchored]).astype(np.float32, copy=False)
        train = train[self.retrieval_rng.permutation(n)]

        log = self._common_log(idx, len(bank), train)
        log["s"] = self.s
        if self.clf is not None:
            a_labels = self._labels(anchored)
            true = self.bank_labels[idx]
            for k in [*range(10), OFF_DISTRIBUTION]:
                log[f"anchored_{'off' if k == OFF_DISTRIBUTION else k}"] = float(np.mean(a_labels == k))
            for k in range(10):
                in_k = true == k
                log[f"anchor_fidelity_{k}"] = float(np.mean(a_labels[in_k] == k)) if in_k.any() else np.nan
            if self.generation in PAIR_GENERATIONS:
                keep = np.concatenate([np.flatnonzero(true == k)[:N_PAIRS] for k in self.rare_idx])
                self.pairs[self.generation] = {
                    "bank_idx": idx[keep],
                    "anchored": to_uint8(anchored[keep]),
                    "anchored_label": a_labels[keep],
                    "true_label": true[keep],
                }
        log.update({"anchor_time_s": t_anchor, "strategy_time_s": time.time() - t0})
        return train, n_anchor, log


class RealReuse(_BankStrategy):
    """Strategy: direct reuse of generation-0 real images (image version of the 2D real_reuse_injection; condition
    real_reuse_injection{frac}), the fair baseline of retrieval anchoring: same real-data budget, no VAE in between.

    Each generation: the first n_plain of the loop's VAE images plus n_anchor generation-0 images drawn without
    replacement within the generation (a new subset each generation), shuffled. Unlike in 2D, the draw and the shuffle
    use the retrieval stream SeedSequence(seed, spawn_key=(11,)), never the loop stream.
    """

    def __init__(self, seed, bank_labels, clf=None, threshold=None, frac=0.25):
        super().__init__(seed, bank_labels, clf, threshold, frac)
        self.__name__ = f"real_reuse_injection{frac:g}"

    def __call__(self, model, synthetic, real, rng=None):
        t0 = time.time()
        self.generation += 1
        bank = self._bank(real)
        n = len(synthetic)
        n_plain, m = _split(n, self.frac)
        idx = self.retrieval_rng.choice(len(bank), size=m, replace=m > len(bank))
        train = np.concatenate([synthetic[:n_plain], bank[idx]]).astype(np.float32, copy=False)
        train = train[self.retrieval_rng.permutation(n)]
        log = self._common_log(idx, len(bank), train)
        log["strategy_time_s"] = time.time() - t0
        return train, m, log


def retrieval_anchor(seed, bank_labels, clf=None, threshold=None, frac=0.25, s=0.5, **kwargs):
    """A new RetrievalAnchor strategy for one seed (build one per seed: it holds the seed's stream and state)."""
    return RetrievalAnchor(seed, bank_labels, clf, threshold, frac, s, **kwargs)


def real_reuse(seed, bank_labels, clf=None, threshold=None, frac=0.25):
    """A new RealReuse strategy for one seed."""
    return RealReuse(seed, bank_labels, clf, threshold, frac)
