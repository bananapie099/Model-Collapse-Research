"""Multi-agent verification on images (Experiment 7, strategy 3): the Fashion-MNIST version of
src.strategies.multi_agent_verification (Experiment 5).

A verifier is a CNN with the architecture and training settings of the evaluation classifier (src/classifier.py,
FashionCNN), trained from its own seed on its own images. It accepts a candidate image if its highest class probability
is at least tau, the q quantile of its highest class probabilities on its own HELD-OUT images (20% of its images, never
trained on; also used for early stopping). It also predicts a class. The K votes are combined by a rule
(image_agreement):
  all       every verifier accepts and all predict the same class,
  majority  more than K / 2 verifiers accept AND predict the same class (for K = 3: at least 2 accept with one class),
  any       at least one verifier accepts (no class agreement needed).
Verifiers:
  fixed  trained once per seed on K disjoint random parts of the generation-0 real set (with its real labels), never
         changed; they use no new real data (they reuse the 10,000 generation-0 images),
  peer   generation 1 uses the fixed verifiers; from generation 2 on, the K verifiers are retrained every generation
         on K disjoint parts of the previous generation's accepted training set, labelled with the committee's own
         class for each accepted image (fresh real images, if any, with their real labels). A committee that only
         learns from what it approved before.
The evaluation classifier is never a verifier; it only labels candidates for the logs (acceptance per class).

Random numbers: the verifiers (parts, held-out splits, torch seeds, epoch shuffles) use SeedSequence(seed,
spawn_key=VERIFIER_SPAWN_KEY), extra candidates SeedSequence(seed, spawn_key=CANDIDATE_SPAWN_KEY) (keys 7 and 8, as in
the 2D code). The first batch of candidates is the loop's own n samples, so the loop stream and generation 0 are
identical to no_prevention for the same seed.
"""

import copy

import numpy as np
import torch
from torch.nn import functional as F

from src.classifier import CLASSIFIER_SETTINGS, FashionCNN, predict
from src.image_metrics import OFF_DISTRIBUTION
from src.strategies import CANDIDATE_SPAWN_KEY, RULES, VERIFIER_SPAWN_KEY, VERIFIER_TYPES, _split
from src.vae import sample_vae

N_CLASSES = 10
VERIFIER_SETTINGS = {**CLASSIFIER_SETTINGS, "holdout": 0.2, "patience": 3}  # epochs = the maximum (15)
N_EXAMPLES = 64  # accepted and rejected candidates kept per rare class for the image grids
EXAMPLE_GENERATIONS = (1, 10)


def _stream(seed, key):
    """numpy Generator for seed and spawn key (an independent random stream)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(key)))


def per_class_accuracy(pred, y, n_classes=N_CLASSES):
    """Accuracy per true class (NaN for a class without images)."""
    return [float(np.mean(pred[y == c] == c)) if np.any(y == c) else float("nan") for c in range(n_classes)]


def train_verifier(x, y, q, rng, dev, settings=None):
    """(model in eval mode, tau, info) for one verifier trained on images x (float (n, 1, 28, 28)) with labels y.

    rng gives the held-out split (a share settings["holdout"] of the images, at random), the torch seed and the epoch
    shuffles. Training: FashionCNN with the evaluation classifier's settings for at most settings["epochs"] epochs,
    keeping the epoch with the best held-out accuracy (stops after settings["patience"] epochs without improvement).
    tau = q quantile of the highest class probability on the held-out images."""
    s = {**VERIFIER_SETTINGS, **(settings or {})}
    y = np.asarray(y, dtype=np.int64)
    perm = rng.permutation(len(x))
    n_held = int(round(s["holdout"] * len(x)))
    held, fit = perm[:n_held], perm[n_held:]
    torch_seed = int(rng.integers(2**31 - 1))
    torch.manual_seed(torch_seed)
    model = FashionCNN(s["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    data = torch.as_tensor(np.asarray(x[fit], dtype=np.float32), device=dev)
    labels = torch.as_tensor(y[fit], device=dev)
    x_held, y_held = x[held], y[held]
    best, best_acc, best_epoch, waited = None, -1.0, 0, 0
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(len(fit)), device=dev)
        for start in range(0, len(fit), s["batch_size"]):
            idx = order[start : start + s["batch_size"]]
            loss = F.cross_entropy(model(data[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        acc = float(np.mean(predict(model, x_held)[0].argmax(1) == y_held))
        if acc > best_acc:
            best, best_acc, best_epoch, waited = copy.deepcopy(model.state_dict()), acc, epoch, 0
        else:
            waited += 1
            if waited >= s["patience"]:
                break
    model.load_state_dict(best)
    model.eval()
    probs = predict(model, x_held)[0]
    tau = float(np.quantile(probs.max(1), q))
    info = {
        "n_images": len(x),
        "train_counts": np.bincount(y[fit], minlength=N_CLASSES).tolist(),
        "held_counts": np.bincount(y_held, minlength=N_CLASSES).tolist(),
        "held_accuracy": float(np.mean(probs.argmax(1) == y_held)),
        "held_accuracy_per_class": per_class_accuracy(probs.argmax(1), y_held),
        "tau": tau,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "torch_seed": torch_seed,
    }
    return model, tau, info


def image_agreement(accept, pred, rule):
    """(decision (n,) bool, committee class (n,) int, -1 if rejected) from accept (K, n) bool (verifier j's highest
    class probability is at least its tau) and pred (K, n) int (verifier j's most likely class).
    all: every verifier accepts and all predict one class; majority: more than K / 2 verifiers accept and predict the
    same class; any: at least one verifier accepts (class: the most common class among the accepting verifiers, ties
    to the lower class index)."""
    accept, pred = np.asarray(accept, bool), np.asarray(pred, dtype=np.int64)
    K, n = accept.shape
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    # votes[c, i]: verifiers that accept candidate i AND predict class c
    votes = np.zeros((N_CLASSES, n), dtype=np.int64)
    for j in range(K):
        np.add.at(votes, (pred[j][accept[j]], np.flatnonzero(accept[j])), 1)
    top = votes.argmax(0)
    top_votes = votes.max(0)
    if rule == "all":
        ok = top_votes == K
    elif rule == "majority":
        ok = 2 * top_votes > K
    else:
        ok = accept.any(0)
    return ok, np.where(ok, top, -1)


def multi_agent_verification_images(
    verifier="fixed",
    k=3,
    rule="majority",
    q=0.05,
    real_frac=0.0,
    max_factor=20,
    seed=None,
    x_train=None,
    y_train=None,
    x_test=None,
    y_test=None,
    labeler=None,
    rare_idx=(),
    dev=None,
    settings=None,
):
    """Strategy build_training_set(vae, synthetic, real, rng): train only on VAE images that the committee accepts.

    Each generation, with n = len(synthetic) and (n_syn, m) = _split(n, real_frac):
      1. candidates come in batches of n: first the loop's synthetic images, then new VAE images from the candidate
         stream, until n_syn are accepted or max_factor * n candidates have been drawn,
      2. the training set is the first n_syn accepted candidates in the order drawn (fewer if the cap is reached);
         if m > 0, m fresh real images are added and shuffled with real.rng, as in real_data_injection.
    labeler(images) -> evaluation classifier labels (OFF_DISTRIBUTION = -1 for off distribution), used only for the
    logs. x_test, y_test: real test images, for the verifiers' accuracy per class (saved in build.verifier_info).
    Extra logs (one value per generation): train_size, n_candidates, cap_reached, accept_rate, accept_rate_k and
    accept_rate_off (per evaluation-classifier class, NaN if no candidate of that class), n_candidates_k,
    verifier_accept_j (share of candidates verifier j accepts alone), verifier_accept_j_class{c} (the same among
    candidates of rare class c), verifier_tau_j, train_comp_k (evaluation classes of the accepted VAE images), real_frac and
    reused_real_verifiers (generation-0 images the current verifiers were trained on).
    The fixed verifiers' details are in build.verifier_info; build.examples holds, for EXAMPLE_GENERATIONS, up to
    N_EXAMPLES accepted and rejected candidates per rare class (uint8). get_state / set_state let the loop checkpoint
    the strategy's random streams.
    """
    if verifier not in VERIFIER_TYPES:
        raise ValueError(f"verifier must be one of {VERIFIER_TYPES}, got {verifier!r}")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if k < 1 or not 0 <= q < 1 or max_factor < 1:
        raise ValueError(f"need k >= 1, q in [0, 1) and max_factor >= 1, got k={k}, q={q}, max_factor={max_factor}")
    _split(1, real_frac)
    if seed is None or x_train is None or y_train is None or labeler is None:
        raise ValueError("multi_agent_verification_images needs seed, x_train, y_train and labeler")
    dev = dev or torch.device("cpu")
    verifier_rng = _stream(seed, VERIFIER_SPAWN_KEY)
    candidate_rng = _stream(seed, CANDIDATE_SPAWN_KEY)

    def train_committee(x, y):
        parts = np.array_split(verifier_rng.permutation(len(x)), k)
        committee, infos = [], []
        for p in parts:
            model, tau, info = train_verifier(x[p], y[p], q, verifier_rng, dev, settings)
            if x_test is not None:
                info["test_accuracy_per_class"] = per_class_accuracy(predict(model, x_test)[0].argmax(1), y_test)
            committee.append((model, tau))
            infos.append(info)
        return committee, infos, parts

    def judge(batch):
        accept, pred = [], []
        for model, tau in build.committee:
            p = predict(model, batch)[0]
            accept.append(p.max(1) >= tau)
            pred.append(p.argmax(1))
        accept, pred = np.array(accept), np.array(pred)
        ok, cls = image_agreement(accept, pred, rule)
        return accept, ok, cls

    def build(vae, synthetic, real, rng):
        build.generation += 1
        g = build.generation
        n = len(synthetic)
        n_syn, m = _split(n, real_frac)
        if verifier == "peer" and build.previous is not None:
            build.committee, infos, _ = train_committee(*build.previous)
            build.peer_info.append({"generation": g, "verifiers": infos})
        kept, kept_cls, drawn, n_ok = [], [], 0, 0
        acc_votes = np.zeros(k)
        acc_votes_rare = np.zeros((k, len(rare_idx)))
        per_class_n = np.zeros(N_CLASSES + 1)
        per_class_ok = np.zeros(N_CLASSES + 1)
        examples = {c: {"accepted": [], "rejected": []} for c in rare_idx} if g in EXAMPLE_GENERATIONS else None
        batch = synthetic
        while True:
            accept, ok, cls = judge(batch)
            lab = np.asarray(labeler(batch))
            idx = np.where(lab == OFF_DISTRIBUTION, N_CLASSES, lab)
            np.add.at(per_class_n, idx, 1)
            np.add.at(per_class_ok, idx[ok], 1)
            acc_votes += accept.sum(1)
            for r, c in enumerate(rare_idx):
                acc_votes_rare[:, r] += accept[:, lab == c].sum(1)
            drawn += len(batch)
            n_ok += int(ok.sum())
            take = np.flatnonzero(ok)[: max(n_syn - sum(len(a) for a in kept), 0)]
            kept.append(batch[take])
            kept_cls.append(cls[take])
            if examples is not None:
                for c in rare_idx:
                    for name, sel in (("accepted", ok), ("rejected", ~ok)):
                        have = sum(len(a) for a in examples[c][name])
                        pick = np.flatnonzero(sel & (lab == c))[: max(N_EXAMPLES - have, 0)]
                        examples[c][name].append(batch[pick])
            if sum(len(a) for a in kept) >= n_syn or drawn >= max_factor * n:
                break
            batch = sample_vae(vae, min(n, max_factor * n - drawn), candidate_rng)
        train, train_cls = np.concatenate(kept), np.concatenate(kept_cls)
        cap_reached = len(train) < n_syn
        train_lab = np.asarray(labeler(train)) if len(train) else np.zeros(0, int)
        if m > 0:
            x_real, y_real = real.fresh_labelled(m)
            train, train_cls = np.concatenate([train, x_real]), np.concatenate([train_cls, y_real])
            perm = real.rng.permutation(len(train))
            train, train_cls = train[perm], train_cls[perm]
        if verifier == "peer":
            build.previous = (train, train_cls)
        if examples is not None:
            from src.fmnist_data import to_uint8

            build.examples[g] = {
                c: {
                    name: to_uint8(np.concatenate(v)) if sum(len(a) for a in v) else np.zeros((0, 28, 28), np.uint8)
                    for name, v in d.items()
                }
                for c, d in examples.items()
            }
        log = {
            "train_size": len(train),
            "n_candidates": drawn,
            "cap_reached": int(cap_reached),
            "accept_rate": n_ok / drawn,
            "real_frac": real_frac,
            "reused_real_verifiers": len(x_train) if (verifier == "fixed" or g == 1) else 0,
        }
        for c in range(N_CLASSES + 1):
            name = "off" if c == N_CLASSES else c
            log[f"n_candidates_{name}"] = int(per_class_n[c])
            log[f"accept_rate_{name}"] = float(per_class_ok[c] / per_class_n[c]) if per_class_n[c] else np.nan
        log.update({f"verifier_accept_{j}": float(acc_votes[j] / drawn) for j in range(k)})
        log.update(
            {
                f"verifier_accept_{j}_class{c}": (
                    float(acc_votes_rare[j, r] / per_class_n[c]) if per_class_n[c] else np.nan
                )
                for j in range(k)
                for r, c in enumerate(rare_idx)
            }
        )
        log.update({f"verifier_tau_{j}": float(build.committee[j][1]) for j in range(k)})
        log.update(
            {f"train_comp_{c}": float(np.mean(train_lab == c)) if len(train_lab) else np.nan for c in range(N_CLASSES)}
        )
        return train, m, log

    def get_state():
        state = {
            "generation": build.generation,
            "verifier_rng": verifier_rng.bit_generator.state,
            "candidate_rng": candidate_rng.bit_generator.state,
            "examples": build.examples,
            "peer_info": build.peer_info,
            "previous": build.previous,
        }
        return state

    def set_state(state):
        build.generation = state["generation"]
        verifier_rng.bit_generator.state = state["verifier_rng"]
        candidate_rng.bit_generator.state = state["candidate_rng"]
        build.examples = state["examples"]
        build.peer_info = state["peer_info"]
        build.previous = state["previous"]
        # peer: the committee of the last finished generation is rebuilt in the next call from build.previous; the
        # fixed committee was trained at construction and never changes.

    build.committee, build.verifier_info, build.parts = train_committee(x_train, np.asarray(y_train))
    build.generation, build.examples, build.peer_info, build.previous = 0, {}, [], None
    build.get_state, build.set_state = get_state, set_state
    build.__name__ = f"{verifier}_k{k}_{rule}_q{q:g}" + (f"_real{real_frac:g}" if real_frac else "")
    return build
