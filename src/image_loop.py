"""Recursive training loop for images: train a VAE, sample from it, train a new VAE on the samples, repeat.

Same structure as src/loop.run_loop. Random streams (see src/fmnist_data.py):
  loop_rng  the torch seed of every VAE fit and the latents of the n samples that become the next training set,
  eval_rng  the latents of the evaluation images and the fresh real images of the noise floor,
  real.rng  fresh real data (inside FMNISTRealData).
The strategy is any function build_training_set(model, synthetic, real, rng) of src/strategies.py that only
concatenates or replaces arrays (no_prevention, fresh_real, ...), or of src/image_strategies.py; it returns (training
set, number of real samples in it[, extra logs]). A strategy with its own random streams or state (an object with
get_state() and set_state(), e.g. provenance filtering) has that state saved in the checkpoint too.

Checkpoints: with checkpoint=<path>, the full loop state is written there after every generation (atomically): the
metrics so far, the next training set (float32, exact), the saved arrays, the noise floors, the counters and the states
of loop_rng, eval_rng and the fresh real data. Every VAE is trained from scratch, so no model needs saving. If the file
exists when the loop starts, the loop continues after the last finished generation and gives the same results as an
uninterrupted run (on the same machine, library versions and number of threads).
"""

import os
import pickle
import time

import numpy as np

from src.classifier import predict
from src.fmnist_data import sample_pool, to_uint8
from src.image_metrics import evaluate, feature_metrics
from src.loop import _unpack
from src.vae import sample_vae, train_vae

SAVE_GENERATIONS = (0, 5, 10, 20)
# The evaluation images and their labels are saved for every generation, so that the class shares can be recomputed
# with another classifier or threshold without rerunning (the training sets only at SAVE_GENERATIONS).
SAVE_EVAL_EVERY_GENERATION = True
N_EVAL = 10_000


def _new_seed(rng):
    """Integer torch seed for one VAE fit (as src.loop._new_seed)."""
    return int(rng.integers(2**31 - 1))


def noise_floors(x_train, real, ref, clf, eval_rng, n_fresh=N_EVAL):
    """What a perfect model would still score, from real data only: {"train_<m>": generation-0 training set vs test,
    "fresh_<m>": n_fresh new real images (true proportions, drawn from the fresh pool with eval_rng WITHOUT consuming
    real) vs test} for m in fid, density, coverage, mean_confidence (mean highest class probability of the real images)."""
    x_fresh = sample_pool(real.pool_images, real.pool, n_fresh, eval_rng, real.weights)
    out = {}
    for name, x in (("train", x_train), ("fresh", x_fresh)):
        probs, feats = predict(clf, x)
        out.update({f"{name}_{k}": v for k, v in feature_metrics(feats, ref).items()})
        out[f"{name}_mean_confidence"] = float(probs.max(1).mean())
    return out


def save_checkpoint(path, state, n_generations, loop_rng, eval_rng, real, strategy=None):
    """Write the loop state and every random stream state to path (write to a temporary file, then rename). A
    strategy with get_state() (own streams, reserved data) is saved too."""
    if path is None:
        return
    content = {
        "state": state,
        "n_generations": n_generations,
        "loop_rng": loop_rng.bit_generator.state,
        "eval_rng": eval_rng.bit_generator.state,
        "real": real.get_state(),
    }
    if hasattr(strategy, "get_state"):
        content["strategy"] = strategy.get_state()
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(content, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_checkpoint(path, n_generations, loop_rng, eval_rng, real, strategy=None):
    """Loop state from path, restoring loop_rng, eval_rng, real and the strategy (if it has set_state) in place; None
    if there is no checkpoint."""
    if path is None or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        content = pickle.load(f)
    if content["n_generations"] != n_generations:
        raise ValueError(f"checkpoint {path} is for G = {content['n_generations']}, not {n_generations}")
    loop_rng.bit_generator.state = content["loop_rng"]
    eval_rng.bit_generator.state = content["eval_rng"]
    real.set_state(content["real"])
    if content.get("strategy") is not None and hasattr(strategy, "set_state"):
        strategy.set_state(content["strategy"])
    return content["state"]


def run_image_loop(
    x_train,
    ref,
    config,
    n_generations,
    n_samples,
    loop_rng,
    eval_rng,
    real,
    build_training_set,
    clf,
    threshold,
    epochs,
    dev=None,
    save_generations=SAVE_GENERATIONS,
    save_eval_every_generation=SAVE_EVAL_EVERY_GENERATION,
    n_eval=N_EVAL,
    n_floor=N_EVAL,
    vae_settings=None,
    progress=None,
    checkpoint=None,
):
    """Run generations 0..n_generations.

    Generation g trains a new VAE on its training set (the real generation-0 set for g = 0), draws n_eval evaluation
    images with eval_rng and labels them with the classifier and the off distribution rule. The next training set is
    build_training_set(vae, n_samples new VAE images drawn with loop_rng, real, loop_rng).
    ref: src.image_metrics.Reference of the held-out test set; threshold: off distribution threshold.
    Returns (metrics, saved, floors):
      metrics: one dict per generation: share_k, norm_share_k (share / true weight) and share_rel_gen0_k (share /
               the same class's share at generation 0 of this run, NaN if that was 0) per class, rare_share,
               typical_share, off_distribution_share, fid, density, coverage, mean_confidence, real_samples_used
               (real images in the training sets of generations 0..g, including the generation-0 set),
               new_real_used (real images never in the generation-0 set, cumulative), reused_real_used (cumulative;
               a strategy that reuses real images logs how many of its n_real were reused as "reused_real", else 0), fresh_with_replacement (cumulative fresh draws made with
               replacement), fresh_real_k (fresh real images of class k drawn to build generation g's training
               set; 0 in row 0) and fresh_repeats (how many of those draws were made with replacement), vae_seed, train_time_s, eval_time_s, vae_final_loss, plus the strategy's extra logs
               (row g describes how generation g's training set was built; NaN in row 0),
      saved:   {"x_gen{g}": training set, "eval_gen{g}": evaluation images (both uint8), "eval_labels_gen{g}"} for the
               requested generations (clamped to n_generations); with save_eval_every_generation, also
               "eval_gen{g}" and "eval_labels_gen{g}" for every other generation,
      floors:  noise_floors() (computed first, so they use the start of eval_rng).
    checkpoint: path of the checkpoint file (see the module docstring), or None for no checkpoints.
    """
    save_at = {min(g, n_generations) for g in save_generations}
    state = load_checkpoint(checkpoint, n_generations, loop_rng, eval_rng, real, build_training_set)
    if state is None:
        floors = noise_floors(x_train, real, ref, clf, eval_rng, n_floor)
        state = {
            "next_generation": 0,
            "metrics": [],
            "saved": {},
            "floors": floors,
            "train": x_train,
            "extra": {},
            "real_used": len(x_train),
            "new_used": 0,
            "reused": 0,
            "gen0_share": None,
            "fresh": np.zeros(config.n_components, dtype=np.int64),
            "repeats": 0,
        }
    st = state
    st.setdefault("fresh", np.zeros(config.n_components, dtype=np.int64))  # checkpoints from before these columns
    st.setdefault("repeats", 0)
    for g in range(st["next_generation"], n_generations + 1):
        seed = _new_seed(loop_rng)
        vae, log = train_vae(st["train"], seed, epochs, dev, settings=vae_settings)
        t0 = time.time()
        x_eval = sample_vae(vae, n_eval, eval_rng)
        row, labels = evaluate(x_eval, clf, threshold, ref, config)
        if g == 0:
            st["gen0_share"] = np.array([row[f"share_{c}"] for c in range(config.n_components)])
        gen0_share = st["gen0_share"]
        row.update(
            {
                f"share_rel_gen0_{c}": (row[f"share_{c}"] / gen0_share[c] if gen0_share[c] > 0 else np.nan)
                for c in range(config.n_components)
            }
        )
        row = {
            "generation": g,
            **row,
            "real_samples_used": st["real_used"],
            "new_real_used": st["new_used"],
            "reused_real_used": st["reused"],
            "fresh_with_replacement": getattr(real, "n_with_replacement", 0),
            **{f"fresh_real_{c}": int(st["fresh"][c]) for c in range(config.n_components)},
            "fresh_repeats": int(st["repeats"]),
            "vae_seed": seed,
            "train_time_s": log["train_time_s"],
            "eval_time_s": time.time() - t0,
            "vae_final_loss": log["final_loss"],
            **st["extra"],
        }
        st["metrics"].append(row)
        if g in save_at:
            st["saved"].update(
                {f"x_gen{g}": to_uint8(st["train"]), f"eval_gen{g}": to_uint8(x_eval), f"eval_labels_gen{g}": labels}
            )
        elif save_eval_every_generation:
            st["saved"].update({f"eval_gen{g}": to_uint8(x_eval), f"eval_labels_gen{g}": labels})
        if progress:
            progress(row)
        if g < n_generations:
            drawn0 = np.array(getattr(real, "drawn_per_class", np.zeros(config.n_components)), dtype=np.int64)
            repl0 = getattr(real, "n_with_replacement", 0)
            out = build_training_set(vae, sample_vae(vae, n_samples, loop_rng), real, loop_rng)
            st["fresh"] = np.array(getattr(real, "drawn_per_class", drawn0), dtype=np.int64) - drawn0
            st["repeats"] = getattr(real, "n_with_replacement", 0) - repl0
            train, n_real, extra = _unpack(out)
            st["train"], st["extra"] = train, dict(extra)
            st["real_used"] += n_real
            st["reused"] += st["extra"].get("reused_real", 0)
            st["new_used"] += n_real - st["extra"].get("reused_real", 0)
        del vae
        st["next_generation"] = g + 1
        save_checkpoint(checkpoint, st, n_generations, loop_rng, eval_rng, real, build_training_set)
    metrics, saved, floors = st["metrics"], st["saved"], st["floors"]
    keys = list(dict.fromkeys(k for row in metrics for k in row))
    for row in metrics:
        for k in keys:
            row.setdefault(k, np.nan)
    return metrics, saved, floors
