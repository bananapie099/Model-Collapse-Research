"""Stage 0 pipeline check on seed 0: choose the number of VAE epochs and measure the time per generation.

Usage (from the repository root):
    python3 scripts/check_fmnist_gen0.py --epochs 10 20 40           # generation-0 VAE at several epoch counts
    python3 scripts/check_fmnist_gen0.py --full-generation 20        # one full generation, timed

--epochs: one generation-0 VAE fit (seed 0, the loop stream's first torch seed) with checkpoints at the smaller epoch
counts; with a constant learning rate a checkpoint equals a fit of that many epochs from scratch. For each epoch count:
training time, FID, density, coverage, mean confidence, off distribution share and share / true weight of every class
of 10,000 evaluation images. Writes results/fmnist/stage0/epochs_seed{seed}.csv and
figures/fmnist/stage0/gen0_seed{seed}_epochs{E}.png (64 samples) and gen0_seed{seed}_epochs{E}_rare.png (images
assigned to each rare class).
--full-generation E: train on the generation-0 set, draw the next training set, evaluate, i.e. exactly one generation of
run_fmnist.py; prints the time and peak memory and estimates the runtime of 7 conditions x 5 seeds x 21 fits and of
stage 1 (2 conditions).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_fmnist import class_images, draw_tile, save_grid  # noqa: E402
from scripts.run_fmnist import peak_rss_gb, setup_seed  # noqa: E402
from src.fmnist_data import CLASS_NAMES, EVAL_SPAWN_KEY, LOOP_SPAWN_KEY, stream  # noqa: E402
from src.image_loop import _new_seed, noise_floors  # noqa: E402
from src.image_metrics import evaluate  # noqa: E402
from src.strategies import no_prevention  # noqa: E402
from src.vae import device, sample_vae, setup_torch, train_vae  # noqa: E402

OUT = ROOT / "results" / "fmnist" / "stage0"
FIG = ROOT / "figures" / "fmnist" / "stage0"


def rare_figure(images, labels, config, out, title, m=16):
    rare = sorted(config.rare_idx, key=lambda k: config.weights[k])
    fig, axes = plt.subplots(1, len(rare), figsize=(2.3 * len(rare), 2.6))
    for ax, k in zip(axes, rare):
        n_k = int(np.sum(labels == k))
        draw_tile(ax, class_images(images, labels, k, m), 4, f"{CLASS_NAMES[k]}: {n_k} of {len(labels):,}", "none")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def check_epochs(epochs_list, d, clf, clf_info, ref, dev, seed):
    config = d["config"]
    loop_rng = stream(seed, LOOP_SPAWN_KEY)
    eval_rng = stream(seed, EVAL_SPAWN_KEY)
    floors = noise_floors(d["x_train"], d["real"], ref, clf, eval_rng)
    print("noise floors: " + ", ".join(f"{k} {v:.3f}" for k, v in floors.items()), flush=True)
    fit_seed = _new_seed(loop_rng)  # the generation-0 torch seed of run_fmnist.py
    E = max(epochs_list)
    model, log = train_vae(d["x_train"], fit_seed, E, dev, checkpoints=tuple(epochs_list))
    fits = {**log["checkpoints"], E: (model, log)}
    latents_state = eval_rng.bit_generator.state
    rows = []
    for e in sorted(epochs_list):
        m, lg = fits[e]
        eval_rng.bit_generator.state = latents_state  # the same latents for every epoch count
        t0 = time.time()
        x = sample_vae(m, 10_000, eval_rng)
        row, labels = evaluate(x, clf, clf_info["threshold"], ref, config)
        row = {"epochs": e, "train_time_s": lg["train_time_s"], "final_loss": lg["final_loss"],
               "eval_time_s": time.time() - t0, **row}
        rows.append(row)
        save_grid(x[:64], FIG / f"gen0_seed{seed}_epochs{e}.png", f"generation 0 VAE, {e} epochs (seed {seed})")
        rare_figure(x, labels, config, FIG / f"gen0_seed{seed}_epochs{e}_rare.png",
                    f"generation 0 VAE, {e} epochs, seed {seed}: evaluation images assigned to each rare class")
        rare = " ".join(f"{CLASS_NAMES[k]} {row[f'norm_share_{k}']:.2f}" for k in config.rare_idx)
        print(f"epochs {e:3d}: train {lg['train_time_s']:.0f}s, loss {lg['final_loss']:.1f}, FID {row['fid']:.2f}, "
              f"coverage {row['coverage']:.3f}, density {row['density']:.3f}, confidence {row['mean_confidence']:.3f}, "
              f"off {row['off_distribution_share']:.3f}; share/w {rare}", flush=True)
    with open(OUT / f"epochs_seed{seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"noise_floors_seed{seed}.json").write_text(json.dumps(floors, indent=1) + "\n")
    print(f"\nshare / true weight per class (perfect model reference in the last row):")
    print(f"{'epochs':>6} " + " ".join(f"{CLASS_NAMES[k][:9]:>9}" for k in range(10)))
    for r in rows:
        print(f"{r['epochs']:>6} " + " ".join(f"{r[f'norm_share_{k}']:>9.3f}" for k in range(10)))
    print(f"{'ref':>6} " + " ".join(f"{v:>9.3f}" for v in clf_info["reference_share_over_weight"]))


def full_generation(epochs, d, clf, clf_info, ref, dev, seed, threads):
    config = d["config"]
    loop_rng, eval_rng = stream(seed, LOOP_SPAWN_KEY), stream(seed, EVAL_SPAWN_KEY)
    t0 = time.time()
    floors = noise_floors(d["x_train"], d["real"], ref, clf, eval_rng)
    t_floor = time.time() - t0
    t1 = time.time()
    model, log = train_vae(d["x_train"], _new_seed(loop_rng), epochs, dev)
    t_train = time.time() - t1
    t2 = time.time()
    row, _ = evaluate(sample_vae(model, 10_000, eval_rng), clf, clf_info["threshold"], ref, config)
    t_eval = time.time() - t2
    t3 = time.time()
    no_prevention(model, sample_vae(model, 10_000, loop_rng), d["real"], loop_rng)
    t_next = time.time() - t3
    per_gen = t_train + t_eval + t_next
    fits = 21
    stage1 = 2 * 5 * fits * per_gen + 2 * 5 * t_floor
    full = 7 * 5 * fits * per_gen + 7 * 5 * t_floor
    info = {"epochs": epochs, "threads": threads, "device": str(dev), "train_s": t_train, "evaluate_s": t_eval,
            "next_training_set_s": t_next, "noise_floors_s": t_floor, "per_generation_s": per_gen,
            "peak_rss_gb": peak_rss_gb(), "estimate_stage1_serial_h": stage1 / 3600,
            "estimate_7x5x21_serial_h": full / 3600, "fid": row["fid"], "coverage": row["coverage"]}
    (OUT / f"timing_epochs{epochs}_threads{threads}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"one generation with {epochs} epochs, {threads} threads on {dev}: train {t_train:.0f}s, evaluate "
          f"{t_eval:.0f}s, next training set {t_next:.1f}s -> {per_gen:.0f}s per generation "
          f"(+ {t_floor:.0f}s noise floors once per run); peak memory {peak_rss_gb():.2f} GB")
    print(f"estimate, one process: stage 1 (2 conditions x 5 seeds x 21 fits) {stage1 / 3600:.1f} h; "
          f"7 conditions x 5 seeds x 21 fits {full / 3600:.1f} h")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, nargs="+", default=None)
    parser.add_argument("--full-generation", type=int, default=None, metavar="E")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    threads = setup_torch(args.threads)
    dev = device()
    print(f"device: {dev}, torch {torch.__version__}, threads {threads}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    d, clf, clf_info, ref = setup_seed(args.seed, 10_000, dev)
    if args.epochs:
        check_epochs(args.epochs, d, clf, clf_info, ref, dev, args.seed)
    if args.full_generation:
        full_generation(args.full_generation, d, clf, clf_info, ref, dev, args.seed, threads)


if __name__ == "__main__":
    main()
