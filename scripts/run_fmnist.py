"""Recursive training of the VAE on Fashion-MNIST with a strategy (Testbed 2).

Usage (from the repository root):
    python3 scripts/run_fmnist.py --strategy no_prevention --seeds 0 1 2 3 4
    python3 scripts/run_fmnist.py --strategy fresh_real --seeds 0 --threads 4
    # seeds in parallel: one process per seed (see the README for the command used)

Strategies: no_prevention, fresh_real (the functions of src/strategies.py, unchanged). Writes
results/fmnist/<condition>/condition.json and per seed seed{seed}/metrics.csv, run_info.json (settings, spawn keys,
device, threads, versions, noise floors, config), samples.npz (compressed; x_gen{g}: training set of generation g,
eval_gen{g}: the 10,000 evaluation images, both uint8, eval_labels_gen{g}: their classifier labels, -1 = off
distribution; g = 0, 5, 10, 20) and image grids samples_gen{g}.png (64 evaluation images) and rare_gen{g}_class{k}.png
(evaluation images assigned to rare class k). Needs the classifier (scripts/train_fmnist_classifier.py).

Interruptions: while a seed runs, its state is saved after every generation to seed{seed}/checkpoint.pkl (see
src/image_loop.py). Rerunning the same command skips seeds that are finished (metrics.csv exists; --overwrite reruns
them) and continues an interrupted seed after its last finished generation, with identical results as long as the
number of threads (--threads) is the same. The checkpoint is deleted once the seed's results are saved.
"""

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_fmnist_dataset import load_or_make_fmnist  # noqa: E402
from scripts.plot_fmnist import class_images, save_grid  # noqa: E402
from src.classifier import load_classifier  # noqa: E402
from src.fmnist_data import CLASS_NAMES, EVAL_SPAWN_KEY, LOOP_SPAWN_KEY, SPAWN_KEYS, stream  # noqa: E402
from src.image_loop import SAVE_GENERATIONS, run_image_loop  # noqa: E402
from src.image_metrics import Reference  # noqa: E402
from src.strategies import fresh_real, no_prevention  # noqa: E402
from src.vae import VAE_SETTINGS, device, setup_torch  # noqa: E402

STRATEGIES = {"no_prevention": no_prevention, "fresh_real": fresh_real}
RESULTS = ROOT / "results" / "fmnist"


def peak_rss_gb():
    """Peak resident memory of this process in GB (Linux: ru_maxrss in KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def setup_seed(seed, n, dev):
    """(dataset dict, classifier, classifier info, Reference of the held-out test set) for one seed."""
    d = load_or_make_fmnist(seed, n)
    clf, clf_info = load_classifier(dev)
    return d, clf, clf_info, Reference(clf, d["x_test"])


def save_seed(out_dir, metrics, saved, floors, info, config):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    gens = sorted(int(k[5:]) for k in saved if k.startswith("x_gen"))
    np.savez_compressed(out_dir / "samples.npz", generations=np.array(gens), **saved)
    (out_dir / "run_info.json").write_text(json.dumps({**info, "noise_floors": floors, "config": {
        k: np.asarray(v).tolist() for k, v in config.to_dict().items()}}, indent=1) + "\n")
    for g in gens:
        save_grid(saved[f"eval_gen{g}"], out_dir / f"samples_gen{g}.png", f"generation {g}")
        for k in config.rare_idx:
            imgs = class_images(saved[f"eval_gen{g}"], saved[f"eval_labels_gen{g}"], k, 64)
            if len(imgs):
                save_grid(imgs, out_dir / f"rare_gen{g}_class{k}.png", f"generation {g}: {CLASS_NAMES[k]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=tuple(STRATEGIES), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--generations", "-G", type=int, default=20)
    parser.add_argument("--n-samples", "-n", type=int, default=10_000, help="training-set size per generation")
    parser.add_argument("--epochs", type=int, default=VAE_SETTINGS["epochs"], help="VAE epochs (default: VAE_SETTINGS)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads of this process")
    parser.add_argument("--out", type=Path, default=None, help="default: results/fmnist/<condition>")
    parser.add_argument("--overwrite", action="store_true", help="rerun seeds that already have metrics.csv")
    args = parser.parse_args()

    threads = setup_torch(args.threads)
    dev = device()
    condition = args.strategy
    out_root = args.out or RESULTS / condition
    out_root = out_root if out_root.is_absolute() else Path.cwd() / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    settings = {"strategy": args.strategy, "generations": args.generations, "n_samples": args.n_samples,
                "vae": {**VAE_SETTINGS, "epochs": args.epochs}, "n_eval": 10_000,
                "save_generations": list(SAVE_GENERATIONS)}
    (out_root / "condition.json").write_text(json.dumps({"condition": condition, **settings}, indent=2) + "\n")
    print(f"device: {dev}, torch {torch.__version__}, threads {threads}", flush=True)

    t_start = time.time()
    for seed in args.seeds:
        seed_dir = out_root / f"seed{seed}"
        if (seed_dir / "metrics.csv").exists() and not args.overwrite:
            print(f"{condition} seed {seed}: already finished ({seed_dir / 'metrics.csv'}), skipped", flush=True)
            continue
        seed_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = seed_dir / "checkpoint.pkl"
        if args.overwrite and checkpoint.exists():
            checkpoint.unlink()
        t_seed = time.time()
        print(f"{condition} seed {seed}: G={args.generations}, n={args.n_samples}, epochs={args.epochs}", flush=True)
        d, clf, clf_info, ref = setup_seed(seed, args.n_samples, dev)
        resumed = checkpoint.exists()
        if resumed:
            print(f"  resuming from {checkpoint}", flush=True)
        config = d["config"]
        rare = sorted(config.rare_idx, key=lambda k: config.weights[k])

        def progress(row):
            shares = " ".join(f"{row[f'norm_share_{k}']:.2f}" for k in rare)
            print(f"  gen {row['generation']:3d}  share/w [{shares}]  off {row['off_distribution_share']:.3f}  "
                  f"FID {row['fid']:.2f}  cov {row['coverage']:.3f}  dens {row['density']:.3f}  "
                  f"conf {row['mean_confidence']:.3f}  repl {row['fresh_with_replacement']:.0f}  "
                  f"({row['train_time_s']:.0f}s + {row['eval_time_s']:.0f}s, {time.time() - t_seed:.0f}s)", flush=True)

        metrics, saved, floors = run_image_loop(
            d["x_train"], ref, config, args.generations, args.n_samples, stream(seed, LOOP_SPAWN_KEY),
            stream(seed, EVAL_SPAWN_KEY), d["real"], STRATEGIES[args.strategy], clf, clf_info["threshold"],
            args.epochs, dev, progress=progress, checkpoint=checkpoint)
        info = {"condition": condition, "seed": seed, "n_samples": args.n_samples, "n_generations": args.generations,
                "settings": settings, "spawn_keys": SPAWN_KEYS, "device": str(dev), "threads": threads,
                "torch": torch.__version__, "numpy": np.__version__, "threshold": clf_info["threshold"],
                "runtime_s": time.time() - t_seed, "peak_rss_gb": peak_rss_gb()}
        info["resumed"] = resumed
        save_seed(seed_dir, metrics, saved, floors, info, config)
        checkpoint.unlink(missing_ok=True)
        print(f"  noise floors: " + ", ".join(f"{k} {v:.3f}" for k, v in floors.items()), flush=True)
        print(f"  saved {out_root / f'seed{seed}'} ({time.time() - t_seed:.0f}s, peak memory {peak_rss_gb():.2f} GB)",
              flush=True)
    print(f"Total runtime: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
