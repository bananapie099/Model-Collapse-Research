"""Recursive training with NO prevention: each generation trains only on the previous model's samples.

Usage (from the repository root):
    python scripts/run_no_prevention.py                                   # seeds 0-19, G=100, n=1000
    python scripts/run_no_prevention.py --rarest-weight 0.005             # -> results/no_prevention_rarest0.005
    python scripts/run_no_prevention.py --seeds 0 --generations 500 --out results/no_prevention_pilot

Writes results/no_prevention[_rarest{w}]/seed{seed}/metrics.csv and samples.npz.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_dataset import dataset_path, generate_dataset  # noqa: E402
from src.data import GMMConfig  # noqa: E402
from src.loop import run_loop  # noqa: E402
from src.strategies import RealData, no_prevention  # noqa: E402

# Spawn key 2 of the dataset seed: keys 0 and 1 are the train and test streams in make_dataset.py.
LOOP_SPAWN_KEY = (2,)


def load_or_make_dataset(seed, rarest_weight=None):
    """Load data/gmm2d[_rarest{w}]_seed{seed}.npz, generating it first if it does not exist."""
    path = dataset_path(seed, rarest_weight)
    if not path.exists():
        generate_dataset(seed, rarest_weight=rarest_weight)
        print(f"  generated {path.relative_to(ROOT)}")
    d = np.load(path)
    return d["x_train"], d["x_test"], GMMConfig.from_dict(d)


RUN_INFO_KEYS = ("seed", "n_generations", "n_samples", "means", "covs", "weights", "rare_idx")


def run_info(samples):
    """Small JSON-able summary of a samples.npz (or the arrays saved in it): everything the comparison plots need
    except the saved training sets, i.e. seed, n_generations, n_samples, every noise floor and the config."""
    keys = [k for k in samples if k in RUN_INFO_KEYS or k.startswith("noise_floor_") or k == "x"]
    return {k: np.asarray(samples[k]).tolist() for k in keys}


def save_results(out_dir, metrics, saved, noise_floors, config, config_seed, args, info=None, **extra):
    """Write metrics.csv, samples.npz and run_info.json (see run_info, plus the JSON-able dict info, e.g. settings)
    for one seed (extra keyword arrays are added to the npz)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    arrays = {f"x_gen{g}": x for g, x in saved.items()}
    floors = {f"noise_floor_{k}": v for k, v in noise_floors.items()}  # train, fresh (+ fresh_<quality metric>)
    np.savez(
        out_dir / "samples.npz",
        generations=np.array(sorted(saved)),
        **floors,
        seed=config_seed,
        n_generations=args.generations,
        n_samples=args.n_samples,
        **arrays,
        **config.to_dict(),
        **extra,
    )
    write_run_info(out_dir, info)


def write_run_info(out_dir, info=None):
    """Write out_dir/run_info.json from out_dir/samples.npz, plus the entries of info."""
    with np.load(out_dir / "samples.npz") as samples:
        content = {**run_info(samples), **(info or {})}
    (out_dir / "run_info.json").write_text(json.dumps(content, indent=1) + "\n")


def main():
    """Command line: run Experiment 1 (no prevention) for the given seeds."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--generations", "-G", type=int, default=100)
    parser.add_argument("--n-samples", "-n", type=int, default=1_000, help="samples per generation")
    parser.add_argument(
        "--rarest-weight",
        type=float,
        default=None,
        help="use the dataset variant with this rarest weight (e.g. 0.005, see make_dataset.py)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: results/no_prevention, or results/no_prevention_rarest{w} with --rarest-weight",
    )
    args = parser.parse_args()
    if args.out is None:
        tag = "" if args.rarest_weight is None else f"_rarest{args.rarest_weight:g}"
        args.out = ROOT / "results" / f"no_prevention{tag}"
    out_root = args.out if args.out.is_absolute() else Path.cwd() / args.out

    t_start = time.time()
    for seed in args.seeds:
        t_seed = time.time()
        print(f"seed {seed}: G={args.generations}, n={args.n_samples}")
        x_train, x_test, config = load_or_make_dataset(seed, args.rarest_weight)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=LOOP_SPAWN_KEY))

        def progress(row):
            g = row["generation"]
            if g % 10 == 0 or g == args.generations:
                shares = " ".join(f"{row[f'share_{k}']:.3f}" for k in config.rare_idx)
                print(
                    f"  gen {g:4d}  rare [{shares}]  typical {row['typical_share']:.3f}  "
                    f"W2 {row['wasserstein2']:.3f}  ({time.time() - t_seed:.0f}s)",
                    flush=True,
                )

        real = RealData.from_seed(x_train, config, seed)  # unused by no_prevention; spawn key (3,)
        metrics, saved, noise_floors = run_loop(
            x_train,
            x_test,
            config,
            args.generations,
            args.n_samples,
            rng,
            real=real,
            build_training_set=no_prevention,
            progress=progress,
        )
        out_dir = out_root / f"seed{seed}"
        save_results(out_dir, metrics, saved, noise_floors, config, seed, args)
        print(
            f"  noise floor W2: train {noise_floors['train']:.3f}, fresh {noise_floors['fresh']:.3f}; saved {out_dir} ({time.time() - t_seed:.0f}s)"
        )
    print(f"Total runtime: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
