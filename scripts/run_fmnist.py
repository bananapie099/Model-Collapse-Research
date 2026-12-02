"""Recursive training of the VAE on Fashion-MNIST with a strategy (Testbed 2).

Usage (from the repository root):
    python3 scripts/run_fmnist.py --strategy no_prevention --seeds 0 1 2 3 4
    python3 scripts/run_fmnist.py --strategy fresh_real --seeds 0 --threads 4
    python3 scripts/run_fmnist.py --strategy provenance --r 0.5 --seeds 0 --threads 4   # = provenance_trained_r0.5
    python3 scripts/run_fmnist.py --strategy quality --keep 0.5 --seeds 0 --threads 4   # = quality_conf_keep0.5
    python3 scripts/run_fmnist.py --strategy retrieval --frac 0.25 --s 0.5 --seeds 0 --threads 4
                                  # = retrieval_uniform_m10000_frac0.25_s0.5
    python3 scripts/run_fmnist.py --strategy real_reuse --frac 0.25 --seeds 0 --threads 4   # = real_reuse_injection0.25
    python3 scripts/run_fmnist.py --strategy real_data_injection --frac 0.10 --seeds 0 1 2 3 4 --threads 4   # = x10
    python3 scripts/run_fmnist.py --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --seeds 0
                                  # = verification/fixed_k3_majority_q0.05
    # seeds in parallel: one process per seed (see docs/fmnist_testbed.md for the command used)

Strategies: no_prevention, fresh_real and real_data_injection (--frac x: (1 - x)·n VAE images + x·n fresh real images
per generation; condition x{100x} in results/fmnist/real_data_injection/) (the functions of src/strategies.py, unchanged), provenance (provenance
filtering with a trained detector, src/image_strategies.py; condition provenance_trained_r{r}) and quality (quality
filtering with a classifier confidence score; condition quality_conf_keep{keep}; the scorer is saved as
seed{seed}/scorer.pt and loaded on resume), retrieval (retrieval anchoring with the whole generation-0 set as the
bank; condition retrieval_uniform_m{n}_frac{frac}_s{s}; anchored images next to their bank images are saved as
seed{seed}/anchor_pairs.npz) and real_reuse (direct reuse of generation-0 images; condition
real_reuse_injection{frac}), and verification (--verifier fixed | peer, --k, --rule all | majority | any, --q,
optional --frac x of fresh real images added after verification; src/image_verification.py; results in
results/fmnist/verification/<verifier>_k<k>_<rule>_q<q>[_real<x>]/, with per seed also verifiers.json (each fixed
verifier's training counts, held-out and test accuracy per class, threshold; peer verifiers per generation) and
verification_examples.npz (accepted and rejected candidates per rare class, generations 1 and 10)). --strategy also accepts the condition name, e.g. provenance_trained_r0.5,
quality_conf_keep0.5 or retrieval_uniform_m10000_frac0.25_s0.5, so the launcher can pass condition names. run_info.json records the computer (CPU, OS). Writes
results/fmnist/<condition>/condition.json and per seed seed{seed}/metrics.csv, run_info.json (settings, spawn keys,
device, threads, versions, noise floors, config), samples.npz (compressed; x_gen{g}: training set of generation g,
eval_gen{g}: the 10,000 evaluation images (every generation), both uint8, eval_labels_gen{g}: their classifier labels, -1 = off
distribution; x_gen at g = 0, 5, 10, 20, eval_gen and eval_labels_gen at every g) and image grids samples_gen{g}.png (64 evaluation images) and rare_gen{g}_class{k}.png
(evaluation images assigned to rare class k). Needs the classifier (scripts/train_fmnist_classifier.py).

Interruptions: while a seed runs, its state is saved after every generation to seed{seed}/checkpoint.pkl (see
src/image_loop.py). Rerunning the same command skips seeds that are finished (metrics.csv exists; --overwrite reruns
them) and continues an interrupted seed after its last finished generation, with identical results as long as the
number of threads (--threads) is the same. The checkpoint is deleted once the seed's results are saved.
"""

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_fmnist_dataset import load_or_make_fmnist  # noqa: E402
from scripts.plot_fmnist import class_images, save_grid  # noqa: E402
from src.classifier import CLASSIFIER_SETTINGS, load_classifier, predict  # noqa: E402
from src.fmnist_data import CLASS_NAMES, EVAL_SPAWN_KEY, LOOP_SPAWN_KEY, SPAWN_KEYS, stream  # noqa: E402
from src.image_loop import SAVE_EVAL_EVERY_GENERATION, SAVE_GENERATIONS, run_image_loop  # noqa: E402
from src.image_metrics import Reference, label_images  # noqa: E402
from src.image_strategies import (  # noqa: E402
    DETECTOR_SETTINGS,
    N_DETECTOR,
    provenance_trained,
    quality_confidence,
    real_reuse,
    retrieval_anchor,
)
from src.image_verification import multi_agent_verification_images  # noqa: E402
from src.strategies import RULES, VERIFIER_TYPES, _split, fresh_real, no_prevention, real_data_injection  # noqa: E402
from src.vae import VAE_SETTINGS, device, setup_torch  # noqa: E402

STRATEGIES = {
    "no_prevention": no_prevention,
    "fresh_real": fresh_real,
    "provenance": None,
    "quality": None,
    "retrieval": None,
    "real_reuse": None,
    "real_data_injection": None,
    "verification": None,
}
PROVENANCE_PREFIX = "provenance_trained_r"
QUALITY_PREFIX = "quality_conf_keep"
RETRIEVAL_PREFIX = "retrieval_uniform_m"
REUSE_PREFIX = "real_reuse_injection"


def verification_params(args):
    """The verification parameters of the parsed arguments (--frac: fresh real data added after verification)."""
    return {
        "verifier": args.verifier,
        "k": args.k,
        "rule": args.rule,
        "q": args.q,
        "frac": args.frac or 0.0,
        "max_factor": args.max_factor,
    }


def verification_condition(p):
    """Folder name of a verification condition, e.g. fixed_k3_majority_q0.05 or fixed_k3_majority_q0.05_real0.1."""
    return f"{p['verifier']}_k{p['k']}_{p['rule']}_q{p['q']:g}" + (f"_real{p['frac']:g}" if p["frac"] else "")


def make_verification(p, seed, d, clf, threshold, dev):
    """The verification strategy of one seed (trains its fixed verifiers on the seed's generation-0 images)."""

    def labeler(x):
        return label_images(predict(clf, x)[0], threshold)

    return multi_agent_verification_images(
        p["verifier"],
        k=p["k"],
        rule=p["rule"],
        q=p["q"],
        real_frac=p["frac"],
        max_factor=p["max_factor"],
        seed=seed,
        x_train=d["x_train"],
        y_train=d["y_train"],
        x_test=d["x_test"],
        y_test=d["y_test"],
        labeler=labeler,
        rare_idx=d["config"].rare_idx,
        dev=dev,
    )


def x_dirname(x):
    """Folder name with x as a percentage, e.g. 0.05 -> 'x5', 1.0 -> 'x100' (as in the old 2D Experiment 3 runner)."""
    return f"x{round(100 * x, 6):g}"


RESULTS = ROOT / "results" / "fmnist"


def parse_strategy(name, r, keep=0.5, frac=None, s=0.5):
    """(strategy, parameter) from --strategy: a strategy name, or a condition name provenance_trained_r{r},
    quality_conf_keep{keep}, retrieval_uniform_m{m}_frac{frac}_s{s} or real_reuse_injection{frac}. The parameter is r
    for provenance, keep for quality, (frac, s) for retrieval, frac for real_reuse (default 0.25) and
    real_data_injection (required) (else r, unused). The bank size m
    of a retrieval condition name is not a parameter: the bank is always the whole generation-0 set (-n)."""
    if name.startswith(PROVENANCE_PREFIX):
        return "provenance", float(name[len(PROVENANCE_PREFIX) :])
    if name.startswith(QUALITY_PREFIX):
        return "quality", float(name[len(QUALITY_PREFIX) :])
    if name.startswith(RETRIEVAL_PREFIX):
        try:
            _, f, sv = name[len(RETRIEVAL_PREFIX) :].split("_")
            return "retrieval", (float(f.removeprefix("frac")), float(sv.removeprefix("s")))
        except ValueError:
            raise SystemExit(f"bad retrieval condition {name!r}: expected {RETRIEVAL_PREFIX}<m>_frac<frac>_s<s>")
    if name.startswith(REUSE_PREFIX):
        return "real_reuse", float(name[len(REUSE_PREFIX) :])
    if name not in STRATEGIES:
        raise SystemExit(
            f"unknown strategy {name!r}: choose from {', '.join(STRATEGIES)}, {PROVENANCE_PREFIX}<r>, "
            f"{QUALITY_PREFIX}<keep>, {RETRIEVAL_PREFIX}<m>_frac<frac>_s<s> or {REUSE_PREFIX}<frac>"
        )
    if name == "real_data_injection":
        if frac is None:
            raise SystemExit("--frac is required for real_data_injection")
        return name, frac
    frac = 0.25 if frac is None else frac
    return name, {"quality": keep, "retrieval": (frac, s), "real_reuse": frac}.get(name, r)


def condition_name(strategy, param, n=10_000):
    """Results folder name of a strategy and its parameter, e.g. provenance_trained_r0.5."""
    if strategy == "provenance":
        return f"{PROVENANCE_PREFIX}{param:g}"
    if strategy == "quality":
        return f"{QUALITY_PREFIX}{param:g}"
    if strategy == "retrieval":
        return f"{RETRIEVAL_PREFIX}{n}_frac{param[0]:g}_s{param[1]:g}"
    if strategy == "real_reuse":
        return f"{REUSE_PREFIX}{param:g}"
    if strategy == "real_data_injection":
        return x_dirname(param)
    return strategy


def make_strategy(
    strategy, seed, clf, threshold, param, detector_epochs, dev, seed_dir=None, bank_labels=None, rare_idx=(1, 8, 9)
):
    """The strategy of one seed (provenance, quality, retrieval and reuse hold per-seed streams and state, so a new one
    per seed). param: r for provenance, keep for quality, (frac, s) for retrieval, frac for real_reuse; bank_labels:
    true labels of the generation-0 set (retrieval, real_reuse)."""
    if strategy == "retrieval":
        return retrieval_anchor(seed, bank_labels, clf, threshold, param[0], param[1], rare_idx=rare_idx)
    if strategy == "real_reuse":
        return real_reuse(seed, bank_labels, clf, threshold, param)
    if strategy == "provenance":
        return provenance_trained(seed, clf, threshold, param, settings={"epochs": detector_epochs}, dev=dev)
    if strategy == "real_data_injection":
        return real_data_injection(param)
    if strategy == "quality":
        return quality_confidence(
            seed, clf, threshold, param, dev=dev, scorer_path=None if seed_dir is None else seed_dir / "scorer.pt"
        )
    return STRATEGIES[strategy]


def computer():
    """CPU model, core count, memory and OS of this computer, for run_info.json."""
    cpu = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
            mem = (
                int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)
                / 1e9
            )
        else:
            lines = Path("/proc/cpuinfo").read_text().splitlines()
            cpu = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")), cpu)
            mem = (
                int(
                    next(
                        ln.split()[1]
                        for ln in Path("/proc/meminfo").read_text().splitlines()
                        if ln.startswith("MemTotal")
                    )
                )
                / 1e6
            )
    except (OSError, ValueError, StopIteration, subprocess.CalledProcessError):
        mem = float("nan")
    os_name = platform.platform()
    if "microsoft" in platform.release().lower():
        os_name += " (WSL2)"
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_gb": round(mem, 1),
        "os": os_name,
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def peak_rss_gb():
    """Peak resident memory of this process in GB (ru_maxrss is in KB on Linux, in bytes on macOS)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)


def setup_seed(seed, n, dev):
    """(dataset dict, classifier, classifier info, Reference of the held-out test set) for one seed."""
    d = load_or_make_fmnist(seed, n)
    clf, clf_info = load_classifier(dev)
    return d, clf, clf_info, Reference(clf, d["x_test"])


def save_seed(out_dir, metrics, saved, floors, info, config):
    """Write one seed's metrics.csv, samples.npz and run_info.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    gens = sorted(int(k[5:]) for k in saved if k.startswith("x_gen"))
    np.savez_compressed(out_dir / "samples.npz", generations=np.array(gens), **saved)
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                **info,
                "noise_floors": floors,
                "config": {k: np.asarray(v).tolist() for k, v in config.to_dict().items()},
            },
            indent=1,
        )
        + "\n"
    )
    for g in gens:
        save_grid(saved[f"eval_gen{g}"], out_dir / f"samples_gen{g}.png", f"generation {g}")
        for k in config.rare_idx:
            imgs = class_images(saved[f"eval_gen{g}"], saved[f"eval_labels_gen{g}"], k, 64)
            if len(imgs):
                save_grid(imgs, out_dir / f"rare_gen{g}_class{k}.png", f"generation {g}: {CLASS_NAMES[k]}")


def save_verification(out_dir, strategy):
    """verifiers.json (fixed verifiers, and the peer verifiers of every generation) and verification_examples.npz
    (gen{g}_class{k}_accepted / _rejected: uint8 candidates labelled class k by the evaluation classifier)."""
    (out_dir / "verifiers.json").write_text(
        json.dumps({"fixed": strategy.verifier_info, "peer": strategy.peer_info}, indent=1) + "\n"
    )
    arrays = {
        f"gen{g}_class{c}_{name}": imgs
        for g, per in strategy.examples.items()
        for c, d in per.items()
        for name, imgs in d.items()
    }
    np.savez_compressed(out_dir / "verification_examples.npz", **arrays)


def main():
    """Command line: run the recursive VAE loop for one strategy and the given seeds."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--strategy", required=True, help=f"{', '.join(STRATEGIES)}, or a condition name {PROVENANCE_PREFIX}<r>"
    )
    parser.add_argument("--r", type=float, default=0.5, help="provenance: real share of the web pool (default 0.5)")
    parser.add_argument(
        "--detector-epochs",
        type=int,
        default=DETECTOR_SETTINGS["epochs"],
        help="provenance: detector epochs (default: DETECTOR_SETTINGS)",
    )
    parser.add_argument("--keep", type=float, default=0.5, help="quality: share of the candidates kept (default 0.5)")
    parser.add_argument(
        "--frac",
        type=float,
        default=None,
        help="retrieval, real_reuse: share of each training set from the bank (default 0.25); "
        "real_data_injection: share x of fresh real images per generation (required)",
    )
    parser.add_argument("--s", type=float, default=0.5, help="retrieval: latent noise scale (default 0.5)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--generations", "-G", type=int, default=20)
    parser.add_argument("--n-samples", "-n", type=int, default=10_000, help="training-set size per generation")
    parser.add_argument("--epochs", type=int, default=VAE_SETTINGS["epochs"], help="VAE epochs (default: VAE_SETTINGS)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads of this process")
    parser.add_argument("--verifier", choices=VERIFIER_TYPES, default="fixed", help="verification: fixed or peer")
    parser.add_argument("--k", type=int, default=3, help="verification: number of verifiers")
    parser.add_argument("--rule", choices=RULES, default="majority", help="verification: agreement rule")
    parser.add_argument(
        "--q",
        type=float,
        default=0.05,
        help="verification: threshold = q quantile of each verifier's held-out confidence",
    )
    parser.add_argument(
        "--max-factor", type=int, default=20, help="verification: at most max_factor * n candidates per generation"
    )
    parser.add_argument("--out", type=Path, default=None, help="default: results/fmnist/<condition>")
    parser.add_argument("--overwrite", action="store_true", help="rerun seeds that already have metrics.csv")
    args = parser.parse_args()

    threads = setup_torch(args.threads)
    dev = device()
    strategy, r = parse_strategy(args.strategy, args.r, args.keep, args.frac, args.s)
    condition = condition_name(strategy, r, args.n_samples)
    default_out = (
        RESULTS / "real_data_injection" / condition if strategy == "real_data_injection" else RESULTS / condition
    )
    if strategy == "verification":
        r = verification_params(args)
        condition = verification_condition(r)
        default_out = RESULTS / "verification" / condition
    out_root = args.out or default_out
    out_root = out_root if out_root.is_absolute() else Path.cwd() / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    settings = {
        "strategy": strategy,
        "generations": args.generations,
        "n_samples": args.n_samples,
        "vae": {**VAE_SETTINGS, "epochs": args.epochs},
        "n_eval": 10_000,
        "save_generations": list(SAVE_GENERATIONS),
        "save_eval_every_generation": SAVE_EVAL_EVERY_GENERATION,
    }
    if strategy == "provenance":
        settings.update(
            {
                "r": r,
                "web_pool": 2 * args.n_samples,
                "n_detector": N_DETECTOR,
                "detector": {
                    **DETECTOR_SETTINGS,
                    "epochs": args.detector_epochs,
                    "architecture": "FashionCNN (src/classifier.py) with 2 outputs",
                },
                "decision": "real if P(real) > 0.5",
            }
        )
    if strategy == "quality":
        settings.update(
            {
                "keep": r,
                "n_candidates": int(np.ceil(round(args.n_samples / r, 9))),
                "score": "highest class probability of the scorer",
                "scorer": {
                    **CLASSIFIER_SETTINGS,
                    "architecture": "FashionCNN (src/classifier.py), 10 outputs",
                    "train_data": "full balanced official train split (60,000 images)",
                    "seed": "SeedSequence(seed, spawn_key=(6,))",
                },
                "selection": "the n highest-scoring candidates, in candidate order",
            }
        )
    if strategy in ("retrieval", "real_reuse"):
        frac = r[0] if strategy == "retrieval" else r
        settings.update(
            {
                "frac": frac,
                "n_from_bank": int(np.floor(frac * args.n_samples + 0.5)),
                "bank": "the whole generation-0 training set (fixed)",
                "stream": "SeedSequence(seed, spawn_key=(11,))",
            }
        )
        if strategy == "retrieval":
            settings.update(
                {
                    "s": r[1],
                    "mode": "uniform, with replacement",
                    "anchoring": "encode with the current VAE, z = mu + s * sigma * eps, decode (mean pixels)",
                }
            )
        else:
            settings["draw"] = "without replacement within a generation, a new subset each generation"
    if strategy == "real_data_injection":
        settings.update({"frac": r, "real_per_generation": _split(args.n_samples, r)[1]})
    if strategy == "verification":
        settings.update({**r, "real_per_generation": _split(args.n_samples, r["frac"])[1]})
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
        if strategy == "verification":
            build = make_verification(r, seed, d, clf, clf_info["threshold"], dev)
            print(
                "  fixed verifiers: "
                + "; ".join(
                    f"tau {v['tau']:.3f}, held-out acc {v['held_accuracy']:.3f}, Trouser {v['train_counts'][1]}+"
                    f"{v['held_counts'][1]}"
                    for v in build.verifier_info
                ),
                flush=True,
            )
        else:
            build = make_strategy(
                strategy,
                seed,
                clf,
                clf_info["threshold"],
                r,
                args.detector_epochs,
                dev,
                seed_dir,
                d["y_train"],
                tuple(config.rare_idx),
            )
        rare = sorted(config.rare_idx, key=lambda k: config.weights[k])

        def progress(row):
            shares = " ".join(f"{row[f'norm_share_{k}']:.2f}" for k in rare)
            det = ""
            if "det_acc" in row:  # provenance: row g describes how generation g's training set was built
                det = (
                    f"  det real {row['det_acc_real']:.3f} syn {row['det_acc_synthetic']:.3f}  "
                    f"real share {row['train_real_share']:.3f}  top-up {row['topped_up']:.0f}  "
                    f"det {row['det_train_time_s']:.0f}s/{row['strategy_time_s']:.0f}s"
                )
            if "score_threshold" in row:  # quality: row g describes how generation g's training set was built
                kept = " ".join(f"{row.get(f'kept_{k}', np.nan):.2f}" for k in rare)
                det = (
                    f"  kept rare [{kept}]  score thr {row['score_threshold']:.3f}  kept/dropped "
                    f"{row['score_mean_kept']:.3f}/{row['score_mean_dropped']:.3f}  corr "
                    f"{row.get('scorer_eval_corr', np.nan):.2f}  sample {row['sample_time_s']:.0f}s  score "
                    f"{row['score_time_s']:.0f}s  scorer {row['scorer_train_time_s']:.0f}s"
                )
            if "n_distinct_bank" in row and np.isfinite(row["n_distinct_bank"]):  # retrieval, real_reuse
                ret = " ".join(f"{row.get(f'retrieved_{k}', np.nan):.3f}" for k in rare)
                det = f"  retrieved rare [{ret}]  distinct {row['n_distinct_bank']:.0f}"
                if "anchor_time_s" in row:
                    fid_ = " ".join(f"{row.get(f'anchor_fidelity_{k}', np.nan):.2f}" for k in rare)
                    anc = " ".join(f"{row.get(f'anchored_{k}', np.nan):.3f}" for k in rare)
                    det += f"  anchored rare [{anc}]  fidelity [{fid_}]  anchor {row['anchor_time_s']:.1f}s"
            print(
                f"  gen {row['generation']:3d}  share/w [{shares}]  off {row['off_distribution_share']:.3f}  "
                f"FID {row['fid']:.2f}  cov {row['coverage']:.3f}  dens {row['density']:.3f}  "
                f"conf {row['mean_confidence']:.3f}  repl {row['fresh_with_replacement']:.0f}{det}  "
                f"({row['train_time_s']:.0f}s + {row['eval_time_s']:.0f}s, {time.time() - t_seed:.0f}s)",
                flush=True,
            )
            if "accept_rate" in row and np.isfinite(row["accept_rate"]):
                rates = " ".join(f"{row[f'accept_rate_{k}']:.2f}" for k in rare)
                print(
                    f"           accepted {row['accept_rate']:.3f} of {row['n_candidates']} candidates, "
                    f"rare [{rates}], off {row['accept_rate_off']:.2f}, train {row['train_size']}"
                    f"{' (cap reached)' if row['cap_reached'] else ''}",
                    flush=True,
                )

        metrics, saved, floors = run_image_loop(
            d["x_train"],
            ref,
            config,
            args.generations,
            args.n_samples,
            stream(seed, LOOP_SPAWN_KEY),
            stream(seed, EVAL_SPAWN_KEY),
            d["real"],
            build,
            clf,
            clf_info["threshold"],
            args.epochs,
            dev,
            progress=progress,
            checkpoint=checkpoint,
        )
        info = {
            "condition": condition,
            "seed": seed,
            "n_samples": args.n_samples,
            "n_generations": args.generations,
            "settings": settings,
            "spawn_keys": SPAWN_KEYS,
            "device": str(dev),
            "threads": threads,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "threshold": clf_info["threshold"],
            "runtime_s": time.time() - t_seed,
            "peak_rss_gb": peak_rss_gb(),
            "computer": computer(),
        }
        info["resumed"] = resumed
        if getattr(build, "scorer_info", None) is not None:
            info["scorer"] = build.scorer_info
        save_seed(seed_dir, metrics, saved, floors, info, config)
        if getattr(build, "pairs", None):  # retrieval: anchored images next to the bank images they came from
            np.savez_compressed(
                seed_dir / "anchor_pairs.npz",
                generations=np.array(sorted(build.pairs)),
                **{f"{key}_gen{g}": v for g, p in build.pairs.items() for key, v in p.items()},
            )
        if strategy == "verification":
            save_verification(seed_dir, build)
        checkpoint.unlink(missing_ok=True)
        print("  noise floors: " + ", ".join(f"{k} {v:.3f}" for k, v in floors.items()), flush=True)
        print(
            f"  saved {out_root / f'seed{seed}'} ({time.time() - t_seed:.0f}s, peak memory {peak_rss_gb():.2f} GB)",
            flush=True,
        )
    print(f"Total runtime: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
