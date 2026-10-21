# ML-Research
Which model-collapse prevention strategies best preserve rare data under recursive training of generative models?

Testbed for studying model collapse: generative models trained recursively on their own outputs.

## Ground truth distribution

A 2D mixture of 6 isotropic Gaussians (covariance 0.5 I) with means on a circle of radius 5, 60° apart.

| cluster | weight | type    |
|--------:|-------:|---------|
| 0       | 0.39   | typical |
| 1       | 0.30   | typical |
| 2       | 0.20   | typical |
| 3       | 0.07   | rare    |
| 4       | 0.03   | rare    |
| 5       | 0.01   | rare    |

Going around the circle, typical and rare clusters alternate (order 0, 3, 1, 4, 2, 5 starting at angle 0),
so no two rare clusters are adjacent. The rarest weight can be changed with `--rarest-weight`, which
rescales the other weights so they still sum to 1 (`with_rarest_weight` in `src/data.py`).

## Folders

| folder     | contents |
|------------|----------|
| `src/`     | `data.py`: mixture config, `sample_real`, `assign_true_cluster`, `rare_share`; `loop.py`: recursive training loop; `strategies.py`: how each generation's training set is built (`no_prevention`, `real_data_injection`) |
| `scripts/` | `make_dataset.py` / `plot_dataset.py` for the dataset; `run_*.py` / `plot_*.py` for each experiment |
| `data/`    | saved datasets (`gmm2d_seed{seed}.npz`) |
| `results/` | experiment outputs (`results/<experiment>/seed{seed}/metrics.csv`, `samples.npz`, `half_life.csv`) |
| `figures/` | saved plots |
| `tests/`   | tests for `src/data.py` and `src/strategies.py` |
| `docs/`    | notes relating the strategies to the literature |

## Usage

Run everything from the repository root:

```bash
pip install -r requirements.txt

python scripts/make_dataset.py --seed 0     # -> data/gmm2d_seed0.npz
python scripts/plot_dataset.py --seed 0     # -> figures/gmm2d_real_seed0.png, figures/gmm2d_weights_seed0.png

# variant with a different rarest weight, e.g. 0.5%
python scripts/make_dataset.py --seed 0 --rarest-weight 0.005  # -> data/gmm2d_rarest0.005_seed0.npz
python scripts/plot_dataset.py --seed 0 --rarest-weight 0.005

# tests (pytest optional)
python -m pytest tests      # or: python tests/test_data.py
```

Each `.npz` file has `x_train` (1,000 × 2), `y_train`, `x_test` (10,000 × 2), `y_test`, `seed`, and the
config (`means`, `covs`, `weights`, `rare_idx`). Load the config with `GMMConfig.from_dict(np.load(path))`.
Train and test sets use independent random streams spawned from `np.random.SeedSequence(seed)`.

To count rare data in model-generated samples, use the true posterior (no fitted model involved):

```python
from src.data import assign_true_cluster, rare_share
rare, typical, per_cluster = rare_share(assign_true_cluster(samples))
```

## Experiment 1: recursive training with no prevention

Each generation fits a new `GaussianMixture` (6 components, taken from the config; `covariance_type="full"`,
other settings scikit-learn defaults, identical every generation) and trains the next one only on its own samples.

- Generation 0 is fit on the 1,000 real training points. Generation g+1 is fit on
  `strategy(synthetic, real_sampler, rng)`. Here the strategy is `no_prevention` (`src/strategies.py`), which
  returns the n synthetic samples from generation g unchanged. Other strategies are passed to `run_loop` as
  `strategy=` without changing the loop.
- One master seed per run: the loop's `default_rng` uses `SeedSequence(seed, spawn_key=(2,))` (keys 0 and 1
  are the dataset's train and test streams). Every fit and every `sample` call gets a fresh integer seed from it.
- Every generation, 10,000 evaluation samples are drawn from the model and labelled with `assign_true_cluster`
  (the true mixture posterior, never the fitted GMM's components). `metrics.csv` stores the share of each
  cluster, the combined rare and typical shares, and the Wasserstein distance.
- **Wasserstein distance:** exact Wasserstein-2 (POT `ot.emd2`, squared Euclidean cost, uniform weights) between
  2,000 evaluation samples and a fixed random subsample of 2,000 test points. Not the sliced approximation.
- **Noise floors** (the distance a perfect model would still get): `noise_floor_train` = the 1,000 real training
  points vs the same 2,000 test points, as originally specified; `noise_floor_fresh` = 2,000 fresh samples from the
  true distribution vs the same test points. Only the fresh floor matches the sample sizes of the model curve,
  so it is the fair baseline; the train floor is higher because it uses fewer points.
- Training sets at generations 0, 10, 50 and 100 (clamped to G) are saved in `samples.npz`.
- **Half life:** first generation where a share divided by its generation-0 value is <= 0.5. Shown as `> G`
  if it never gets there (censored); the mean is over non-censored seeds only.

```bash
# pilot: one seed, 500 generations
python scripts/run_no_prevention.py --seeds 0 -G 500 --out results/no_prevention_pilot
python scripts/plot_no_prevention.py --results results/no_prevention_pilot --figures figures/no_prevention_pilot

# main run: seeds 0-4, 100 generations, 1,000 samples per generation (the defaults)
python scripts/run_no_prevention.py --seeds 0 1 2 3 4 -G 100 -n 1000
python scripts/plot_no_prevention.py        # -> figures/no_prevention/, results/no_prevention/half_life.csv
```

Figures: `fig_a_scatter.png` (training data at saved generations, first seed), `fig_b_shares.png` (rare-cluster
and typical shares normalised to generation 0, mean ± std across seeds), `fig_c_wasserstein.png` (distance to the
real test set with both noise floors). Runtime is about 1 s per generation per seed (mostly the exact Wasserstein).

Caveat: with scikit-learn's default `n_init=1`, the generation-0 fit often does not give the 1% cluster its own
component (it did in about 26% of fits across seeds 0-4), so part of that cluster's loss happens at generation 0,
before any recursion.

## Experiment 2: real data injection

Same loop, models and metrics as Experiment 1. The training set for generation g+1 still has n points:
(1 − x)·n samples from generation g plus x·n **fresh** real samples. x·n is rounded to the nearest integer,
with halves rounding up. The strategy is `real_data_injection` in `src/strategies.py`. x = 0 is no prevention
and x = 1 trains only on fresh real data. See `docs/real_data_injection_notes.md` for how this relates to
Alemohammad et al. (2024, fresh data loop) and Bertrand et al. (2024).

- **Fresh** means new draws from the true mixture every generation (`RealSampler`). They are never reused,
  and never come from the training or test set. They use their own stream `SeedSequence(seed, spawn_key=(3,))`.
  The loop stream (key 2) is the same as in Experiment 1, and the strategy never draws from it. So every x
  sees the same loop random numbers, generation 0 is identical for every x, and **x = 0 reproduces
  `results/no_prevention` exactly**.
- `metrics.csv` has the Experiment 1 columns plus `real_samples_used`: real points used up to that
  generation (1,000 at generation 0, then + x·n per generation). `samples.npz` also stores `x`,
  `n_real_per_gen` and `real_samples_used` at the saved generations.

```bash
# x = 0 0.05 0.10 0.25 1.0, seeds 0-4, G = 100, n = 1000 (the defaults)
python scripts/run_real_data_injection.py --x 0 0.05 0.10 0.25 1.0 --seeds 0 1 2 3 4 -G 100 -n 1000
python scripts/plot_real_data_injection.py   # -> figures/real_data_injection/, results/real_data_injection/summary.csv
```

Each x value is independent, so runs can be split across processes (e.g. one `--x` per process). Outputs go to
`results/real_data_injection/x{100x}/seed{seed}/` (`x0`, `x5`, `x10`, `x25`, `x100`).

Figures: `fig_d_shares.png` (normalised share per rare cluster and typical total, one line per x),
`fig_e_equilibrium_vs_x.png` (equilibrium share against x), `fig_f_equilibrium_vs_real.png` (equilibrium share
against total real samples used), `fig_g_wasserstein.png` (distance to the test set with the fresh noise floor)
and `fig_h_scatter_final.png` (final-generation training data, first seed, one panel per x). The bounds x = 0 and
x = 1 are dashed. **Equilibrium share** = mean share over the last 10 generations, per seed.

Figures D, E and F come in two versions. The default one divides each share by its generation-0 value, the
share produced by the first model. The `*_vs_true_weight.png` version divides by the cluster's true weight in the
real distribution, so 1.0 means "as common as in reality". The true-weight version is easier to read: the
generation-0 share is itself a noisy estimate, and in one seed it is only 0.0007 for the 1% cluster, which
inflates every ratio for that seed about 14×. `summary.csv` gives the equilibrium share on both scales
(mean ± std), the half life (relative to generation 0, as in Experiment 1) and the total real samples for each
x and rare cluster.
