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
| `src/`     | `data.py`: mixture config, `sample_real`, `assign_true_cluster`, `rare_share`; `loop.py`: recursive training loop |
| `scripts/` | `make_dataset.py` / `plot_dataset.py` for the dataset; `run_no_prevention.py` / `plot_no_prevention.py` for the experiment |
| `data/`    | saved datasets (`gmm2d_seed{seed}.npz`) |
| `results/` | experiment outputs (`results/<experiment>/seed{seed}/metrics.csv`, `samples.npz`, `half_life.csv`) |
| `figures/` | saved plots |
| `tests/`   | tests for `src/data.py` |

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

- Generation 0 is fit on the 1,000 real training points. Generation g+1 is fit on `next_training_set(...)`,
  which for this experiment returns the n synthetic samples from generation g unchanged. Other strategies
  (e.g. mixing in real data) can be passed to `run_loop` as `build_training_set` without changing the loop.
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
