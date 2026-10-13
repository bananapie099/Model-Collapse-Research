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
| `src/`     | `data.py`: mixture config, `sample_real`, `assign_true_cluster`, `rare_share` |
| `scripts/` | `make_dataset.py` generates and saves data, `plot_dataset.py` plots it |
| `data/`    | saved datasets (`gmm2d_seed{seed}.npz`) |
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
