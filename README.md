# ML-Research

**Which model-collapse prevention strategies preserve rare data?** Generative models trained recursively on their
own outputs lose rare data first. This repository compares five prevention strategies (real-data injection, data
provenance filtering, quality filtering, multi-agent verification and retrieval anchoring) on two testbeds, with
"no prevention" and "fresh real data" as the lower and upper baselines:

- **2D Gaussian mixture** (Experiments 1 to 6): 6 clusters, rare clusters of 7%, 3% and 1%, a Gaussian mixture model
  refitted every generation; 20 seeds, 100 generations, 1,000 samples per generation.
- **Fashion-MNIST** (Experiment 7): 10 classes, rare classes Ankle boot 7%, Bag 3% and Trouser 1%, an unconditional
  convolutional VAE retrained every generation; 5 seeds, 20 generations, 10,000 images per generation.

The paper draft is in `paper_draft/` (`main.tex`, `references.bib`, `figs/`).

## Folders

| folder | contents |
|---|---|
| `src/` | library code. 2D: `data.py` (mixture, counting rare data), `loop.py` (recursive training), `strategies.py` (how each training set is built), `quality.py`. Fashion-MNIST: `fmnist_data.py` (classes, weights, splits), `vae.py`, `classifier.py`, `image_loop.py`, `image_metrics.py`, `image_strategies.py`, `image_verification.py` |
| `scripts/` | entry points: `run_*.py` / `run_*.sh` run experiments, `plot_*.py` make figures and summary tables, `run_all.sh` reruns all of Experiments 1 to 6 |
| `tests/` | `python -m pytest tests` (93 tests; the Fashion-MNIST ones use small fake images, no download) |
| `data/` | datasets and split indices (`gmm2d_seed{seed}.npz`, `fmnist_seed{seed}.npz`); the Fashion-MNIST download goes to `data/fashion_mnist/` (git-ignored) |
| `results_final/`, `figures_final/` | **final 2D results** (Experiments 1 to 6, one machine, `scripts/run_all.sh`) |
| `results/fmnist/`, `figures/fmnist/` | **Fashion-MNIST results** (Experiment 7); `results/fmnist/summary_all.csv` has every condition in one table |
| `figures/gmm2d_*.png` | the 2D dataset (paper Figure 1) |
| `archive/` | earlier 2D runs, superseded by the final rerun (`results_2d_previous/`, `figures_2d_previous/`); `docs/final_vs_previous.md` compares them |
| `docs/` | detailed notes, see [Documentation](#documentation) |
| `paper_draft/` | the paper (`main.tex`, `references.bib`) and its figures (`figs/`, made by `scripts/make_paper_figures.py`) |

## Install

Two environments, because the two testbeds were run with different library versions:

```bash
# 2D (Experiments 1-6): exact versions of the final rerun, Python 3.11 (run_all.sh checks them)
CONDA_SUBDIR=osx-arm64 conda create -n mlr-final python=3.11 && conda activate mlr-final
pip install -r requirements-final.txt

# Fashion-MNIST (Experiment 7): torch, Python 3.13
python3.13 -m venv .venv && .venv/bin/pip install -r requirements-fmnist.txt
```

`requirements.txt` lists minimum versions for both. Results are bit-for-bit reproducible only with the same library
versions, thread counts and machine; otherwise they agree across seeds, not seed by seed (see
`docs/experiments_2d.md`, "Reproducibility").

## Reproduce the 2D results (Experiments 1 to 6)

```bash
mkdir -p logs/results_final && nohup bash scripts/run_all.sh > logs/results_final/run_all.log 2>&1 &
```

`run_all.sh` runs all 159 jobs (4 processes, one thread each), checks the trivial settings
(`results_final/checks/check_result.txt`), and writes the figures to `figures_final/`, the summary tables to
`results_final/<experiment>/` and the comparison with the earlier runs to `docs/final_vs_previous.md`. Single
conditions: `scripts/run_strategies.py --strategy ... --out ...`, then `scripts/plot_strategies.py --experiment exp2`
(or `exp4`, `exp5`, `exp6`); see `docs/experiments_2d.md`.

## Reproduce the Fashion-MNIST results (Experiment 7)

Prepare once (downloads Fashion-MNIST), then run each condition and plot. Every run resumes from its checkpoint after
an interruption.

```bash
for s in 0 1 2 3 4; do python scripts/make_fmnist_dataset.py --seed $s; done   # -> data/fmnist_seed{s}.npz
python scripts/train_fmnist_classifier.py                                      # -> results/fmnist/classifier/

R="python scripts/run_fmnist.py --seeds 0 1 2 3 4 --epochs 50 --threads 4"
$R --strategy no_prevention                                   # baselines -> results/fmnist/no_prevention
$R --strategy fresh_real                                      #           -> results/fmnist/fresh_real
for x in 0.05 0.10 0.25 0.50; do $R --strategy real_data_injection --frac $x; done   # -> real_data_injection/x{100x}
$R --strategy provenance --r 0.5                              # -> provenance_trained_r0.5
$R --strategy quality --keep 0.5                              # -> quality_conf_keep0.5
$R --strategy retrieval --frac 0.25 --s 0.5                   # -> retrieval_uniform_m10000_frac0.25_s0.5
$R --strategy real_reuse --frac 0.25                          # -> real_reuse_injection0.25
$R --strategy verification --verifier fixed --k 3 --rule majority --q 0.05            # -> verification/fixed_k3_majority_q0.05
$R --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --frac 0.1  # ..._real0.1
for rule in all any; do                                       # 3 seeds in the paper -> verification/fixed_k3_<rule>_q0.05
  python scripts/run_fmnist.py --seeds 0 1 2 --epochs 50 --threads 4 \
    --strategy verification --verifier fixed --k 3 --rule $rule --q 0.05; done

python scripts/plot_fmnist.py              # baselines -> figures/fmnist/, results/fmnist/summary.csv
python scripts/plot_fmnist_injection.py    # -> figures/fmnist/real_data_injection/
python scripts/plot_fmnist_provenance.py   # -> figures/fmnist/provenance/
python scripts/plot_fmnist_quality.py      # -> figures/fmnist/quality/
python scripts/plot_fmnist_retrieval.py    # -> figures/fmnist/retrieval/
python scripts/plot_fmnist_verification.py # -> figures/fmnist/verification/
python scripts/combine_fmnist_summary.py   # -> results/fmnist/summary_all.csv
python scripts/plot_fmnist_cross.py        # -> figures/fmnist/cross/
```

To run seeds in parallel (several processes with 4 threads each, detached), use `scripts/run_fmnist_stage1.sh` (any
condition, `CONDITIONS=...`), `scripts/run_fmnist_injection.sh` or `scripts/run_fmnist_verification.sh`; see
`docs/fmnist_testbed.md`.

## Expected runtimes (CPU only)

| what | computer | time |
|---|---|---|
| 2D, all of `run_all.sh` (786 seed runs) | Apple M1, 4 processes | 2 h 20 min |
| Fashion-MNIST, one generation (VAE training + evaluation) | Apple M1 or AMD Ryzen 7 (WSL2), 4 threads | 4.5 to 6 min |
| Fashion-MNIST, one seed (21 VAE fits) | same | 1 h 25 min to 2 h 25 min |
| Fashion-MNIST, one condition (5 seeds) | 2 to 3 processes × 4 threads | about 6 h |
| Fashion-MNIST, evaluation classifier | 8 threads | 6 min |
| figures and summary tables of both testbeds | Apple M1 | under 1 min |

Per-condition runtimes are in `docs/fmnist_testbed.md`.

## Paper figures

Numbered as in `paper_draft/main.tex`. The files in `paper_draft/figs/` are made by `scripts/make_paper_figures.py`,
which draws each figure with the same function and data as the per-experiment script, at the size it is printed with
readable fonts (Figures 6 and 9 are plain copies of the per-experiment figures). `python
scripts/make_paper_figures.py` regenerates all of them; no table is touched.

| figure | content | paper file (`paper_draft/figs/`) | per-experiment figure | made by |
|---|---|---|---|---|
| 1 | the 2D testbed | `2d_gmm2d_real_seed0.png` | `figures/gmm2d_real_seed0.png` | `plot_dataset.py --seed 0` |
| 2a | survival without prevention, 2D | `2d_no_prevention_fig_d_survival.png` | `figures_final/no_prevention/fig_d_survival.png` | `plot_no_prevention.py` |
| 2b | survival without prevention, Fashion-MNIST | `fm_fig_c_survival.png` | `figures/fmnist/fig_c_survival.png` | `plot_fmnist.py` |
| 3a | real-data injection, 2D | `2d_real_data_injection_fig_e_equilibrium_vs_x.png` | `figures_final/real_data_injection/fig_e_equilibrium_vs_x.png` | `plot_real_data_injection.py` |
| 3b | real-data injection, Fashion-MNIST | `fm_real_data_injection_fig_c_equilibrium_vs_x.png` | `figures/fmnist/real_data_injection/fig_c_equilibrium_vs_x.png` | `plot_fmnist_injection.py` |
| 4 | provenance filtering, 2D | `2d_exp2_provenance_fig_d_retention.png` | `figures_final/exp2_provenance/fig_d_retention.png` | `plot_strategies.py --experiment exp2` |
| 5 | quality filtering, 2D | `2d_exp4_quality_fig_d_quality_vs_rare.png` | `figures_final/exp4_quality/fig_d_quality_vs_rare.png` | `plot_strategies.py --experiment exp4` |
| 6 | quality filtering, Fashion-MNIST | `fm_quality_fig_f_samples.png` | `figures/fmnist/quality/fig_f_samples.png` | `plot_fmnist_quality.py` |
| 7 | multi-agent verification, 2D | `2d_exp5_verification_fig_c_acceptance.png` | `figures_final/exp5_verification/fig_c_acceptance.png` | `plot_strategies.py --experiment exp5` |
| 8 | multi-agent verification, Fashion-MNIST | `fm_verification_fig_c_acceptance.png` | `figures/fmnist/verification/fig_c_acceptance.png` | `plot_fmnist_verification.py` |
| 9 | retrieval anchoring, Fashion-MNIST | `fm_retrieval_fig_g_pairs.png` | `figures/fmnist/retrieval/fig_g_pairs.png` | `plot_fmnist_retrieval.py` |
| 10 | trade-offs: real data used against rare data kept, 2D | `2d_exp6_retrieval_fig_g_real_data.png` | `figures_final/exp6_retrieval/fig_g_real_data.png` | `plot_strategies.py --experiment exp6` |
| planned | cross-strategy figure, Fashion-MNIST (to be added; commented out in `main.tex`) | `fm_cross_fig_sq3_real_vs_rare.png` | `figures/fmnist/cross/fig_sq3_real_vs_rare.png` | `plot_fmnist_cross.py` |

`paper_draft/figs/fm_fig_a_samples.png` is not used by `main.tex`.

## Documentation

- `docs/experiments_2d.md`: the 2D testbed, the counting rule, reproducibility and the final rerun, the strategy
  interface, and Experiments 1 to 6 (settings, commands, results, runtimes).
- `docs/fmnist_testbed.md`: Testbed 2 (data, VAE, classifier, metrics) and every Experiment 7 strategy (settings,
  commands, results, runtimes), the combined table and the cross-strategy figure.
- Literature and hypotheses: `docs/real_data_injection_notes.md` and `docs/verification_notes.md` (2D),
  `docs/fmnist_*_notes.md` (one per Experiment 7 strategy).
- `docs/google_doc_updates.md`: the results as written up for the planning doc, newest first.
- `docs/final_vs_previous.md`: the final 2D rerun against the earlier runs (Mann-Whitney tests per condition).
- `docs/environment_final.txt`, `docs/environment.txt`: full environments of the final 2D rerun and of the earlier runs.
