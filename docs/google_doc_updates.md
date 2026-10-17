### Update 17 Oct 2026 — Experiment 1 fixes

**What was updated**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Testbed 1, real data | 5 clusters, 40/30/20/7/3% | 6 clusters on a circle (radius 5, variance 0.5), 39/30/20/7/3/1%. Rare and typical clusters alternate around the circle. 1,000 training and 10,000 test points per seed. | The doc was out of date; the code already had an extra 1% cluster. |
| Testbed 1, rare vs typical | 7% and 3% | 7%, 3% and 1% | Same as above. |
| Testbed 1, model | GaussianMixture, K = 5 | GaussianMixture, K = 6, full covariance, n_init = 50, the same in every generation | K must match the number of clusters. With few random starts the first model often missed the rarest cluster, so part of its loss happened before any recursion. The first model finds every cluster in 8, 14 and 19 of 20 seeds with 1, 10 and 50 starts. |
| Testbed 1, seeds | 5 | 20 | Rare shares behave like a random walk. With 5 seeds the 7% half-life rested on 3 seeds. |
| Testbed 1, runtime | Seconds | About 2 min per seed (97–148 s). 20 seeds take about 40 min in one process, or about 10 min split over 4 parallel processes. | Measured on the new runs. Most of the time is the exact Wasserstein distance and the 50 random starts. |
| Extra for SQ1 | 1% instead of 5% | 2D: rarest cluster 1% vs 0.5%. MNIST: rare digit 5% vs 1%. | The old sentence only fitted MNIST. |
| Strategy 1 and ★ | "Fresh real samples", not defined | Fresh real data is newly drawn from the true mixture each generation. Optional variant: reuse the original training data instead. | The code reused the same 1,000 training points, which is a different strategy. |
| Metrics, counting | Not defined | A point counts for a cluster only if it lies within 3 standard deviations of that cluster's true centre. All other points are off-distribution, and their share is reported separately. | Points far from every cluster were counted as rare data, so dead clusters looked alive. Even a perfect model has about 1.1% off-distribution points. |
| Metrics, SQ1 | Normalised to generation 0 | Share divided by the true weight (1.0 = perfectly preserved). Half-life: first generation where share / true weight is 0.5 or less. Extinction: first generation where the share is below 0.001 (fewer than 10 of 10,000 evaluation samples). Runs that never get there are censored ("> 100"), and the number of censored seeds is reported. | Normalising to the generation-0 model hid any loss at generation 0. |
| Metrics, noise floor | Real-train vs real-test | Two floors: train floor (1,000 training points vs test) and fresh floor (2,000 new real points vs test). The fresh floor is the fair baseline. | Only the fresh floor has the same sample sizes as the model curve. |
| Metrics, supporting | Wasserstein distance | Exact Wasserstein-2 distance between 2,000 model samples and a fixed set of 2,000 test points | States exactly what is computed. |
| Figures rule | All line plots mean ± std | Rare shares: one thin line per seed plus the median, and survival curves (fraction of seeds in which each cluster is not yet extinct). Mean ± std only for smooth metrics such as the Wasserstein distance. Every figure states n per generation and the number of seeds. | Averaging random walks gave a curve that matched no real run. |
| SQ3 wording | "uncommon data" | "rare data" | Same term everywhere. |

**New results**

No prevention, n = 1,000 per generation, G = 100. Each cell gives the median over seeds, then the mean over seeds
that reached the threshold, then the number of censored seeds (never reached it). "First run" is the old run with 5
seeds and the old settings; its extinction was recomputed with the new threshold but the old counting rule.
"10 starts" is the 20-seed run with all fixes but n_init = 10. "50 starts" is the current run.

Default setting (rarest cluster 1%):

| | 7% cluster | 3% cluster | 1% cluster |
|---|---|---|---|
| Half-life, first run (5 seeds) | 81 (43.7; 2 of 5) | 24 (25.4; 0 of 5) | 4 (3.6; 0 of 5) |
| Half-life, 10 starts | 27 (32.9; 2 of 20) | 27.5 (25.1; 4 of 20) | 3 (5.5; 0 of 20) |
| Half-life, 50 starts | 62 (34.2; 7 of 20) | 11.5 (12.9; 3 of 20) | 5.5 (12.8; 1 of 20) |
| Extinction, first run (5 seeds) | > 100 (–; 5 of 5) | 33 (35.5; 1 of 5) | 2 (2.8; 0 of 5) |
| Extinction, 10 starts | > 100 (69.9; 13 of 20) | 72 (52.8; 7 of 20) | 6 (13.8; 0 of 20) |
| Extinction, 50 starts | > 100 (72.9; 12 of 20) | 59 (44.2; 6 of 20) | 20 (28.1; 2 of 20) |

Final Wasserstein-2 at generation 100 (mean ± std): first run 3.02 ± 1.01, 10 starts 2.85 ± 0.96, 50 starts
2.87 ± 1.09. Fresh noise floor: 0.64.

Rarer setting (rarest cluster 0.5%, other weights rescaled):

| | 7% cluster | 3% cluster | 0.5% cluster |
|---|---|---|---|
| Half-life, 10 starts | 43.5 (31.7; 6 of 20) | 15.5 (12.7; 5 of 20) | 1 (2.1; 0 of 20) |
| Half-life, 50 starts | 63.5 (34.8; 8 of 20) | 38.5 (29.5; 7 of 20) | 2.5 (4.1; 1 of 20) |
| Extinction, 10 starts | > 100 (73.2; 14 of 20) | > 100 (26.8; 10 of 20) | 1 (6.2; 0 of 20) |
| Extinction, 50 starts | > 100 (56.3; 17 of 20) | 71 (38.8; 9 of 20) | 3 (4.7; 3 of 20) |

Final Wasserstein-2 (mean ± std): 10 starts 2.85 ± 0.72, 50 starts 3.20 ± 0.90.

Generation-0 coverage (the first model has a component within 3 std of every true cluster), seeds 0–19. Every miss
is the rarest cluster.

| Random starts | 1 | 10 | 50 |
|---|---|---|---|
| Rarest cluster 1% | 8 of 20 | 14 of 20 | 19 of 20 |
| Rarest cluster 0.5% | 2 of 20 | 9 of 20 | 15 of 20 |

What the numbers say:
- The rarest cluster is lost first in every setting. With 50 starts the 1% cluster dies in 18 of 20 seeds (median generation 20) and the 0.5% cluster in 17 of 20 (median generation 3).
- More random starts mainly change the rarest cluster: with 10 starts the 1% cluster died by generation 6 (median) and in every seed, partly because the first model had already missed it.
- The 3% cluster dies in 14 of 20 seeds and the 7% cluster in 8 of 20. Their half-lives move a lot between runs (for example 27 vs 62 for the 7% cluster), which shows how noisy these random walks are, even with 20 seeds.
- Typical clusters stay close to their true weight and never die with 50 starts.
- The 0.5% cluster is still missed by the first model in 5 of 20 seeds, so in the rarer setting part of the loss is fitting, not recursion.

**Still to do**

- Run the prevention strategies (fresh real data, real-data injection with new and reused data) with 20 seeds and compare them with no prevention.
- Decide whether 20 seeds are enough for the 7% and 3% clusters, whose half-lives vary a lot between runs, or report survival curves as the main result.
- Repeat the setup on MNIST with the same metrics and figure rules.
