### Update 17 Oct 2026 — Experiment 1 fixes

**What was updated**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Testbed 1, real data | 5 clusters, 40/30/20/7/3% | 6 clusters on a circle (radius 5, variance 0.5), 39/30/20/7/3/1%. Rare and typical clusters alternate around the circle. 1,000 training and 10,000 test points per seed. | The doc was out of date; the code already had an extra 1% cluster. |
| Testbed 1, rare vs typical | 7% and 3% | 7%, 3% and 1% | Same as above. |
| Testbed 1, model | GaussianMixture, K = 5 | GaussianMixture, K = 6, full covariance, n_init = 10, the same in every generation | K must match the number of clusters. With 1 random start, the first model found the 1% cluster in only 8 of 20 seeds, so part of its loss happened before any recursion. With 10 starts: 14 of 20. |
| Testbed 1, seeds | 5 | 20 | Rare shares behave like a random walk. With 5 seeds the 7% half-life rested on 3 seeds. |
| Testbed 1, runtime | Seconds | About 1.5 min per seed (68–134 s). 20 seeds take about 31 min in one process, or 8 min split over 4 parallel processes. | Measured on the new run. Most of the time is the exact Wasserstein distance. |
| Extra for SQ1 | 1% instead of 5% | 2D: rarest cluster 1% vs 0.5%. MNIST: rare digit 5% vs 1%. | The old sentence only fitted MNIST. |
| Strategy 1 and ★ | "Fresh real samples", not defined | Fresh real data is newly drawn from the true mixture each generation. Optional variant: reuse the original training data instead. | The code reused the same 1,000 training points, which is a different strategy. |
| Metrics, counting | Not defined | A point counts for a cluster only if it lies within 3 standard deviations of that cluster's true centre. All other points are off-distribution, and their share is reported separately. | Points far from every cluster were counted as rare data, so dead clusters looked alive. Even a perfect model has about 1.1% off-distribution points. |
| Metrics, SQ1 | Normalised to generation 0 | Share divided by the true weight (1.0 = perfectly preserved). Half-life: first generation where share / true weight is 0.5 or less. Extinction: first generation where the share is below 0.001 (fewer than 10 of 10,000 evaluation samples). Runs that never get there are censored ("> 100"), and the number of censored seeds is reported. | Normalising to the generation-0 model hid any loss at generation 0. |
| Metrics, noise floor | Real-train vs real-test | Two floors: train floor (1,000 training points vs test) and fresh floor (2,000 new real points vs test). The fresh floor is the fair baseline. | Only the fresh floor has the same sample sizes as the model curve. |
| Metrics, supporting | Wasserstein distance | Exact Wasserstein-2 distance between 2,000 model samples and a fixed set of 2,000 test points | States exactly what is computed. |
| Figures rule | All line plots mean ± std | Rare shares: one thin line per seed plus the median, and survival curves (fraction of seeds in which each cluster is not yet extinct). Mean ± std only for smooth metrics such as the Wasserstein distance. Every figure states n per generation and the number of seeds. | Averaging random walks gave a curve that matched no real run. |
| SQ3 wording | "uncommon data" | "rare data" | Same term everywhere. |

**New results**

No prevention, n = 1,000 per generation, G = 100. Old: 5 seeds with the old settings. New: 20 seeds with all fixes.
Values are the median over seeds, then the mean over seeds that reached the threshold, then the number of censored
seeds. Old extinction was recomputed from the old run with the new threshold but the old counting rule.

| | 7% cluster | 3% cluster | 1% cluster |
|---|---|---|---|
| Half-life, old | 81 (43.7; 2 of 5 censored) | 24 (25.4; 0 of 5) | 4 (3.6; 0 of 5) |
| Half-life, new | 27 (32.9; 2 of 20 censored) | 27.5 (25.1; 4 of 20) | 3 (5.5; 0 of 20) |
| Extinction, old | > 100 (never extinct in 5 of 5) | 33 (35.5; 1 of 5 censored) | 2 (2.8; 0 of 5) |
| Extinction, new | > 100 (69.9; 13 of 20 censored) | 72 (52.8; 7 of 20) | 6 (13.8; 0 of 20) |
| Final Wasserstein-2, mean ± std | old 3.02 ± 1.01, new 2.85 ± 0.96 | fresh noise floor 0.61 (old) / 0.64 (new) | |

Rarer variant (rarest cluster 0.5% instead of 1%, other weights rescaled), 20 seeds, same settings:

| | 7% cluster | 3% cluster | 0.5% cluster |
|---|---|---|---|
| Half-life | 43.5 (31.7; 6 of 20 censored) | 15.5 (12.7; 5 of 20) | 1 (2.1; 0 of 20) |
| Extinction | > 100 (73.2; 14 of 20 censored) | > 100 (26.8; 10 of 20) | 1 (6.2; 0 of 20) |
| Final Wasserstein-2, mean ± std | 2.85 ± 0.72 | | |

The 0.5% cluster is gone by generation 1 in most seeds (1% cluster: generation 6). Much of this is the first fit: with
about 5 training points, the first model finds the 0.5% cluster in only 9 of 20 seeds even with 10 random starts
(2 of 20 with 1 start). So for the 0.5% variant, the result says as much about fitting as about recursion.

Generation-0 coverage (the first model has a component within 3 std of every true cluster), seeds 0–19:
8 of 20 with 1 random start, 14 of 20 with 10 random starts. Every miss is the 1% cluster.

What the numbers say:
- The 1% cluster dies in every seed, usually within the first 10 generations (median generation 6).
- The 3% cluster dies in 13 of 20 seeds. The 7% cluster loses half its share by about generation 27 and dies in 7 of 20 seeds.
- Typical clusters stay close to their true weight, though one 30% cluster died at generation 98 in one seed.
- With the old counting rule the 7% cluster never died and the old half-life (81) was much too optimistic.

**Still to do**

- Run the prevention strategies (fresh real data, real-data injection with new and reused data) with 20 seeds and compare them with no prevention.
- Decide whether to raise the number of random starts (50 starts find the 1% cluster in 19 of 20 seeds, at about 5 times the cost).
- Repeat the setup on MNIST with the same metrics and figure rules.
