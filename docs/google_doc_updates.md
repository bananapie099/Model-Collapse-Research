### Update 22 Oct 2026 — Experiment 6: retrieval anchoring (RAG-style memory bank)

**Status**

Done on the 2D testbed: 8 retrieval conditions and 5 baselines, 20 seeds each, 100 generations. Not yet run on MNIST.
(Experiment 5 is not run yet; the number is kept for it.)

**Goal**

Retrieval-augmented generation (RAG) systems keep a database of real documents and pull from it while generating. We
tested the same idea against model collapse: keep a fixed "memory bank" of real points saved once at the start, and
in every generation build part of the training data around points retrieved from the bank. No new real data is
collected after the first generation. Hypotheses:

- H1: picking bank points uniformly at random preserves rare clusters, because the bank has the true proportions.
- H2: retrieving the bank point nearest to a model sample ("query" retrieval) does not bring back a cluster the model
  has already forgotten, because the model no longer produces samples near it.
- H3: anchoring on a reused bank works about as well as reusing the same real points directly, and worse than adding
  fresh real data at the same share, especially for the 1% cluster when the bank is small.

**New symbols and terms**

- **RAG** (retrieval-augmented generation): a model that looks things up in a fixed database while generating. Here
  the "database" is the memory bank.
- **m** (bank size): how many of the original 1,000 real training points are kept in the bank (500 or 100). Needed to
  test whether a small bank still contains the rare clusters.
- **frac** (anchored fraction): the share of each generation's 1,000 training points that is built from bank points
  (10%, 25% or 100%); the rest are ordinary samples from the current model. Needed to compare with real-data injection
  at the same share.
- **s** (noise scale): every anchored point gets random noise added, of size s times the spread of the nearby model
  cluster (s = 0.5, or s = 0 for exact copies of bank points). Needed so the model is not trained on the same few
  points over and over; s = 0 tests whether the noise matters.
- **alpha** (pull towards the bank, query retrieval only): an anchored point lies a share alpha of the way from the
  model sample to its nearest bank point (alpha = 1: the bank point itself; alpha = 0.5: halfway). Needed to separate
  "which bank point is retrieved" from "how strongly the sample is replaced by it".
- **Sigma_k** (covariance of model component k): the shape and size of the current model's cluster k, the one the bank
  point belongs to according to the model. The noise is drawn with this shape, so it follows the cluster's spread.
- **Uniform vs query retrieval**: uniform picks bank points at random, each equally likely; query generates a model
  sample and retrieves the bank point closest to it.
- **Over-representation**: a cluster's share / true weight above 1 means the model produces it *more* often than
  reality does. This is a distortion, not better preservation: the target is 1.0. Figures B and C shade values above
  1.5.
- **Log deviation**: the median, over generations 51–100, of |log(share / true weight)|, then the median over seeds.
  It measures the distance from the true weight in either direction: 0 = exact, 0.69 = half or double the true
  weight, 6.91 = absent (a share of 0 is counted as 1/1000 of the true weight). Needed because the late share alone
  rewards over-representation.

**How the experiment was run**

Same testbed and settings as Experiments 1–4: 6 clusters (39/30/20/7/3/1%, rare = 7/3/1%), a 6-component Gaussian
mixture refitted every generation with 50 random starts, 1,000 training points per generation, 100 generations,
20 seeds, 3-std counting rule. The bank is drawn once per seed from the original training points and never changes;
the m = 100 bank is part of the m = 500 bank. Every random draw of the retrieval (which bank points, query samples,
noise) has its own random stream, so the model's own random numbers are the same as with no prevention.

Conditions: uniform with m = 500, frac 25% and s 0.5 (main condition); the same with frac 10%, with m = 100, and with
s = 0; uniform with m = 1,000 (the whole original training set) and s = 0; query with frac 100% and alpha 0.5 or 1,
and with frac 25% and alpha 0.5. Baselines: reusing the original real points directly (25% of each training set drawn
from the 1,000 original points, or only from the same 500 bank points as the uniform m = 500 conditions), 25% fresh
real data each generation, no prevention and fresh real data only. No prevention and fresh real data are the Experiment 4 runs, which a rerun of
two seeds reproduced exactly; 25% fresh real data was rerun, because the Experiment 3 run was made on another computer.

Real data used counts only new real points (never seen in the first generation). Retrieval and reuse use none; the
reused points are counted separately (the bank, or all 1,000 original points for direct reuse).

**Results**

"Late share": share / true weight averaged over generations 51–100 (1.0 = as common as in reality, above 1 =
over-represented), median over seeds. "Log deviation": see above (0 = exact). "Time extinct": share of generations in
which the cluster is below 0.1% of samples. Fresh real data reaches
log-likelihood −3.53, coverage 0.97, distance 0.64.

| Condition | 1%: late share | 1%: log deviation | 1%: time extinct | 1%: never extinct (of 20) | 3%: late share | 3%: log deviation | New real data | Reused real points | Final Wasserstein-2 | Final log-likelihood | Final coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 6.91 | 66% | 3 | 0.01 | 6.91 | 0 | 0 | 3.03 | −3.63 | 0.51 |
| Uniform, m 500, 25%, s 0.5 | 0.83 | 0.50 | 12% | 6 | 0.97 | 0.23 | 0 | 500 | 1.06 | −3.83 | 0.95 |
| Uniform, m 500, 10%, s 0.5 | 0.56 | 0.90 | 23% | 3 | 0.83 | 0.43 | 0 | 500 | 1.10 | −3.91 | 0.93 |
| Uniform, m 100, 25%, s 0.5 | 0.78 | 0.60 | 30% | 8 | 0.84 | 0.41 | 0 | 100 | 1.44 | −3.74 | 0.89 |
| Uniform, m 500, 25%, s 0 | 0.88 | 0.55 | 13% | 8 | 0.94 | 0.25 | 0 | 500 | 1.05 | −3.52 | 0.95 |
| Uniform, m 1,000, 25%, s 0 | 0.92 | 0.40 | 5% | 5 | 0.94 | 0.26 | 0 | 1,000 | 0.99 | −3.53 | 0.95 |
| Query, m 500, 100%, alpha 0.5 | 12.14 (over-represented) | 2.48 | 1% | 15 | 3.54 (over-represented) | 1.25 | 0 | 500 | 3.06 | −6.54 | 0.63 |
| Query, m 500, 100%, alpha 1 | 2.79 (over-represented) | 1.80 | 20% | 6 | 2.11 (over-represented) | 1.06 | 0 | 500 | 2.69 | −4.94 | 0.78 |
| Query, m 500, 25%, alpha 0.5 | 0.76 | 1.09 | 17% | 5 | 0.55 | 0.94 | 0 | 500 | 2.85 | −5.72 | 0.71 |
| Reuse real points 25% (all 1,000) | 1.02 | 0.39 | 4% | 6 | 0.96 | 0.22 | 0 | 1,000 | 0.89 | −3.49 | 0.96 |
| Reuse bank points 25% (the 500 of the bank) | 0.95 | 0.45 | 12% | 9 | 0.87 | 0.26 | 0 | 500 | 1.08 | −3.50 | 0.95 |
| Fresh real 25% | 1.01 | 0.34 | 3% | 2 | 0.98 | 0.20 | 25,000 | 0 | 0.87 | −3.53 | 0.96 |
| Fresh real every generation | 0.98 | 0.22 | 0% | 15 | 0.98 | 0.12 | 100,000 | 0 | 0.81 | −3.52 | 0.97 |

"Never extinct" is a weak measure here: with real data the 1% cluster often drops out for a generation and comes
back, so time extinct is the better comparison.

Fair comparison: anchoring and direct reuse with the same pool of real points (25% of each training set; uniform
anchoring here without noise, s = 0, except the main condition):

| Condition | Pool of real points | 1%: late share | 1%: time extinct | 3%: late share | 3%: time extinct | Final Wasserstein-2 | Final coverage |
|---|---|---|---|---|---|---|---|
| Uniform anchoring, s 0.5 (main condition) | 500 (bank) | 0.83 | 12% | 0.97 | 0% | 1.06 | 0.95 |
| Uniform anchoring, s 0 | 500 (bank) | 0.88 | 13% | 0.94 | 0% | 1.05 | 0.95 |
| Direct reuse | 500 (same bank) | 0.95 | 12% | 0.87 | 0% | 1.08 | 0.95 |
| Uniform anchoring, s 0 | 1,000 (all) | 0.92 | 5% | 0.94 | 0% | 0.99 | 0.95 |
| Direct reuse | 1,000 (all) | 1.02 | 4% | 0.96 | 0% | 0.89 | 0.96 |

With the same pool, anchoring and direct reuse do not differ beyond seed-to-seed noise (paired over the 20 seeds, no
difference in late share, time extinct or log deviation is significant). The pool size matters: going from 500 to
1,000 points lowers the 1% cluster's log deviation for both (0.55 → 0.40 for anchoring, 0.45 → 0.39 for reuse; paired
test p = 0.03 for each). The 3% cluster's late share looks lower for reuse of the 500 bank points (0.87) than for the
main uniform condition (0.97), but seed by seed the difference is small (median −0.01, reuse lower in 12 of 20 seeds)
and not significant (paired Wilcoxon test, p = 0.55).

Points of each rare cluster in the bank (per seed): m = 500: 2–10 points of the 1% cluster (median 4.5), 5–22 of the
3% cluster, 26–39 of the 7% cluster. m = 100: 0–3 points of the 1% cluster (none in 6 of 20 seeds), 0–8 of the 3%
cluster (none in 2 seeds).

What happens after the model loses the 1% cluster (generations in which it had less than 0.1% of the model's samples):

| Condition | Next training set contains a 1% bank point | Cluster back within 5 generations |
|---|---|---|
| Uniform, m 500, 25% | 78% | 86% |
| Uniform, m 500, 10% | 50% | 59% |
| Uniform, m 100, 25% | 4% | 5% |
| Query, m 500, 100%, alpha 1 | 38% | 45% |
| Query, m 500, 25%, alpha 0.5 | 12% | 50% |
| Reuse real points 25% | – | 77% |
| Fresh real 25% | – | 100% |

**Main findings**

- Uniform retrieval preserves rare data (H1 supported, with a caveat). With a bank of 500 and 25% anchoring, the 1%
  cluster keeps 0.83 of its weight (log deviation 0.50) and is absent 12% of the time (no prevention: 0.00 and 66%),
  and the 3% cluster is never lost. All of this without any new real data. At 10% anchoring the 1% cluster is weaker
  (0.56, absent 23%).
- Bank size matters through the bank's contents: with 100 points, 6 of 20 banks contain no 1% point at all. In those
  seeds the 1% cluster is absent 96% of the time and almost never comes back; in the other 14 seeds it is preserved
  (late share 0.96). A bank can only protect rare data that it contains. A bank of all 1,000 points is better than 500
  (1% cluster absent 5% instead of 13%).
- Query retrieval does not reliably revive forgotten clusters (H2 supported for revival): after the model loses the 1%
  cluster, only 12–38% of the next training sets contain a 1% bank point, against 78% with uniform retrieval. With
  100% query retrieval the rare clusters are instead strongly over-represented: the 1% cluster at 2.8–12 times its
  true weight and the 3% cluster at 2.1–3.5 times (log deviation 1.1–2.5, worse than any uniform condition). The reason
  is that isolated rare bank points are the nearest neighbour of many stray model samples. This is a distortion, not
  better preservation, and it comes with poor sample quality (log-likelihood −4.9 to −6.5, coverage 0.63–0.78,
  distance 2.7–3.1, as bad as no prevention).
- Anchoring works as well as reusing the same real points directly (H3, first part, supported once the pool is the
  same). The first comparison (bank of 500 vs reuse of all 1,000 points: 1% cluster 0.83 vs 1.02, absent 12% vs 4%)
  mixed two things; with the same 500 points the two are equal within noise, and with all 1,000 points as well (see
  the fair comparison above). The noise added to anchored points (s = 0.5 vs 0) makes no measurable difference for
  rare data; without noise the log-likelihood equals that of real data (−3.52).
- Fresh real data at 25% is better for the 1% cluster than anchoring on a bank of 500 (late share 1.01, log deviation
  0.34, absent 3%; distance 0.87), but costs 25,000 new real points (H3, second part, supported). Anchoring on all
  1,000 original points comes close (log deviation 0.40, absent 5%, distance 0.99) with no new real data.
- Compared with Experiments 3 and 4: uniform anchoring sits between 10% and 25% fresh real injection in rare-data
  preservation and quality, at the cost of no prevention in new real data. Quality filtering (Experiment 4) inflated
  log-likelihood while collapsing coverage; query retrieval does the opposite (log-likelihood below real data, because
  anchored points are pulled between model samples and bank points), and neither is a good quality trade-off.

**Answer for SQ2 / SQ3 so far**

- SQ2: a fixed bank of real points with uniform retrieval is the best strategy so far that uses no new real data,
  provided the bank contains the rare clusters; it is as good as reusing the same points directly, and a larger bank
  helps the rarest cluster. Query retrieval and quality filtering are not reliable; query retrieval over-represents
  rare clusters instead of preserving them.
- SQ3: uniform anchoring costs some quality relative to fresh real data (distance 0.99–1.06 vs 0.87, coverage 0.95 vs
  0.96) but none of the real-data cost. Query retrieval loses quality and distorts the rare clusters.

**Limitations and next steps**

- The rare-cluster count of the bank depends on chance at m = 100; a stratified bank (a fixed minimum per cluster)
  would separate the effect of bank size from the effect of missing clusters.
- Query retrieval with a distance limit (retrieve only bank points within a few standard deviations of the query)
  would remove the over-representation of isolated rare points.
- Only the 2D testbed. Next: repeat on MNIST, where retrieval would use an embedding space.

**Figures**

- Figure A: presence (share of seeds in which the 1% and 3% clusters are present in each generation) and survival.
- Figure B: median share / true weight of each rare cluster over generations; values above 1.5 (over-representation)
  are shaded. The 1% panel is cut at 2 so the uniform, reuse and fresh-data lines can be compared; the two query
  lines that go above it are marked with an arrow and their peak value (4.6 and 14.0).
- Figure C: share / true weight of the retrieved bank points and the anchored points per rare cluster over
  generations, uniform vs query retrieval; values above 1.5 are shaded.
- Figure D: final log-likelihood and coverage against the late share of the 1% and 3% clusters.
- Figure E: half-life, seeds never extinct and time extinct per rare cluster and condition.
- Figure F: distance to real data (Wasserstein-2) over generations, with the noise floors of fresh real data and of
  the 1,000 training points.
- Figure G: log deviation of the 1% cluster (0 = exact, lower = better; loss and over-representation both count as
  bad) against total real data used, with the Experiment 3 and 4 conditions and no prevention as a reference line.
  The earlier version with the late share is kept as fig_g_real_data_share.

---

### Update 22 Oct 2026 — Experiment 4: quality filtering

**Status**

Done on the 2D testbed: 10 conditions, 20 seeds each, 100 generations. Not yet run on MNIST.

**Goal**

Quality filtering ("cherry-picking", Alemohammad et al. 2024) is a common way to clean synthetic training data: the
model generates more samples than needed, each sample gets a quality score, and only the best ones are used for
training. Rare clusters lie in regions where the model gives low scores, so our hypothesis was that the filter removes
rare data first: rare data should disappear faster than with no prevention, and faster the stronger the filter. We
also asked whether a small share of fresh real data cancels the damage, and what happens to sample quality.

**How the experiment was run**

Same testbed and settings as Experiments 1–3: 6 clusters (39/30/20/7/3/1%, rare = 7/3/1%), a 6-component Gaussian
mixture refitted every generation with 50 random starts, 1,000 training points per generation, 100 generations,
20 seeds, and the 3-std counting rule. Each generation:

- the model generates 1,000 / keep candidates (e.g. 2,000 for keep 0.5),
- every candidate gets a score: its likelihood under the current model ("self" scorer), or under a fixed reference
  model fitted once on the original 1,000 real training points ("reference" scorer, like a quality model trained on
  real data),
- the next model trains on the 1,000 highest-scoring candidates.

Conditions: self scorer keeping 90%, 75%, 50% or 25% of the candidates; reference scorer keeping 75% or 50%; self
scorer keeping 50% plus 10% fresh real data (900 filtered model samples + 100 new real points); and three baselines
rerun with the new quality measurements: no prevention, fresh real data every generation, and 10% fresh real data
without a filter (Experiment 3's 10% setting). The extra candidates come from their own random stream, so the first
model is identical in every condition of a seed.

New quality measurements, on 2,000 model samples every 5 generations, compared to real test data:

- **true log-likelihood**: how likely the samples are under the real distribution (higher looks like "better quality"),
- **density** (Naeem et al. 2020): whether samples lie where real data lies; about 1 for a perfect model,
- **coverage** (Naeem et al. 2020): the share of real data that has a model sample nearby (diversity); 0.97 for
  fresh real data,
- **total variance**: how spread out the samples are (25.0 for real data).

Rare-data metrics as before. "Time extinct": share of generations in which the cluster is below 0.1%. "Late share":
share / true weight averaged over generations 51–100 (1.0 = fully preserved), median over seeds. "Equilibrium share"
(Experiment 3): share / true weight averaged over the last 10 generations, mean ± std over seeds.

**Results**

1% cluster, per condition (fresh real data reaches −3.53 log-likelihood, density 1.00, coverage 0.97, distance 0.64):

| Condition | Never extinct (of 20) | Time extinct | Late share | Equilibrium share | Real data used | Final Wasserstein-2 | Final true log-likelihood | Final density | Final coverage |
|---|---|---|---|---|---|---|---|---|---|
| No prevention | 3 | 66% | 0.00 | 0.41 ± 1.14 | 1,000 | 3.03 ± 0.71 | −3.63 | 0.97 | 0.51 |
| Quality, self, keep 90% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.81 ± 0.58 | −2.46 | 1.07 | 0.003 |
| Quality, self, keep 75% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.88 ± 0.40 | −2.49 | 1.14 | 0.003 |
| Quality, self, keep 50% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.77 ± 0.37 | −2.30 | 0.92 | 0.003 |
| Quality, self, keep 25% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.56 ± 0.21 | −2.22 | 1.00 | 0.003 |
| Quality, reference, keep 75% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.61 ± 0.08 | −2.09 | 1.00 | 0.003 |
| Quality, reference, keep 50% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.61 ± 0.07 | −2.09 | 0.96 | 0.003 |
| Quality, self, keep 50% + 10% real | 0 | 69% | 0.07 | 0.07 ± 0.03 | 11,000 | 6.23 ± 0.20 | −2.35 | 0.95 | 0.34 |
| 10% real, no filter | 0 | 13% | 0.76 | 0.65 ± 0.41 | 11,000 | 1.10 ± 0.28 | −3.56 | 0.99 | 0.95 |
| Fresh real data | 15 | 0% | 0.98 | 0.94 ± 0.10 | 101,000 | 0.81 ± 0.27 | −3.52 | 1.00 | 0.97 |

With every quality filter, the 1% cluster is gone after the first filtered generation in all 20 seeds. The 3% cluster
goes extinct at a median generation of 1–4 for every filter except "self, keep 90%" (38). The 7% cluster lasts longer
only with the mildest filters (median extinction 46 at keep 90%, 17 at keep 75%) or with 10% real data (11 of 20
seeds keep it); with every other filter it is gone by generation 2. Without prevention,
the 1% cluster goes extinct at a median generation of 26.

Share of candidates the filter keeps, per true cluster (averaged over the generations in which the cluster still had
candidates; "off" = points far from every cluster):

| Filter | 39% | 30% | 20% | 7% | 3% | 1% | off |
|---|---|---|---|---|---|---|---|
| Self, keep 90% | 0.86 | 0.88 | 0.84 | 0.85 | 0.74 | 0.05 | 0.00 |
| Self, keep 75% | 0.71 | 0.70 | 0.67 | 0.54 | 0.00 | 0.00 | 0.00 |
| Self, keep 50% | 0.49 | 0.45 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| Self, keep 25% | 0.25 | 0.21 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| Reference, keep 75% | 0.76 | 0.57 | 0.43 | 0.12 | 0.00 | 0.00 | 0.00 |
| Reference, keep 50% | 0.51 | 0.31 | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 |
| Self, keep 50% + 10% real | 0.35 | 0.17 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |

**Main findings**

- Quality filtering destroys rare data almost immediately. Even the mildest filter (dropping the worst 10%) removes
  95% of the 1% cluster's samples, so the cluster dies after one generation instead of a median of 26 generations
  without prevention. The filter removes rare clusters in order of rarity, as predicted.
- A stronger filter removes rarer data at once and then also typical data. It ends in total collapse: the model shrinks
  to almost a single point. Spread (total variance) reaches zero by generation 10 (keep 25%), 20 (keep 50%), 50
  (keep 75%) and 100 (keep 90%), and coverage drops from 0.97 to 0.003. At the end, the model sits on a single cluster:
  a typical one in almost every seed, the 7% cluster in 3 of the 80 self-scorer runs.
- The reference scorer is even faster than the self scorer: it always pulls the model to the most likely point of the
  real distribution (the centre of the 39% cluster, in all 20 seeds), and collapses within about 5–10 generations even
  when keeping 75%. A fixed quality model does not protect rare data; it judges rare data as low quality.
- 10% fresh real data does not cancel the damage. With the filter, rare clusters stay at about 0.07–0.10 of their true
  weight, which is what the 100 real points alone supply: the filter discards the rare samples the model learns from
  them. Coverage settles at 0.34 and the distance to real data at 6.2. The same 10% of real data without a filter keeps
  the 1% cluster at 0.76 and coverage at 0.95.
- Usual quality measures improve while the distribution collapses. True log-likelihood rises from −3.53 to between
  −2.5 and −2.1 (samples sit on cluster centres), and density stays near 1. Only coverage, total variance and the
  Wasserstein distance (6.6–6.9, more than twice no prevention) show the collapse.

**Answer for SQ2 / SQ3 so far**

- SQ2 (which strategy preserves rare data best): quality filtering is the worst strategy tested so far, worse than
  no prevention. Strategies that let a steady stream of real data through (fresh real data, real-data injection,
  provenance filtering) preserve rare data; filtering by likelihood removes it.
- SQ3 (trade-off with quality): quality filtering trades diversity for sample-level "quality". Likelihood and density
  look as good as or better than real data, but the model loses all rare data and almost all diversity. A quality
  measure based on likelihood or density alone would rate the collapsed model as the best one; coverage, spread or a
  distance to real data is needed to see the loss.

**Limitations and next steps**

- The scores are exact log-likelihoods of a Gaussian mixture, a hard cut at a fixed share. Real quality filters
  (classifiers, reward models) are less directly tied to likelihood. Next: a softer filter (keep each sample with a
  probability that grows with its score) and a filter that keeps a fixed share per cluster, to see whether any
  version avoids the collapse.
- Combinations with more real data (25%, 50%) are still to be run, to find how much real data a filter needs to stay
  stable.
- Only the 2D testbed. Next: repeat on MNIST, where a classifier-based quality score is more realistic.
- The no-prevention baseline was rerun for this experiment. It agrees with Experiment 1 statistically (1% cluster
  extinct in 17 vs 18 of 20 seeds, median generation 26 vs 20, final distance 3.03 vs 2.87) but not exactly, because
  results differ in the last digits between computing environments.
- The same holds for 10% real data without a filter, compared with Experiment 3's 10% run (made on another computer). No
  seed gives identical numbers; the runs drift apart from the first generations on. Over the 20 seeds they agree: the
  1% cluster's late share is 0.76 here vs 0.56 in Experiment 3 (medians), its equilibrium share 0.62 vs 0.81, its time
  extinct 11% vs 15%, and it is extinct at the end in 4 seeds in both runs; the 3% cluster's late share is 0.83 vs 0.88
  and it never goes extinct; the final distance is 1.13 vs 0.92. None of these differences is statistically
  significant. Conclusion: results agree between computers in distribution, not seed by seed.

**Figures**

- Figure A: survival of the 1% and 3% clusters (share of seeds in which the cluster has not yet gone extinct), one
  line per condition, and presence (share of seeds in which the cluster is present in that generation; with real data
  a cluster can disappear and come back). The six filter-only curves overlap: they fall at generation 1.
- Figure B: median share / true weight of each rare cluster over generations.
- Figure C: share of candidates the filter keeps, per true cluster.
- Figure D: quality (true log-likelihood; coverage) against rare-data preservation (late share of the 1% and 3%
  clusters), with the value of real data.
- Figure E: coverage and density over generations.
- Figure F: distance to real data (Wasserstein-2) over generations, with the fresh-data floor.

---

### Update 17 Oct 2026 — Experiment 2: provenance filtering

**What was done**

We tested data provenance filtering on the 2D testbed (6 clusters, 39/30/20/7/3/1%, rare = 7/3/1%). Each generation
the model sees a "web" of 3,000 points: half fresh real data, half samples from the current model. A detector labels
every point real or AI-made, and the next model trains on 1,000 points drawn from those judged real. We compared:

- simulated detectors that are right with a fixed probability everywhere: 50% (no information, i.e. plain web
  mixing), 80%, 95% and 100% (perfect provenance),
- a biased simulated detector: 95% right overall, but real points in the rarest 10% of the data are wrongly removed
  three times as often (12.5% instead of 4.2%),
- a trained detector: a small neural network retrained every generation on 1,000 extra real points and 1,000 model
  samples, labelling a point real if it thinks the chance is above 50%,
- baselines: no prevention, fresh real data every generation, and mixing in 95% fresh real data (the real share the
  95% detector delivers, so both use the same amount of real data).

20 seeds, 100 generations, 1,000 points per generation. Everything else as in Experiment 1 (50 random starts, 3-std
counting rule, share divided by the true weight). The no-prevention numbers are the Experiment 1 run, which has the
exact same settings.

**Results**

Extinction: median generation (seeds that never went extinct out of 20). "Time extinct": share of generations in
which the cluster was below 0.1%. "Late share": share / true weight averaged over generations 51–100 (1.0 = fully
preserved). Real data used: real points in training sets over the whole run; the trained detector needs another
100,000 real points to train the detector.

| Condition | 3% cluster: extinction (never extinct) | 1% cluster: extinction (never extinct) | 1% cluster: time extinct | 1% cluster: late share | Real data used | Final Wasserstein-2 |
|---|---|---|---|---|---|---|
| No prevention | 59 (6 of 20) | 20 (2 of 20) | 61% | 0.01 | 1,000 | 2.87 ± 1.09 |
| Detector 50% (plain mixing) | never (20 of 20) | never (11 of 20) | 1% | 0.95 | 51,000 | 0.75 ± 0.25 |
| Detector 80% | never (20 of 20) | never (15 of 20) | 0% | 1.00 | 81,000 | 0.76 ± 0.19 |
| Detector 95% | never (20 of 20) | never (15 of 20) | 0% | 0.97 | 96,000 | 0.75 ± 0.22 |
| Detector 100% | never (20 of 20) | never (14 of 20) | 0% | 0.99 | 101,000 | 0.73 ± 0.22 |
| Biased detector 95% | never (20 of 20) | never (11 of 20) | 1% | 0.91 | 96,000 | 0.72 ± 0.22 |
| Trained detector | 2.5 (0 of 20) | 1.5 (0 of 20) | 28% | 1.26 (swings between 0 and about 2) | 76,000 + 100,000 | 4.69 ± 0.58 |
| Real injection 95% | never (20 of 20) | never (10 of 20) | 1% | 0.98 | 96,000 | 0.75 ± 0.26 |
| Fresh real data | never (20 of 20) | never (15 of 20) | 0% | 0.98 | 101,000 | 0.82 ± 0.29 |

The fresh noise floor is 0.64. With fresh real data in every generation, a cluster can drop to zero for a single
generation (one fit misses it) and come back the next. That is why even the upper bound shows "extinctions" of the 1%
cluster in 5 of 20 seeds, and why "time extinct" and "late share" are the better comparison here.

**Does the detector remove rare real data? (key hypothesis)**

Share of real points the detector keeps, by cluster (averaged over all generations and seeds):

| Detector | 39% | 30% | 20% | 7% | 3% | 1% | AI-made points removed |
|---|---|---|---|---|---|---|---|
| 50% | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| 80% | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| 95% | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |
| 100% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Biased 95% | 0.95 | 0.95 | 0.95 | 0.94 | 0.91 | 0.87 | 0.95 |
| Trained | 0.50 | 0.50 | 0.50 | 0.51 | 0.52 | 0.53 | 0.955 |

- The trained detector does **not** remove rare real data more often. On average it keeps slightly more of it (53% of
  the 1% cluster vs 50% of the typical clusters), because the model under-produces rare clusters, so real points there
  look clearly real.
- But the trained detector is harmful anyway. It keeps a whole region when the model under-produces it and throws the
  whole region away (real data included) when the model over-produces it. Clusters therefore swing between gone and
  doubled from one generation to the next. All rare clusters hit zero within a few generations and spend about a
  quarter of the time there, and the distance to the real data ends worse than with no prevention at all.
- A detector that is biased against rare real data does hurt rare data, even at 95% accuracy: the 1% cluster keeps
  0.91 of its weight instead of 0.97, and never goes extinct in 11 seeds instead of 15.

Main findings:
- Any filter that lets a steady stream of real data through prevents collapse. Even a useless detector (50%, plain
  mixing) keeps the 1% cluster at 0.95 of its true weight, against 0.01 with no prevention.
- At the same amount of real data, a 95% detector, mixing in 95% real data and fresh real data perform the same. In
  this setup the value of provenance filtering is simply the real data it lets through.
- Detector accuracy matters little here because half of the web is real. It matters for rare data when the detector's
  errors fall on rare real points (biased detector).
- A real-vs-AI classifier with a hard yes/no rule makes training unstable and destroys rare data. How a detector
  decides matters more than how accurate it is on average.

Runtime: about 2.8 hours of computing in total, 43 minutes on 4 parallel processes.

**Still to do**

- Repeat with less real data on the web (e.g. 10–20% real), where detector quality should matter much more.
- Try a trained detector that keeps each point with its estimated chance of being real, instead of a hard yes/no cut,
  to see whether the swings disappear.
- Compare with the other strategies (quality filtering, verification) at the same real-data budget, and repeat on MNIST.

---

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
