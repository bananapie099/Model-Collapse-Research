# Multi-agent verification: relation to the literature

Our strategy (`multi_agent_verification` in `src/strategies.py`, run as Experiment 5): every generation the current
model generates candidates, and K verifiers each accept or reject every candidate. A verifier is a 6-component
Gaussian mixture (same settings as the main model). It accepts a candidate if the candidate's log-likelihood under it
is at least tau, the q quantile of the log-likelihoods of the verifier's own training points (q = 0.05 in the main
setting, so a verifier accepts about 95% of data that looks like its own training data). An agreement rule turns
the K votes into one decision: **all** (unanimous), **majority** (more than K/2) or **any** (at least one). Candidates
are drawn in batches until n = 1,000 are accepted (at most 50·n candidates). Verifiers are either **fixed** (trained
once per seed on K disjoint parts of the 1,000 original real training points, never changed) or **peer** (retrained
every generation on bootstrap resamples of n samples from the current model). Page numbers below are the printed
page numbers of the PDFs in `papers/`; for papers not in `papers/`, section numbers refer to the arXiv version named.

"Multi-agent" here means a committee: the verifiers vote independently and never see each other's votes. There is
no debate or exchange between them, unlike multi-agent debate in language models (Du et al. below).

## Feng et al. (2025), *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification* (ICLR 2025)

Not in `papers/`; read on arXiv (2406.07515v2). Feng et al. study synthetic **labels**: inputs x come from the real
distribution, a generator assigns labels y′, and a verifier ("pruner") keeps or removes each pair. In the theory
(Sec. 4.1–4.2) the data is a binary Gaussian mixture and the pruner is a linear classifier that keeps a sample if its
decision agrees with the synthetic label (Eq. 5), a hard yes/no selection. Theorem 4.2 (Sec. 4.3) shows a sharp phase
transition at the breakdown point p* = 1/(1 + ψ/φ), where φ is the chance of keeping a correctly labelled sample and
ψ the chance of keeping a wrong one: below p* the model trained on the selected data reaches 100% accuracy (in the
infinite-sample limit), above it 0%. In the experiments (Sec. 6) an oracle verifier nearly doubles the accuracy of a
transformer predicting matrix eigenvalues, while Llama-3 as verifier for news summaries does no better than random
selection. Sec. 7 notes that selection is the only form of curation they study.

What it implies for us: what matters is whether a verifier keeps good samples more often than bad ones. Feng et al.
use one verifier and measure accuracy; they do not look at rare data. In our setting the "good" samples include
realistic points of rare clusters, and those are exactly the samples a likelihood verifier keeps least often, so a
verifier can have a good overall accept/reject ratio and still remove rare data.

## Alemohammad et al. (2024), *Self-Consuming Generative Models Go MAD* (ICLR 2024)

Sec. 2 (p. 4) defines **sampling bias**: practitioners favour high-quality samples "through manual curation
(cherry-picking)" or by sampling closer to the modes, controlled by a parameter λ (λ = 1 is unbiased). Sec. 1 (p. 3)
and Sec. 3 (pp. 5–6, Figs. 4–6) show that in a fully synthetic loop, unbiased sampling loses both quality and
diversity, while biased sampling keeps quality "at the expense of diversity", which then degrades even faster. In the
fresh data loop (Sec. 5, pp. 8–9, Fig. 10) a stronger bias also lowers how much synthetic data can be mixed in
before the model degrades. Verification by likelihood is a form of sampling bias: it keeps samples in likely regions.
Prediction for us: diversity, and rare clusters in particular, should be lost faster than with no prevention. This
was already the case for quality filtering in Experiment 4.

## Yi, Liu, Cheng and Xu (2026), *Escaping Model Collapse via Synthetic Data Verification: Near-term Improvements and Long-term Convergence* (ICLR 2026)

arXiv 2510.16657 (v3). The verifier knows a ball around a center θc (fixed, with fixed radius r) and gives yes/no
feedback per sample (Sec. 2, Eq. 1). Theorem 3.1 (Sec. 3.2) shows a short-term improvement over training without
verification; Theorem 4.1 (Sec. 4) shows that repeated verified retraining converges to the verifier's "knowledge
center" θc, not to the truth, so a biased verifier eventually stops the improvement. In the MNIST experiment
(Sec. 5.2), a discriminator verifier keeps the top 10% of samples per digit; the authors condition on the digit
because otherwise "easily generated digits would dominate the retained synthetic data", and they attribute the
remaining gap to the verifier "disproportionately rejecting harder-to-generate modes". What it implies for us: fixed
verifiers should pull the model towards what the verifiers consider likely, which in our mixture means the typical
clusters, and hard (rare) modes should be rejected more often.

## Ferbach, Bertrand, Bose and Gidel (2024), *Self-Consuming Generative Models with Curated Data Provably Optimize Human Preferences* (NeurIPS 2024)

arXiv 2407.09499. Curation picks samples by a reward r(x) with a generalised Bradley–Terry rule (Sec. 2, Eqs. 1–2).
Theorem 2.1: retraining only on curated samples converges to the highest-reward level set of the initial model, so
the model "will lose diversity and collapse to the highest reward samples". Theorem 2.4: if a share of real data is
kept every generation, the drift from the real distribution is bounded. Sec. 4: on a Gaussian mixture, curated-only
training collapses to one mode, and on CIFAR-10 class proportions become more and more unequal, i.e. the curation
amplifies the biases of the reward model. With likelihood as the "reward", this predicts that mass flows to the
densest clusters, and that fresh real data limits but does not undo the drift.

## Qiao et al. (2026), *When Sample Selection Bias Precipitates Model Collapse* (ICML 2026)

arXiv 2606.13732 (v2). This is the closest setting to our fixed verifiers. The real data is split across K = 10
parties ("silos"), with IID or skewed (Dirichlet) splits, and each party selects synthetic data using only its own
fragment as reference (Sec. 4, Sec. 6). Theorem 1 (Sec. 3.1): repeated top-α selection makes the covariance of a
Gaussian model go to 0 almost surely; Theorem 2: its trace decays as a power law. Sec. 3.3 and Sec. 7 argue that
selection bias is "an intrinsic consequence of fragmented access to the global distribution": rare modes missing from
a silo's reference are filtered out. Sec. 6 reports that local selection methods "lag behind Random in non-IID
scenarios". Their fix builds a shared reference across silos (Wasserstein barycenter, Sec. 4.4). They do **not**
compare agreement rules (union, intersection, voting). What it implies for us: a fixed verifier whose subset has few
or no points of the 1% cluster rejects that cluster, and the agreement rule decides whether one such verifier is
enough to remove it.

## Shumailov et al. (2024), *AI models collapse when trained on recursively generated data* (Nature)

Abstract and Fig. 1 (p. 755): in recursive training "tails of the original content distribution disappear", first
the low-probability events. Our rare clusters are such tails, and a likelihood threshold removes them directly
instead of waiting for sampling noise to do so.

## Dohmatob, Feng, Yang, Charton and Kempe (2024), *A Tale of Tails: Model Collapse as a Change of Scaling Laws* (ICML 2024)

arXiv 2402.07043. Theorem 2.1 models synthetic data as the real distribution with its tail cut at a finite rank; once
the tail is cut, more synthetic data stops helping. A likelihood threshold is exactly a tail cut.

## Wyllie, Shumailov and Papernot (2024), *Fairness Feedback Loops: Training on Synthetic Data Amplifies Bias* (FAccT 2024)

arXiv 2403.07857, abstract: model-induced distribution shifts lose minoritized-group representation over generations,
even from an initially unbiased dataset. Their remedy ("algorithmic reparation") curates training batches to be
representative of each group. Our verification is not stratified by cluster, so it should lose minorities in the
same way.

## Drayson, Yilmaz and Lampos (2025), *Machine-generated text detection prevents language model collapse* (EMNLP 2025)

arXiv 2502.15654. A detector estimates the chance q(x) that a text is machine-made, and training data is resampled
with weights (1 − q(x))^b (Sec. 6.2, Eq. 4): a soft weighting, not a hard threshold. Sec. 6.3: this prevents collapse
and preserves diversity. They do not test a hard threshold. Our yes/no rule is the harsher variant; soft acceptance
probabilities are a natural follow-up. Code: github.com/GeorgeDrayson/model_collapse (language models, so not
directly comparable with our implementation).

## Gillman et al. (2024), *Self-Correcting Self-Consuming Loops for Generative Model Training* (ICML 2024)

arXiv 2402.07087, abstract: an idealised correction function that moves samples towards the true distribution makes
the loop much more stable. A verifier can only reject; it never moves a sample, so it cannot add back mass the model
has lost.

## Committees and agreement rules

**Du, Li, Torralba, Tenenbaum and Mordatch (2024), *Improving Factuality and Reasoning in Language Models through
Multiagent Debate*** (ICML 2024, arXiv 2305.14325). Several language model instances answer, read each other's answers
and debate for several rounds. The default is 3 agents and 2 rounds, with majority voting as a baseline (Sec. 3.1);
more agents help (Sec. 3.3). The limitations (Sec. 5, App. A.1) note that agents sometimes converge to the same
incorrect answer. For us: K = 3 is the usual committee size, and agreement between correlated agents is not proof of
correctness. Our verifiers are trained on the same distribution, so they tend to make the same mistakes (all of them
find rare points unlikely).

**Zhou and Li (2005), *Tri-training: exploiting unlabeled data using three classifiers*** (IEEE TKDE 17(11),
1529–1541). Read only through secondary descriptions, not the paper itself: three classifiers are trained on
bootstrap samples of the labelled data, and an unlabelled point gets a pseudo-label for one classifier when the other
two agree. This is the closest precedent for our peer verifiers (bootstrap-trained committee members) and for
agreement-based acceptance.

**Han et al. (2018), *Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels*** (NeurIPS
2018, arXiv 1804.06872): two networks each select their small-loss (confident) samples and train each other on them.
Later work reports that such confidence-based selection removes minority data: Wei, Feng, Wang and An (2024,
*Understanding and Mitigating the Bias in Sample Selection for Learning with Noisy Labels*, arXiv 2401.13360,
abstract) find that sample selection yields "imbalanced selected sets", and Zhang et al. (2025, *Non-Uniform
Class-Wise Coreset Selection for Vision Model Fine-tuning*, arXiv 2504.13234, abstract) that class-agnostic selection
by difficulty "disproportionately prune[s]" samples from overly easy or hard classes.

**How agreement rules change acceptance.** No paper we found compares unanimous, majority and "any" acceptance of
synthetic data in a self-consuming loop. For each candidate the accepted sets are nested (accepted by all ⊆ accepted
by a majority ⊆ accepted by any), so acceptance of every cluster is ordered any ≥ majority ≥ all. This is set
inclusion, not an empirical result. If the K verifiers rejected independently with probability q each, the all rule
would reject 1 − (1 − q)^K of real-looking data (14.3% for K = 3, q = 0.05); because the verifiers are positively
correlated, the real figure lies between q and that value.

## Not found or not used

- *Query by committee* (Seung, Opper and Sompolinsky, COLT 1992): the search did not return the paper, so it is not
  cited.
- Co-training (Blum and Mitchell, 1998): not checked, not cited.
- No public code was found for Feng et al., Yi et al. or Qiao et al. The only filtering code for self-consuming loops
  that we found is Drayson et al.'s (soft resampling for language models), so our implementation could not be compared
  with an existing one.

## Where our setup differs

- **Verifiers are density models, not classifiers.** Each verifier scores a candidate by its log-likelihood under a
  GMM. Feng et al. and Yi et al. verify labels or regression targets; Ferbach et al. use a reward; Qiao et al. use
  distances to a reference. Ours is closest to Alemohammad et al.'s sampling bias and to our Experiment 4.
- **Several verifiers and an agreement rule**, where Feng et al. and Yi et al. use one verifier.
- **An absolute threshold** (fixed verifiers) instead of keeping the top x% of candidates (Yi et al.'s MNIST
  experiment, Qiao et al.'s top-α, our Experiment 4). The share of candidates kept is therefore not set in advance.
- **Fixed training size by rejection sampling:** candidates are drawn until 1,000 are accepted (at most 50,000).
- **We measure rare data**, not accuracy: the share of each true cluster, as in Experiments 1 to 6.
- **Same testbed and loop as Experiments 1 to 6:** 2D mixture of 6 Gaussians (39/30/20/7/3/1%), a new GMM fitted
  from scratch every generation, 20 seeds, 100 generations.

## Design choices: supported by the literature or our own

| choice | basis |
|---|---|
| hard yes/no acceptance per sample | Feng et al. (Eq. 5), Yi et al. (Eq. 1) |
| fixed verifiers built from real data | Feng et al., Yi et al. (fixed verifier) |
| each verifier sees only part of the real data | Qiao et al. (silos) |
| K = 3 | Du et al. (default), tri-training |
| peer verifiers trained on bootstrap samples | tri-training (bootstrap members); self-selection in Feng et al. (Sec. 6.2) |
| GMM log-likelihood as the score | our choice (close to Alemohammad et al.'s sampling bias and Experiment 4) |
| threshold = q quantile of the verifier's own training log-likelihoods, q = 0.05 and 0.20 | our choice |
| rules all, majority, any | our choice; their ordering follows from set inclusion |
| K = 5 | our choice (fewer real points per verifier) |
| fixed n = 1,000 by rejection sampling, cap 50·n | our choice (keeps the training size equal to the other experiments) |

## A check before the experiment

To set expectations, we computed the acceptance of **real** data (fresh draws from the true mixture) per true
cluster, for an "oracle" verifier that thresholds the true density at its own q quantile, and for fixed GMM verifiers
(n_init = 50) trained on disjoint parts of 1,000 real points (3 seeds; a scratch computation, not part of the
results). Ranges are across the 3 seeds.

| verifier, rule | 39% | 30% | 20% | 7% | 3% | 1% | overall |
|---|---|---|---|---|---|---|---|
| oracle, q 0.05 | 0.98 | 0.97 | 0.96 | 0.88 | 0.73 | 0.17 | 0.95 |
| oracle, q 0.20 | 0.90 | 0.87 | 0.80 | 0.43 | 0.00 | 0.00 | 0.80 |
| fixed K 3, all | 0.94–0.97 | 0.94–0.96 | 0.93–0.94 | 0.64–0.79 | 0.32–0.47 | 0.00–0.10 | 0.90–0.92 |
| fixed K 3, majority | 0.97–0.98 | 0.97 | 0.94–0.95 | 0.78–0.87 | 0.51–0.69 | 0.07–0.39 | 0.93–0.95 |
| fixed K 3, any | 0.98 | 0.98 | 0.95–0.97 | 0.87–0.92 | 0.73–0.82 | 0.34–0.63 | 0.95–0.97 |
| fixed K 5, majority | 0.96 | 0.95–0.97 | 0.92–0.95 | 0.63–0.81 | 0.39–0.57 | 0.03–0.13 | 0.90–0.93 |

Even a perfect verifier at q = 0.05 accepts only 17% of the 1% cluster, because the whole 1% cluster lies in the
lowest-density part of the mixture. Each K = 3 verifier saw 2–6 points of the 1% cluster, each K = 5 verifier 1–5.

## Hypotheses for Experiment 5

With fixed verifiers, the acceptance a_k of cluster k depends only on where the cluster lies, so each generation
multiplies the cluster's share by about r_k = a_k / ā (ā = overall acceptance). Under a density threshold the rare
clusters always have r_k < 1. Late share, log deviation, time extinct and half-life are defined as in Experiments 2
to 6; rare shares are summarised by medians over seeds.

| | statement | based on | prediction | metric |
|---|---|---|---|---|
| H1 | Verification is selection: rare clusters lie where likelihood is low, so they are rejected more often and lost faster than without prevention. | Feng et al. Sec. 4.2; Alemohammad et al. Sec. 2–3; Yi et al. Sec. 5.2; Ferbach et al. Thm 2.1; Shumailov et al. p. 755; Experiment 4 | Acceptance rises with cluster weight in every condition (generation 1, fixed K 3 majority q 0.05: typical about 0.94–0.98, 7% about 0.8–0.9, 3% about 0.5–0.7, 1% about 0.1–0.4). The 1% cluster goes extinct earlier than without prevention (median generation below 26) and is extinct more of the time (above 66%); the 7% cluster's late share falls below 0.89. (No prevention's 1% late share is already 0.00, so late share alone cannot show "worse".) | acceptance per true cluster, extinction, time extinct, half-life, late share |
| H2 | With fixed verifiers, rare clusters decay geometrically, at a rate set by r_k. | Yi et al. Thm 4.1; Qiao et al. Thm 1; our derivation | Extinction order 1% → 3% → 7%. For K 3 majority: 1% extinct within about 1–3 generations, 3% within about 6–15, 7% within about 25–60; typical clusters kept. | extinction generation per cluster vs r_k at generation 1 |
| H3 | The stricter the rule, the faster rare data is lost: all before majority before any. No rule preserves the 1% cluster. | set inclusion; Du et al. Sec. 5 (correlated agents agree on mistakes) | 1% and 3% extinction earliest under all and latest under any. The all rule rejects between 5% and 14.3% of real-looking data (K 3; correlated verifiers), much more in rare clusters. Even under any, acceptance of the 1% cluster (about 0.34–0.63) stays far below the overall acceptance (about 0.96). | acceptance per cluster, extinction, time extinct, log deviation |
| H4 | Fixed verifiers protect only what they know: the 1% cluster survives longer when more verifiers' fits cover it. Under all, one verifier that does not cover it is enough to reject it; under any, one that covers it is enough to accept it. | Qiao et al. Sec. 3.3, 6; Experiment 6 (bank contents) | Generation-1 acceptance of the 1% cluster and its extinction generation increase with the number of covering verifiers and with the number of 1% points in the training set (6–18 per seed). K 5 majority (about 200 points per verifier) is worse than K 3 majority. | acceptance of the 1% cluster, extinction, late share vs verifier coverage (Figure F) |
| H5 | Peer verifiers do not protect anything and collapse the model: their thresholds follow the model, so every generation removes the model's own lowest-density 5–10%, like Experiment 4's self scorer applied again and again. | Qiao et al. Thm 1–2; Ferbach et al. Thm 2.1; Yi et al. Thm 4.1; Feng et al. (self-selection); Experiment 4 | Not "no prevention plus mild trimming" but progressive collapse: 1% cluster gone within the first few generations, 3% extinct well before no prevention, total variance falling steadily (towards the 0.74 of Experiment 4's keep 90% at generation 100; real data: 25.0), coverage falling and Wasserstein-2 above no prevention (3.03). Peer all worse than peer majority. Fixed verifiers, with an absolute threshold, keep their total variance near that of the typical clusters. | total variance, coverage, Wasserstein-2, extinction |
| H6 | Verification trades diversity for likelihood, like quality filtering, but much more mildly with fixed verifiers. | Alemohammad et al.; Experiment 4 | True log-likelihood above real data (−3.52) and coverage below fresh real data (0.97) in every condition. Fixed q 0.05: log-likelihood about −3.45 to −3.3, coverage about 0.85–0.9 (the rare clusters hold about 11% of the real data), Wasserstein-2 between 0.81 and 3, and no collapse to a point. Fixed q 0.20: the 3% and 1% clusters gone at generation 1, the 7% cluster within about 10 generations. Peer: values close to Experiment 4. | true log-likelihood, density, coverage, total variance, Wasserstein-2 |
| H7 | Adding 10% fresh real data does not fix the selection. | Ferbach et al. Thm 2.4; Experiment 4 | Equilibrium share / true weight about 0.1 / (1 − 0.9·r_k): 1% about 0.13–0.2, 3% about 0.2–0.35, 7% about 0.4–0.6. Far below 10% fresh real data without verification (Experiment 4: 1% 0.76, 3% 0.83), above quality filtering plus 10% real data (0.07, 0.09). | late share, equilibrium share, log deviation, time extinct |

## Outcome (27 Oct 2026)

Full results are in `results_final/exp5_verification/` (earlier run: `archive/results_2d_previous/exp5_verification/`) and the Experiment 5 section of `docs/google_doc_updates.md`.

- H1 supported: acceptance falls with cluster weight in every condition, and the 1% cluster dies at a median
  generation of 1 to 4.5 with fixed verifiers (no prevention: 39).
- H2 not supported: the loss is front-loaded. After the first generations the model sits inside the fixed verifiers'
  approved region (overall acceptance above 0.99 from generation 5), so verification stops removing anything and the
  remaining loss is ordinary drift. The decay is not steady.
- H3 supported for the 3% and 1% clusters (all before majority before any), not for the 7% cluster. In generation 1 the
  all rule rejected 10% of candidates, between 5% and 14.3% as expected for correlated verifiers.
- H4 not supported as stated: covering the 1% cluster does not protect it, because a verifier fitted to a few points
  of a cluster (median 3) learns only a small patch of it (median 35% of its area). K = 5 was worse than K = 3 for
  the 3% cluster.
- H5 supported: peer verifiers collapse the model like repeated quality filtering (total variance 2.1–5.6, coverage
  0.003–0.005).
- H6 supported in direction, not in size: log-likelihood rises above real data and coverage falls, but with fixed
  verifiers coverage ends below no prevention (0.33–0.41 vs 0.51), without collapse to a point.
- H7 supported: with 10% fresh real data the 1% and 3% clusters settle at 0.05 and 0.33 of their true weight, against
  0.81 and 0.79 without verification.

## References

- Alemohammad, S., Casco-Rodriguez, J., Luzi, L., Humayun, A. I., Babaei, H., LeJeune, D., Siahkoohi, A. and
  Baraniuk, R. G. (2024). Self-Consuming Generative Models Go MAD. ICLR 2024. arXiv 2307.01850.
  `papers/ICLR-2024-self-consuming-generative-models-go-mad-Paper-Conference.pdf`.
- Dohmatob, E., Feng, Y., Yang, P., Charton, F. and Kempe, J. (2024). A Tale of Tails: Model Collapse as a Change of
  Scaling Laws. ICML 2024, PMLR 235:11165–11197. arXiv 2402.07043. https://arxiv.org/abs/2402.07043
- Drayson, G., Yilmaz, E. and Lampos, V. (2025). Machine-generated text detection prevents language model collapse.
  EMNLP 2025. arXiv 2502.15654. https://arxiv.org/abs/2502.15654
- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B. and Mordatch, I. (2024). Improving Factuality and Reasoning in
  Language Models through Multiagent Debate. ICML 2024, PMLR 235:11733–11763. arXiv 2305.14325.
  https://arxiv.org/abs/2305.14325
- Feng, Y., Dohmatob, E., Yang, P., Charton, F. and Kempe, J. (2025). Beyond Model Collapse: Scaling Up with
  Synthesized Data Requires Verification. ICLR 2025. arXiv 2406.07515. https://arxiv.org/abs/2406.07515
- Ferbach, D., Bertrand, Q., Bose, A. J. and Gidel, G. (2024). Self-Consuming Generative Models with Curated Data
  Provably Optimize Human Preferences. NeurIPS 2024. arXiv 2407.09499. https://arxiv.org/abs/2407.09499
- Gillman, N., Freeman, M., Aggarwal, D., Hsu, C.-H., Luo, C., Tian, Y. and Sun, C. (2024). Self-Correcting
  Self-Consuming Loops for Generative Model Training. ICML 2024. arXiv 2402.07087. https://arxiv.org/abs/2402.07087
- Han, B., Yao, Q., Yu, X., Niu, G., Xu, M., Hu, W., Tsang, I. and Sugiyama, M. (2018). Co-teaching: Robust Training
  of Deep Neural Networks with Extremely Noisy Labels. NeurIPS 2018. arXiv 1804.06872.
  https://arxiv.org/abs/1804.06872
- Qiao, X., Du, X., Liu, W., Zhang, J., Mai, P., Zhang, M. and Pang, Y. (2026). When Sample Selection Bias
  Precipitates Model Collapse. ICML 2026. arXiv 2606.13732. https://arxiv.org/abs/2606.13732
- Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R. and Gal, Y. (2024). AI models collapse when
  trained on recursively generated data. Nature 631, 755–759. https://doi.org/10.1038/s41586-024-07566-y.
  `papers/s41586-024-07566-y.pdf`.
- Wei, Q., Feng, L., Wang, H. and An, B. (2024). Understanding and Mitigating the Bias in Sample Selection for
  Learning with Noisy Labels. arXiv 2401.13360. https://arxiv.org/abs/2401.13360
- Wyllie, S., Shumailov, I. and Papernot, N. (2024). Fairness Feedback Loops: Training on Synthetic Data Amplifies
  Bias. FAccT 2024. arXiv 2403.07857. https://arxiv.org/abs/2403.07857
- Yi, B., Liu, Q., Cheng, Y. and Xu, H. (2026). Escaping Model Collapse via Synthetic Data Verification: Near-term
  Improvements and Long-term Convergence. ICLR 2026. arXiv 2510.16657. https://arxiv.org/abs/2510.16657
- Zhang, H., Xing, Z., He, R., Yang, W., Ma, C., Tan, W. and Yan, B. (2025). Non-Uniform Class-Wise Coreset Selection
  for Vision Model Fine-tuning. arXiv 2504.13234. https://arxiv.org/abs/2504.13234
- Zhou, Z.-H. and Li, M. (2005). Tri-training: exploiting unlabeled data using three classifiers. IEEE Transactions
  on Knowledge and Data Engineering 17(11), 1529–1541. https://doi.org/10.1109/TKDE.2005.186 (method read from
  secondary descriptions only).
