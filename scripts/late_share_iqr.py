"""Median and interquartile range over seeds of the late share of the 1% cluster (2D) and Trouser (Fashion-MNIST)."""
import csv, glob, sys
from pathlib import Path
import numpy as np

# Usage: python scripts/late_share_iqr.py [repo root]
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1])

def late(folder, col, weight, first, last):
    vals = []
    for f in sorted(glob.glob(f"{ROOT}/{folder}/seed*/metrics.csv")):
        rows = [r for r in csv.DictReader(open(f)) if first <= int(float(r["generation"])) <= last]
        vals.append(np.mean([float(r[col]) for r in rows]) / weight)
    v = np.array(vals)
    return len(v), np.median(v), np.percentile(v, 25), np.percentile(v, 75)

D2 = [("No prevention", "results_final/baselines/no_prevention"),
      ("Fresh real data", "results_final/baselines/fresh_real"),
      ("Injection 10%", "results_final/baselines/real_data_injection0.1"),
      ("Injection 25%", "results_final/baselines/real_data_injection0.25"),
      ("Provenance, 95%", "results_final/exp2_provenance/provenance_symmetric_acc0.95"),
      ("Provenance, biased", "results_final/exp2_provenance/provenance_biased_acc0.95"),
      ("Provenance, MLP", "results_final/exp2_provenance/provenance_trained"),
      ("Quality, self 50%", "results_final/exp4_quality/quality_self_keep0.5"),
      ("Anchoring, m=500", "results_final/exp6_retrieval/retrieval_uniform_m500_frac0.25_s0.5"),
      ("Reuse, 1,000 points", "results_final/exp6_retrieval/real_reuse_injection0.25")]
FM = [("No prevention", "results/fmnist/no_prevention"),
      ("Fresh real data", "results/fmnist/fresh_real"),
      ("Injection 10%", "results/fmnist/real_data_injection/x10"),
      ("Injection 25%", "results/fmnist/real_data_injection/x25"),
      ("Injection 50%", "results/fmnist/real_data_injection/x50"),
      ("Provenance, CNN", "results/fmnist/provenance_trained_r0.5"),
      ("Quality, keep 50%", "results/fmnist/quality_conf_keep0.5"),
      ("Verification, majority", "results/fmnist/verification/fixed_k3_majority_q0.05"),
      ("Verification, majority + 10%", "results/fmnist/verification/fixed_k3_majority_q0.05_real0.1"),
      ("Anchoring", "results/fmnist/retrieval_uniform_m10000_frac0.25_s0.5"),
      ("Reuse", "results/fmnist/real_reuse_injection0.25")]
print("2D, 1% cluster (share_5), generations 51-100")
for name, f in D2:
    n, med, q1, q3 = late(f, "share_5", 0.01, 51, 100)
    print(f"  {name:32s} n={n:2d}  {med:.2f} [{q1:.2f}, {q3:.2f}]")
print("Fashion-MNIST, Trouser (share_1), generations 11-20")
for name, f in FM:
    n, med, q1, q3 = late(f, "share_1", 0.01, 11, 20)
    print(f"  {name:32s} n={n:2d}  {med:.2f} [{q1:.2f}, {q3:.2f}]")
