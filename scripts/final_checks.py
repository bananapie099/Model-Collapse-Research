"""Check that the trivial settings of the final rerun reproduce no prevention exactly.

Usage (from the repository root):
    python scripts/final_checks.py --out results_final

Every condition in <out>/checks (quality filtering with keep = 1, real data injection with frac = 0, retrieval
anchoring with frac = 0) is compared seed by seed with <out>/baselines/no_prevention: metrics.csv must be byte-identical
(same measurement settings). Exits with status 1 if any seed differs.
"""

import argparse
import filecmp
import sys
from pathlib import Path


def main():
    """Command line: check the trivial settings of the final rerun and print the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results_final"))
    args = parser.parse_args()
    reference = args.out / "baselines" / "no_prevention"
    ok = True
    for condition in sorted(d for d in (args.out / "checks").iterdir() if d.is_dir()):
        for seed_dir in sorted(condition.glob("seed*"), key=lambda p: int(p.name[4:])):
            same = filecmp.cmp(seed_dir / "metrics.csv", reference / seed_dir.name / "metrics.csv", shallow=False)
            ok &= same
            print(
                f"{condition.name} {seed_dir.name}: metrics.csv "
                f"{'byte-identical to' if same else 'DIFFERS from'} no prevention"
            )
    print("all trivial settings reproduce no prevention exactly" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
