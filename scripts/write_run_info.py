"""Write run_info.json next to every samples.npz under the given results folders (for runs saved before
save_results wrote it). run_info.json holds what plot_strategies.py needs (noise floors, n_samples, config), so the
comparison plots also work where samples.npz is not committed.

Usage (from the repository root):
    python scripts/write_run_info.py results/no_prevention results/exp2_provenance results/exp4_quality
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_no_prevention import write_run_info  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    n = 0
    for folder in args.folders:
        for npz in sorted(folder.rglob("samples.npz")):
            write_run_info(npz.parent)
            n += 1
    print(f"wrote {n} run_info.json files")


if __name__ == "__main__":
    main()
