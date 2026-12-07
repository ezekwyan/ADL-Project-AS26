"""Join the per-task tables of a cluster run (hpc/evaluate.slurm) into one table per kind.

  python scripts/08_merge.py --aspect P            # results/metrics_P__*__*.csv -> metrics_P.csv
  python scripts/08_merge.py --aspect P --suffix _cov

Refuses to write if a split x model piece is missing, so a failed task cannot go unnoticed.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config  # noqa: E402

KINDS = ["metrics", "conformal", "reliability", "riskcoverage"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aspect", default="P")
    ap.add_argument("--suffix", default="", help="as passed to the tasks, e.g. _cov")
    ap.add_argument("--expect", type=int, default=56, help="number of split x model pieces")
    args = ap.parse_args()
    res = load_config()["paths"]["results"]
    for kind in KINDS:
        parts = sorted(res.glob(f"{kind}_{args.aspect}{args.suffix}__*__*.csv"))
        if len(parts) != args.expect:
            sys.exit(f"{kind}: {len(parts)} pieces, expected {args.expect} - a task failed?")
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out = res / f"{kind}_{args.aspect}{args.suffix}.csv"
        df.to_csv(out, index=False)
        print(f"wrote {out}  ({len(df)} rows from {len(parts)} pieces)")


if __name__ == "__main__":
    main()
