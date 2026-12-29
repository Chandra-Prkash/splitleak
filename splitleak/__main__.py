import argparse
import sys

import pandas as pd

from .checks import FAIL, check


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="splitleak",
                                description="Find leakage between a training CSV and a test CSV.")
    p.add_argument("train")
    p.add_argument("test")
    p.add_argument("--target", help="column the model predicts")
    p.add_argument("--date", help="column with the date each prediction is made")
    p.add_argument("--horizon", help="how far ahead the target looks: 30d, 4w, 6mo, 1y")
    p.add_argument("--entity", help="id column, e.g. customer_id")
    a = p.parse_args(argv)
    try:
        findings = check(pd.read_csv(a.train), pd.read_csv(a.test), target=a.target,
                         date=a.date, horizon=a.horizon, entity=a.entity)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for f in findings:
        print(f"{f.level:<4}  {f.check}: {f.message}")
    fails = sum(f.level == FAIL for f in findings)
    print(f"\n{fails} failing check(s)." if fails else "\nNo leakage found by the checks that ran.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
