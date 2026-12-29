"""Hard dataset, solver 1: Python only, no notes -> causes_hard_python.csv

Usage: python hard_python.py [--data-dir data_hard] [--out causes_hard_python.csv]
"""

import argparse

import pandas as pd

from hard_prep import (OUT_COLUMNS, PROVABLE, annotate, broken_accounts, describe,
                       load_hard, rank_key, solutions, to_row)


def solve_account(acct_txns, account_id, gap):
    sols = sorted(solutions(acct_txns, gap), key=rank_key)
    if not sols:
        return to_row(account_id, [], "low",
                      f"No candidate fix closes the gap of {gap:.2f}.")
    best = sols[0]
    tied = [s for s in sols if rank_key(s)[:2] == rank_key(best)[:2]]
    if len(tied) > 1:
        conf = "low"
        why = f"{len(tied)} equally ranked fixes close the gap; picked by order."
    elif all(c["cause"] in PROVABLE for c in best):
        conf, why = "high", "Only provable anomalies; closes the gap exactly."
    else:
        conf, why = "medium", "Closes the gap exactly; includes an inferred fix."
    return to_row(account_id, best, conf, f"{describe(best)}. {why}")


def solve_all(accounts, txns):
    txns = annotate(txns)
    rows = []
    for a in broken_accounts(accounts, txns).itertuples():
        acct_txns = txns[txns["account_id"] == a.account_id]
        rows.append(solve_account(acct_txns, a.account_id, a.gap))
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data_hard")
    parser.add_argument("--out", default="causes_hard_python.csv")
    args = parser.parse_args(argv)
    accounts, txns, _ = load_hard(args.data_dir)
    out = solve_all(accounts, txns)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(out)} broken accounts")
    print(out.groupby(["confidence"]).size().to_string())
    print("\ncause types used:")
    print(out["cause_types"].str.split(";").explode().value_counts().to_string())


if __name__ == "__main__":
    main()
