"""Python-only comparison for step 2 (no AI).

Same inputs, same evidence and same output format as root_cause_agent.py, but the
balance decision is a fixed rule instead of Claude:
  - exactly one transaction closes the gap -> caused_by_transaction
  - no candidate at all                      -> balance_wrong_on_own
  - anything else                            -> unknown

Usage: python root_cause_rule.py [--out root_causes_python.csv]
"""

import argparse

import pandas as pd

from checker import load
from root_cause_prep import (OUT_COLUMNS, build_balance_evidence,
                             label_simple_findings, validate)


def rule_answer(packet):
    """Return an answer dict in the same shape Claude returns."""
    account_id = packet["account_id"]
    closing = sorted({c["transaction_id"] for c in packet["candidates"]
                      if c["closes_gap"]})
    if len(closing) == 1:
        fixes = [c["fix"] for c in packet["candidates"]
                 if c["transaction_id"] == closing[0] and c["closes_gap"]]
        orphan = any(f.startswith("orphan") for f in fixes)
        return {"account_id": account_id, "cause": "caused_by_transaction",
                "record_ids": [closing[0], account_id],
                "confidence": "medium" if orphan else "high",
                "explanation": f"Rule: only {closing[0]} closes the gap ({fixes[0]})."}
    if not packet["candidates"]:
        return {"account_id": account_id, "cause": "balance_wrong_on_own",
                "record_ids": [account_id], "confidence": "medium",
                "explanation": "Rule: no flagged transaction explains the gap."}
    return {"account_id": account_id, "cause": "unknown", "record_ids": [account_id],
            "confidence": "low",
            "explanation": f"Rule: {len(closing)} transactions close the gap; "
                           "cannot pick one."}


def investigate_by_rule(packets):
    rows = [validate(rule_answer(p), p) for p in packets]
    for r in rows:
        r["source"] = "python_rule"
    return rows


def compare(a, b):
    """Rows of balance answers that differ on cause or caused_by."""
    cols = ["record_id", "cause", "caused_by"]
    pick = lambda df: df.loc[df["rule"] == "balance_mismatch", cols].fillna("")
    merged = pick(a).merge(pick(b), on="record_id", how="outer",
                           suffixes=("_a", "_b")).fillna("")
    diff = (merged["cause_a"] != merged["cause_b"]) | \
           (merged["caused_by_a"] != merged["caused_by_b"])
    return merged[diff], len(merged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--findings", default="findings.csv")
    parser.add_argument("--out", default="root_causes_python.csv")
    parser.add_argument("--compare-to", default="root_causes.csv")
    args = parser.parse_args(argv)

    customers, accounts, transactions = load(args.data_dir)
    findings = pd.read_csv(args.findings, dtype=str)
    labeled = label_simple_findings(findings, accounts, transactions)
    packets = build_balance_evidence(findings, accounts, transactions)
    rule_rows = pd.DataFrame(investigate_by_rule(packets), columns=OUT_COLUMNS)
    out = pd.concat([labeled, rule_rows], ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(labeled)} Python labels + {len(rule_rows)} "
          f"rule-based balance answers")
    print(rule_rows.groupby(["cause", "confidence"]).size().to_string())

    other = pd.read_csv(args.compare_to, dtype=str, keep_default_na=False)
    diff, n = compare(out.astype(str), other)
    print(f"\nBalance answers that differ from {args.compare_to}: {len(diff)} of {n}")
    if len(diff):
        print(diff.to_string(index=False))


if __name__ == "__main__":
    main()
