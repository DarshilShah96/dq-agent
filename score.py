"""Step 4: score our results against the answer key.

The answer key is read ONLY here. Prints totals only; per-error detail goes
to the --details file for the human to review.

Usage: python score.py --key PATH --details PATH [--causes root_causes.csv]
"""

import argparse

import pandas as pd

# (our rule, our cause) -> answer-key error_type. cause=None matches any cause.
TYPE_MAP = {
    ("email_missing", None): "missing_email",
    ("state_invalid", None): "invalid_state",
    ("txn_id_duplicate", None): "duplicate_transaction",
    ("account_missing", None): "orphan_account",
    ("sign_mismatch", None): "wrong_sign",
    ("amount_out_of_range", None): "decimal_shift_x100",
    ("date_out_of_window", "future_date"): "future_date",
    ("date_out_of_window", "before_opening"): "before_account_opened",
    ("date_out_of_window", "after_closing"): "after_account_closed",
    ("balance_mismatch", None): "balance_mismatch",
}
KEY_COLUMNS = ["error_id", "error_type", "table", "record_id", "also_breaks_balance_of"]


def error_type(rule, cause):
    return TYPE_MAP.get((rule, cause)) or TYPE_MAP.get((rule, None), "unmapped")


def _split(ids):
    return [i for i in str(ids).split(";") if i]


def score(key, root_causes):
    """Return (totals dict, details DataFrame)."""
    missing = [c for c in KEY_COLUMNS if c not in key.columns]
    if missing:
        raise ValueError(f"answer key is missing columns: {missing}")
    key = key.fillna("").astype(str)
    rc = root_causes.fillna("").astype(str).copy()
    rc["error_type"] = [error_type(r, c) for r, c in zip(rc["rule"], rc["cause"])]

    key_set = set(zip(key["table"], key["record_id"], key["error_type"]))
    ours_set = set(zip(rc["table"], rc["record_id"], rc["error_type"]))
    details = []

    # ---- recall ----
    found = 0
    for k in key.itertuples():
        hit = (k.table, k.record_id, k.error_type) in ours_set
        found += hit
        details.append({"section": "recall", "id": k.error_id, "table": k.table,
                        "record_id": k.record_id, "expected": k.error_type,
                        "ours": k.error_type if hit else "", "result": "found" if hit
                        else "missed"})

    # ---- root cause accuracy (per broken balance in the key) ----
    true_cause = {}  # account_id -> set of txn ids, or {"own"}
    for k in key.itertuples():
        for acct in _split(k.also_breaks_balance_of):
            true_cause.setdefault(acct, set()).add(k.record_id)
        if k.error_type == "balance_mismatch":
            true_cause.setdefault(k.record_id, set()).add("own")
    ours_bal = rc[rc["rule"] == "balance_mismatch"].set_index("record_id")

    def trace_ok(acct):
        if acct not in ours_bal.index or acct not in true_cause:
            return False
        r = ours_bal.loc[acct]
        if r["cause"] == "balance_wrong_on_own":
            return true_cause[acct] == {"own"}
        if r["cause"] == "caused_by_transaction":
            return bool(set(_split(r["caused_by"])) & true_cause[acct])
        return False

    traced = 0
    for acct, causes in sorted(true_cause.items()):
        ok = trace_ok(acct)
        traced += ok
        ours = (ours_bal.loc[acct, "cause"] + ":" + ours_bal.loc[acct, "caused_by"]
                if acct in ours_bal.index else "")
        details.append({"section": "root_cause", "id": acct, "table": "accounts",
                        "record_id": acct, "expected": ";".join(sorted(causes)),
                        "ours": ours, "result": "correct" if ok else "wrong"})

    # ---- precision ----
    counted = correct = excluded = 0
    for r in rc.itertuples():
        if (r.rule == "balance_mismatch" and r.cause == "caused_by_transaction"
                and trace_ok(r.record_id)):
            excluded += 1
            result = "excluded (correct trace)"
        else:
            counted += 1
            ok = (r.table, r.record_id, r.error_type) in key_set
            if r.rule == "balance_mismatch" and r.cause == "caused_by_transaction":
                ok = False  # wrong trace counts as a wrong finding
            correct += ok
            result = "correct" if ok else "wrong"
        details.append({"section": "precision", "id": "", "table": r.table,
                        "record_id": r.record_id, "expected": "",
                        "ours": r.error_type, "result": result})

    totals = {
        "recall": (found, len(key)),
        "precision": (correct, counted),
        "root_cause_accuracy": (traced, len(true_cause)),
        "excluded_from_precision": excluded,
    }
    return totals, pd.DataFrame(details)


def _pct(n, d):
    return f"{n}/{d} = {n / d:.1%}" if d else f"{n}/0"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True, help="answer key CSV")
    parser.add_argument("--details", required=True, help="where to write detail CSV")
    parser.add_argument("--causes", "--root-causes", dest="causes",
                        default="root_causes.csv",
                        help="root causes CSV to score (Claude or Python rule)")
    args = parser.parse_args(argv)

    key = pd.read_csv(args.key, dtype=str, keep_default_na=False)
    root_causes = pd.read_csv(args.causes, dtype=str, keep_default_na=False)
    totals, details = score(key, root_causes)
    details.to_csv(args.details, index=False)

    print(f"Scoring {args.causes}")
    print(f"Recall:              {_pct(*totals['recall'])}")
    print(f"Precision:           {_pct(*totals['precision'])}  "
          f"({totals['excluded_from_precision']} correctly traced balances excluded)")
    print(f"Root cause accuracy: {_pct(*totals['root_cause_accuracy'])}")
    print(f"Details written to {args.details}")


if __name__ == "__main__":
    main()
