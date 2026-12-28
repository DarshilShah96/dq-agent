"""Step 3a: turn root causes into proposed fixes (no AI, never edits data/).

One fix per root cause. A balance broken by a bad transaction gets no fix of
its own; it is resolved by that transaction's fix (see the `resolves` column).

Usage: python propose_fixes.py [data_dir] [findings_csv] [root_causes_csv] [out_csv]
"""

import sys

import pandas as pd

from checker import load, prepare
from root_cause_prep import build_balance_evidence

FIX_COLUMNS = ["fix_id", "record_id", "table", "csv_row", "field", "action",
               "current_value", "proposed_value", "reason", "evidence_ids",
               "confidence", "resolves", "status", "decided_by", "decided_at", "note"]

MANUAL_FIELDS = {"email_missing": "email", "state_invalid": "state",
                 "date_out_of_window": "txn_date", "balance_mismatch": "current_balance"}


def _fmt(x):
    return f"{x:.2f}"


def propose(customers, accounts, transactions, findings, root_causes):
    """Return a DataFrame of pending fixes."""
    packets = {p["account_id"]: p
               for p in build_balance_evidence(findings, accounts, transactions)}
    _, acc, txns = prepare(customers, accounts, transactions)
    txns["extra_copy"] = txns.duplicated("transaction_id", keep="first")
    first_txn = txns[~txns["extra_copy"]].set_index("transaction_id")
    cust_row = {c: i + 2 for i, c in enumerate(customers["customer_id"])}
    acc_idx = acc.set_index("account_id")
    acc_row = {a: i + 2 for i, a in enumerate(acc["account_id"])}

    balances = root_causes[root_causes["rule"] == "balance_mismatch"]
    resolved_by = {r.caused_by: r.record_id for r in balances.itertuples()
                   if r.cause == "caused_by_transaction" and r.caused_by}

    fixes = []

    def add(rc, row, field, action, current, proposed, reason, confidence, resolves=""):
        fixes.append({"record_id": rc.record_id, "table": rc.table, "csv_row": row,
                      "field": field, "action": action, "current_value": current,
                      "proposed_value": proposed, "reason": reason,
                      "evidence_ids": rc.evidence_ids, "confidence": confidence,
                      "resolves": resolves, "status": "pending", "decided_by": "",
                      "decided_at": "", "note": ""})

    def manual(rc, row, current, reason):
        add(rc, row, MANUAL_FIELDS.get(rc.rule, ""), "manual_review", current, "",
            reason, "")

    for rc in root_causes.itertuples():
        if rc.table == "customers":
            value = customers.loc[customers["customer_id"] == rc.record_id,
                                  MANUAL_FIELDS[rc.rule]].iloc[0]
            manual(rc, cust_row[rc.record_id], "" if pd.isna(value) else value,
                   f"{rc.cause}: a person must supply the correct value")
            continue

        if rc.table == "accounts":
            p = packets[rc.record_id]
            if rc.cause == "caused_by_transaction":
                continue  # fixed by the transaction fix that names it in `resolves`
            if rc.cause == "balance_wrong_on_own":
                expected = p["opening_balance"] + p["sum_of_transactions"]
                add(rc, acc_row[rc.record_id], "current_balance", "update",
                    _fmt(p["current_balance"]), _fmt(expected),
                    "stored balance differs from opening + transactions; no "
                    "transaction explains the gap", rc.confidence)
            else:
                manual(rc, acc_row[rc.record_id], _fmt(p["current_balance"]),
                       "balance cause unknown")
            continue

        # transactions
        t = first_txn.loc[rc.record_id]
        resolves = resolved_by.get(rc.record_id, "")
        if rc.rule == "txn_id_duplicate":
            extra = txns[(txns["transaction_id"] == rc.record_id) & txns["extra_copy"]]
            for e in extra.itertuples():
                add(rc, int(e.row_num), "", "delete_row", f"{e.amount_num:.2f}", "",
                    f"extra copy of {rc.record_id} (original at CSV row "
                    f"{int(t.row_num)})", "high", resolves)
        elif rc.rule == "sign_mismatch":
            add(rc, int(t.row_num), "amount", "update", _fmt(t.amount_num),
                _fmt(-t.amount_num), f"type={t.type} needs the opposite sign",
                "high", resolves)
        elif rc.rule == "amount_out_of_range" and resolves:
            implied = t.amount_num + packets[resolves]["gap"]
            add(rc, int(t.row_num), "amount", "update", _fmt(t.amount_num),
                _fmt(implied), f"amount that makes {resolves}'s balance add up",
                "high", resolves)
        elif rc.rule == "account_missing" and resolves:
            add(rc, int(t.row_num), "account_id", "update", t.account_id, resolves,
                f"amount matches {resolves}'s balance gap; account_id likely "
                "mistyped", "medium", resolves)
        elif rc.rule == "date_out_of_window":
            a = acc_idx.loc[t.account_id]
            end = ("closed " + f"{a.closed_date:%Y-%m-%d}" if pd.notna(a.closed_date)
                   else "as-of 2026-12-01")
            manual(rc, int(t.row_num), t.txn_date,
                   f"{rc.cause}: date must fall between opened "
                   f"{a.opened_date:%Y-%m-%d} and {end}; correct date unknown")
        else:
            manual(rc, int(t.row_num), "", f"{rc.cause}: no automatic fix")

    out = pd.DataFrame(fixes, columns=FIX_COLUMNS)
    out["fix_id"] = [f"F{i:03d}" for i in range(1, len(out) + 1)]
    return out


def main(data_dir="data", findings_csv="findings.csv",
         root_causes_csv="root_causes.csv", out_csv="proposed_fixes.csv"):
    customers, accounts, transactions = load(data_dir)
    findings = pd.read_csv(findings_csv, dtype=str)
    root_causes = pd.read_csv(root_causes_csv, dtype=str).fillna("")
    fixes = propose(customers, accounts, transactions, findings, root_causes)
    fixes.to_csv(out_csv, index=False)
    print(f"Wrote {len(fixes)} proposed fixes to {out_csv} (all pending)")
    print(fixes.groupby(["table", "action", "field"]).size().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
