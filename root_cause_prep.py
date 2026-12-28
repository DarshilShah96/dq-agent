"""Step 2a: deterministic root-cause prep (no AI).

- Labels every non-balance finding directly from the data.
- Builds an evidence packet for each balance_mismatch account, including
  "what if we fixed this flagged transaction?" math, for Claude to judge.
"""

import pandas as pd

from checker import AS_OF_DATE, BALANCE_TOLERANCE, MAX_AMOUNT, MIN_AMOUNT, prepare

OUT_COLUMNS = ["record_id", "table", "rule", "cause", "caused_by", "evidence_ids",
               "confidence", "explanation", "source", "check_note"]

SIMPLE_CAUSES = {
    "email_missing": ("missing_email", "Customer has no email address."),
    "state_invalid": ("invalid_state", "Customer state is not an allowed value."),
    "txn_id_duplicate": ("duplicate_transaction", "Same transaction_id recorded twice."),
    "account_missing": ("unknown_account", "Transaction points to an account that does not exist."),
    "sign_mismatch": ("wrong_sign", "Amount sign does not match the transaction type."),
    "amount_out_of_range": ("abnormal_amount", "Amount is outside the normal 10-900 range."),
}


def date_cause(txn_date, opened, closed):
    """Classify an out-of-window transaction date."""
    if txn_date < opened:
        return "before_opening"
    if pd.notna(closed) and txn_date > closed:
        return "after_closing"
    if txn_date > pd.Timestamp(AS_OF_DATE):
        return "future_date"
    return "unknown"


def _row(record_id, table, rule, cause, caused_by, evidence_ids, confidence,
         explanation, source, check_note=""):
    return dict(zip(OUT_COLUMNS, [record_id, table, rule, cause, caused_by,
                                  ";".join(evidence_ids), confidence, explanation,
                                  source, check_note]))


def label_simple_findings(findings, accounts, transactions):
    """Python labels for every finding except balance_mismatch."""
    _, accounts, transactions = prepare(pd.DataFrame(columns=["customer_id"]),
                                        accounts, transactions)
    acct = accounts.set_index("account_id")
    txn_first = transactions.drop_duplicates("transaction_id").set_index("transaction_id")
    rows = []
    for f in findings.itertuples():
        if f.rule == "balance_mismatch":
            continue
        if f.table == "customers":
            cause, text = SIMPLE_CAUSES[f.rule]
            rows.append(_row(f.record_id, f.table, f.rule, cause, "", [f.record_id],
                             "high", f"{text} ({f.evidence})", "python"))
            continue
        t = txn_first.loc[f.record_id]
        ids = [f.record_id, t.account_id]
        if f.rule == "date_out_of_window":
            a = acct.loc[t.account_id]
            cause = date_cause(t.txn_date_parsed, a.opened_date, a.closed_date)
            text = f"Transaction date is {cause.replace('_', ' ')}."
        elif f.rule in SIMPLE_CAUSES:
            cause, text = SIMPLE_CAUSES[f.rule]
            if f.rule == "account_missing":
                ids = [f.record_id]
        else:
            cause, text = "unknown", "No Python label for this rule."
        rows.append(_row(f.record_id, f.table, f.rule, cause, "", ids, "high",
                         f"{text} ({f.evidence})", "python"))
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def _candidates(row, flags, gap):
    """What the gap would become if this flagged transaction were fixed.

    gap = current_balance - (opening_balance + sum of amounts).
    Removing amount a -> gap + a. Flipping its sign -> gap + 2a.
    """
    a = row.amount_num
    out = []
    if row.extra_copy:
        out.append(("remove extra copy", gap + a))
    if "sign_mismatch" in flags:
        out.append(("flip sign", gap + 2 * a))
    if "date_out_of_window" in flags:
        out.append(("exclude (date out of window)", gap + a))
    if "amount_out_of_range" in flags:
        implied = a + gap  # the amount that would make the balance add up
        sign_ok = (implied > 0) == (row.type == "deposit")
        plausible = sign_ok and MIN_AMOUNT <= abs(implied) <= MAX_AMOUNT
        out.append((f"replace amount with implied {implied:.2f}"
                    f" ({'normal' if plausible else 'not normal'})",
                    0.0 if plausible else None))
    return [{"transaction_id": row.transaction_id, "fix": fix,
             "gap_after_fix": None if g is None else round(float(g), 2),
             "closes_gap": bool(g is not None and abs(g) < BALANCE_TOLERANCE)}
            for fix, g in out]


def build_balance_evidence(findings, accounts, transactions):
    """One evidence packet per balance_mismatch account."""
    _, accounts, transactions = prepare(pd.DataFrame(columns=["customer_id"]),
                                        accounts, transactions)
    transactions["extra_copy"] = transactions.duplicated("transaction_id", keep="first")
    flags_by_txn = (findings[(findings["table"] == "transactions")
                             & (findings["rule"] != "txn_id_duplicate")]
                    .groupby("record_id")["rule"].apply(set).to_dict())
    orphans = transactions[transactions["transaction_id"].isin(
        findings.loc[findings["rule"] == "account_missing", "record_id"])]
    acct = accounts.set_index("account_id")

    packets = []
    for account_id in findings.loc[findings["rule"] == "balance_mismatch", "record_id"]:
        a = acct.loc[account_id]
        txns = transactions[transactions["account_id"] == account_id]
        total = round(txns["amount_num"].sum(), 2)
        gap = round(a.current_balance - (a.opening_balance + total), 2)
        txn_list, candidates = [], []
        for t in txns.itertuples():
            flags = sorted(flags_by_txn.get(t.transaction_id, set()))
            if t.extra_copy:
                flags.append("extra_copy_of_duplicate")
            txn_list.append({"transaction_id": t.transaction_id, "csv_row": int(t.row_num),
                             "date": t.txn_date, "type": t.type,
                             "amount": float(t.amount_num), "flags": flags})
            candidates += _candidates(t, flags, gap)
        for o in orphans.itertuples():
            if abs(gap - o.amount_num) < BALANCE_TOLERANCE:
                candidates.append({
                    "transaction_id": o.transaction_id,
                    "fix": f"orphan txn (account_id={o.account_id}) may belong here",
                    "gap_after_fix": round(float(gap - o.amount_num), 2), "closes_gap": True})
        packets.append({
            "account_id": account_id,
            "opened_date": f"{a.opened_date:%Y-%m-%d}",
            "closed_date": "" if pd.isna(a.closed_date) else f"{a.closed_date:%Y-%m-%d}",
            "opening_balance": float(a.opening_balance),
            "current_balance": float(a.current_balance),
            "sum_of_transactions": float(total), "gap": float(gap),
            "transactions": txn_list, "candidates": candidates,
        })
    return packets


def allowed_ids(packet):
    return ({packet["account_id"]}
            | {t["transaction_id"] for t in packet["transactions"]}
            | {c["transaction_id"] for c in packet["candidates"]})


def validate(answer, packet):
    """Check one Claude answer against its evidence. Returns an output row."""
    account_id = packet["account_id"]

    def unknown(note):
        return _row(account_id, "accounts", "balance_mismatch", "unknown", "",
                    [account_id], "low", answer.get("explanation", "") if answer else "",
                    "claude", note)

    if answer is None:
        return unknown("no answer returned for this account")
    ids = list(dict.fromkeys(answer.get("record_ids", [])))
    stray = [i for i in ids if i not in allowed_ids(packet)]
    if stray:
        return unknown(f"rejected: cited IDs not in evidence: {stray}")
    closing = {c["transaction_id"] for c in packet["candidates"] if c["closes_gap"]}
    cause = answer.get("cause")
    if cause == "caused_by_transaction":
        hits = [i for i in ids if i in closing]
        if not hits:
            return unknown("rejected: no cited transaction closes the gap")
        return _row(account_id, "accounts", "balance_mismatch", cause, ";".join(hits),
                    ids, answer["confidence"], answer["explanation"], "claude")
    if cause == "balance_wrong_on_own":
        if closing:
            return unknown(f"rejected: candidates {sorted(closing)} close the gap")
        return _row(account_id, "accounts", "balance_mismatch", cause, "",
                    ids or [account_id], answer["confidence"], answer["explanation"],
                    "claude")
    return _row(account_id, "accounts", "balance_mismatch", "unknown", "",
                ids or [account_id], answer.get("confidence", "low"),
                answer.get("explanation", ""), "claude")
