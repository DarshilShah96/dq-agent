"""Hard dataset: shared Python base (no AI). data_hard/ is read-only.

gap = current_balance - (opening_balance + sum of amounts). current_balance is
correct, so a set of fixes explains an account when the sum of their effects
on the transaction total equals the gap.
"""

from itertools import combinations
from pathlib import Path

import pandas as pd

TOL = 0.005
MIN_AMOUNT, MAX_AMOUNT = 10, 900
PROVABLE = {"duplicate_transaction", "wrong_sign", "decimal_shift_x100"}
CAUSE_ORDER = ["duplicate_transaction", "wrong_sign", "decimal_shift_x100",
               "repeat_charge", "wrong_amount", "missing_transaction"]
OUT_COLUMNS = ["account_id", "cause_types", "record_ids", "confidence", "explanation"]


# ---------------------------------------------------------------- loading

def load_hard(data_dir="data_hard"):
    d = Path(data_dir)
    read = lambda f: pd.read_csv(d / f, dtype=str, keep_default_na=False)
    accounts, txns, notes = read("accounts.csv"), read("transactions.csv"), read("case_notes.csv")
    for col in ["opening_balance", "current_balance"]:
        accounts[col] = accounts[col].astype(float)
    txns = txns.reset_index(drop=True)
    txns["row_num"] = txns.index + 2
    txns["amount"] = txns["amount"].astype(float)
    return accounts, txns, notes


def annotate(txns):
    t = txns.copy()
    t["extra_copy"] = t.duplicated("transaction_id", keep="first")
    t["sign_bad"] = (((t["type"] == "deposit") & (t["amount"] <= 0))
                     | ((t["type"] == "withdrawal") & (t["amount"] >= 0)))
    return t


def broken_accounts(accounts, txns):
    totals = txns.groupby("account_id")["amount"].sum()
    a = accounts.copy()
    a["txn_total"] = a["account_id"].map(totals).fillna(0.0)
    a["gap"] = (a["current_balance"] - (a["opening_balance"] + a["txn_total"])).round(2)
    return a[a["gap"].abs() > TOL].reset_index(drop=True)


# ---------------------------------------------------------------- candidates

def _cand(cause, txn_id, delta, detail, amount=None):
    return {"cause": cause, "txn_id": txn_id, "delta": round(delta, 2),
            "detail": detail, "amount": amount}


def fixed_candidates(acct_txns):
    """Fixes whose effect doesn't depend on the gap."""
    t = acct_txns
    out = []
    for r in t[t["extra_copy"]].itertuples():
        out.append(_cand("duplicate_transaction", r.transaction_id, -r.amount,
                         f"remove extra copy at CSV row {r.row_num}"))
    for r in t[t["sign_bad"] & ~t["extra_copy"]].itertuples():
        out.append(_cand("wrong_sign", r.transaction_id, -2 * r.amount,
                         f"flip sign: {r.amount:.2f} -> {-r.amount:.2f}"))
    for r in t[~t["extra_copy"]].itertuples():
        small = r.amount / 100
        if abs(r.amount) > MAX_AMOUNT and MIN_AMOUNT <= abs(small) <= MAX_AMOUNT:
            out.append(_cand("decimal_shift_x100", r.transaction_id, small - r.amount,
                             f"amount / 100: {r.amount:.2f} -> {small:.2f}", small))
    base = t[~t["extra_copy"]].sort_values(["txn_date", "row_num"])
    for _, grp in base.groupby(["amount", "description"]):
        if grp["transaction_id"].nunique() < 2:
            continue
        first = grp.iloc[0]
        for r in grp.iloc[1:].itertuples():
            out.append(_cand("repeat_charge", r.transaction_id, -r.amount,
                             f"remove: same {r.amount:.2f} '{r.description}' as "
                             f"{first.transaction_id} ({first.txn_date})"))
    return out


def _digits(x):
    return f"{abs(x):.2f}"


def is_typo(a, b):
    """b is a with one digit changed or two adjacent digits swapped (same sign)."""
    if (a > 0) != (b > 0) or abs(a - b) < TOL:
        return False
    s, u = _digits(a), _digits(b)
    if len(s) != len(u):
        return False
    diff = [i for i, (x, y) in enumerate(zip(s, u)) if x != y]
    if len(diff) == 1:
        return True
    return (len(diff) == 2 and diff[1] == diff[0] + 1
            and s[diff[0]] == u[diff[1]] and s[diff[1]] == u[diff[0]])


def recurring_missing(acct_txns):
    """Amounts of monthly series (same description+amount, >=3 hits) with a month gap."""
    base = acct_txns[~acct_txns["extra_copy"]]
    out = []
    for (amount, desc), grp in base.groupby(["amount", "description"]):
        months = sorted(set(pd.to_datetime(grp["txn_date"]).dt.to_period("M")))
        if len(months) < 3:
            continue
        missing = sorted(set(pd.period_range(months[0], months[-1], freq="M")) - set(months))
        if missing:
            out.append((amount, desc, [str(m) for m in missing]))
    return out


def flex_candidates(acct_txns, residual, used_ids):
    """Gap-dependent fixes for a remaining residual."""
    out = []
    for r in acct_txns[~acct_txns["extra_copy"]].itertuples():
        if r.transaction_id in used_ids:
            continue
        new = round(r.amount + residual, 2)
        if is_typo(r.amount, new):
            out.append(_cand("wrong_amount", r.transaction_id, residual,
                             f"typo: {r.amount:.2f} -> {new:.2f}", new))
    for amount, desc, missing in recurring_missing(acct_txns):
        if abs(amount - residual) < TOL:
            out.append(_cand("missing_transaction", "", amount,
                             f"monthly '{desc}' {amount:.2f} missing in "
                             f"{', '.join(missing)}", amount))
    return out


# ---------------------------------------------------------------- search

def solutions(acct_txns, gap, max_fixes=3):
    """All fix sets (up to max_fixes) whose effects close the gap."""
    fixed = fixed_candidates(acct_txns)
    found = {}
    for k in range(0, max_fixes + 1):
        for combo in combinations(fixed, k):
            ids = [c["txn_id"] for c in combo]
            if len(set(ids)) != len(ids):
                continue
            residual = round(gap - sum(c["delta"] for c in combo), 2)
            options = []
            if abs(residual) < TOL and k:
                options.append(list(combo))
            elif k < max_fixes:
                options += [list(combo) + [f] for f in
                            flex_candidates(acct_txns, residual, set(ids))]
            for sol in options:
                key = frozenset((c["cause"], c["txn_id"]) for c in sol)
                found.setdefault(key, sorted(
                    sol, key=lambda c: (CAUSE_ORDER.index(c["cause"]), c["txn_id"])))
    return list(found.values())


def rank_key(sol):
    unprovable = sum(c["cause"] not in PROVABLE for c in sol)
    return (unprovable, len(sol),
            [CAUSE_ORDER.index(c["cause"]) for c in sol], [c["txn_id"] for c in sol])


def is_proven(sols):
    return len(sols) == 1 and all(c["cause"] in PROVABLE for c in sols[0])


def to_row(account_id, sol, confidence, explanation):
    if not sol:
        return {"account_id": account_id, "cause_types": "unknown", "record_ids": "",
                "confidence": confidence, "explanation": explanation}
    return {"account_id": account_id,
            "cause_types": ";".join(c["cause"] for c in sol),
            "record_ids": ";".join(c["txn_id"] for c in sol if c["txn_id"]),
            "confidence": confidence, "explanation": explanation}


def describe(sol):
    return "; ".join(f"{c['cause']} {c['txn_id'] or ''} ({c['detail']})".replace("  ", " ")
                     for c in sol)
