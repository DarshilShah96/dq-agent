"""Read-only data quality tools, exposed over MCP by dq_mcp/server.py.

Plain functions so they can be tested directly. Inputs are checked against
fixed allow-lists; nothing here writes files or accepts a file path.
"""

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError

BASE = Path(__file__).resolve().parent.parent
DATASETS = {
    "data": "Easy: 50 planted errors, rule checks + 25 broken balances",
    "data_hard": "Hard: 40 broken balances, two-error accounts, staff notes",
    "data_hard_human": "Hard, with staff notes reworded by another model",
}
TABLES = {
    "data": ["customers", "accounts", "transactions"],
    "data_hard": ["customers", "accounts", "transactions", "case_notes"],
    "data_hard_human": ["customers", "accounts", "transactions", "case_notes"],
}
MAX_TEXT = 120
MAX_NOTE = 2000  # staff notes are evidence: never cut them short


class ToolError(MCPToolError, ValueError):
    """Bad input. MCP passes this message to the caller; other crashes stay hidden."""


def check_dataset(dataset):
    if dataset not in DATASETS:
        raise ToolError(f"unknown dataset {dataset!r}; choose one of {sorted(DATASETS)}")
    return dataset


def check_table(dataset, table):
    check_dataset(dataset)
    if table not in TABLES[dataset]:
        raise ToolError(f"unknown table {table!r} for {dataset}; "
                        f"choose one of {TABLES[dataset]}")
    return table


@lru_cache(maxsize=None)
def _read(dataset, table):
    return pd.read_csv(BASE / dataset / f"{table}.csv", dtype=str, keep_default_na=False)


def read_table(dataset, table):
    check_table(dataset, table)
    return _read(dataset, table).copy()


def _clip(value, limit=MAX_TEXT):
    s = str(value)
    return s if len(s) <= limit else s[:limit - 1] + "…"


# ---------------------------------------------------------------- tools

def list_datasets():
    """Datasets available to inspect, with their tables and row counts."""
    return {"datasets": [
        {"name": name, "description": desc,
         "tables": {t: len(_read(name, t)) for t in TABLES[name]}}
        for name, desc in DATASETS.items()]}


def _kind(values):
    vals = values[values != ""]
    if vals.empty:
        return "empty"
    if pd.to_numeric(vals, errors="coerce").notna().all():
        return "number"
    if (vals.str.fullmatch(r"\d{4}-\d{2}-\d{2}")).all():
        return "date"
    return "text"


def profile_table(dataset, table):
    """Per-column profile: type, blanks, distinct values, min/max, examples."""
    df = read_table(dataset, table)
    cols = []
    for name in df.columns:
        s = df[name]
        kind = _kind(s)
        filled = s[s != ""]
        col = {"column": name, "type": kind, "blank": int((s == "").sum()),
               "distinct": int(filled.nunique()),
               "examples": [_clip(v) for v in filled.drop_duplicates().head(3)]}
        if kind == "number":
            nums = pd.to_numeric(filled)
            col.update(min=float(nums.min()), max=float(nums.max()))
        elif kind == "date":
            col.update(min=filled.min(), max=filled.max())
        cols.append(col)
    return {"dataset": dataset, "table": table, "rows": len(df), "columns": cols}


# ---------------------------------------------------------------- step 2

ID_COLUMN = {"customers": "customer_id", "accounts": "account_id",
             "transactions": "transaction_id", "case_notes": "account_id"}
ID_PATTERN = re.compile(r"[A-Z]\d{3,6}")
MAX_IDS, MAX_FINDINGS = 20, 100


@lru_cache(maxsize=None)
def _findings(dataset):
    from checker import run_all
    t = _read(dataset, "transactions")
    return run_all(_read(dataset, "customers"), _read(dataset, "accounts"),
                   t.drop(columns=[c for c in t.columns if c == "description"]))


def run_checks(dataset, rule=None, limit=20):
    """Rule-check findings: counts per rule plus the first `limit` findings."""
    check_dataset(dataset)
    f = _findings(dataset)
    if rule is not None:
        if rule not in set(f["rule"]):
            raise ToolError(f"unknown rule {rule!r}; rules found: {sorted(set(f['rule']))}")
        f = f[f["rule"] == rule]
    limit = max(1, min(int(limit), MAX_FINDINGS))
    out = {"dataset": dataset, "total": len(f),
           "counts": f.groupby("rule").size().to_dict(),
           "findings": [{k: _clip(v) for k, v in r.items()}
                        for r in f.head(limit).to_dict("records")],
           "truncated": len(f) > limit}
    if dataset != "data":
        out["note"] = ("On hard datasets, amounts above 900 and equal charges can be "
                       "real; only broken balances (balance_mismatch) are errors for sure.")
    return out


def get_records(dataset, table, ids):
    """Exact rows for up to 20 IDs (for case_notes, IDs are account IDs)."""
    check_table(dataset, table)
    ids = list(dict.fromkeys(ids))
    if not ids or len(ids) > MAX_IDS:
        raise ToolError(f"pass 1 to {MAX_IDS} ids")
    bad = [i for i in ids if not ID_PATTERN.fullmatch(str(i))]
    if bad:
        raise ToolError(f"invalid id format: {bad[:5]}")
    df = read_table(dataset, table)
    rows = df[df[ID_COLUMN[table]].isin(ids)]
    found = set(rows[ID_COLUMN[table]])
    return {"dataset": dataset, "table": table,
            "records": [{k: _clip(v, MAX_NOTE if k == "note" else MAX_TEXT)
                         for k, v in r.items()} for r in rows.to_dict("records")],
            "not_found": [i for i in ids if i not in found]}


# ---------------------------------------------------------------- steps 3-4

FIX_TYPES = ["duplicate_transaction", "wrong_sign", "decimal_shift_x100",
             "repeat_charge", "wrong_amount", "missing_transaction"]


@lru_cache(maxsize=None)
def _ledger(dataset):
    """(accounts with gap, annotated transactions, notes) for a dataset."""
    from hard_prep import annotate, broken_accounts
    accounts = _read(dataset, "accounts").copy()
    for col in ["opening_balance", "current_balance"]:
        accounts[col] = accounts[col].astype(float)
    t = _read(dataset, "transactions").copy().reset_index(drop=True)
    t["row_num"] = t.index + 2
    t["amount"] = pd.to_numeric(t["amount"], errors="coerce")
    if "description" not in t.columns:
        t["description"] = ""
    t = annotate(t)
    notes = (_read(dataset, "case_notes") if "case_notes" in TABLES[dataset]
             else pd.DataFrame(columns=["account_id", "note_date", "note"]))
    totals = t.groupby("account_id")["amount"].sum()
    accounts["txn_total"] = accounts["account_id"].map(totals).fillna(0.0)
    accounts["gap"] = (accounts["current_balance"]
                       - (accounts["opening_balance"] + accounts["txn_total"])).round(2)
    return accounts.set_index("account_id", drop=False), t, notes


def _packet(dataset, account_id):
    from hard_claude import build_packet
    check_dataset(dataset)
    if not ID_PATTERN.fullmatch(str(account_id)):
        raise ToolError(f"invalid account id {account_id!r}")
    accounts, t, notes = _ledger(dataset)
    if account_id not in accounts.index:
        raise ToolError(f"account {account_id} not found in {dataset}")
    a = accounts.loc[account_id]
    acct_txns = t[t["account_id"] == account_id]
    packet = build_packet(a, acct_txns, notes[notes["account_id"] == account_id])
    return packet, acct_txns


def explain_balance(dataset, account_id):
    """Evidence for one account: gap, transactions with flags, candidate fixes,
    fix combinations that close the gap, and staff notes."""
    packet, _ = _packet(dataset, account_id)
    packet["reconciles"] = abs(packet["gap"]) < 0.005
    if packet["reconciles"]:
        packet["closing_combinations_unranked"] = []
    accounts, t, _ = _ledger(dataset)
    orphans = t[~t["account_id"].isin(accounts.index)]
    packet["orphan_transactions_matching_gap"] = [
        {"transaction_id": r.transaction_id, "account_id": r.account_id,
         "amount": float(r.amount)}
        for r in orphans.itertuples() if abs(r.amount - packet["gap"]) < 0.005]
    for n in packet["staff_notes"]:
        n["note"] = _clip(n["note"], MAX_NOTE)
    return packet


def validate_fix(dataset, account_id, fixes, note_ids=()):
    """Check a proposed root cause against the data. Each fix is
    {cause_type, transaction_id, amount}. Returns valid + reason."""
    from hard_claude import validate
    packet, acct_txns = _packet(dataset, account_id)
    clean = []
    for f in fixes:
        if f.get("cause_type") not in FIX_TYPES:
            raise ToolError(f"cause_type must be one of {FIX_TYPES}")
        clean.append({"cause_type": f["cause_type"],
                      "transaction_id": str(f.get("transaction_id") or ""),
                      "amount": f.get("amount")})
    answer = {"account_id": account_id, "fixes": clean, "note_ids": list(note_ids),
              "confidence": "low", "explanation": ""}
    row, extra = validate(answer, packet, acct_txns)
    valid = not extra["check_note"] and (bool(clean) or packet["gap"] != 0)
    return {"account_id": account_id, "gap": packet["gap"], "valid": valid,
            "reason": extra["check_note"] or ("fixes close the gap" if clean
                                              else "no fixes: answer is unknown"),
            "cause_types": row["cause_types"], "record_ids": row["record_ids"]}
