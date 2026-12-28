"""Step 1: rule checker.

Runs every clean-data rule from README.md against the CSVs in data/ and
writes findings to findings.csv. Never modifies anything in data/.

Usage: python checker.py [data_dir] [output_csv]
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

AS_OF_DATE = "2026-12-01"
VALID_STATES = ["NC", "NJ", "NY", "TX", "GA", "FL", "IL", "VA"]
MIN_AMOUNT, MAX_AMOUNT = 10, 900
BALANCE_TOLERANCE = 0.01
COLUMNS = ["record_id", "table", "rule", "severity", "evidence"]


def _finding(record_id, table, rule, severity, evidence):
    return {"record_id": record_id, "table": table, "rule": rule,
            "severity": severity, "evidence": evidence}


def _sql(query, **tables):
    """Run a DuckDB query over the given pandas DataFrames."""
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    return con.execute(query).df()


def prepare(customers, accounts, transactions):
    """Copy inputs and parse numeric/date columns (bad values become NaN/NaT)."""
    customers = customers.copy()
    accounts = accounts.copy()
    transactions = transactions.copy().reset_index(drop=True)
    transactions["row_num"] = transactions.index + 2  # line number in the CSV
    for col in ["opening_balance", "current_balance"]:
        accounts[col] = pd.to_numeric(accounts[col], errors="coerce")
    for col in ["opened_date", "closed_date"]:
        accounts[col] = pd.to_datetime(accounts[col], errors="coerce")
    transactions["amount_num"] = pd.to_numeric(transactions["amount"], errors="coerce")
    transactions["txn_date_parsed"] = pd.to_datetime(transactions["txn_date"], errors="coerce")
    return customers, accounts, transactions


# ---------- customers ----------

def check_email_missing(customers):
    email = customers["email"].fillna("").astype(str).str.strip()
    return [_finding(r.customer_id, "customers", "email_missing", "medium",
                     "email is blank")
            for r in customers[email == ""].itertuples()]


def check_state_invalid(customers):
    bad = customers[~customers["state"].isin(VALID_STATES)]
    return [_finding(r.customer_id, "customers", "state_invalid", "medium",
                     f"state={r.state!r} not in {','.join(VALID_STATES)}")
            for r in bad.itertuples()]


# ---------- transactions ----------

def check_txn_id_duplicate(transactions):
    """Flag every copy after the first occurrence of a transaction_id."""
    dup = transactions[transactions.duplicated("transaction_id", keep="first")]
    findings = []
    for r in dup.itertuples():
        first = transactions[transactions["transaction_id"] == r.transaction_id].iloc[0]
        findings.append(_finding(
            r.transaction_id, "transactions", "txn_id_duplicate", "high",
            f"transaction_id repeated at CSV row {r.row_num} "
            f"(first seen at row {first.row_num}); amount={r.amount}, date={r.txn_date}"))
    return findings


def check_account_missing(transactions, accounts):
    bad = _sql("""
        SELECT t.transaction_id, t.account_id
        FROM t LEFT JOIN a ON t.account_id = a.account_id
        WHERE a.account_id IS NULL
    """, t=transactions[["transaction_id", "account_id"]], a=accounts[["account_id"]])
    return [_finding(r.transaction_id, "transactions", "account_missing", "high",
                     f"account_id={r.account_id} not found in accounts")
            for r in bad.itertuples()]


def check_invalid_value(transactions):
    """Unparseable amount/date or unknown type, so other rules can't judge the row."""
    findings = []
    for r in transactions.itertuples():
        problems = []
        if pd.isna(r.amount_num):
            problems.append(f"amount={r.amount!r} is not a number")
        if pd.isna(r.txn_date_parsed):
            problems.append(f"txn_date={r.txn_date!r} is not a valid date")
        if r.type not in ("deposit", "withdrawal"):
            problems.append(f"type={r.type!r} is not deposit/withdrawal")
        if problems:
            findings.append(_finding(r.transaction_id, "transactions",
                                     "invalid_value", "high", "; ".join(problems)))
    return findings


def check_sign_mismatch(transactions):
    t = transactions
    bad = t[((t["type"] == "deposit") & (t["amount_num"] <= 0))
            | ((t["type"] == "withdrawal") & (t["amount_num"] >= 0))]
    return [_finding(r.transaction_id, "transactions", "sign_mismatch", "high",
                     f"type={r.type} but amount={r.amount_num:.2f}")
            for r in bad.itertuples()]


def check_amount_out_of_range(transactions):
    size = transactions["amount_num"].abs()
    bad = transactions[size.notna() & ((size < MIN_AMOUNT) | (size > MAX_AMOUNT))]
    return [_finding(r.transaction_id, "transactions", "amount_out_of_range", "low",
                     f"|amount|={abs(r.amount_num):.2f} outside normal "
                     f"{MIN_AMOUNT}-{MAX_AMOUNT}")
            for r in bad.itertuples()]


def check_date_out_of_window(transactions, accounts):
    bad = _sql(f"""
        SELECT t.transaction_id, t.account_id, t.txn_date_parsed AS txn_date,
               a.opened_date, a.closed_date,
               COALESCE(a.closed_date, TIMESTAMP '{AS_OF_DATE}') AS window_end
        FROM t JOIN a ON t.account_id = a.account_id
        WHERE t.txn_date_parsed IS NOT NULL
          AND (t.txn_date_parsed < a.opened_date
               OR t.txn_date_parsed > COALESCE(a.closed_date, TIMESTAMP '{AS_OF_DATE}'))
    """, t=transactions[["transaction_id", "account_id", "txn_date_parsed"]],
        a=accounts[["account_id", "opened_date", "closed_date"]])
    findings = []
    for r in bad.itertuples():
        end_label = "closed" if pd.notna(r.closed_date) else "as-of"
        findings.append(_finding(
            r.transaction_id, "transactions", "date_out_of_window", "high",
            f"txn_date={r.txn_date:%Y-%m-%d} outside account {r.account_id} window "
            f"opened {r.opened_date:%Y-%m-%d} to {end_label} {r.window_end:%Y-%m-%d}"))
    return findings


# ---------- accounts ----------

def check_balance_mismatch(accounts, transactions):
    bad = _sql(f"""
        SELECT a.account_id, a.opening_balance, a.current_balance,
               COALESCE(s.total, 0) AS txn_total, COALESCE(s.n, 0) AS n_txns,
               ROUND(a.opening_balance + COALESCE(s.total, 0), 2) AS expected
        FROM a LEFT JOIN (
            SELECT account_id, SUM(amount_num) AS total, COUNT(*) AS n
            FROM t GROUP BY account_id
        ) s ON a.account_id = s.account_id
        WHERE a.opening_balance IS NULL OR a.current_balance IS NULL
           OR ABS(a.current_balance - (a.opening_balance + COALESCE(s.total, 0)))
              >= {BALANCE_TOLERANCE}
    """, a=accounts[["account_id", "opening_balance", "current_balance"]],
        t=transactions[["account_id", "amount_num"]])
    findings = []
    for r in bad.itertuples():
        if pd.isna(r.expected) or pd.isna(r.current_balance):
            evidence = (f"cannot compute: opening_balance={r.opening_balance}, "
                        f"current_balance={r.current_balance}")
        else:
            evidence = (f"expected {r.expected:.2f} (opening {r.opening_balance:.2f} + "
                        f"{r.n_txns} txns totaling {r.txn_total:.2f}), "
                        f"got {r.current_balance:.2f} "
                        f"(diff {r.current_balance - r.expected:+.2f})")
        findings.append(_finding(r.account_id, "accounts", "balance_mismatch",
                                 "high", evidence))
    return findings


def run_all(customers, accounts, transactions):
    """Run every rule and return a findings DataFrame."""
    customers, accounts, transactions = prepare(customers, accounts, transactions)
    findings = (
        check_email_missing(customers)
        + check_state_invalid(customers)
        + check_txn_id_duplicate(transactions)
        + check_account_missing(transactions, accounts)
        + check_invalid_value(transactions)
        + check_sign_mismatch(transactions)
        + check_amount_out_of_range(transactions)
        + check_date_out_of_window(transactions, accounts)
        + check_balance_mismatch(accounts, transactions)
    )
    return pd.DataFrame(findings, columns=COLUMNS)


def load(data_dir):
    data_dir = Path(data_dir)
    read = lambda name: pd.read_csv(data_dir / name, dtype=str, keep_default_na=False,
                                    na_values=[""])
    return read("customers.csv"), read("accounts.csv"), read("transactions.csv")


def main(data_dir="data", out_path="findings.csv"):
    findings = run_all(*load(data_dir))
    findings.to_csv(out_path, index=False)
    print(f"Wrote {len(findings)} findings to {out_path}")
    print(findings.groupby(["table", "rule", "severity"]).size().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
