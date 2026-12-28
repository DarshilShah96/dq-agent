"""Tests for checker.py using tiny made-up tables (never the real data/)."""

import pandas as pd
import pytest

from checker import COLUMNS, main, run_all


def make_customers(rows=None):
    rows = rows if rows is not None else [{"customer_id": "C1", "name": "Ann Test",
                     "email": "ann@example.com", "state": "NY"}]
    return pd.DataFrame(rows)


def make_accounts(rows=None):
    rows = rows if rows is not None else [{"account_id": "A1", "customer_id": "C1", "type": "checking",
                     "opened_date": "2025-01-01", "closed_date": None,
                     "status": "open", "opening_balance": "1000.00",
                     "current_balance": "1100.00"}]
    return pd.DataFrame(rows)


def make_txns(rows=None):
    rows = rows if rows is not None else [
        {"transaction_id": "T1", "account_id": "A1", "txn_date": "2025-02-01",
         "type": "deposit", "amount": "150.00"},
        {"transaction_id": "T2", "account_id": "A1", "txn_date": "2025-03-01",
         "type": "withdrawal", "amount": "-50.00"},
    ]
    return pd.DataFrame(rows)


def rules_for(findings, record_id):
    return set(findings.loc[findings["record_id"] == record_id, "rule"])


def test_clean_data_has_no_findings():
    findings = run_all(make_customers(), make_accounts(), make_txns())
    assert list(findings.columns) == COLUMNS
    assert findings.empty


# ---------- customers ----------

@pytest.mark.parametrize("email", [None, "", "   "])
def test_email_missing(email):
    customers = make_customers([{"customer_id": "C9", "name": "X",
                                 "email": email, "state": "TX"}])
    findings = run_all(customers, make_accounts(), make_txns())
    assert rules_for(findings, "C9") == {"email_missing"}


@pytest.mark.parametrize("state", ["CA", "ny", "", None])
def test_state_invalid(state):
    customers = make_customers([{"customer_id": "C9", "name": "X",
                                 "email": "x@example.com", "state": state}])
    findings = run_all(customers, make_accounts(), make_txns())
    assert rules_for(findings, "C9") == {"state_invalid"}


# ---------- transactions ----------

def test_duplicate_flags_only_extra_copies():
    txns = make_txns()
    txns = pd.concat([txns, txns.iloc[[0]], txns.iloc[[0]]], ignore_index=True)
    findings = run_all(make_customers(), make_accounts(), txns)
    dups = findings[findings["rule"] == "txn_id_duplicate"]
    assert list(dups["record_id"]) == ["T1", "T1"]  # 3 copies -> 2 extras
    assert "row 4" in dups.iloc[0]["evidence"]
    assert "first seen at row 2" in dups.iloc[0]["evidence"]


def test_account_missing():
    txns = make_txns()
    txns.loc[0, "account_id"] = "A404"
    findings = run_all(make_customers(), make_accounts(), txns)
    assert "account_missing" in rules_for(findings, "T1")
    assert "A404" in findings.loc[findings["rule"] == "account_missing", "evidence"].iloc[0]


@pytest.mark.parametrize("txn_type,amount", [("deposit", "-150.00"),
                                             ("withdrawal", "50.00"),
                                             ("deposit", "0")])
def test_sign_mismatch(txn_type, amount):
    txns = make_txns([{"transaction_id": "T9", "account_id": "A1",
                       "txn_date": "2025-02-01", "type": txn_type, "amount": amount}])
    findings = run_all(make_customers(), make_accounts(), txns)
    assert "sign_mismatch" in rules_for(findings, "T9")


@pytest.mark.parametrize("amount,flagged", [("5.00", True), ("-9.99", True),
                                            ("10.00", False), ("900.00", False),
                                            ("900.01", True), ("-5000", True)])
def test_amount_out_of_range(amount, flagged):
    txn_type = "deposit" if not amount.startswith("-") else "withdrawal"
    txns = make_txns([{"transaction_id": "T9", "account_id": "A1",
                       "txn_date": "2025-02-01", "type": txn_type, "amount": amount}])
    findings = run_all(make_customers(), make_accounts(), txns)
    assert ("amount_out_of_range" in rules_for(findings, "T9")) == flagged
    if flagged:
        assert findings.loc[findings["rule"] == "amount_out_of_range",
                            "severity"].iloc[0] == "low"


@pytest.mark.parametrize("txn_date,closed_date,flagged", [
    ("2024-12-31", None, True),          # before opening
    ("2025-01-01", None, False),         # on opening day
    ("2026-12-01", None, False),         # open account, on as-of date
    ("2026-12-02", None, True),          # open account, after as-of date
    ("2025-06-30", "2025-06-30", False), # on closing day
    ("2025-07-01", "2025-06-30", True),  # after closing
])
def test_date_out_of_window(txn_date, closed_date, flagged):
    accounts = make_accounts()
    accounts.loc[0, "closed_date"] = closed_date
    txns = make_txns([{"transaction_id": "T9", "account_id": "A1",
                       "txn_date": txn_date, "type": "deposit", "amount": "100.00"}])
    findings = run_all(make_customers(), accounts, txns)
    assert ("date_out_of_window" in rules_for(findings, "T9")) == flagged


def test_invalid_values_are_flagged_not_crashing():
    txns = make_txns([{"transaction_id": "T9", "account_id": "A1",
                       "txn_date": "not-a-date", "type": "refund", "amount": "abc"}])
    findings = run_all(make_customers(), make_accounts(), txns)
    row = findings[findings["record_id"] == "T9"]
    assert list(row["rule"]) == ["invalid_value"]
    evidence = row["evidence"].iloc[0]
    assert "amount" in evidence and "txn_date" in evidence and "type" in evidence


# ---------- accounts ----------

def test_balance_mismatch():
    accounts = make_accounts()
    accounts.loc[0, "current_balance"] = "1200.00"
    findings = run_all(make_customers(), accounts, make_txns())
    bal = findings[findings["rule"] == "balance_mismatch"]
    assert list(bal["record_id"]) == ["A1"]
    assert "expected 1100.00" in bal.iloc[0]["evidence"]
    assert "diff +100.00" in bal.iloc[0]["evidence"]


def test_balance_within_one_cent_is_ok():
    accounts = make_accounts()
    accounts.loc[0, "current_balance"] = "1100.004"
    findings = run_all(make_customers(), accounts, make_txns())
    assert findings.empty


def test_account_with_no_transactions():
    accounts = make_accounts()
    accounts.loc[0, "current_balance"] = "1000.00"
    findings = run_all(make_customers(), accounts, make_txns([]).reindex(
        columns=["transaction_id", "account_id", "txn_date", "type", "amount"]))
    assert findings.empty


def test_duplicate_also_breaks_balance():
    """A duplicated txn is counted in the sum, so the balance is off too."""
    txns = make_txns()
    txns = pd.concat([txns, txns.iloc[[0]]], ignore_index=True)
    findings = run_all(make_customers(), make_accounts(), txns)
    assert rules_for(findings, "T1") == {"txn_id_duplicate"}
    assert rules_for(findings, "A1") == {"balance_mismatch"}


# ---------- end to end ----------

def test_main_writes_csv_and_leaves_inputs_alone(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    make_customers([{"customer_id": "C1", "name": "A", "email": "",
                     "state": "NY"}]).to_csv(data / "customers.csv", index=False)
    make_accounts().to_csv(data / "accounts.csv", index=False)
    make_txns().to_csv(data / "transactions.csv", index=False)
    before = {p.name: p.read_bytes() for p in data.iterdir()}

    out = tmp_path / "findings.csv"
    main(data, out)

    result = pd.read_csv(out)
    assert list(result.columns) == COLUMNS
    assert list(result["rule"]) == ["email_missing"]
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before
