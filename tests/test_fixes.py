"""Tests for propose_fixes.py and approve.py using tiny made-up data."""

import pandas as pd
import pytest

from approve import (ApprovalError, apply_approved, approve, preview, reject,
                     set_value)
from checker import run_all
from propose_fixes import propose
from root_cause_prep import label_simple_findings


def make_tables():
    customers = pd.DataFrame([
        {"customer_id": "C1", "name": "A", "email": "a@example.com", "state": "NY"},
        {"customer_id": "C2", "name": "B", "email": None, "state": "ZZ"},
    ])
    accounts = pd.DataFrame([
        # A1: duplicate T1 (balance built without the copy)
        {"account_id": "A1", "customer_id": "C1", "type": "checking",
         "opened_date": "2025-01-01", "closed_date": None, "status": "open",
         "opening_balance": "1000.00", "current_balance": "1100.00"},
        # A2: T2 has wrong sign (should be +50)
        {"account_id": "A2", "customer_id": "C1", "type": "savings",
         "opened_date": "2025-01-01", "closed_date": None, "status": "open",
         "opening_balance": "500.00", "current_balance": "550.00"},
        # A3: balance wrong on its own
        {"account_id": "A3", "customer_id": "C2", "type": "checking",
         "opened_date": "2025-01-01", "closed_date": None, "status": "open",
         "opening_balance": "200.00", "current_balance": "999.99"},
        # A4: T4 was mistyped to A404; balance still includes its 70
        {"account_id": "A4", "customer_id": "C2", "type": "checking",
         "opened_date": "2025-01-01", "closed_date": None, "status": "open",
         "opening_balance": "100.00", "current_balance": "170.00"},
    ])
    txns = pd.DataFrame([
        {"transaction_id": "T1", "account_id": "A1", "txn_date": "2025-02-01",
         "type": "deposit", "amount": "100.00"},
        {"transaction_id": "T1", "account_id": "A1", "txn_date": "2025-02-01",
         "type": "deposit", "amount": "100.00"},
        {"transaction_id": "T2", "account_id": "A2", "txn_date": "2025-02-01",
         "type": "deposit", "amount": "-50.00"},
        {"transaction_id": "T3", "account_id": "A3", "txn_date": "2024-01-01",
         "type": "deposit", "amount": "20.00"},
        {"transaction_id": "T4", "account_id": "A404", "txn_date": "2025-03-01",
         "type": "deposit", "amount": "70.00"},
    ])
    return customers, accounts, txns


def fake_root_causes(findings, customers, accounts, txns):
    """Python labels plus hand-written 'Claude' balance answers."""
    labeled = label_simple_findings(findings, accounts, txns)
    balances = pd.DataFrame([
        {"record_id": "A1", "cause": "caused_by_transaction", "caused_by": "T1"},
        {"record_id": "A2", "cause": "caused_by_transaction", "caused_by": "T2"},
        {"record_id": "A3", "cause": "balance_wrong_on_own", "caused_by": ""},
        {"record_id": "A4", "cause": "caused_by_transaction", "caused_by": "T4"},
    ]).assign(table="accounts", rule="balance_mismatch", evidence_ids="x",
              confidence="medium", explanation="", source="claude", check_note="")
    return pd.concat([labeled, balances], ignore_index=True).fillna("")


@pytest.fixture
def setup():
    customers, accounts, txns = make_tables()
    findings = run_all(customers, accounts, txns).astype(str)
    rc = fake_root_causes(findings, customers, accounts, txns)
    fixes = propose(customers, accounts, txns, findings, rc).astype(str)
    return customers, accounts, txns, findings, fixes


def fix_for(fixes, record_id, action=None):
    rows = fixes[fixes["record_id"] == record_id]
    if action:
        rows = rows[rows["action"] == action]
    assert len(rows) == 1, rows
    return rows.iloc[0]


# ---------- propose ----------

def test_all_fixes_start_pending(setup):
    fixes = setup[-1]
    assert set(fixes["status"]) == {"pending"}
    assert fixes["fix_id"].is_unique


def test_duplicate_deletes_extra_copy_only(setup):
    f = fix_for(setup[-1], "T1")
    assert (f["action"], f["csv_row"], f["resolves"]) == ("delete_row", "3", "A1")


def test_sign_fix(setup):
    f = fix_for(setup[-1], "T2")
    assert (f["field"], f["current_value"], f["proposed_value"]) == \
        ("amount", "-50.00", "50.00")
    assert f["resolves"] == "A2"


def test_orphan_reassigned(setup):
    f = fix_for(setup[-1], "T4", "update")
    assert (f["field"], f["proposed_value"], f["confidence"]) == \
        ("account_id", "A4", "medium")


def test_standalone_balance_recomputed(setup):
    f = fix_for(setup[-1], "A3")
    assert (f["field"], f["proposed_value"]) == ("current_balance", "220.00")


def test_balances_caused_by_txn_get_no_own_fix(setup):
    fixes = setup[-1]
    assert not fixes["record_id"].isin(["A1", "A2", "A4"]).any()


def test_manual_reviews_have_no_value(setup):
    fixes = setup[-1]
    manual = fixes[fixes["action"] == "manual_review"]
    assert set(manual["record_id"]) == {"C2", "T3"}  # email, state, date
    assert set(manual["field"]) == {"email", "state", "txn_date"}
    assert (manual["proposed_value"] == "").all()


# ---------- approve / reject / set ----------

def test_approve_and_reject(setup):
    fixes = setup[-1]
    t1, t2 = fix_for(fixes, "T1")["fix_id"], fix_for(fixes, "T2")["fix_id"]
    fixes = approve(fixes, [t1], by="tester")
    fixes = reject(fixes, [t2], by="tester", note="nope")
    assert fix_for(fixes, "T1")["status"] == "approved"
    assert fix_for(fixes, "T1")["decided_by"] == "tester"
    assert fix_for(fixes, "T2")["status"] == "rejected"
    assert fix_for(fixes, "T2")["note"] == "nope"


def test_cannot_decide_twice(setup):
    fixes = setup[-1]
    fid = fix_for(fixes, "T1")["fix_id"]
    fixes = approve(fixes, [fid], by="tester")
    with pytest.raises(ApprovalError, match="already decided"):
        reject(fixes, [fid], by="tester")


def test_unknown_id_rejected(setup):
    with pytest.raises(ApprovalError, match="unknown"):
        approve(setup[-1], ["F999"], by="tester")


def test_manual_review_needs_value_before_approval(setup):
    fixes = setup[-1]
    fid = fix_for(fixes, "T3")["fix_id"]
    with pytest.raises(ApprovalError, match="need a value"):
        approve(fixes, [fid], by="tester")
    fixes = set_value(fixes, fid, "2025-03-01", by="tester")
    assert fix_for(fixes, "T3")["status"] == "pending"
    fixes = approve(fixes, [fid], by="tester")
    assert fix_for(fixes, "T3")["status"] == "approved"


def test_by_is_required(setup):
    with pytest.raises(ApprovalError, match="--by"):
        approve(setup[-1], [setup[-1].iloc[0]["fix_id"]], by="")


# ---------- preview ----------

def write_data(tmp_path, customers, accounts, txns):
    d = tmp_path / "data"
    d.mkdir()
    customers.to_csv(d / "customers.csv", index=False)
    accounts.to_csv(d / "accounts.csv", index=False)
    txns.to_csv(d / "transactions.csv", index=False)
    return d


def test_preview_applies_only_approved_and_leaves_data_alone(setup, tmp_path):
    customers, accounts, txns, _, fixes = setup
    data = write_data(tmp_path, customers, accounts, txns)
    before = {p.name: p.read_bytes() for p in data.iterdir()}

    ids = [fix_for(fixes, r, a)["fix_id"] for r, a in
           [("T1", None), ("T2", None), ("A3", None), ("T4", "update")]]
    fixes = approve(fixes, ids, by="tester")
    table = preview(fixes, data, tmp_path / "cleaned", log=lambda *_: None)

    assert {p.name: p.read_bytes() for p in data.iterdir()} == before
    after = table["after"]
    for rule in ["balance_mismatch", "txn_id_duplicate", "sign_mismatch",
                 "account_missing"]:
        assert after.get(rule, 0) == 0, rule
    assert after["date_out_of_window"] == 1  # still pending manual review
    cleaned = pd.read_csv(tmp_path / "cleaned" / "transactions.csv", dtype=str)
    assert len(cleaned) == 4  # extra copy of T1 removed


def test_preview_refuses_to_write_into_data(setup, tmp_path):
    customers, accounts, txns, _, fixes = setup
    data = write_data(tmp_path, customers, accounts, txns)
    with pytest.raises(ApprovalError, match="data folder"):
        apply_approved(fixes, data, data)


def test_apply_checks_row_matches_record(setup, tmp_path):
    customers, accounts, txns, _, fixes = setup
    data = write_data(tmp_path, customers, accounts, txns)
    fid = fix_for(fixes, "T2")["fix_id"]
    fixes = approve(fixes, [fid], by="tester")
    fixes.loc[fixes["fix_id"] == fid, "csv_row"] = "2"  # points at T1's row
    with pytest.raises(ApprovalError, match="is not T2"):
        apply_approved(fixes, data, tmp_path / "cleaned")
