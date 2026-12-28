"""Tests for root_cause_prep.py and root_cause_agent.py.

Tiny made-up data only; Claude is replaced by a fake runner (no real calls).
"""

import json
import subprocess

import pandas as pd
import pytest

import root_cause_agent
from checker import run_all
from root_cause_agent import investigate, run_claude_cli
from root_cause_prep import (build_balance_evidence, date_cause,
                             label_simple_findings, validate)


def accounts(current="1100.00", closed=None):
    return pd.DataFrame([{"account_id": "A1", "customer_id": "C1", "type": "checking",
                          "opened_date": "2025-01-01", "closed_date": closed,
                          "status": "open", "opening_balance": "1000.00",
                          "current_balance": current}])


def customers():
    return pd.DataFrame([{"customer_id": "C1", "name": "A",
                          "email": "a@example.com", "state": "NY"}])


def txn(tid, amount, ttype=None, date="2025-02-01", account="A1"):
    ttype = ttype or ("deposit" if not str(amount).startswith("-") else "withdrawal")
    return {"transaction_id": tid, "account_id": account, "txn_date": date,
            "type": ttype, "amount": str(amount)}


def scenario(txns, current="1100.00", closed=None):
    acc, tx = accounts(current, closed), pd.DataFrame(txns)
    findings = run_all(customers(), acc, tx).astype(str)
    return findings, acc, tx


def closing(packet):
    return {c["transaction_id"] for c in packet["candidates"] if c["closes_gap"]}


# ---------- Python labels ----------

@pytest.mark.parametrize("txn_date,closed,expected", [
    ("2024-12-01", None, "before_opening"),
    ("2026-12-05", None, "future_date"),
    ("2025-08-01", "2025-06-30", "after_closing"),
])
def test_date_cause(txn_date, closed, expected):
    opened = pd.Timestamp("2025-01-01")
    closed = pd.Timestamp(closed) if closed else pd.NaT
    assert date_cause(pd.Timestamp(txn_date), opened, closed) == expected


def test_label_simple_findings_skips_balances_and_labels_dates():
    findings, acc, tx = scenario([txn("T1", "100.00", date="2024-06-01")])
    labeled = label_simple_findings(findings, acc, tx)
    assert list(labeled["record_id"]) == ["T1"]
    row = labeled.iloc[0]
    assert row["cause"] == "before_opening"
    assert row["evidence_ids"] == "T1;A1"
    assert row["source"] == "python"


# ---------- evidence math ----------

def test_duplicate_closes_gap():
    findings, acc, tx = scenario([txn("T1", "100.00"), txn("T1", "100.00")])
    [packet] = build_balance_evidence(findings, acc, tx)
    assert packet["gap"] == -100.0
    assert closing(packet) == {"T1"}


def test_sign_flip_closes_gap():
    findings, acc, tx = scenario([txn("T1", "-100.00", ttype="deposit")])
    [packet] = build_balance_evidence(findings, acc, tx)
    assert packet["gap"] == 200.0
    assert closing(packet) == {"T1"}


def test_out_of_range_implied_amount():
    findings, acc, tx = scenario([txn("T1", "10000.00")])  # balance built with 100
    [packet] = build_balance_evidence(findings, acc, tx)
    [cand] = packet["candidates"]
    assert "implied 100.00 (normal)" in cand["fix"]
    assert cand["closes_gap"]


def test_orphan_transaction_matches_gap():
    # T9's account_id was mistyped; A1's balance still includes its 100.
    findings, acc, tx = scenario([txn("T9", "100.00", account="A404")])
    [packet] = build_balance_evidence(findings, acc, tx)
    assert closing(packet) == {"T9"}
    assert "orphan" in packet["candidates"][0]["fix"]


def test_standalone_wrong_balance_has_no_closing_candidate():
    findings, acc, tx = scenario([txn("T1", "100.00")], current="1234.56")
    [packet] = build_balance_evidence(findings, acc, tx)
    assert packet["candidates"] == []


# ---------- validation of Claude's answer ----------

@pytest.fixture
def dup_packet():
    findings, acc, tx = scenario([txn("T1", "100.00"), txn("T1", "100.00")])
    return build_balance_evidence(findings, acc, tx)[0]


def answer(cause, ids, confidence="high"):
    return {"account_id": "A1", "cause": cause, "record_ids": ids,
            "confidence": confidence, "explanation": "x"}


def test_validate_accepts_correct_link(dup_packet):
    row = validate(answer("caused_by_transaction", ["T1", "A1"]), dup_packet)
    assert (row["cause"], row["caused_by"], row["check_note"]) == \
        ("caused_by_transaction", "T1", "")


def test_validate_rejects_invented_id(dup_packet):
    row = validate(answer("caused_by_transaction", ["T999"]), dup_packet)
    assert row["cause"] == "unknown"
    assert "T999" in row["check_note"]


def test_validate_rejects_wrong_on_own_when_candidate_closes_gap(dup_packet):
    row = validate(answer("balance_wrong_on_own", ["A1"]), dup_packet)
    assert row["cause"] == "unknown"
    assert "close the gap" in row["check_note"]


def test_validate_rejects_link_that_does_not_close_gap():
    findings, acc, tx = scenario([txn("T1", "100.00")], current="1234.56")
    [packet] = build_balance_evidence(findings, acc, tx)
    row = validate(answer("caused_by_transaction", ["T1"]), packet)
    assert row["cause"] == "unknown"


def test_validate_missing_answer(dup_packet):
    row = validate(None, dup_packet)
    assert row["cause"] == "unknown"
    assert "no answer" in row["check_note"]


# ---------- batching with a fake Claude ----------

def test_investigate_batches_and_validates():
    packets = [{"account_id": f"A{i}", "transactions": [], "candidates": []}
               for i in range(7)]
    calls = []

    def fake_runner(prompt):
        batch = json.loads(prompt[prompt.index("["):])
        calls.append([p["account_id"] for p in batch])
        return {"results": [answer("unknown", [], "low") | {"account_id": p["account_id"]}
                            for p in batch[:-1]]}, None  # drops last one

    rows = investigate(packets, runner=fake_runner, batch_size=5, log=lambda *_: None)
    assert [len(c) for c in calls] == [5, 2]
    assert len(rows) == 7
    assert rows[4]["check_note"] == "no answer returned for this account"


def test_run_claude_cli_has_no_tools_and_no_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        out = {"is_error": False, "structured_output": {"results": []}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setattr(root_cause_agent.subprocess, "run", fake_run)
    result, _ = run_claude_cli("prompt")
    assert result == {"results": []}
    cmd = seen["cmd"]
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert "--strict-mcp-config" in cmd
    assert "ANTHROPIC_API_KEY" not in seen["env"]


def test_evidence_serializes_as_plain_json_types(dup_packet):
    text = json.dumps(dup_packet)  # no default=str: fails on numpy types
    assert '"closes_gap": true' in text
