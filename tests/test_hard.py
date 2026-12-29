"""Tests for the hard-dataset solvers. Made-up data; Claude is faked."""

import json

import pandas as pd
import pytest

import hard_claude
from hard_claude import build_packet, investigate, split_accounts, validate
from hard_prep import annotate, broken_accounts, is_typo, solutions
from hard_python import solve_all

N = iter(range(1, 10_000))


def tx(acct, amount, ttype=None, date="2026-03-05", desc="Corner Pharmacy", tid=None):
    ttype = ttype or ("deposit" if amount > 0 else "withdrawal")
    return {"transaction_id": tid or f"T{next(N):05d}", "account_id": acct,
            "txn_date": date, "type": ttype, "amount": float(amount),
            "description": desc}


def account(acct, opening, current):
    return {"account_id": acct, "customer_id": "C1", "type": "checking",
            "opened_date": "2025-01-01", "closed_date": "", "status": "open",
            "opening_balance": float(opening), "current_balance": float(current)}


def frames(accts, txns, notes=()):
    t = pd.DataFrame(txns).reset_index(drop=True)
    t["row_num"] = t.index + 2
    n = pd.DataFrame(list(notes), columns=["account_id", "note_date", "note"])
    return pd.DataFrame(accts), annotate(t), n


def solve(accts, txns):
    a, t, _ = frames(accts, txns)
    return solve_all(a, t.drop(columns=["extra_copy", "sign_bad"])).set_index("account_id")


# ---------------------------------------------------------------- python solver

def test_duplicate():
    d = tx("A1", -50, tid="TD")
    out = solve([account("A1", 1000, 950)], [d, dict(d)])
    assert out.loc["A1", ["cause_types", "record_ids", "confidence"]].tolist() == \
        ["duplicate_transaction", "TD", "high"]


def test_two_errors_at_once():
    txns = [tx("A1", -50, ttype="deposit", tid="TS"),      # should be +50
            tx("A1", -20000, tid="TX")]                     # should be -200
    out = solve([account("A1", 1000, 1000 + 50 - 200)], txns)
    assert sorted(out.loc["A1", "cause_types"].split(";")) == \
        ["decimal_shift_x100", "wrong_sign"]
    assert out.loc["A1", "confidence"] == "high"


def test_big_amount_on_balanced_account_is_not_flagged():
    out = solve([account("A1", 1000, 6000)], [tx("A1", 5000)])
    assert out.empty


def test_equal_charges_left_alone_unless_needed():
    a = tx("A1", -40, date="2026-03-01")
    b = tx("A1", -40, date="2026-03-02")
    assert solve([account("A1", 1000, 920)], [a, b]).empty
    out = solve([account("A1", 1000, 960)], [a, b])
    assert (out.loc["A1", "cause_types"], out.loc["A1", "record_ids"]) == \
        ("repeat_charge", b["transaction_id"])
    assert out.loc["A1", "confidence"] == "medium"


def test_wrong_amount_typo():
    t = tx("A1", -123.45, tid="TT")             # real amount -132.45
    out = solve([account("A1", 1000, 1000 - 132.45)], [t])
    assert (out.loc["A1", "cause_types"], out.loc["A1", "record_ids"]) == \
        ("wrong_amount", "TT")


def test_missing_monthly_transaction():
    pay = [tx("A1", 2500, date=f"2026-{m:02d}-01", desc="Payroll") for m in (1, 2, 4, 5)]
    out = solve([account("A1", 0, 2500 * 5)], pay)
    assert out.loc["A1", "cause_types"] == "missing_transaction"
    assert out.loc["A1", "record_ids"] == ""


def test_no_fix_is_unknown():
    out = solve([account("A1", 1000, 1234.56)], [tx("A1", -77.77)])
    assert out.loc["A1", "cause_types"] == "unknown"


def test_tie_gets_low_confidence():
    # two different repeat pairs, each alone closes the gap
    txns = [tx("A1", -60, desc="Pine Gym", date="2026-03-01"),
            tx("A1", -60, desc="Pine Gym", date="2026-03-02"),
            tx("A1", -60, desc="Fuel Stop 12", date="2026-03-01"),
            tx("A1", -60, desc="Fuel Stop 12", date="2026-03-03")]
    out = solve([account("A1", 1000, 1000 - 180)], txns)
    assert out.loc["A1", "confidence"] == "low"


@pytest.mark.parametrize("a,b,ok", [(123.45, 132.45, True), (123.45, 123.46, True),
                                    (123.45, 321.45, False), (-50.0, 50.0, False),
                                    (99.0, 990.0, False)])
def test_is_typo(a, b, ok):
    assert is_typo(a, b) == ok


# ---------------------------------------------------------------- validator

@pytest.fixture
def packet_case():
    a = tx("A1", -40, date="2026-03-01", tid="TA")
    b = tx("A1", -40, date="2026-03-02", tid="TB")
    c = tx("A1", -75.00, tid="TC")
    accts, txns, notes = frames([account("A1", 1000, 1000 - 40 - 40 - 70)], [a, b, c],
                                [("A1", "2026-04-01", "some note: $70.00")])
    acct = broken_accounts(accts, txns).iloc[0]
    acct_txns = txns[txns["account_id"] == "A1"]
    return build_packet(acct, acct_txns, notes), acct_txns


def ans(fixes, note_ids=(), conf="medium"):
    return {"account_id": "A1", "fixes": fixes, "note_ids": list(note_ids),
            "confidence": conf, "explanation": "x"}


def fix(cause, tid="", amount=None):
    return {"cause_type": cause, "transaction_id": tid, "amount": amount}


def test_validator_accepts_answer_python_would_not_pick(packet_case):
    packet, t = packet_case  # gap = +5: TC should be -70, not -75
    row, extra = validate(ans([fix("wrong_amount", "TC", -70.0)], ["A1#1"]), packet, t)
    assert (row["cause_types"], row["record_ids"], extra["check_note"]) == \
        ("wrong_amount", "TC", "")


def test_validator_rejects_id_not_on_account(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([fix("wrong_amount", "T999", -70.0)], ["A1#1"]), packet, t)
    assert row["cause_types"] == "unknown"
    assert "not a transaction on this account" in extra["check_note"]


def test_validator_rejects_fix_that_does_not_close_gap(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([fix("repeat_charge", "TB")]), packet, t)
    assert row["cause_types"] == "unknown"
    assert "gap is 5.00" in extra["check_note"]


def test_validator_requires_note_for_wrong_amount(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([fix("wrong_amount", "TC", -70.0)]), packet, t)
    assert row["cause_types"] == "unknown"
    assert "cites no staff note" in extra["check_note"]


def test_validator_rejects_note_from_other_account(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([fix("wrong_amount", "TC", -70.0)], ["A9#1"]), packet, t)
    assert "not on this account" in extra["check_note"]


def test_validator_rejects_wrong_sign_on_correct_sign(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([fix("wrong_sign", "TC")]), packet, t)
    assert "already matches" in extra["check_note"]


def test_validator_turns_a_tie_into_unknown(packet_case):
    packet, t = packet_case
    a = ans([fix("wrong_amount", "TC", -70.0)], ["A1#1"])
    row, extra = validate({**a, "equally_likely": ["TA"]}, packet, t)
    assert row["cause_types"] == "unknown"
    assert extra["check_note"] == "evidence does not settle between TC, TA"
    # the picked record itself, or an ID from elsewhere, is not a rival
    row, _ = validate({**a, "equally_likely": ["TC", "T999"]}, packet, t)
    assert row["cause_types"] == "wrong_amount"


@pytest.mark.parametrize("note,cause,tid,amount,ok", [
    ("Ordered new checks.", "missing_transaction", "", 561.32, False),       # invented
    ("Never got her $400.00 deposit.", "missing_transaction", "", 561.32, False),
    ("Never got her $561.32 deposit.", "missing_transaction", "", 561.32, True),
    ("ATM log shows 1,561.32 paid.", "missing_transaction", "", -1561.32, True),
    ("Store voided the sale.", "missing_transaction", "", 75.0, True),       # reverses TC
    ("Ordered new checks.", "wrong_amount", "TC", -340.18, False),           # invented
    ("Receipt says $340.18.", "wrong_amount", "TC", -340.18, True),
    ("Charged $90 too much.", "wrong_amount", "TC", -165.0, True),           # difference quoted
    ("Two digits flipped.", "wrong_amount", "TC", -57.0, True),              # typo of 75.00
    ("Called on Oct 9, 2026.", "missing_transaction", "", 9.0, False),       # a date
])
def test_validator_needs_evidence_for_the_amount(note, cause, tid, amount, ok):
    txns = [tx("A1", -40, tid="TA"), tx("A1", -75.0, tid="TC")]
    old = 0 if not tid else -75.0
    accts, t, notes = frames([account("A1", 1000, 1000 - 115 + amount - old)], txns,
                             [("A1", "2026-04-01", note)])
    packet = build_packet(broken_accounts(accts, t).iloc[0], t, notes)
    row, extra = validate(ans([fix(cause, tid, amount)], ["A1#1"]), packet, t)
    assert (row["cause_types"] == cause) == ok
    assert ok or "no evidence for the amount" in extra["check_note"]


def test_validator_keeps_honest_unknown(packet_case):
    packet, t = packet_case
    row, extra = validate(ans([], conf="low"), packet, t)
    assert (row["cause_types"], extra["check_note"]) == ("unknown", "")


# ---------------------------------------------------------------- split + batching

def test_proven_accounts_skip_claude():
    d = tx("A1", -50, tid="TD")
    accts, txns, notes = frames(
        [account("A1", 1000, 950), account("A2", 1000, 1234.56)],
        [d, dict(d), tx("A2", -10.0)])
    py_rows, packets = split_accounts(accts, txns, notes)
    assert [r["account_id"] for r, _ in py_rows] == ["A1"]
    assert [p["account_id"] for p in packets] == ["A2"]


def test_investigate_with_fake_claude(packet_case):
    packet, t = packet_case

    def fake_runner(prompt, schema, system):
        assert "Evidence (JSON)" in prompt and "some note" in prompt
        assert schema is hard_claude.SCHEMA
        return {"results": [ans([fix("wrong_amount", "TC", -70.0)], ["A1#1"])]}, \
            {"modelUsage": {"claude-test": {}}}

    [(row, extra)] = investigate([packet], t, runner=fake_runner, log=lambda *_: None)
    assert row["cause_types"] == "wrong_amount"
    assert (extra["source"], extra["model"]) == ("claude", "claude-test")


def test_packet_is_plain_json(packet_case):
    packet, _ = packet_case
    json.dumps(packet)  # no numpy types


# ---------------------------------------------------------------- confidence cap

from confidence_cap import apply_cap, capped


@pytest.mark.parametrize("conf,causes,notes,expected", [
    ("high", ["wrong_sign"], [], "high"),                       # provable
    ("high", ["repeat_charge"], [], "medium"),                  # inferred, no note
    ("high", ["repeat_charge"], ["A1#1"], "high"),              # note-backed
    ("high", ["wrong_sign", "repeat_charge"], [], "medium"),
    ("medium", ["repeat_charge"], [], "medium"),                # never raised
    ("low", ["wrong_sign"], [], "low"),
    ("high", [], [], "high"),                                   # unknown untouched
])
def test_capped(conf, causes, notes, expected):
    fixes = [{"cause_type": c} for c in causes]
    assert capped(conf, fixes, notes) == expected


def test_apply_cap_keeps_answers_and_python_rows():
    audit = pd.DataFrame([
        {"account_id": "A1", "cause_types": "repeat_charge", "record_ids": "T1",
         "confidence": "high", "explanation": "", "source": "claude", "check_note": "",
         "fixes": json.dumps([{"cause_type": "repeat_charge"}]), "note_ids": "", "model": ""},
        {"account_id": "A2", "cause_types": "repeat_charge", "record_ids": "T2",
         "confidence": "high", "explanation": "", "source": "python", "check_note": "",
         "fixes": "[]", "note_ids": "", "model": ""},
    ])
    out = apply_cap(audit)
    assert list(out["confidence"]) == ["medium", "high"]
    assert list(out["record_ids"]) == ["T1", "T2"]
