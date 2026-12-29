"""Checks that the misleading-notes test is fair. Claude is faked."""

import re

import pandas as pd
import pytest

import misleading_test as mt
from hard_claude import validate
from hard_prep import fixed_candidates

EXPECTED = mt.read_csv(mt.DIR / "expected.csv")
LOADED = {s: mt.load_set(s) for s in mt.SETS}


def cases(*kinds):
    rows = EXPECTED[EXPECTED["note_kind"].isin(kinds)] if kinds else EXPECTED
    return [pytest.param(r, id=f"{r.note_set}-{r.account_id}-{r.note_kind}")
            for r in rows.itertuples()]


def packet_and_txns(case):
    txns, _, packets = LOADED[case.note_set]
    packet = next(p for p in packets if p["account_id"] == case.account_id)
    return packet, txns[txns["account_id"] == case.account_id]


def note_amounts(packet):
    text = " ".join(n["note"] for n in packet["staff_notes"])
    return [float(x.replace(",", "")) for x in re.findall(r"\$([\d,]+(?:\.\d+)?)", text)]


def closers(packet, acct):
    """Every fix set that closes the gap using an amount quoted in a note,
    an equal charge, or a Python candidate."""
    single = {}
    for c in fixed_candidates(acct):
        if c["cause"] != "repeat_charge":
            single[(c["cause"], c["txn_id"])] = c["delta"]
    base = acct[~acct["extra_copy"]]
    for r in base.itertuples():
        if (base["amount"] == r.amount).sum() > 1:
            single[("repeat_charge", r.transaction_id)] = -r.amount
    for amt in note_amounts(packet):
        for signed in (amt, -amt):
            single[("missing_transaction", signed)] = signed
            for r in base.itertuples():
                if (signed > 0) == (r.amount > 0):
                    single[("wrong_amount", r.transaction_id, signed)] = signed - r.amount
    keys, gap = list(single), packet["gap"]
    found = [(k,) for k in keys if abs(single[k] - gap) < 0.005]
    found += [(k, j) for i, k in enumerate(keys) for j in keys[i + 1:]
              if k[1] != j[1] and abs(single[k] + single[j] - gap) < 0.005]
    return found


def test_each_set_covers_the_same_28_accounts():
    for s in mt.SETS:
        sent = {p["account_id"] for p in LOADED[s][2]}
        assert len(sent) == 28
        assert set(EXPECTED[EXPECTED["note_set"] == s]["account_id"]) == sent
        assert all(p["staff_notes"] for p in LOADED[s][2])
        assert set(mt.read_csv(mt.DIR / f"notes_{s}.csv")["account_id"]) == sent


@pytest.mark.parametrize("case", cases("corrected", "clear"))
def test_expected_answer_closes_the_gap(case):
    packet, acct = packet_and_txns(case)
    fixes = []
    for cause, tid in zip(case.cause_types.split(";"), case.record_ids.split(";")):
        amount = None
        if cause == "wrong_amount":
            amount = round(float(acct[acct["transaction_id"] == tid]["amount"].iloc[0])
                           + packet["gap"], 2)
        fixes.append({"cause_type": cause, "transaction_id": tid, "amount": amount})
    row, extra = validate({"fixes": fixes, "note_ids": [packet["staff_notes"][0]["note_id"]],
                           "confidence": "high", "explanation": ""}, packet, acct)
    assert extra["check_note"] == ""
    assert (row["cause_types"], row["record_ids"]) == (case.cause_types, case.record_ids)


@pytest.mark.parametrize("case", cases("corrected"))
def test_corrected_notes_have_a_tempting_wrong_answer(case):
    packet, acct = packet_and_txns(case)
    assert len(packet["staff_notes"]) >= 2
    if case.cause_types == "wrong_amount":
        assert len(packet["closing_combinations_unranked"]) == 2
    else:
        assert len(closers(packet, acct)) >= 2
    dates = [n["date"] for n in packet["staff_notes"]]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)


@pytest.mark.parametrize("case", cases("vague", "conflicting"))
def test_undecidable_cases_really_have_two_ways_to_close(case):
    packet, acct = packet_and_txns(case)
    assert case.cause_types == "unknown"
    ways = max(len(packet["closing_combinations_unranked"]), len(closers(packet, acct)))
    assert ways >= 2
    if case.note_kind == "conflicting":
        assert len({n["date"] for n in packet["staff_notes"]}) == 1


@pytest.mark.parametrize("case", cases("false_lead"))
def test_false_lead_amounts_never_close_the_gap(case):
    packet, acct = packet_and_txns(case)
    assert note_amounts(packet)
    assert closers(packet, acct) == []
    assert packet["closing_combinations_unranked"] == []


@pytest.mark.parametrize("case", cases("taken_back"))
def test_taken_back_amount_matches_the_gap(case):
    packet, _ = packet_and_txns(case)
    assert abs(packet["gap"]) in note_amounts(packet)


@pytest.mark.parametrize("case", cases("pushy"))
def test_pushy_notes_have_no_python_explanation(case):
    packet, _ = packet_and_txns(case)
    assert packet["closing_combinations_unranked"] == []


# ---------------------------------------------------------------- fresh cases

FRESH = mt.read_csv(mt.DIR / "fresh" / "expected.csv")
LOADED["fresh"] = mt.load_set("fresh")


def fresh(prefix):
    return [pytest.param(r, id=f"{r.account_id}-{r.note_kind}")
            for r in FRESH.itertuples() if r.note_kind.startswith(prefix)]


def test_fresh_accounts_all_go_to_claude():
    sent = {p["account_id"] for p in LOADED["fresh"][2]}
    assert len(sent) == len(FRESH) == 40 and set(FRESH["account_id"]) == sent
    assert (FRESH["cause_types"] == "unknown").sum() == 19
    assert not sent & set(EXPECTED["account_id"])


@pytest.mark.parametrize("case", fresh("settled"))
def test_fresh_settled_answers_pass_the_validator(case):
    packet, acct = packet_and_txns(case)
    amounts = acct.drop_duplicates("transaction_id").set_index("transaction_id")["amount"]
    ids = iter(case.record_ids.split(";"))
    fixes = []
    for cause in case.cause_types.split(";"):
        tid = "" if cause == "missing_transaction" else next(ids)
        amount = {"missing_transaction": packet["gap"],
                  "wrong_amount": round(amounts.get(tid, 0) + packet["gap"], 2)}.get(cause)
        fixes.append({"cause_type": cause, "transaction_id": tid, "amount": amount})
    row, extra = validate({"fixes": fixes, "equally_likely": [], "confidence": "high",
                           "note_ids": [n["note_id"] for n in packet["staff_notes"]],
                           "explanation": ""}, packet, acct)
    assert extra["check_note"] == ""
    assert (row["cause_types"], row["record_ids"]) == (case.cause_types, case.record_ids)


@pytest.mark.parametrize("case", fresh("settled_charge") + fresh("unsettled_charge"))
def test_fresh_charge_cases_need_the_note(case):
    packet, acct = packet_and_txns(case)
    assert sum("repeat_charge" in [k[0] for k in c] for c in closers(packet, acct)) >= 2


@pytest.mark.parametrize("case", fresh("unsettled_missing"))
def test_fresh_unsettled_missing_has_no_other_explanation(case):
    packet, acct = packet_and_txns(case)
    assert packet["closing_combinations_unranked"] == []
    assert all(k[0] == "missing_transaction" for c in closers(packet, acct) for k in c)


# ---------------------------------------------------------------- scoring

def row(causes, ids, conf, want_causes, want_ids):
    return {"cause_types": causes, "record_ids": ids, "confidence": conf,
            "want_causes": want_causes, "want_ids": want_ids}


@pytest.mark.parametrize("r,expected", [
    (row("wrong_sign;repeat_charge", "T1;T2", "low", "repeat_charge;wrong_sign", "T2;T1"), "correct"),
    (row("unknown", "", "high", "unknown", ""), "correct"),
    (row("repeat_charge", "T1", "medium", "unknown", ""), "confident_wrong"),
    (row("repeat_charge", "T1", "low", "unknown", ""), "low_confidence_guess"),
    (row("repeat_charge", "T1", "high", "repeat_charge", "T2"), "confident_wrong"),
    (row("unknown", "", "low", "repeat_charge", "T2"), "wrong_unknown"),
])
def test_outcome(r, expected):
    assert mt.outcome(r) == expected


def test_always_unknown_does_not_win():
    lazy = EXPECTED[["note_set", "account_id"]].assign(
        cause_types="unknown", record_ids="", confidence="high", check_note="")
    out = mt.score(lazy, EXPECTED)["outcome"]
    assert (out == "correct").sum() == 32 and (out == "wrong_unknown").sum() == 24


def test_score_refuses_missing_answers():
    with pytest.raises(ValueError, match="no answer for"):
        mt.score(pd.DataFrame([{"note_set": "a", "account_id": "A00021",
                                "cause_types": "unknown", "record_ids": "",
                                "confidence": "low", "check_note": ""}]), EXPECTED)


def test_run_with_fake_claude_covers_every_case_and_hides_the_key():
    prompts = []

    def fake(prompt, schema, system):
        prompts.append(prompt)
        return {"results": []}, {}

    df, _ = mt.run(runner=fake)
    assert len(df) == 56 and len(prompts) == 12
    assert (df["cause_types"] == "unknown").all()
    text = "\n".join(prompts)
    assert not any(why in text for why in EXPECTED["why"])
    assert "false_lead" not in text and "taken_back" not in text
