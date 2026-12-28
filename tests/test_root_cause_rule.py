"""Tests for the Python-only comparison rule (made-up data)."""

import pandas as pd

from root_cause_rule import compare, rule_answer


def packet(candidates):
    return {"account_id": "A1", "transactions": [], "candidates": candidates}


def cand(tid, closes, fix="remove extra copy"):
    return {"transaction_id": tid, "fix": fix, "gap_after_fix": 0.0 if closes else 5.0,
            "closes_gap": closes}


def test_single_closing_candidate_is_traced():
    a = rule_answer(packet([cand("T1", True), cand("T2", False)]))
    assert (a["cause"], a["record_ids"], a["confidence"]) == \
        ("caused_by_transaction", ["T1", "A1"], "high")


def test_orphan_match_is_medium():
    a = rule_answer(packet([cand("T9", True, "orphan txn (account_id=A404) ...")]))
    assert (a["cause"], a["confidence"]) == ("caused_by_transaction", "medium")


def test_no_candidates_is_wrong_on_own():
    a = rule_answer(packet([]))
    assert (a["cause"], a["record_ids"]) == ("balance_wrong_on_own", ["A1"])


def test_two_closing_candidates_is_unknown():
    assert rule_answer(packet([cand("T1", True), cand("T2", True)]))["cause"] == "unknown"


def test_candidates_that_do_not_close_is_unknown():
    assert rule_answer(packet([cand("T1", False)]))["cause"] == "unknown"


def test_compare_counts_differences():
    def df(rows):
        return pd.DataFrame([{"record_id": r, "rule": "balance_mismatch", "cause": c,
                              "caused_by": t} for r, c, t in rows])
    a = df([("A1", "caused_by_transaction", "T1"), ("A2", "balance_wrong_on_own", "")])
    b = df([("A1", "caused_by_transaction", "T1"), ("A2", "unknown", "")])
    diff, n = compare(a, b)
    assert (len(diff), n) == (1, 2)
    assert list(diff["record_id"]) == ["A2"]
