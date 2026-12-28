"""Tests for score.py with a made-up answer key (never the real one)."""

import pandas as pd
import pytest

from score import error_type, main, score


def make_key(rows):
    cols = ["error_id", "error_type", "table", "record_id", "column",
            "original_value", "planted_value", "also_breaks_balance_of"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


KEY = make_key([
    ("E1", "missing_email", "customers", "C1", "email", "a@x.com", "", ""),
    ("E2", "duplicate_transaction", "transactions", "T1", "", "", "", "A1"),
    ("E3", "wrong_sign", "transactions", "T2", "amount", "50", "-50", "A2"),
    ("E4", "future_date", "transactions", "T3", "txn_date", "", "", ""),
    ("E5", "balance_mismatch", "accounts", "A3", "current_balance", "", "", ""),
])


def rc_row(table, record_id, rule, cause, caused_by=""):
    return {"record_id": record_id, "table": table, "rule": rule, "cause": cause,
            "caused_by": caused_by}


def perfect_rc():
    return pd.DataFrame([
        rc_row("customers", "C1", "email_missing", "missing_email"),
        rc_row("transactions", "T1", "txn_id_duplicate", "duplicate_transaction"),
        rc_row("transactions", "T2", "sign_mismatch", "wrong_sign"),
        rc_row("transactions", "T3", "date_out_of_window", "future_date"),
        rc_row("accounts", "A1", "balance_mismatch", "caused_by_transaction", "T1"),
        rc_row("accounts", "A2", "balance_mismatch", "caused_by_transaction", "T2"),
        rc_row("accounts", "A3", "balance_mismatch", "balance_wrong_on_own"),
    ])


@pytest.mark.parametrize("rule,cause,expected", [
    ("date_out_of_window", "before_opening", "before_account_opened"),
    ("date_out_of_window", "after_closing", "after_account_closed"),
    ("date_out_of_window", "future_date", "future_date"),
    ("amount_out_of_range", "abnormal_amount", "decimal_shift_x100"),
    ("account_missing", "unknown_account", "orphan_account"),
    ("balance_mismatch", "balance_wrong_on_own", "balance_mismatch"),
])
def test_type_mapping(rule, cause, expected):
    assert error_type(rule, cause) == expected


def test_perfect_score():
    totals, _ = score(KEY, perfect_rc())
    assert totals["recall"] == (5, 5)
    assert totals["precision"] == (5, 5)  # 7 findings - 2 correctly traced
    assert totals["excluded_from_precision"] == 2
    assert totals["root_cause_accuracy"] == (3, 3)  # A1, A2, A3


def test_wrong_type_is_not_found():
    rc = perfect_rc()
    rc.loc[rc["record_id"] == "T3", "cause"] = "before_opening"  # key says future
    totals, details = score(KEY, rc)
    assert totals["recall"] == (4, 5)
    assert totals["precision"] == (4, 5)
    missed = details[(details["section"] == "recall") & (details["result"] == "missed")]
    assert list(missed["record_id"]) == ["T3"]


def test_wrong_trace_counts_as_wrong_finding():
    rc = perfect_rc()
    rc.loc[rc["record_id"] == "A2", "caused_by"] = "T1"  # key says T2
    totals, _ = score(KEY, rc)
    assert totals["root_cause_accuracy"] == (2, 3)
    assert totals["excluded_from_precision"] == 1
    assert totals["precision"] == (5, 6)  # A2 now counted, and wrong


def test_standalone_called_traced_is_wrong():
    rc = perfect_rc()
    rc.loc[rc["record_id"] == "A3", ["cause", "caused_by"]] = \
        ["caused_by_transaction", "T2"]
    totals, _ = score(KEY, rc)
    assert totals["root_cause_accuracy"] == (2, 3)
    assert totals["precision"] == (4, 5)


def test_extra_finding_lowers_precision_only():
    rc = pd.concat([perfect_rc(), pd.DataFrame([
        rc_row("customers", "C9", "state_invalid", "invalid_state")])])
    totals, _ = score(KEY, rc)
    assert totals["recall"] == (5, 5)
    assert totals["precision"] == (5, 6)


def test_table_must_match():
    rc = perfect_rc()
    rc.loc[rc["record_id"] == "C1", "table"] = "accounts"
    totals, _ = score(KEY, rc)
    assert totals["recall"] == (4, 5)


def test_missing_key_column_is_clear_error():
    with pytest.raises(ValueError, match="also_breaks_balance_of"):
        score(KEY.drop(columns=["also_breaks_balance_of"]), perfect_rc())


def test_main_prints_totals_only(tmp_path, capsys):
    key_path, rc_path = tmp_path / "key.csv", tmp_path / "rc.csv"
    details_path = tmp_path / "details.csv"
    KEY.to_csv(key_path, index=False)
    perfect_rc().to_csv(rc_path, index=False)
    main(["--key", str(key_path), "--details", str(details_path),
          "--root-causes", str(rc_path)])
    out = capsys.readouterr().out
    assert "Recall:              5/5 = 100.0%" in out
    assert "Root cause accuracy: 3/3 = 100.0%" in out
    for record_id in ["C1", "T1", "T2", "T3", "A3"]:
        assert record_id not in out  # no per-record detail on screen
    assert set(pd.read_csv(details_path)["section"]) == \
        {"recall", "precision", "root_cause"}


def test_main_accepts_causes_flag(tmp_path, capsys):
    key_path, rc_path = tmp_path / "key.csv", tmp_path / "rule.csv"
    KEY.to_csv(key_path, index=False)
    perfect_rc().to_csv(rc_path, index=False)
    main(["--key", str(key_path), "--details", str(tmp_path / "d.csv"),
          "--causes", str(rc_path)])
    out = capsys.readouterr().out
    assert f"Scoring {rc_path}" in out
    assert "Precision:           5/5 = 100.0%" in out
