"""Tests for app.py using Streamlit's AppTest, against temp copies of the CSVs."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app(tmp_path, monkeypatch):
    """App wired to a temp proposed_fixes.csv and temp output dir; data/ is read-only."""
    fixes = tmp_path / "proposed_fixes.csv"
    shutil.copy(ROOT / "proposed_fixes.csv", fixes)
    monkeypatch.setenv("DQ_FIXES", str(fixes))
    monkeypatch.setenv("DQ_OUT_DIR", str(tmp_path / "cleaned"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at, fixes


def status_of(fixes_path, fix_id):
    df = pd.read_csv(fixes_path, dtype=str, keep_default_na=False)
    return df.loc[df["fix_id"] == fix_id].iloc[0]


def first_pending(fixes_path, action):
    df = pd.read_csv(fixes_path, dtype=str, keep_default_na=False)
    return df[(df["status"] == "pending") & (df["action"] == action)].iloc[0]["fix_id"]


def test_all_tabs_render(app):
    at, _ = app
    assert [t.label for t in at.tabs] == \
        ["Findings", "Root causes", "Approvals", "Preview", "Scoring", "Hard dataset"]
    assert at.metric[0].value == "70 of 70"  # findings shown
    assert any(m.value == "0 of 25" for m in at.metric)  # Claude vs rule


def test_approve_requires_name(app):
    at, fixes = app
    fid = first_pending(fixes, "manual_review")
    at.multiselect(key="a_ids").select(fid).run()
    at.button(key="approve_btn").click().run()
    assert "--by is required" in at.error[0].value
    assert status_of(fixes, fid)["status"] == "pending"


def test_reject_writes_decision(app):
    at, fixes = app
    fid = first_pending(fixes, "manual_review")
    at.text_input(key="reviewer").input("Tester").run()
    at.multiselect(key="a_ids").select(fid).run()
    at.text_input(key="a_note").input("no source").run()
    at.button(key="reject_btn").click().run()
    row = status_of(fixes, fid)
    assert (row["status"], row["decided_by"], row["note"]) == \
        ("rejected", "Tester", "no source")


def test_manual_needs_value_then_set_then_approve(app):
    at, fixes = app
    fid = first_pending(fixes, "manual_review")
    at.text_input(key="reviewer").input("Tester").run()
    at.multiselect(key="a_ids").select(fid).run()
    at.button(key="approve_btn").click().run()
    assert "need a value" in at.error[0].value

    at.selectbox(key="s_id").select(fid).run()
    at.text_input(key="s_value").input("x@example.com").run()
    at.button(key="set_btn").click().run()
    assert status_of(fixes, fid)["proposed_value"] == "x@example.com"
    assert status_of(fixes, fid)["status"] == "pending"

    at.multiselect(key="a_ids").select(fid).run()
    at.button(key="approve_btn").click().run()
    assert status_of(fixes, fid)["status"] == "approved"


def test_preview_does_not_touch_data(app, tmp_path):
    at, _ = app
    before = {p.name: p.read_bytes() for p in (ROOT / "data").iterdir()}
    at.button(key="preview_btn").click().run()
    assert not at.exception
    assert (tmp_path / "cleaned" / "transactions.csv").exists()
    assert {p.name: p.read_bytes() for p in (ROOT / "data").iterdir()} == before


def test_real_fixes_file_untouched_by_tests(app):
    # the fixture points the app at a temp copy
    at, fixes = app
    assert fixes != ROOT / "proposed_fixes.csv"


def test_hard_tab_shows_comparison_and_notes(app):
    at, _ = app
    assert at.tabs[5].label == "Hard dataset"
    assert any(m.value == "12 of 40" for m in at.metric)
    at.selectbox(key="h_acct").select("A00029").run()
    assert not at.exception
    texts = " ".join(t.value for t in at.text)
    assert "earlier charge that never completed" in texts
    md = " ".join(m.value for m in at.markdown)
    assert "T000923" in md and "T002807" in md
