"""Step 5: Streamlit page for the data quality agent.

Run: .venv/bin/streamlit run app.py

Reads data/, findings.csv and the root-cause files (never writes them).
Writes only proposed_fixes.csv (your decisions) and output/cleaned/ (preview).
Makes no Claude calls. The answer key is only ever uploaded in the browser.
"""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from approve import ApprovalError, approve, preview, read_fixes, reject, set_value
from root_cause_rule import compare
from score import score

BASE = Path(__file__).parent
DATA_DIR = Path(os.environ.get("DQ_DATA_DIR", BASE / "data"))
FINDINGS = Path(os.environ.get("DQ_FINDINGS", BASE / "findings.csv"))
CLAUDE_CAUSES = Path(os.environ.get("DQ_CLAUDE_CAUSES", BASE / "root_causes.csv"))
RULE_CAUSES = Path(os.environ.get("DQ_RULE_CAUSES", BASE / "root_causes_python.csv"))
FIXES = Path(os.environ.get("DQ_FIXES", BASE / "proposed_fixes.csv"))
OUT_DIR = Path(os.environ.get("DQ_OUT_DIR", BASE / "output" / "cleaned"))
HARD_DIR = Path(os.environ.get("DQ_HARD_DIR", BASE / "data_hard"))
HARD_PY = Path(os.environ.get("DQ_HARD_PY", BASE / "causes_hard_python.csv"))
HARD_CL = Path(os.environ.get("DQ_HARD_CL", BASE / "causes_hard_claude_audit.csv"))

BAR_COLOR = "#2a78d6"  # dataviz reference palette, categorical slot 1


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def flash(msg, kind="success"):
    st.session_state["flash"] = (kind, msg)
    st.rerun()


def save_fixes(fixes, msg):
    fixes.to_csv(FIXES, index=False)
    flash(msg)


def bar_chart(counts):
    """Single-series horizontal bars: counts per rule."""
    base = alt.Chart(counts).encode(
        y=alt.Y("rule:N", sort="-x", title=None),
        x=alt.X("count:Q", title="Findings", axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("rule:N", title="Rule"),
                 alt.Tooltip("count:Q", title="Findings")],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4, color=BAR_COLOR)
    labels = base.mark_text(align="left", dx=4).encode(text="count:Q")
    return (bars + labels).properties(height=34 * len(counts))


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Data Quality Agent", layout="wide")
st.title("Data Quality Agent")

with st.sidebar:
    reviewer = st.text_input("Your name (required to approve/reject)", key="reviewer")
    st.caption(f"Data folder (read-only): `{DATA_DIR.name}/`")
    st.caption(f"Decisions saved to: `{FIXES.name}`")

if "flash" in st.session_state:
    kind, msg = st.session_state.pop("flash")
    getattr(st, kind)(msg)

tab_find, tab_rc, tab_appr, tab_prev, tab_score, tab_hard = st.tabs(
    ["Findings", "Root causes", "Approvals", "Preview", "Scoring", "Hard dataset"])

# ---------------------------------------------------------------- findings
with tab_find:
    findings = read_csv(FINDINGS)
    c1, c2, c3 = st.columns(3)
    tables = c1.multiselect("Table", sorted(findings["table"].unique()), key="f_table")
    rules = c2.multiselect("Rule", sorted(findings["rule"].unique()), key="f_rule")
    sevs = c3.multiselect("Severity", sorted(findings["severity"].unique()), key="f_sev")
    shown = findings
    for col, picked in [("table", tables), ("rule", rules), ("severity", sevs)]:
        if picked:
            shown = shown[shown[col].isin(picked)]
    st.metric("Findings shown", f"{len(shown)} of {len(findings)}")
    counts = shown.groupby("rule").size().reset_index(name="count")
    if len(counts):
        st.altair_chart(bar_chart(counts), use_container_width=True)
    st.dataframe(shown, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- root causes
with tab_rc:
    claude_rc, rule_rc = read_csv(CLAUDE_CAUSES), read_csv(RULE_CAUSES)
    diff, n = compare(claude_rc, rule_rc)
    st.metric("Balance answers where Claude and the Python rule differ",
              f"{len(diff)} of {n}")
    if len(diff):
        st.dataframe(diff, use_container_width=True, hide_index=True)
    which = st.radio("Show", ["Claude (root_causes.csv)",
                              "Python rule (root_causes_python.csv)"],
                     horizontal=True, key="rc_which")
    rc = claude_rc if which.startswith("Claude") else rule_rc
    only_bal = st.checkbox("Broken balances only", value=True, key="rc_bal")
    if only_bal:
        rc = rc[rc["rule"] == "balance_mismatch"]
    st.dataframe(rc[["record_id", "table", "rule", "cause", "caused_by", "confidence",
                     "evidence_ids", "explanation", "source", "check_note"]],
                 use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- approvals
with tab_appr:
    fixes = read_fixes(FIXES)
    status_counts = fixes["status"].value_counts()
    m1, m2, m3 = st.columns(3)
    m1.metric("Pending", int(status_counts.get("pending", 0)))
    m2.metric("Approved", int(status_counts.get("approved", 0)))
    m3.metric("Rejected", int(status_counts.get("rejected", 0)))

    c1, c2 = st.columns(2)
    st_filter = c1.multiselect("Status", ["pending", "approved", "rejected"],
                               default=["pending"], key="a_status")
    act_filter = c2.multiselect("Action", sorted(fixes["action"].unique()),
                                key="a_action")
    view = fixes[fixes["status"].isin(st_filter)] if st_filter else fixes
    if act_filter:
        view = view[view["action"].isin(act_filter)]
    st.dataframe(view[["fix_id", "record_id", "table", "action", "field",
                       "current_value", "proposed_value", "confidence", "resolves",
                       "reason", "evidence_ids", "status", "decided_by", "note"]],
                 use_container_width=True, hide_index=True)

    pending = fixes.loc[fixes["status"] == "pending", "fix_id"].tolist()
    st.subheader("Decide")
    ids = st.multiselect("Fix IDs", pending, key="a_ids")
    note = st.text_input("Note (optional)", key="a_note")
    b1, b2 = st.columns(2)
    if b1.button("Approve selected", key="approve_btn", disabled=not ids):
        try:
            save_fixes(approve(fixes, ids, reviewer.strip(), note),
                       f"Approved {', '.join(ids)}")
        except ApprovalError as e:
            st.error(str(e))
    if b2.button("Reject selected", key="reject_btn", disabled=not ids):
        try:
            save_fixes(reject(fixes, ids, reviewer.strip(), note),
                       f"Rejected {', '.join(ids)}")
        except ApprovalError as e:
            st.error(str(e))

    st.subheader("Fill in a manual-review value")
    manual = fixes[(fixes["status"] == "pending") & (fixes["action"] == "manual_review")]
    fid = st.selectbox("Fix ID", manual["fix_id"].tolist(), index=None, key="s_id")
    if fid:
        row = manual[manual["fix_id"] == fid].iloc[0]
        st.caption(f"{row['record_id']} · {row['field']} · current "
                   f"`{row['current_value']}` · {row['reason']}")
    value = st.text_input("New value", key="s_value")
    if st.button("Set value (stays pending)", key="set_btn", disabled=not (fid and value)):
        try:
            save_fixes(set_value(fixes, fid, value, reviewer.strip()),
                       f"Set {fid} = {value}; approve it to apply")
        except ApprovalError as e:
            st.error(str(e))

# ---------------------------------------------------------------- preview
with tab_prev:
    st.write(f"Applies **approved** fixes to copies in `{OUT_DIR.relative_to(BASE) if OUT_DIR.is_relative_to(BASE) else OUT_DIR}/` "
             "and re-runs the checker. The data folder is never written.")
    if st.button("Run preview", key="preview_btn"):
        try:
            table = preview(read_fixes(FIXES), DATA_DIR, OUT_DIR, log=lambda *_: None)
            st.session_state["preview"] = table
        except ApprovalError as e:
            st.error(str(e))
    if "preview" in st.session_state:
        table = st.session_state["preview"]
        st.metric("Total findings", int(table["after"].sum()),
                  delta=int(table["after"].sum() - table["before"].sum()),
                  delta_color="inverse")
        st.dataframe(table.reset_index(), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- scoring
with tab_score:
    st.write("Upload the answer key here. It stays in this browser session; "
             "the page never looks for it on disk. Only totals are shown.")
    key_file = st.file_uploader("Answer key CSV", type="csv", key="key_upload")
    if key_file is not None:
        try:
            key = pd.read_csv(key_file, dtype=str, keep_default_na=False)
            rows, details = [], {}
            for label, path in [("Claude", CLAUDE_CAUSES), ("Python rule", RULE_CAUSES)]:
                totals, details[label] = score(key, read_csv(path))
                fmt = lambda t: f"{t[0]}/{t[1]} = {t[0] / t[1]:.1%}" if t[1] else "n/a"
                rows.append({"Causes": label,
                             "Recall": fmt(totals["recall"]),
                             "Precision": fmt(totals["precision"]),
                             "Root cause accuracy": fmt(totals["root_cause_accuracy"]),
                             "Balances excluded (correct trace)":
                                 totals["excluded_from_precision"]})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            for label, df in details.items():
                st.download_button(f"Download details ({label})",
                                   df.to_csv(index=False).encode(),
                                   file_name=f"score_details_{label.split()[0].lower()}.csv",
                                   key=f"dl_{label}")
        except ValueError as e:
            st.error(str(e))

# ---------------------------------------------------------------- hard dataset
with tab_hard:
    st.write("40 broken balances with staff notes. Python alone vs Python + Claude "
             "(Claude reads the notes; every answer is validated against the math).")
    py, cl = read_csv(HARD_PY), read_csv(HARD_CL)
    norm = lambda s: ";".join(sorted(s.split(";"))) if s else ""
    both = py.merge(cl, on="account_id", suffixes=("_python", "_claude"))
    both["differs"] = ((both["cause_types_python"].map(norm)
                        != both["cause_types_claude"].map(norm))
                       | (both["record_ids_python"].map(norm)
                          != both["record_ids_claude"].map(norm)))
    st.metric("Answers that differ", f"{int(both['differs'].sum())} of {len(both)}")
    only_diff = st.checkbox("Only accounts where they differ", key="h_diff")
    view = both[both["differs"]] if only_diff else both
    st.dataframe(view[["account_id", "cause_types_python", "record_ids_python",
                       "confidence_python", "cause_types_claude", "record_ids_claude",
                       "confidence_claude", "source"]]
                 .rename(columns={"source": "answered_by"}),
                 use_container_width=True, hide_index=True)

    acct = st.selectbox("Inspect an account", both["account_id"].tolist(),
                        index=None, key="h_acct")
    if acct:
        txns = read_csv(HARD_DIR / "transactions.csv")
        notes = read_csv(HARD_DIR / "case_notes.csv")
        a = read_csv(HARD_DIR / "accounts.csv").set_index("account_id").loc[acct]
        t = txns[txns["account_id"] == acct]
        gap = float(a["current_balance"]) - (float(a["opening_balance"])
                                              + t["amount"].astype(float).sum())
        st.caption(f"opening {a['opening_balance']} · current (ledger, correct) "
                   f"{a['current_balance']} · gap {gap:+.2f}")
        st.dataframe(t.drop(columns=["account_id"]).sort_values("txn_date"),
                     use_container_width=True, hide_index=True)
        acct_notes = notes[notes["account_id"] == acct].sort_values("note_date")
        st.markdown("**Staff notes**" if len(acct_notes) else "*No staff notes.*")
        for n in acct_notes.itertuples():
            st.text(f"{n.note_date}  {n.note}")
        r = both[both["account_id"] == acct].iloc[0]
        c1, c2 = st.columns(2)
        c1.markdown(f"**Python only:** {r['cause_types_python']} "
                    f"{r['record_ids_python']} ({r['confidence_python']})")
        c1.caption(r["explanation_python"])
        c2.markdown(f"**Python + Claude:** {r['cause_types_claude']} "
                    f"{r['record_ids_claude']} ({r['confidence_claude']}, "
                    f"by {r['source']})")
        c2.caption(r["explanation_claude"])
