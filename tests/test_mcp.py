"""Tests for the data quality MCP server. No Claude calls."""

import asyncio
import json

import pytest
from mcp import Client

from dq_mcp import tools
from dq_mcp.server import server


def call(name, args=None):
    """Call a tool through a real MCP client connected in-process."""
    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, args or {})
    return asyncio.run(go())


def payload(result):
    return result.structured_content or json.loads(result.content[0].text)


# ---------------------------------------------------------------- step 1

def test_list_datasets():
    out = tools.list_datasets()
    names = [d["name"] for d in out["datasets"]]
    assert names == ["data", "data_hard", "data_hard_human"]
    easy = out["datasets"][0]["tables"]
    assert easy == {"customers": 500, "accounts": 800, "transactions": 5005}


def test_profile_table_types_and_ranges():
    out = tools.profile_table("data", "transactions")
    cols = {c["column"]: c for c in out["columns"]}
    assert out["rows"] == 5005
    assert cols["amount"]["type"] == "number"
    assert cols["txn_date"]["type"] == "date"
    assert cols["transaction_id"]["distinct"] == 5000  # 5 duplicates
    assert len(cols["type"]["examples"]) <= 3


def test_profile_counts_blank_emails():
    cols = {c["column"]: c for c in tools.profile_table("data", "customers")["columns"]}
    assert cols["email"]["blank"] == 5


@pytest.mark.parametrize("dataset,table", [
    ("../data", "customers"), ("/etc", "passwd"), ("data", "../../secret"),
    ("data", "case_notes"), ("answer_key", "planted_errors")])
def test_rejects_unknown_dataset_or_table(dataset, table):
    with pytest.raises(tools.ToolError):
        tools.profile_table(dataset, table)


def test_long_text_is_clipped():
    cols = {c["column"]: c for c in
            tools.profile_table("data_hard", "case_notes")["columns"]}
    assert all(len(e) <= tools.MAX_TEXT for e in cols["note"]["examples"])


# ---------------------------------------------------------------- over MCP

def test_server_lists_read_only_tools():
    async def go():
        async with Client(server) as client:
            return await client.list_tools()
    listed = {t.name: t for t in asyncio.run(go()).tools}
    assert {"list_datasets", "profile_table"} <= set(listed)
    for t in listed.values():
        assert t.annotations.read_only_hint is True
        assert t.annotations.destructive_hint is False


def test_call_profile_over_mcp():
    out = payload(call("profile_table", {"dataset": "data", "table": "accounts"}))
    assert out["rows"] == 800


def test_bad_input_returns_error_not_crash():
    res = call("profile_table", {"dataset": "nope", "table": "accounts"})
    assert res.is_error
    assert "unknown dataset" in res.content[0].text


# ---------------------------------------------------------------- step 2

def test_run_checks_matches_step1_counts():
    out = tools.run_checks("data")
    assert out["total"] == 70
    assert out["counts"]["balance_mismatch"] == 25
    assert out["counts"]["date_out_of_window"] == 15
    assert len(out["findings"]) == 20 and out["truncated"]


def test_run_checks_rule_filter_and_limit():
    out = tools.run_checks("data", rule="txn_id_duplicate", limit=500)
    assert out["total"] == 5 and len(out["findings"]) == 5 and not out["truncated"]
    with pytest.raises(tools.ToolError, match="unknown rule"):
        tools.run_checks("data", rule="nope")


def test_run_checks_hard_dataset_has_caveat():
    out = tools.run_checks("data_hard", rule="balance_mismatch")
    assert out["total"] == 40
    assert "can be real" in out["note"]


def test_get_records():
    out = tools.get_records("data", "transactions", ["T002378", "T999999"])
    assert len(out["records"]) == 2  # the duplicated id appears twice
    assert out["not_found"] == ["T999999"]
    notes = tools.get_records("data_hard", "case_notes", ["A00029"])["records"]
    assert "City Water" in notes[0]["note"]


@pytest.mark.parametrize("ids", [[], ["A1'; DROP"], ["../x"], [f"T{i:06d}" for i in range(21)]])
def test_get_records_rejects_bad_ids(ids):
    with pytest.raises(tools.ToolError):
        tools.get_records("data", "transactions", ids)


# ---------------------------------------------------------------- steps 3-4

def test_explain_balance_hard():
    p = tools.explain_balance("data_hard", "A00029")
    assert p["gap"] == 428.83 and not p["reconciles"]
    assert any(c["transaction_id"] == "T000923" for c in p["candidate_fixes"])
    assert "City Water" in p["staff_notes"][0]["note"]


def test_explain_balance_easy_finds_orphan():
    # easy dataset: a balance broken by a mistyped account_id (A99xxx)
    out = tools.run_checks("data", rule="account_missing", limit=5)
    orphan = out["findings"][0]["record_id"]
    hits = [a for a in ["A00324", "A00639", "A00573", "A00631", "A00237"]
            if any(o["transaction_id"] == orphan for o in
                   tools.explain_balance("data", a)["orphan_transactions_matching_gap"])]
    assert len(hits) == 1


def test_explain_balance_healthy_and_bad_ids():
    assert tools.explain_balance("data", "A00001")["reconciles"]
    with pytest.raises(tools.ToolError, match="not found"):
        tools.explain_balance("data", "A99999")
    with pytest.raises(tools.ToolError, match="invalid"):
        tools.explain_balance("data", "../A1")


def test_validate_fix_accepts_note_backed_answer():
    out = tools.validate_fix("data_hard", "A00029",
                             [{"cause_type": "repeat_charge", "transaction_id": "T002807"}],
                             ["A00029#1"])
    assert out["valid"] and out["record_ids"] == "T002807"


def test_validate_fix_rejects_wrong_math_and_foreign_ids():
    bad = tools.validate_fix("data_hard", "A00022",
                             [{"cause_type": "wrong_amount", "transaction_id": "T001387",
                               "amount": -300.00}], ["A00022#1"])
    assert not bad["valid"] and "gap" in bad["reason"]
    foreign = tools.validate_fix("data_hard", "A00022",
                                 [{"cause_type": "repeat_charge", "transaction_id": "T002807"}])
    assert not foreign["valid"] and "not a transaction on this account" in foreign["reason"]
    with pytest.raises(tools.ToolError, match="cause_type"):
        tools.validate_fix("data_hard", "A00022", [{"cause_type": "delete_everything"}])


# ---------------------------------------------------------------- full server

def test_all_six_tools_registered_read_only():
    async def go():
        async with Client(server) as client:
            return await client.list_tools()
    listed = {t.name: t for t in asyncio.run(go()).tools}
    assert set(listed) == {"list_datasets", "profile_table", "run_checks",
                           "get_records", "explain_balance", "validate_fix"}
    assert all(t.annotations.read_only_hint for t in listed.values())
    fix_schema = json.dumps(listed["validate_fix"].input_schema)
    assert "decimal_shift_x100" in fix_schema  # cause types are an enum


def test_validate_fix_over_mcp():
    out = payload(call("validate_fix", {
        "dataset": "data_hard", "account_id": "A00029",
        "fixes": [{"cause_type": "repeat_charge", "transaction_id": "T002807"}],
        "note_ids": ["A00029#1"]}))
    assert out["valid"] is True


def test_invalid_cause_type_rejected_by_schema():
    res = call("validate_fix", {"dataset": "data_hard", "account_id": "A00029",
                                "fixes": [{"cause_type": "delete_row"}]})
    assert res.is_error


def test_stdio_subprocess_end_to_end():
    """Start the server the way Claude Code will, as a subprocess over stdio."""
    import sys
    from pathlib import Path
    from mcp import StdioServerParameters
    root = Path(__file__).resolve().parent.parent
    params = StdioServerParameters(command=sys.executable, args=["-m", "dq_mcp.server"],
                                   cwd=str(root))

    async def go():
        async with Client(params) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            res = await client.call_tool("explain_balance",
                                         {"dataset": "data_hard", "account_id": "A00022"})
            return names, payload(res)
    names, packet = asyncio.run(go())
    assert "validate_fix" in names
    assert packet["gap"] == 270.0


# ---------------------------------------------------------------- mcp_agent

def test_mcp_agent_revalidates_and_never_trusts_claude():
    import mcp_agent

    def fake_session(acct, dataset):
        # claims a fix that does NOT close A00029's gap
        return ({"fixes": [{"cause_type": "wrong_sign", "transaction_id": "T002807",
                            "amount": None}],
                 "note_ids": [], "confidence": "high", "explanation": "x"},
                {"num_turns": 3, "modelUsage": {"claude-test": {}}})

    [(row, extra)] = mcp_agent.investigate(["A00029"], "data_hard",
                                           runner=fake_session, log=lambda *_: None)
    assert row["cause_types"] == "unknown"
    assert extra["check_note"] and extra["source"] == "claude_mcp"


def test_mcp_agent_session_is_locked_down(monkeypatch):
    import subprocess
    import mcp_agent
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        seen["cfg"] = json.loads(open(cmd[cmd.index("--mcp-config") + 1]).read())
        lines = [{"type": "assistant", "message": {"content": [
                     {"type": "tool_use", "name": "mcp__dq-agent__explain_balance",
                      "input": {"dataset": "data_hard", "account_id": "A00029"}}]}},
                 {"type": "result", "is_error": False, "structured_output": {"fixes": []}}]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, lines)), "")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(mcp_agent.subprocess, "run", fake_run)
    _, env = mcp_agent.run_session("A00029", "data_hard")
    assert [c["tool"] for c in env["tool_calls"]] == ["explain_balance"]
    cmd = seen["cmd"]
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in cmd
    allowed = cmd[cmd.index("--allowedTools") + 1: cmd.index("--setting-sources")]
    assert allowed and all(a.startswith("mcp__dq-agent__") for a in allowed)
    assert list(seen["cfg"]["mcpServers"]) == ["dq-agent"]
    assert "ANTHROPIC_API_KEY" not in seen["env"]


def test_staff_notes_are_never_truncated():
    import pandas as pd
    full = pd.read_csv(tools.BASE / "data_hard" / "case_notes.csv", dtype=str)
    full = full.loc[full.account_id == "A00791", "note"].iloc[0]
    assert len(full) > tools.MAX_TEXT  # the one long note
    assert tools.explain_balance("data_hard", "A00791")["staff_notes"][0]["note"] == full
    assert tools.get_records("data_hard", "case_notes", ["A00791"])["records"][0]["note"] == full
