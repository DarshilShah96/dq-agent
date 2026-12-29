"""Step 2b: root cause agent for broken balances.

Python builds the evidence; Claude (Sonnet, via `claude -p` with the user's
Claude login) only judges it. Claude gets no tools and no file access.

Usage: python root_cause_agent.py [--limit N] [--batch-size N]
"""

import argparse
import json
import os
import subprocess
import tempfile

import pandas as pd

from checker import load
from root_cause_prep import (OUT_COLUMNS, build_balance_evidence,
                             label_simple_findings, validate)

SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string"},
                    "cause": {"type": "string", "enum": [
                        "caused_by_transaction", "balance_wrong_on_own", "unknown"]},
                    "record_ids": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "explanation": {"type": "string"},
                },
                "required": ["account_id", "cause", "record_ids", "confidence",
                             "explanation"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["results"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = "You are a careful data-quality analyst for fake banking data."

INSTRUCTIONS = """\
Each account below has a broken balance: current_balance != opening_balance +
sum_of_transactions. "gap" = current_balance - (opening_balance + sum).

For each account, decide the root cause using ONLY the evidence given:
- "caused_by_transaction": a flagged transaction explains the gap. Cite its
  transaction_id. Candidates with closes_gap=true are fixes that make the
  balance add up exactly (computed by Python, trust the arithmetic).
- "balance_wrong_on_own": no transaction explains it; the stored balance itself
  is wrong. Cite the account_id.
- "unknown": the evidence is weak or conflicting. Say why.

Cite only IDs that appear in that account's evidence. Do not guess.
Return one result per account.

Evidence (JSON):
"""


def build_prompt(packets):
    return INSTRUCTIONS + json.dumps(packets, indent=1, default=str)


def run_claude_cli(prompt, schema=SCHEMA, system_prompt=SYSTEM_PROMPT):
    """Call `claude -p` with no tools, no MCP, no project settings.

    API-key env vars are removed so the call uses the Claude login.
    Runs from an empty temp dir so no CLAUDE.md or project files are loaded.
    """
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    cmd = ["claude", "-p", "--model", "sonnet", "--tools", "",
           "--strict-mcp-config", "--setting-sources", "",
           "--no-session-persistence", "--system-prompt", system_prompt,
           "--output-format", "json", "--json-schema", json.dumps(schema)]
    with tempfile.TemporaryDirectory() as empty_dir:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              cwd=empty_dir, env=env, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p failed ({proc.returncode}): "
                           f"{proc.stderr.strip() or proc.stdout.strip()}")
    envelope = json.loads(proc.stdout)
    if envelope.get("is_error"):
        raise RuntimeError(f"claude -p returned an error: {envelope.get('result')}")
    answer = envelope.get("structured_output") or json.loads(envelope["result"])
    return answer, envelope


def investigate(packets, runner=run_claude_cli, batch_size=5, log=print):
    """Send packets to Claude in batches; return validated output rows."""
    rows = []
    for start in range(0, len(packets), batch_size):
        batch = packets[start:start + batch_size]
        answer, envelope = runner(build_prompt(batch))
        log(f"\n--- batch {start // batch_size + 1}: "
            f"{[p['account_id'] for p in batch]} ---")
        log("Claude raw JSON:\n" + json.dumps(answer, indent=2))
        if envelope:
            log(f"usage: {envelope.get('usage')}  cost_usd(equiv): "
                f"{envelope.get('total_cost_usd')}  duration_ms: "
                f"{envelope.get('duration_ms')}")
        by_account = {r["account_id"]: r for r in answer.get("results", [])}
        rows += [validate(by_account.get(p["account_id"]), p) for p in batch]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only investigate the first N balances")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--findings", default="findings.csv")
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    customers, accounts, transactions = load(args.data_dir)
    findings = pd.read_csv(args.findings, dtype=str)
    labeled = label_simple_findings(findings, accounts, transactions)
    packets = build_balance_evidence(findings, accounts, transactions)
    if args.limit:
        packets = packets[:args.limit]
    out = args.out or ("root_causes_trial.csv" if args.limit else "root_causes.csv")

    print(f"Python labeled {len(labeled)} findings. "
          f"Sending {len(packets)} balance(s) to Claude.")
    for p in packets:
        print(f"\n=== evidence for {p['account_id']} ===\n"
              + json.dumps(p, indent=1, default=str))
    claude_rows = pd.DataFrame(investigate(packets, batch_size=args.batch_size),
                               columns=OUT_COLUMNS)
    print("\n=== checked results ===")
    print(claude_rows[["record_id", "cause", "caused_by", "confidence",
                       "check_note"]].to_string(index=False))
    pd.concat([labeled, claude_rows], ignore_index=True).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
