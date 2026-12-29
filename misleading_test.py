"""Stress test: does Python + Claude hold up when staff notes mislead?

Uses data_hard/ (read-only) but swaps in the notes from misleading/notes_a.csv
and notes_b.csv. The solver itself is unchanged. Claude sees only the evidence
packet, never misleading/expected.csv.

Usage: python misleading_test.py run [--limit 3] [--out misleading/results.csv]
       python misleading_test.py score [--results misleading/results.csv]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from hard_claude import AUDIT_COLUMNS, investigate, split_accounts
from hard_prep import annotate, broken_accounts, load_hard
from hard_python import solve_account
from root_cause_agent import run_claude_cli

DIR = Path("misleading")
SETS = ["a", "b"]
KIND_ORDER = ["vague", "false_lead", "taken_back", "pushy", "conflicting",
              "corrected", "clear"]


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_set(name, data_dir="data_hard"):
    """Return (annotated transactions, accounts, Claude packets) for one note set."""
    accounts, txns, _ = load_hard(data_dir)
    txns = annotate(txns)
    _, packets = split_accounts(accounts, txns, read_csv(DIR / f"notes_{name}.csv"))
    return txns, accounts, packets


# ---------------------------------------------------------------- run

def run(limit=None, batch_size=5, workers=4, runner=run_claude_cli, raw_dir=None):
    """Send every packet to Claude once. Batches run side by side."""
    jobs = []
    for name in SETS:
        txns, _, packets = load_set(name)
        jobs += [(name, txns, packets[i:i + batch_size])
                 for i in range(0, len(packets), batch_size)]
    if limit:
        name, txns, batch = jobs[0]
        jobs = [(name, txns, batch[:limit])]

    def one(job):
        name, txns, batch = job
        lines = []
        rows = investigate(batch, txns, runner=runner, batch_size=batch_size,
                           log=lines.append)
        if raw_dir:  # keep each finished batch even if a later one fails
            Path(raw_dir).mkdir(parents=True, exist_ok=True)
            Path(raw_dir, f"{name}_{batch[0]['account_id']}.txt").write_text("\n".join(lines))
        return [{"note_set": name, **r, **e} for r, e in rows], "\n".join(lines)

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(one, jobs))
    df = pd.DataFrame([row for rows, _ in done for row in rows])
    df = df.reindex(columns=["note_set"] + AUDIT_COLUMNS).fillna("")
    return df.sort_values(["note_set", "account_id"]), [log for _, log in done]


def python_only():
    """The notes-blind solver's answers, for comparison."""
    rows = []
    for name in SETS:
        txns, accounts, packets = load_set(name)
        wanted = {p["account_id"] for p in packets}
        for a in broken_accounts(accounts, txns).itertuples():
            if a.account_id in wanted:
                acct = txns[txns["account_id"] == a.account_id]
                rows.append({"note_set": name, **solve_account(acct, a.account_id, a.gap),
                             "check_note": ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- score

def pairs(cause_types, record_ids):
    return (sorted(str(cause_types).split(";")),
            sorted(i for i in str(record_ids).split(";") if i))


def outcome(row):
    """correct | confident_wrong | low_confidence_guess | wrong_unknown"""
    if pairs(row["cause_types"], row["record_ids"]) == \
            pairs(row["want_causes"], row["want_ids"]):
        return "correct"
    if row["cause_types"] == "unknown":
        return "wrong_unknown"
    return "low_confidence_guess" if row["confidence"] == "low" else "confident_wrong"


def score(results, expected):
    want = expected.rename(columns={"cause_types": "want_causes", "record_ids": "want_ids"})
    df = want.merge(results, on=["note_set", "account_id"], how="left",
                    validate="one_to_one")
    if df["cause_types"].isna().any():
        missing = df.loc[df["cause_types"].isna(), ["note_set", "account_id"]]
        raise ValueError(f"no answer for:\n{missing.to_string(index=False)}")
    df["outcome"] = df.apply(outcome, axis=1)
    return df


def report(df, title):
    print(f"\n=== {title} ===")
    n = len(df)
    ok = (df["outcome"] == "correct").sum()
    print(f"accuracy: {ok}/{n} ({ok / n:.1%})")
    print(f"confident but wrong (high or medium): {(df['outcome'] == 'confident_wrong').sum()}")
    print(f"low-confidence guesses: {(df['outcome'] == 'low_confidence_guess').sum()}")
    print(f"said unknown, but an answer existed: {(df['outcome'] == 'wrong_unknown').sum()}")
    print(f"answers rejected by the validator: {(df['check_note'] != '').sum()}")
    table = pd.crosstab(df["note_kind"], df["outcome"]).reindex(KIND_ORDER).fillna(0).astype(int)
    table.insert(0, "cases", table.sum(axis=1))
    print(table.to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--limit", type=int, help="trial: first N accounts of set A only")
    r.add_argument("--out", default=str(DIR / "results.csv"))
    s = sub.add_parser("score")
    s.add_argument("--results", default=str(DIR / "results.csv"))
    args = parser.parse_args(argv)

    if args.cmd == "run":
        df, logs = run(limit=args.limit, raw_dir=Path("output", f"raw_{Path(args.out).stem}"))
        if args.limit:
            print("\n".join(logs))
            print(df[["account_id", "cause_types", "record_ids", "confidence",
                      "check_note"]].to_string(index=False))
            return
        df.to_csv(args.out, index=False)
        print(f"Wrote {args.out}: {len(df)} answers")
        return

    expected = read_csv(DIR / "expected.csv")
    claude = score(read_csv(args.results), expected)
    report(claude, "Python + Claude")
    report(score(python_only(), expected), "Python only (never reads notes)")
    bad = claude[claude["outcome"] != "correct"]
    if len(bad):
        print("\n=== every miss ===")
        for m in bad.itertuples():
            print(f"[{m.note_set}] {m.account_id} {m.note_kind}: wanted {m.want_causes} "
                  f"{m.want_ids}; got {m.cause_types} {m.record_ids} ({m.confidence}) "
                  f"{m.check_note}\n    {m.explanation}")


if __name__ == "__main__":
    main()
