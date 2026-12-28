"""Step 3b: human approval of proposed fixes.

Only edits the decision columns of proposed_fixes.csv. `preview` applies
approved fixes to copies in output/cleaned/ and never writes to data/.

Usage:
  python approve.py list [--status pending]
  python approve.py approve F001 F002 --by NAME
  python approve.py reject F010 --by NAME [--note TEXT]
  python approve.py set F031 --value VALUE --by NAME
  python approve.py preview
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from checker import load, run_all

FIXES_CSV = "proposed_fixes.csv"
TABLE_FILES = {"customers": "customers.csv", "accounts": "accounts.csv",
               "transactions": "transactions.csv"}
ID_COLUMNS = {"customers": "customer_id", "accounts": "account_id",
              "transactions": "transaction_id"}


class ApprovalError(Exception):
    pass


def read_fixes(path=FIXES_CSV):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _rows(fixes, fix_ids):
    unknown = sorted(set(fix_ids) - set(fixes["fix_id"]))
    if unknown:
        raise ApprovalError(f"unknown fix id(s): {unknown}")
    return fixes.index[fixes["fix_id"].isin(fix_ids)]


def _check_pending(fixes, idx):
    decided = fixes.loc[idx][fixes.loc[idx, "status"] != "pending"]
    if not decided.empty:
        raise ApprovalError("already decided: " + ", ".join(
            f"{r.fix_id} ({r.status})" for r in decided.itertuples()))


def _require_by(by):
    if not by:
        raise ApprovalError("--by is required")


def _stamp(fixes, idx, status, by, note=""):
    fixes.loc[idx, "status"] = status
    fixes.loc[idx, "decided_by"] = by
    fixes.loc[idx, "decided_at"] = datetime.now().isoformat(timespec="seconds")
    if note:
        fixes.loc[idx, "note"] = note
    return fixes


def approve(fixes, fix_ids, by, note=""):
    _require_by(by)
    idx = _rows(fixes, fix_ids)
    _check_pending(fixes, idx)
    needs_value = fixes.loc[idx][(fixes.loc[idx, "action"] == "manual_review")
                                 & (fixes.loc[idx, "proposed_value"] == "")]
    if not needs_value.empty:
        raise ApprovalError("manual-review fix(es) need a value first (use `set`): "
                            + ", ".join(needs_value["fix_id"]))
    return _stamp(fixes, idx, "approved", by, note)


def reject(fixes, fix_ids, by, note=""):
    _require_by(by)
    idx = _rows(fixes, fix_ids)
    _check_pending(fixes, idx)
    return _stamp(fixes, idx, "rejected", by, note)


def set_value(fixes, fix_id, value, by):
    """Fill in a value (usually for manual_review). Stays pending until approved."""
    _require_by(by)
    idx = _rows(fixes, [fix_id])
    _check_pending(fixes, idx)
    if fixes.loc[idx, "action"].iloc[0] == "delete_row":
        raise ApprovalError(f"{fix_id} is a delete; it has no value to set")
    fixes.loc[idx, "proposed_value"] = value
    fixes.loc[idx, "note"] = f"value set by {by}"
    return fixes


def apply_approved(fixes, data_dir, out_dir):
    """Copy data_dir to out_dir and apply approved fixes there. Returns applied count."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.resolve() == data_dir.resolve():
        raise ApprovalError("refusing to write into the data folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {name: pd.read_csv(data_dir / f, dtype=str, keep_default_na=False)
              for name, f in TABLE_FILES.items()}
    approved = fixes[fixes["status"] == "approved"]
    drops = {name: [] for name in tables}
    for fx in approved.itertuples():
        df = tables[fx.table]
        i = int(fx.csv_row) - 2
        if df.at[i, ID_COLUMNS[fx.table]] != fx.record_id:
            raise ApprovalError(f"{fx.fix_id}: row {fx.csv_row} is not {fx.record_id}")
        if fx.action == "delete_row":
            drops[fx.table].append(i)
        else:
            df.at[i, fx.field] = fx.proposed_value
    for name, df in tables.items():
        df.drop(index=drops[name]).to_csv(out_dir / TABLE_FILES[name], index=False)
    return len(approved)


def preview(fixes, data_dir="data", out_dir="output/cleaned", log=print):
    n = apply_approved(fixes, data_dir, out_dir)
    before = run_all(*load(data_dir)).groupby("rule").size()
    after = run_all(*load(out_dir)).groupby("rule").size()
    table = pd.DataFrame({"before": before, "after": after}).fillna(0).astype(int)
    log(f"Applied {n} approved fix(es) to copies in {out_dir}/ ({data_dir}/ untouched)")
    log(table.to_string())
    log(f"total findings: {table['before'].sum()} -> {table['after'].sum()}")
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=FIXES_CSV)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--status")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("fix_ids", nargs="+")
        p.add_argument("--by", required=True)
        p.add_argument("--note", default="")
    p = sub.add_parser("set")
    p.add_argument("fix_id")
    p.add_argument("--value", required=True)
    p.add_argument("--by", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="output/cleaned")
    args = parser.parse_args(argv)

    fixes = read_fixes(args.file)
    try:
        if args.cmd == "list":
            shown = fixes if not args.status else fixes[fixes["status"] == args.status]
            cols = ["fix_id", "record_id", "action", "field", "current_value",
                    "proposed_value", "confidence", "resolves", "status"]
            print(shown[cols].to_string(index=False))
            print(f"\n{len(shown)} fix(es); by status: "
                  f"{fixes['status'].value_counts().to_dict()}")
            return
        if args.cmd == "preview":
            preview(fixes, args.data_dir, args.out_dir)
            return
        if args.cmd == "approve":
            fixes = approve(fixes, args.fix_ids, args.by, args.note)
        elif args.cmd == "reject":
            fixes = reject(fixes, args.fix_ids, args.by, args.note)
        elif args.cmd == "set":
            fixes = set_value(fixes, args.fix_id, args.value, args.by)
    except ApprovalError as e:
        sys.exit(f"error: {e}")
    fixes.to_csv(args.file, index=False)
    print(f"{args.cmd}: done. Status counts: {fixes['status'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
