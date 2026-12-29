"""Cap Claude's confidence on the hard dataset (no new Claude calls).

Rule: an answer stays "high" only if every fix is a provable anomaly
(duplicate_transaction, wrong_sign, decimal_shift_x100) or the answer cites a
staff note. Otherwise "high" becomes "medium". Answers and IDs never change, so
accuracy can't change; only the confidence labels do.

Usage: python confidence_cap.py [--audit causes_hard_claude_audit.csv]
                                [--out causes_hard_claude_capped.csv]
"""

import argparse
import json

import pandas as pd

from hard_prep import OUT_COLUMNS, PROVABLE


def capped(confidence, fixes, note_ids):
    if confidence != "high" or not fixes:
        return confidence
    backed = all(f["cause_type"] in PROVABLE for f in fixes) or bool(note_ids)
    return "high" if backed else "medium"


def apply_cap(audit):
    out = audit.copy()
    for i, r in out.iterrows():
        if r["source"] != "claude" or r["cause_types"] == "unknown":
            continue
        fixes = json.loads(r["fixes"] or "[]")
        notes = [n for n in str(r["note_ids"]).split(";") if n]
        out.at[i, "confidence"] = capped(r["confidence"], fixes, notes)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="causes_hard_claude_audit.csv")
    parser.add_argument("--out", default="causes_hard_claude_capped.csv")
    args = parser.parse_args(argv)
    audit = pd.read_csv(args.audit, dtype=str, keep_default_na=False)
    new = apply_cap(audit)
    new[OUT_COLUMNS].to_csv(args.out, index=False)
    changed = new[new["confidence"] != audit["confidence"]]
    print(f"Wrote {args.out}. Answers unchanged; confidence lowered on "
          f"{len(changed)} account(s): {', '.join(changed['account_id']) or 'none'}")
    print("confidence before:", audit["confidence"].value_counts().to_dict())
    print("confidence after: ", new["confidence"].value_counts().to_dict())


if __name__ == "__main__":
    main()
