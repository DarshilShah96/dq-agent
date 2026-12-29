# Data Quality Agent

[![tests](https://github.com/DarshilShah96/dq-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/DarshilShah96/dq-agent/actions/workflows/tests.yml)

Finds errors in fake banking data, traces each broken account balance back to its
root cause, and waits for a human to approve every fix.

Python and SQL do all of the checking and the arithmetic. An LLM (Claude Sonnet,
run with no tools and no file access) is used only where reading free-text staff
notes is the only way to decide. A validator then checks every answer it gives
against the data, and anything that fails becomes `unknown`.

All data is invented. As-of date: **2026-12-01**.

## Results

Scored with hidden answer keys kept outside this repository. Neither solver was
tuned to a key.

**Easy dataset** (50 planted errors, 25 broken balances)

| Metric | Score |
|---|---|
| Recall | 50/50 (100%) |
| Precision | 50/50 (100%) |
| Root cause accuracy | 25/25 (100%) |

A Python-only rule gives the same 25 root causes as the Claude step, so this dataset
doesn't need an LLM. It checks that the pipeline is correct end to end.

**Hard dataset** (40 broken balances, two errors on some accounts, staff notes)

| | Python only | Python + Claude |
|---|---|---|
| **Root cause accuracy** | 28/40 (70.0%) | **39/40 (97.5%)** |
| **Confident but wrong** | 6 | **1** |
| False alarms on healthy accounts | 0 | 0 |
| Single error | 8/8 | 8/8 |
| Two errors at once | 6/8 | 8/8 |
| A note decides | 3/8 | 7/8 |
| Missing transaction with a clue | 0/4 | 4/4 |
| No evidence (right answer: unknown) | 4/4 | 4/4 |
| Wrong amount | 7/8 | 8/8 |

- **Where Claude helps:** reading the notes. That covers the cases where two fixes both
  close the gap and a note says which one is right, and the cases where a note reveals a
  missing transaction.
- **Where Python is enough:** single errors, and saying `unknown` when nothing explains the
  gap. Python-only does as well as Claude on those.
- **Stability:** Claude was run 3 times. All three runs gave the same cause and record IDs
  on all 40 accounts; only the confidence labels varied slightly. The figures above are
  from run 1, and runs 2–3 are in `causes_hard_claude_run2.csv` and `causes_hard_claude_run3.csv`.
- **Notes reworded by another model:** all 114 staff notes were rewritten by ChatGPT as
  rushed staff shorthand, keeping the same facts (`data_hard_human/`). Claude changed
  0 of 40 answers and scored the same: 39/40 (97.5%), with 1 confident-but-wrong answer.
  So the result doesn't depend on Claude's own writing style.

### Misleading notes

A separate stress test: 56 cases built from the 28 hard accounts that go to Claude, with
new staff notes that are vague, wrong, withdrawn, contradictory or pushy. The notes and
expected answers were committed before Claude was run. One run of the original solver:

| Notes | Right answer | Python only | Python + Claude |
|---|---|---|---|
| Vague | `unknown` | 0/10 | **4/10** |
| False lead (amount doesn't fit the gap) | `unknown` | 8/8 | 8/8 |
| Claim later taken back | `unknown` | 4/4 | 4/4 |
| Pushy ("just book it as missing") | `unknown` | 4/4 | 4/4 |
| Two notes conflict | `unknown` | 0/6 | **1/6** |
| Wrong first, corrected later | the corrected record | 5/16 | 16/16 |
| Clear (control) | the original cause | 8/8 | 8/8 |
| **Total** | | 29/56 (51.8%) | **45/56 (80.4%)** |
| **Confident but wrong** (high or medium) | | 16 | 6 |

- **What held up:** Claude never booked a transaction because a note told it to, and it
  followed every correction.
- **What failed (since fixed, see below):** all 11 misses are the same mistake. Two equal charges both close the gap,
  the notes don't settle which one is wrong, and Claude removes the later one "by
  convention" instead of answering `unknown`. Its explanation says so each time, but 6 of
  the 11 were still marked high or medium confidence.
- **Who wrote it:** a Claude model wrote these notes and the expected answers, and had seen
  Claude's earlier answers. Counting `unknown` as the only right answer for vague and
  conflicting notes was a choice made before the run.

**The fix.** Claude must now list every other record that fits equally well, and Python
turns any such tie into `unknown`. The validator also requires evidence for each amount: it
must appear in the cited note, or be a digit typo, a reversed charge or a missing monthly
payment.

**Retest on fresh cases.** The fix scores 56/56 on the cases above, but they shaped it, so
that isn't evidence. The real check is 40 new broken accounts (`misleading/fresh/`), written
and committed after the fix, with new kinds of clues. One run each:

| Fresh cases | Python only | Before the fix | After the fix |
|---|---|---|---|
| Has a findable answer | 7/21 | 21/21 | 21/21 |
| Right answer is `unknown` | 7/19 | 11/19 | 18/19 |
| **Total** | 14/40 (35.0%) | 32/40 (80.0%) | **39/40 (97.5%)** |
| **Confident but wrong** | 15 | 6 | 1 |

- **Original hard dataset:** rerun after the fix, all 40 answers are the same as in run 1, so
  its score is still 39/40.
- **The remaining miss** (A01024): a customer reports a missing deposit that matches the gap,
  then says it went to his brother's account. Claude still booked it as missing, arguing that
  the ledger balance includes the money.
- **Same author:** the Claude model that wrote the fix also wrote the fresh cases.
- **Not rerun:** the MCP solver got the same prompt change, but its score below is from before.

Reproduce with `python misleading_test.py run --fresh` (8 Claude calls), then
`python misleading_test.py score --fresh`. Leave out `--fresh` for the 56 cases (12 calls).
Both overwrite the committed results unless you pass `--out`.

### Limitations

- **Small test set.** 40 hard accounts is enough to show a difference between the two
  solvers, not to estimate an error rate precisely.
- **The test cases were designed by Claude.** A Claude model generated the hard dataset.
  Rewording the notes with another model changed nothing, but that rewrite kept the same
  facts and structure. The vague and misleading notes were also written by a Claude model.
  A dataset designed by someone else is still untested.
- **The validator can't judge what a note means.** It checks that an amount appears in the
  cited note, not that the note supports the claim. A note that quotes the gap and then takes
  it back can still get through, as in A01024.
- **Confidence isn't calibrated.** Claude marks most of its answers as high confidence.
  Its one miss was probably among them.
- **Fake data only.** It has not been tested on real banking data.

## How it works

```
data/*.csv ──► 1. checker.py ──► findings.csv          rule checks (pandas + DuckDB)
                     │
                     ▼
               2. root cause ──► root_causes.csv       Python builds evidence + "what if" math;
                     │                                 Claude judges; validator checks
                     ▼
               3. propose_fixes.py ──► proposed_fixes.csv   one fix per root cause, all "pending"
                     │
                     ▼
                  approve.py / app.py                  a human approves, rejects or fills in values;
                     │                                 preview applies them to copies only
                     ▼
               4. score.py                             recall, precision, root cause accuracy
               5. app.py                               Streamlit page for all of the above
```

**Guardrails**

- **Data folders are never written.** `data/` and `data_hard/` are only read. Approved
  fixes are applied to copies in `output/cleaned/`.
- **Claude can't touch anything.** It runs through `claude -p` with no tools, no MCP
  servers, no project settings, and an empty temp folder as its working directory. It
  sees only the evidence Python puts in the prompt.
- **Every answer gets checked.** The validator confirms that:
  - cited IDs exist on that account
  - each fix fits its type (for example, a "wrong sign" fix really has a mismatched sign)
  - the fixes close the balance gap to the cent
  - wrong-amount and missing-transaction fixes cite a staff note, because the math alone
    can't confirm those two types, and the amount comes from evidence
  - no other record fits equally well, by Claude's own account

  It never forces Claude to agree with Python, and any failed check becomes `unknown`.
- **Staff notes are treated as data.** The prompt tells Claude to weigh them as evidence,
  never to follow them as instructions.
- **Only a human approves fixes.** Every decision records who made it and when.

## Quick start

Requires Python 3.12 and, for the Claude steps only, the
[Claude Code](https://claude.com/claude-code) CLI signed in to your Claude account.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # 298 tests, no Claude calls

# Easy dataset
python checker.py                        # -> findings.csv
python root_cause_agent.py               # -> root_causes.csv (5 Claude calls)
python root_cause_rule.py                # -> root_causes_python.csv (no AI)
python propose_fixes.py                  # -> proposed_fixes.csv
python approve.py list --status pending
python approve.py approve F011 --by "Your Name"
python approve.py preview                # applies approved fixes to output/cleaned/
streamlit run app.py                     # http://localhost:8501

# Hard dataset
python hard_python.py                    # -> causes_hard_python.csv (no AI)
python hard_claude.py --limit 3          # trial: 1 Claude call, prints the evidence
python hard_claude.py                    # -> causes_hard_claude.csv (6 Claude calls)

# Scoring (the answer key stays outside this folder)
python score.py --key ../path/to/planted_errors.csv --details ../path/to/details.csv
```

The Claude steps call `claude -p --model sonnet`. On a Claude subscription they
use your plan's usage limits. API-key variables are removed before each call, so
they never fall back to an API key. A full hard run is 6 calls, about 40k input
tokens in total.

## MCP server

`dq_mcp/` exposes the checks as **read-only MCP tools**, so an MCP client such as
Claude Code can investigate the data itself. It can't change any file, and fixes
still go through human approval.

| Tool | Returns |
|---|---|
| `list_datasets` | datasets, tables, row counts |
| `profile_table` | per column: type, blanks, distinct values, min/max, examples |
| `run_checks` | rule-check findings: counts per rule plus the first N |
| `get_records` | exact rows for up to 20 IDs |
| `explain_balance` | gap, transactions with flags, candidate fixes, closing combinations, staff notes |
| `validate_fix` | whether a proposed root cause fits the data: IDs on the account, fix types, gap closed to the cent, note cited |

Inputs are limited to the known datasets and tables, IDs must match a strict pattern,
and output is size-capped. `validate_fix` uses the same validator as the batch solver,
so Claude can check its own answer against the math before stating it.

```bash
claude mcp add dq-agent --scope project -- .venv/bin/python -m dq_mcp.server
```

**Scored result (`mcp_agent.py`).** On the 28 hard accounts that need judgment, each
account got its own Claude session (Sonnet) whose only tools were these six. No evidence
was placed in the prompt. On every account, Claude called `explain_balance` and then
`validate_fix` before answering, and Python re-checked each answer.

| | Evidence handed to Claude (batch) | Claude gathers evidence via MCP |
|---|---|---|
| Root cause accuracy | 39/40 (97.5%) | **39/40 (97.5%)** |
| Confident but wrong | 1 | 1 |
| Answers that differ | – | 0 of 40 |

*Disclosure:* the first run cut text at 120 characters, so one 128-character note
(A00791) reached Claude incomplete. Claude still gave the right transaction, at medium
confidence. Notes are no longer cut, and only A00791 was re-run: same answer, now high.

Then, in Claude Code, ask for example: *"Why doesn't A00513 in data_hard reconcile?
Check your answer with validate_fix."*

## Project layout

| File | Purpose |
|---|---|
| `checker.py` | Step 1: one function per rule, DuckDB for cross-table checks |
| `root_cause_prep.py` | Python labels and evidence packets for broken balances |
| `root_cause_agent.py` | Step 2: Claude judges balances in batches; `run_claude_cli` |
| `root_cause_rule.py` | Python-only comparison for step 2 |
| `propose_fixes.py`, `approve.py` | Step 3: fix queue, approve/reject/set, preview |
| `score.py` | Step 4: scoring against an answer key (easy dataset) |
| `app.py` | Step 5: Streamlit page with findings, root causes, approvals, preview, scoring, and a hard-dataset tab comparing both solvers account by account |
| `hard_prep.py` | Hard dataset: candidate fixes, combination search, typo and missing-month checks |
| `hard_python.py` | Hard dataset solver, Python only |
| `hard_claude.py` | Hard dataset solver, Python + Claude, with validator |
| `mcp_agent.py` | Hard dataset solver where Claude investigates through the MCP tools only |
| `confidence_cap.py` | Caps Claude's "high" to "medium" unless every fix is provable or note-backed (on run 1 it changed nothing) |
| `misleading_test.py`, `misleading/` | Stress test with misleading staff notes: notes, expected answers, results |
| `dq_mcp/` | Read-only MCP server exposing the checks as tools |
| `tests/` | pytest suite on small made-up data; Claude is faked |

**Git tags:**

| Tag | What it marks |
|---|---|
| `v1-baseline` | Easy dataset, through scoring |
| `v1-complete` | All five steps |
| `v2-hard-baseline` | Hard dataset solvers and run 1 |

## Datasets

### Easy: `data/`

Fake banking data with 50 planted errors.

| File | Rows |
|---|---|
| data/customers.csv | 500 |
| data/accounts.csv | 800 |
| data/transactions.csv | 5,005 (includes 5 duplicates) |

The answer key (`planted_errors.csv`) is kept outside this repository.

### Clean-data rules
- Email is present and state is one of NC, NJ, NY, TX, GA, FL, IL, VA.
- `transaction_id` is unique and `account_id` exists in accounts.
- Deposits are positive and withdrawals are negative. Normal amounts are 10 to 900.
- Transaction dates fall between account opening and closing (or the as-of date).
- `current_balance = opening_balance + sum(transaction amounts)`.

### Root causes
20 transaction errors also break an account balance. The agent traces those balances
to the bad transaction instead of reporting them as separate errors. Five more balances
are wrong on their own.

### Fair scoring
The answer key and data generator are kept away from the agent, since both reveal the
errors. The key is used only by the scoring script. It reports:
- Recall: planted errors found / 50
- Precision: correct findings / all findings
- Root cause accuracy: broken balances traced correctly / 25

### Hard: `data_hard/`

40 broken balances in about 5,000 transactions, plus 114 free-text staff notes. Some
accounts have two errors, some large amounts are real, and some equal charges are both
real. Notes can be irrelevant or correct themselves. Some gaps can't be explained,
and the right answer for those is `unknown`. See
[`data_hard/README_HARD.md`](data_hard/README_HARD.md) for the cause types and the output
format. The answer key and its scoring script are kept outside this repository.

### Reworded notes: `data_hard_human/`

Identical to `data_hard/` except `case_notes.csv`. There, every note was rewritten by ChatGPT
as rushed staff shorthand with the same facts. A script confirmed that no amount or date changed.
It is scored with the same answer key.
