# Harder test: root causes of broken balances

Fake data. As-of date: **2026-12-01**. The export has errors; `current_balance` comes from the
bank ledger and is **correct**. Explain every account where
`opening_balance + sum(transaction amounts)` does not equal `current_balance`.

Files: `customers.csv`, `accounts.csv`, `transactions.csv`, `case_notes.csv` (free-text notes from bank staff).

## What to know
- An account can have more than one error.
- Amounts above 900 can be real. If the balance reconciles, it is not an error.
- Two equal charges can both be real.
- Notes can be irrelevant, or can correct themselves. The explanation must also fit the math.
- If nothing in the files explains the gap, the right answer is `unknown`.

## Cause types
| Type | Meaning | record_ids |
|---|---|---|
| duplicate_transaction | same transaction_id appears twice | that ID |
| wrong_sign | sign does not match the type | that ID |
| decimal_shift_x100 | amount is 100 times too big | that ID |
| repeat_charge | separate charge that should not exist | the charge to remove |
| wrong_amount | amount was entered wrong | that ID |
| missing_transaction | evidence shows a real transaction is absent | blank |
| unknown | the files do not explain the gap | blank |

## Output format
One row per broken account: `account_id, cause_types, record_ids, confidence, explanation`.
Separate several causes or IDs with `;`. Leave healthy accounts out.
