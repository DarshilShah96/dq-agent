# Data quality agent: starter dataset

Fake banking data with 50 planted errors. Every record is invented. As-of date: **2026-12-01**.

| File | Rows |
|---|---|
| data/customers.csv | 500 |
| data/accounts.csv | 800 |
| data/transactions.csv | 5,005 (includes 5 duplicates) |
| answer_key/planted_errors.csv | 50 |

## Clean-data rules
- Email is present and state is one of NC, NJ, NY, TX, GA, FL, IL, VA.
- `transaction_id` is unique and `account_id` exists in accounts.
- Deposits are positive and withdrawals are negative. Normal amounts are 10 to 900.
- Transaction dates fall between account opening and closing (or the as-of date).
- `current_balance = opening_balance + sum(transaction amounts)`.

## Root causes
20 transaction errors also break an account balance. The agent should trace those
balances to the bad transaction, not report them as separate errors. Five more
balances are wrong on their own. See `also_breaks_balance_of` in the answer key.

## Fair scoring
Keep `answer_key/` and `generate_data.py` away from the agent, since both reveal
the errors. Use the key only in your scoring script. Report:
- Recall: planted errors found / 50
- Precision: correct findings / all findings
- Root cause accuracy: broken balances traced correctly / 25
