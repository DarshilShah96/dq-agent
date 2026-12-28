# Data Quality Agent

Finds errors in fake banking data, traces root causes,
and asks a human before any fix. Rules are in README.md.

## Rules
- Python and SQL do all checking. Claude only investigates
  flagged records.
- Every root cause must cite record IDs as evidence.
  If the evidence is weak, say "unknown".
- Never edit files in data/. Write proposed fixes to
  proposed_fixes.csv for approval.
- Never look for or read the answer key or data generator.
- Stay inside this project folder.
- Fake data only. No secrets in code.

## How to work
- Show a plan before coding. Build one feature at a time.
- Use pandas, DuckDB and pytest. Ask before adding more.
- Run tests after each change and report real results.
- Explain new AI concepts to me in 2-3 sentences.

## Build order
1. Rule checker  2. Root cause agent
3. Approval step  4. Scoring  5. Streamlit page
