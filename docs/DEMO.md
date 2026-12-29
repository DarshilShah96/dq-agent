# 2-minute demo script

Every number below is from a real run. See the [README](../README.md) for the full results.

## Before you record (5 minutes)

1. **Run the demo on a copy of the approval queue**, so clicking Approve on camera doesn't
   change the committed `proposed_fixes.csv`:
   ```bash
   source .venv/bin/activate
   mkdir -p output && cp proposed_fixes.csv output/demo_fixes.csv
   DQ_FIXES=output/demo_fixes.csv streamlit run app.py
   ```
   `output/` is ignored by git, so the copy never gets committed.
2. **Get the screen ready:**
   - Set the browser zoom to about 125%, turn on Do Not Disturb, and hide the bookmarks bar.
   - Type your name in the sidebar's **"Your name"** box before you start.
3. **Keep these off screen:** the answer keys and their folder, access tokens, and GitHub
   settings pages.

## Script

| Time | On screen | What you say |
|---|---|---|
| **0:00–0:12** | **Findings** tab: the bar chart and "70 of 70" | "This is a data quality agent for banking data. Python and SQL run the rule checks: here, 70 problems across customers, accounts and transactions." |
| **0:12–0:30** | **Root causes** tab: point at **A00778** (caused_by `T002378`) | "Twenty-five balances don't add up. Rather than report them as separate errors, it traces each one to its cause. This one is off by exactly one duplicated transaction. Every answer cites record IDs and is checked against the math." |
| **0:30–0:55** | **Approvals** tab: filter Action = `manual_review`, select **F031**, click **Approve**, and the red error appears. Then show the 25 already approved. | "Nothing gets fixed without a person. Each fix goes into a queue. Some, like a wrong date, need a human to supply the right value, so the system refuses to approve them until someone does. Every decision records who made it and when." |
| **0:55–1:10** | **Preview** tab: click **Run preview** to show 70 → 25 | "Approved fixes are applied to a copy, never the source data, and the checks run again. Seventy findings drop to twenty-five, and the ones left are waiting on human input." |
| **1:10–1:35** | **Hard dataset** tab: point at "12 of 40" differ, then pick **A00029** in "Inspect an account" to show the two equal City Water charges, the staff note, and both answers side by side (`T000923` vs `T002807`) | "Then I made it harder: forty broken accounts, some with two errors, plus free-text staff notes. On this account, two identical water charges each explain the gap. Python alone has to guess. Claude reads the staff note, which says the earlier charge never went through, and removes that one instead." |
| **1:35–1:52** | **GitHub README**: the hard-dataset results table | "Against a hidden answer key, Python alone traced 70% of root causes correctly. With Claude reading the notes, 97.5%, and confident-but-wrong answers dropped from 6 to 1. It gave the same answers across three runs, and when a different model reworded every note, not one answer changed. Claude only sees evidence Python gives it, has no tools, and every answer is validated. Anything that fails becomes 'unknown'." |
| **1:52–2:00** | README **Limitations** section | "It's 40 accounts of synthetic data, so the next step is testing notes that are vague or misleading. The code and results are on GitHub." |

## After recording

- Stop Streamlit with **Ctrl + C**.
- `output/demo_fixes.csv` can stay or be deleted. The real `proposed_fixes.csv` isn't changed.

**Optional cuts:** if you run long, drop the Preview segment (0:55–1:10). The A00029 example
and the 70% → 97.5% result are the parts that matter most.

**Before posting publicly:**
1. **The repo:** the video points viewers to GitHub, so make the repo public first, or don't
   show the link.
2. **The numbers:** 97.5% is from a synthetic 40-account test. Keep the limitations line in
   the video.

## Recording it automatically

`tools/record_demo.py` plays this script in a headless browser and writes a silent,
captioned video: `output/demo.mp4` (H.264, for LinkedIn), `output/demo.webm`, and
checkpoint frames in `output/demo_frames/`. It runs the app on a copy of the fixes file.
The recording tools aren't in `requirements.txt`:

```bash
pip install playwright imageio-ffmpeg && python -m playwright install chromium
python tools/record_demo.py
```
