"""Record a silent, captioned demo of the Streamlit app (follows docs/DEMO.md).

Needs Playwright (recording tool only, not in requirements.txt):
    pip install playwright && python -m playwright install chromium
Run:
    python tools/record_demo.py            -> output/demo.webm, demo.mp4, demo_frames/*.png
    python tools/record_demo.py --mp4-only -> re-encode an existing demo.webm
MP4 needs imageio-ffmpeg (bundles ffmpeg; also recording-only).

The app runs on a copy of proposed_fixes.csv, so real decisions are never touched.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
FRAMES = OUT / "demo_frames"
PORT = 8597
URL = f"http://localhost:{PORT}"
W, H = 1440, 900

CAPTION_JS = """(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);' +
      'max-width:1100px;padding:14px 22px;border-radius:10px;z-index:2147483646;' +
      'background:rgba(17,17,17,.88);color:#fff;font:500 21px/1.4 -apple-system,' +
      'Segoe UI,sans-serif;text-align:center;box-shadow:0 4px 18px rgba(0,0,0,.25)';
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.display = text ? 'block' : 'none';
}"""

CARD_JS = """(html) => {
  let el = document.getElementById('demo-card');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-card';
    el.style.cssText = 'position:fixed;inset:0;z-index:2147483647;display:flex;' +
      'align-items:center;justify-content:center;background:#111;color:#fff;' +
      'font:500 26px/1.5 -apple-system,Segoe UI,sans-serif;text-align:center';
    document.body.appendChild(el);
  }
  el.innerHTML = html;
  el.style.display = html ? 'flex' : 'none';
}"""

INTRO = """<div><div style="font-size:46px;font-weight:700;margin-bottom:18px">
Data Quality Agent</div>Rule checks, root-cause tracing and human approval<br>
for synthetic banking data &nbsp;·&nbsp; Python + SQL + Claude</div>"""

OUTRO = """<div style="max-width:1000px"><div style="font-size:36px;font-weight:700;
margin-bottom:24px">Hidden answer key, 40 hard accounts</div>
<table style="margin:0 auto;font-size:26px;border-collapse:collapse">
<tr style="color:#9a9a9a;font-size:19px"><td style="padding:6px 28px"></td>
<td style="padding:6px 28px">Root causes right</td>
<td style="padding:6px 28px">Confident but wrong</td></tr>
<tr><td style="padding:6px 28px;text-align:left">Python alone</td>
<td style="padding:6px 28px">70%</td><td style="padding:6px 28px">6</td></tr>
<tr><td style="padding:6px 28px;text-align:left">Python + Claude</td>
<td style="padding:6px 28px"><b>97.5%</b></td><td style="padding:6px 28px"><b>1</b></td></tr>
<tr><td style="padding:6px 28px;text-align:left">Claude via MCP tools only</td>
<td style="padding:6px 28px"><b>97.5%</b></td><td style="padding:6px 28px"><b>1</b></td></tr>
</table>
<div style="font-size:20px;color:#bbb;margin-top:26px">Same answers across runs and when
another model reworded every note. Synthetic data, small test set.<br>
github.com/DarshilShah96/dq-agent</div></div>"""


def start_app():
    OUT.mkdir(exist_ok=True)
    shutil.copy(ROOT / "proposed_fixes.csv", OUT / "demo_fixes.csv")
    env = {**os.environ, "DQ_FIXES": str(OUT / "demo_fixes.csv")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
         "--server.port", str(PORT), "--server.headless", "true",
         "--server.address", "localhost", "--browser.gatherUsageStats", "false",
         "--theme.base", "light"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health").read() == b"ok":
                return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Streamlit did not start")


class Demo:
    def __init__(self, page):
        self.page, self.n = page, 0

    def caption(self, text):
        self.page.evaluate(CAPTION_JS, text)

    def card(self, html):
        self.page.evaluate(CARD_JS, html)

    def shot(self, name):
        self.n += 1
        self.page.screenshot(path=FRAMES / f"{self.n:02d}_{name}.png")

    def hold(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def tab(self, name):
        self.page.get_by_role("tab", name=name).click()
        self.hold(1.2)

    def pick(self, label, value):
        """Choose `value` in a Streamlit selectbox/multiselect with this label."""
        boxes = self.page.locator('[data-testid="stSelectbox"], [data-testid="stMultiSelect"]')
        box = boxes.filter(has_text=label).first
        multi = box.get_attribute("data-testid") == "stMultiSelect"
        self.page.evaluate("() => { const c = document.getElementById('demo-caption');"
                           " if (c) c.style.visibility = 'hidden'; }")
        box.scroll_into_view_if_needed()
        box.locator("input").click()
        self.page.keyboard.type(value, delay=60)
        self.hold(0.5)
        self.page.get_by_role("option", name=value, exact=True).first.click()
        self.hold(0.6)
        if multi:
            self.page.keyboard.press("Escape")  # multiselect stays open; close it
        self.hold(1.2)
        self.page.evaluate("() => { const c = document.getElementById('demo-caption');"
                           " if (c) c.style.visibility = 'visible'; }")

    def button(self, text):
        btn = self.page.locator(f'button:has-text("{text}")').first
        btn.scroll_into_view_if_needed()
        btn.click()


def run(page):
    d = Demo(page)
    page.goto(URL)
    page.get_by_role("tab", name="Findings").wait_for(timeout=30000)
    page.locator('[data-testid="stVegaLiteChart"], .vega-embed').first.wait_for(timeout=30000)

    d.card(INTRO); d.hold(4); d.shot("intro"); d.card("")

    # 0:00 Findings
    d.caption("Python + SQL run the rule checks: 70 problems across customers, "
              "accounts and transactions.")
    d.hold(9); d.shot("findings")

    # 0:12 Root causes
    d.tab("Root causes")
    d.caption("25 balances don't add up. Each is traced to its cause instead of being "
              "reported separately, e.g. A00778 → one duplicated transaction (T002378).")
    d.hold(11); d.shot("root_causes")
    d.caption("Every answer cites record IDs and is checked against the math. "
              "A Python-only rule agrees on all 25.")
    d.hold(6)

    # 0:30 Approvals
    d.tab("Approvals")
    page.get_by_label("Your name (required to approve/reject)").fill("Darshil")
    page.keyboard.press("Enter"); d.hold(1)
    d.caption("Nothing is fixed without a person. 25 fixes approved, 25 waiting "
              "for a human to supply a value.")
    d.hold(6); d.shot("approvals")
    d.pick("Fix IDs", "F031")
    d.button("Approve selected")
    page.locator('[data-testid="stAlert"]').first.wait_for(timeout=10000)
    page.locator('[data-testid="stAlert"]').first.scroll_into_view_if_needed()
    d.caption("F031 is a wrong date with no known correct value, so the system "
              "refuses to approve it until someone fills one in.")
    d.hold(8); d.shot("approve_refused")

    # 0:55 Preview
    d.tab("Preview")
    d.button("Run preview")
    page.get_by_text("Total findings").wait_for(timeout=60000)
    d.caption("Approved fixes are applied to a copy, never the source data, and the "
              "checks re-run: 70 findings → 25 left, all awaiting human input.")
    d.hold(10); d.shot("preview")

    # 1:10 Hard dataset
    d.tab("Hard dataset")
    d.caption("Harder test: 40 broken accounts, some with two errors, plus free-text "
              "staff notes. Python alone and Python + Claude disagree on 12.")
    d.hold(8); d.shot("hard_overview")
    d.pick("Inspect an account", "A00029")
    page.get_by_text("Staff notes", exact=True).wait_for(timeout=30000)
    page.get_by_text("Staff notes", exact=True).scroll_into_view_if_needed()
    d.hold(1)
    d.caption("A00029: two identical City Water charges both explain the gap. "
              "Python alone has to guess…")
    d.hold(8); d.shot("a00029_note")
    page.get_by_text("Python + Claude:", exact=True).scroll_into_view_if_needed()
    d.caption("…Claude reads the note (\"the earlier charge never completed\") and "
              "removes T002807 instead. Every answer is validated against the math.")
    d.hold(10); d.shot("a00029_answers")

    # 1:35 results
    d.caption("")
    d.card(OUTRO); d.hold(12); d.shot("results")


def main():
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)
    video_dir = OUT / "demo_video_tmp"
    shutil.rmtree(video_dir, ignore_errors=True)
    proc = start_app()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": W, "height": H},
                                      record_video_dir=str(video_dir),
                                      record_video_size={"width": W, "height": H},
                                      color_scheme="light")
            page = ctx.new_page()
            try:
                run(page)
            finally:
                video = page.video.path()
                ctx.close()
                browser.close()
        shutil.move(video, OUT / "demo.webm")
        shutil.rmtree(video_dir, ignore_errors=True)
        print(f"Wrote {OUT / 'demo.webm'} and {len(list(FRAMES.iterdir()))} frames "
              f"in {FRAMES}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    to_mp4(OUT / "demo.webm", OUT / "demo.mp4")


def to_mp4(src, dst):
    """H.264 MP4 for LinkedIn/QuickTime. Needs imageio-ffmpeg (bundles ffmpeg)."""
    try:
        import imageio_ffmpeg
    except ImportError:
        print("Skipping MP4: pip install imageio-ffmpeg")
        return
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-preset", "slow", "-r", "30",
                    "-movflags", "+faststart", "-an", str(dst)], check=True)
    print(f"Wrote {dst}")


if __name__ == "__main__" and sys.argv[1:] == ["--mp4-only"]:
    to_mp4(OUT / "demo.webm", OUT / "demo.mp4")
    sys.exit()


if __name__ == "__main__":
    main()
