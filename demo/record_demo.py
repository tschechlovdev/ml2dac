"""Record the ML2DAC demo video: start the app, click through the storyline, export an MP4.

Usage::

    python demo/record_demo.py [--out demo/output] [--browser /path/to/chrome] [--slow 1.0]

The storyline is documented in ``demo/README.md``. Captions and the cursor are overlays that
exist only in the recording browser; the app itself is not modified.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "ml2dac" / "ui" / "app.py"
WIDTH, HEIGHT = 1600, 900

OVERLAY_JS = """
() => {
  if (document.getElementById('demo-caption')) return;
  const style = document.createElement('style');
  style.textContent = `
    #demo-caption { position: fixed; left: 50%; bottom: 28px; transform: translateX(-50%);
      max-width: 1100px; padding: 14px 26px; border-radius: 12px; z-index: 2147483001;
      background: rgba(17, 24, 39, 0.88); color: #fff; font: 500 22px/1.4 system-ui, sans-serif;
      text-align: center; transition: opacity .35s; opacity: 0; pointer-events: none; }
    #demo-title { position: fixed; inset: 0; z-index: 2147483000; display: flex;
      flex-direction: column; align-items: center; justify-content: center; gap: 18px;
      background: rgba(255, 255, 255, 0.97); color: #111827; font-family: system-ui, sans-serif;
      transition: opacity .5s; opacity: 0; pointer-events: none; }
    #demo-title h1 { font-size: 52px; margin: 0; }
    #demo-title p { font-size: 26px; margin: 0; max-width: 1100px; text-align: center;
      color: #374151; line-height: 1.5; }
    #demo-cursor { position: fixed; width: 22px; height: 22px; border-radius: 50%;
      background: rgba(239, 68, 68, 0.35); border: 2px solid rgba(220, 38, 38, 0.9);
      z-index: 2147483002; pointer-events: none; transform: translate(-50%, -50%);
      left: -50px; top: -50px; transition: width .15s, height .15s; }
    #demo-cursor.down { width: 34px; height: 34px; background: rgba(239, 68, 68, 0.55); }`;
  document.head.appendChild(style);
  for (const id of ['demo-caption', 'demo-title', 'demo-cursor']) {
    const el = document.createElement('div'); el.id = id; document.body.appendChild(el);
  }
  const cursor = document.getElementById('demo-cursor');
  document.addEventListener('mousemove', e => {
    cursor.style.left = e.clientX + 'px'; cursor.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => cursor.classList.add('down'), true);
  document.addEventListener('mouseup', () => cursor.classList.remove('down'), true);
}
"""


class Demo:
    """Small helpers that make the recording look like a person using the app."""

    def __init__(self, page: Page, slow: float, captions: bool) -> None:
        self.page = page
        self.slow = slow
        self.captions = captions

    def wait(self, seconds: float) -> None:
        self.page.wait_for_timeout(int(seconds * 1000 * self.slow))

    def overlay(self) -> None:
        self.page.evaluate(OVERLAY_JS)

    def caption(self, text: str | None) -> None:
        if not self.captions:
            return
        self.overlay()
        self.page.evaluate(
            """t => { const c = document.getElementById('demo-caption');
                      if (t) { c.textContent = t; c.style.opacity = 1; }
                      else { c.style.opacity = 0; } }""",
            text,
        )

    def title(self, heading: str | None, text: str = "", seconds: float = 5.0) -> None:
        self.overlay()
        self.page.evaluate(
            """([h, t]) => { const el = document.getElementById('demo-title');
                document.getElementById('demo-cursor').style.opacity = h ? 0 : 1;
                if (!h) { el.style.opacity = 0; return; }
                el.innerHTML = ''; const a = document.createElement('h1'); a.textContent = h;
                const b = document.createElement('p'); b.textContent = t;
                el.append(a, b); el.style.opacity = 1; }""",
            [heading, text],
        )
        if heading:
            self.wait(seconds)

    def scroll_to(self, locator: Locator, block: str = "start") -> None:
        locator.first.evaluate(
            "(el, block) => el.scrollIntoView({behavior: 'smooth', block})", block
        )
        self.wait(1.2)

    def move_to(self, locator: Locator) -> tuple[float, float]:
        box = locator.bounding_box()
        if box is None:
            raise RuntimeError(f"Element not visible: {locator}")
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y, steps=25)
        self.wait(0.35)
        return x, y

    def click(self, locator: Locator, pause: float = 1.2) -> None:
        if locator.count() > 1:
            locator = locator.first
        locator.scroll_into_view_if_needed()
        self.move_to(locator)
        locator.click()
        self.wait(pause)

    def select(self, label: str, option: str, pause: float = 1.5) -> None:
        box = self.page.locator("[data-testid='stSelectbox']").filter(has_text=label)
        self.click(box)
        self.click(self.page.get_by_role("option", name=option, exact=True), pause)

    def settle(self, timeout: float = 120) -> None:
        """Wait until Streamlit finished rerunning (no 'running' indicator)."""
        self.wait(0.6)
        deadline = time.time() + timeout
        status = self.page.locator("[data-testid='stStatusWidget']")
        while time.time() < deadline and status.count() and status.first.is_visible():
            self.page.wait_for_timeout(200)
        self.wait(0.4)


def run_storyline(demo: Demo) -> None:
    page = demo.page
    main = page.locator("[data-testid='stMain']")
    sidebar = page.locator("[data-testid='stSidebar']")

    # 1 intro
    demo.title(
        "ML2DAC",
        "AutoML for clustering without labels, now with transparent, manual "
        "preprocessing and visible meta-learning.",
        seconds=5,
    )
    demo.title(None)
    demo.caption("Data, preprocessing, AutoML results and a benchmark, step by step.")
    demo.wait(3.5)

    # 2 messy data
    demo.caption("Real tables are messy: missing values, mixed units, outliers, IDs.")
    demo.click(sidebar.get_by_text("Make the data messy"), pause=0.5)
    demo.settle()
    demo.scroll_to(main.get_by_text("Injected data-quality problems"), "center")
    demo.wait(4)

    # 3 nothing happens silently
    demo.click(page.get_by_role("tab", name="Preprocessing"))
    demo.caption("Default: no preprocessing. Missing values must be handled explicitly.")
    demo.scroll_to(main.get_by_text("Missing values in feature column(s)"), "center")
    demo.wait(4.5)

    # 4 column plan: impute x1 with the median (cell of the data editor grid)
    demo.caption("Column plan: impute x1 with the median. Every decision is visible.")
    editor = page.locator("[class*='st-key-plan_numeric']").first
    demo.scroll_to(editor, "center")
    box = editor.bounding_box()
    x, y = box["x"] + box["width"] * 0.85, box["y"] + 35 + 17  # row 'x1', column 'missing'
    page.mouse.move(x, y, steps=25)
    demo.wait(0.4)
    page.mouse.dblclick(x, y)
    demo.wait(1.0)
    demo.click(page.get_by_text("median", exact=True).last, pause=0.4)
    page.keyboard.press("Escape")
    demo.settle()
    demo.scroll_to(main.get_by_text("Meta-learning per stage", exact=True))
    demo.caption(
        "Meta-learning: this data lies far outside the meta-knowledge, "
        "so the CVI prediction is unreliable."
    )
    demo.wait(6)

    # 5 scaling
    demo.scroll_to(main.get_by_text("Pipeline steps", exact=False), "start")
    demo.caption("Add optional steps, in any order, each with its own parameters.")
    demo.select("Add a step", "Scaling", pause=0.6)
    demo.click(main.get_by_role("button", name="Add step"))
    demo.settle()
    demo.wait(1.5)

    # 6 outliers
    demo.select("Add a step", "Outlier handling", pause=0.6)
    demo.click(main.get_by_role("button", name="Add step"))
    demo.settle()
    demo.caption("Outlier handling: IQR, z-score, Isolation Forest or LOF.")
    demo.scroll_to(main.get_by_text("2 · Outlier handling"), "center")
    demo.wait(3)
    demo.scroll_to(main.get_by_text("Pipeline", exact=True), "start")
    demo.caption("Each step reports what it changed; removed rows are never dropped silently.")
    demo.wait(4.5)
    demo.scroll_to(main.get_by_text("Meta-learning per stage", exact=True))
    demo.caption(
        "Scaling leaves meta-learning unchanged; removing outliers brings the data back "
        "into the meta-knowledge, and the predicted CVI switches."
    )
    demo.wait(7)

    # 7 order matters
    demo.scroll_to(main.get_by_text("2 · Outlier handling"), "center")
    demo.caption("Steps can be reordered, e.g. remove outliers before scaling.")
    demo.click(main.get_by_role("button", name="↑").nth(1))
    demo.settle()
    demo.wait(2.5)

    # 8 run
    demo.caption("Run ML2DAC: meta-learning selects CVI and warmstarts, then the search runs.")
    demo.click(sidebar.get_by_role("button", name="Run ML2DAC"), pause=0.3)
    page.get_by_text("Clusters found").wait_for(state="attached", timeout=180_000)
    demo.settle()
    demo.click(page.get_by_role("tab", name="Results"))
    demo.scroll_to(main.get_by_text("Best algorithm"), "start")
    demo.wait(5)

    # 9 compare stages: apply the top-3 configurations of this run to every stage
    section = main.get_by_role("heading", name="Compare preprocessing stages")
    demo.scroll_to(section, "start")
    demo.caption("Compare stages: apply the 3 best configurations to the data after every step.")
    slider = main.locator("[data-testid='stSlider']").filter(has_text="Configurations per stage")
    handle = slider.get_by_role("slider")
    demo.move_to(handle)
    handle.focus()
    for _ in range(2):
        page.keyboard.press("ArrowRight")
        demo.wait(0.4)
    demo.settle()
    demo.click(main.get_by_role("button", name="Compare stages"), pause=0.3)
    main.get_by_text("CVI scores are only comparable").wait_for(timeout=180_000)
    demo.settle()
    demo.scroll_to(main.get_by_text("CVI scores are only comparable"), "start")
    demo.caption("CVI scores compare only within a stage; ARI compares across stages.")
    demo.wait(6)
    page.mouse.wheel(0, 700)
    demo.wait(4)

    # 10 compare stages: rerun ML2DAC on every stage
    demo.scroll_to(section, "start")
    demo.caption("Or run ML2DAC again on every stage: it adapts CVI and configurations.")
    demo.click(main.get_by_text("Run ML2DAC again on every stage"))
    demo.click(main.get_by_role("button", name="Compare stages"), pause=0.3)
    main.get_by_text("Mode: Run ML2DAC again").wait_for(timeout=300_000)
    demo.settle()
    demo.scroll_to(main.get_by_text("CVI scores are only comparable"), "start")
    demo.caption("A higher CVI does not always mean a better clustering: compare it with ARI.")
    demo.wait(7)

    # 11 outro
    demo.caption(None)
    demo.title(
        "Takeaways",
        "Explicit, reproducible preprocessing · meta-learning made visible per stage · "
        "results compared step by step",
        seconds=6,
    )


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(port: int) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.headless", "true", "--server.address", "127.0.0.1",
        "--server.port", str(port), "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
            return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("The Streamlit app did not start")


def to_mp4(webm: Path, mp4: Path, start: float = 0.0) -> Path:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found; keeping the WebM recording")
        return webm
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(webm),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4),
        ],
        check=True,
    )  # fmt: skip
    webm.unlink()
    return mp4


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "output")
    parser.add_argument("--browser", help="path to a Chrome/Chromium executable")
    parser.add_argument("--slow", type=float, default=1.0, help="multiply all pauses")
    parser.add_argument("--no-captions", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    port = free_port()
    app = start_app(port)
    try:
        with sync_playwright() as p:
            launch = {"args": ["--no-sandbox"]}
            if args.browser:
                launch["executable_path"] = args.browser
            browser = p.chromium.launch(**launch)
            context = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                record_video_dir=str(args.out),
                record_video_size={"width": WIDTH, "height": HEIGHT},
                color_scheme="light",
            )
            page = context.new_page()
            recording_start = time.monotonic()
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            page.get_by_role("button", name="Run ML2DAC").wait_for(timeout=60_000)
            demo = Demo(page, args.slow, not args.no_captions)
            demo.overlay()
            demo.title("ML2DAC", "", seconds=0)
            trim = time.monotonic() - recording_start  # cut the loading screen
            run_storyline(demo)
            video = Path(page.video.path())
            context.close()
            browser.close()
    finally:
        app.terminate()
        app.wait(timeout=10)
    result = to_mp4(video, args.out / "ml2dac_demo.mp4", start=trim)
    print(f"Demo video: {result}")
    return result


if __name__ == "__main__":
    main()
