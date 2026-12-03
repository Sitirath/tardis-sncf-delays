"""Record a short demo of the dashboard and convert it to docs/img/dashboard_demo.gif.

Start the app first (see scripts/screenshots.py), then:
    python scripts/demo_gif.py --url http://127.0.0.1:8599

Playwright drives a scripted visit and captures a frame at a fixed rate while the page is
shown; ffmpeg assembles the frames into a GIF with an optimised palette. Requires the local
Google Chrome and ffmpeg.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright
from screenshots import wait_rendered

VIEWPORT = {"width": 1280, "height": 760}


class Recorder:
    """Captures screenshots at a fixed rate while the visit pauses on a view."""

    def __init__(self, page, folder: Path, fps: int) -> None:
        self.page, self.folder, self.step_ms, self.n = page, folder, 1000 // fps, 0

    def hold(self, ms: int) -> None:
        for _ in range(max(1, ms // self.step_ms)):
            self.page.screenshot(path=str(self.folder / f"f{self.n:05d}.png"))
            self.n += 1
            self.page.wait_for_timeout(self.step_ms // 2)


def pick(page, label: str, option: str) -> None:
    """Choose an option in a Streamlit selectbox identified by its label."""
    box = page.get_by_test_id("stSelectbox").filter(has_text=label).first
    box.click()
    page.keyboard.type(option, delay=40)
    page.wait_for_timeout(400)
    page.keyboard.press("Enter")
    wait_rendered(page)


def visit(page, url: str, pause) -> None:
    page.goto(url)
    wait_rendered(page)
    page.mouse.move(VIEWPORT["width"] * 0.6, VIEWPORT["height"] * 0.6)  # wheel scrolls the page
    pause(1800)
    page.mouse.wheel(0, 650)
    pause(1500)

    page.get_by_role("link", name="Map").click()
    wait_rendered(page)
    pause(2200)

    page.get_by_role("link", name="Forecast").click()
    wait_rendered(page)
    pause(1200)
    pick(page, "Route", "PARIS MONTPARNASSE → BORDEAUX")
    pause(1500)
    page.mouse.wheel(0, 450)
    pause(1500)
    page.mouse.wheel(0, -450)
    page.get_by_role("tab", name="Replay 2025–2026").click()
    pause(2500)

    page.get_by_role("link", name="Compare two scenarios").click()
    wait_rendered(page)
    pause(2500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8599")
    parser.add_argument("--out", type=Path, default=Path("docs/img/dashboard_demo.gif"))
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required")

    with tempfile.TemporaryDirectory() as tmp:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport=VIEWPORT)
            recorder = Recorder(page, Path(tmp), args.fps)
            visit(page, args.url.rstrip("/"), recorder.hold)
            browser.close()
        frames = ["-framerate", str(args.fps), "-i", str(Path(tmp) / "f%05d.png")]
        scale = f"scale={args.width}:-1:flags=lanczos"
        palette = Path(tmp) / "palette.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *frames,
             "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)],
            check=True,
        )  # fmt: skip
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *frames, "-i", str(palette),
             "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
             str(args.out)],
            check=True,
        )  # fmt: skip
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
