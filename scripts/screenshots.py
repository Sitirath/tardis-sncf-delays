"""Take headless screenshots of every dashboard page (development tool).

Start the app first:
    streamlit run app/dashboard.py --server.port 8599 --server.address 127.0.0.1
then:
    python scripts/screenshots.py --url http://127.0.0.1:8599

Uses Playwright with the locally installed Google Chrome (no browser download).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = {
    "overview": "",
    "map": "map",
    "forecast": "forecast",
    "compare": "compare",
    "method": "method",
}
DESKTOP = {"width": 1400, "height": 1000}
MOBILE = {"width": 390, "height": 844}


def wait_rendered(page, timeout_ms: int = 120_000) -> None:
    """Wait until Streamlit has finished running and every chart is drawn."""
    page.wait_for_selector('[data-testid="stMainBlockContainer"] h1', timeout=timeout_ms)
    page.wait_for_function(
        """() => !document.querySelector('[data-testid="stStatusWidget"]')
                 && !document.querySelector('[data-testid="stSkeleton"]')
                 && !document.querySelector('[data-testid="stSpinner"]')""",
        timeout=timeout_ms,
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('.vega-embed')]
                 .every(e => e.querySelector('canvas, svg'))""",
        timeout=timeout_ms,
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('.js-plotly-plot')]
                 .every(e => e.querySelector('canvas'))""",
        timeout=timeout_ms,
    )
    try:  # map tiles load asynchronously
        page.wait_for_load_state("networkidle", timeout=15_000)
    except Exception:
        pass
    page.wait_for_timeout(2500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8599")
    parser.add_argument("--out", type=Path, default=Path("docs/img"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for device, viewport, names in (
            ("desktop", DESKTOP, PAGES),
            ("mobile", MOBILE, ["overview", "map", "forecast"]),
        ):
            context = browser.new_context(viewport=viewport, device_scale_factor=1)
            page = context.new_page()
            for name in names:
                page.goto(f"{args.url.rstrip('/')}/{PAGES[name]}")
                page.set_viewport_size(viewport)
                wait_rendered(page)
                # Streamlit scrolls inside its main container: grow the viewport to fit it.
                height = page.evaluate(
                    """() => Math.max(...[...document.querySelectorAll(
                        '[data-testid="stMain"], [data-testid="stAppViewContainer"]')]
                        .map(e => e.scrollHeight), document.body.scrollHeight)"""
                )
                page.set_viewport_size({"width": viewport["width"], "height": int(height) + 40})
                wait_rendered(page)
                path = args.out / f"dashboard_{name}_{device}.png"
                page.screenshot(path=str(path), full_page=True)
                print(f"saved {path} ({viewport['width']}x{int(height) + 40})")
            context.close()
        browser.close()


if __name__ == "__main__":
    main()
