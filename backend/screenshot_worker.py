"""
screenshot_worker.py

Runs entirely as a SEPARATE PROCESS from the main FastAPI app (invoked via
subprocess.run from phase4.capture_screenshots). This is the fix for the
"whole app restarts mid-pipeline" issue: launching headless Chromium and
rendering full-page screenshots is memory-hungry, and on a constrained
container the OS OOM-killer was killing the entire Python/Uvicorn process
(not just a thread), which is why the logs showed Uvicorn cold-starting
again with no exception/traceback anywhere.

By moving this work into its own process:
  - If THIS process gets OOM-killed, only it dies. main.py's Uvicorn
    process, the jobs store, and any other in-flight work survive.
  - The parent (phase4.capture_screenshots) sees a normal non-zero exit
    code / timeout, not a full process restart, and the existing
    bump_screenshot_retry / route_after_capture_screenshots retry logic
    in phase4.py handles it exactly like any other capture failure.

Additional memory mitigations vs. the original in-process implementation:
  - Each viewport (desktop/tablet/mobile) gets its OWN browser launch,
    used once, then fully closed before the next one starts. The old code
    kept a single browser + context alive across all three captures, so
    peak memory was roughly the SUM of all three renders. Now peak memory
    is bounded by whichever single capture is largest.
  - `--single-process` and a capped V8 heap (`--js-flags=--max-old-space-size=256`)
    are added to the Chromium launch args to reduce Chromium's own memory
    footprint.

Usage:
    python3 screenshot_worker.py <url> <desktop_path> <tablet_path> <mobile_path>

Exit code 0  -> all three screenshots captured successfully; stdout is a
                JSON object {"status": "ok"}.
Exit code 1  -> capture failed after retries; stdout is a JSON object
                {"status": "error", "error": "..."}; stderr has the
                traceback/diagnostics for debugging.
Exit code 2  -> bad invocation (wrong number of args).
"""

import sys
import os
import time
import json
import traceback
from pathlib import Path

from playwright.sync_api import sync_playwright

LAUNCH_ARGS = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--disable-gpu",
    "--disable-software-rasterizer",
    "--disable-background-networking",
    "--disable-extensions",
    "--disable-sync",
    # NEW: reduce Chromium's own memory footprint. --single-process avoids
    # spawning Chromium's usual multi-process architecture (which roughly
    # multiplies baseline RSS); the V8 heap cap keeps any JS-heavy page
    # from ballooning renderer memory.
    "--single-process",
    "--js-flags=--max-old-space-size=256",
]

# Same markers the original _diagnose/capture logic used to distinguish a
# genuinely broken environment (missing browser binary / shared libs) from
# a transient hiccup worth retrying.
_NON_TRANSIENT_MARKERS = (
    "Executable doesn't exist",
    "shared libraries",
    "cannot open shared object file",
)

_SHOTS = [
    ("desktop", 1920, 1080),
    ("tablet", 768, 1024),
    ("mobile", 390, 844),
]


def _diagnose_env() -> None:
    """Same diagnostic dump the old in-process code did, kept here so a
    future 'Executable doesn't exist' failure is still immediately
    explainable from the subprocess's stderr, which the parent captures
    via subprocess.run(capture_output=True)."""
    try:
        import playwright as _pw

        print("=" * 60, file=sys.stderr)
        print("playwright version:", getattr(_pw, "__version__", "unknown"), file=sys.stderr)
        print("HOME:", os.environ.get("HOME"), file=sys.stderr)
        print("PLAYWRIGHT_BROWSERS_PATH:", os.environ.get("PLAYWRIGHT_BROWSERS_PATH"), file=sys.stderr)

        cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / ".cache" / "ms-playwright"))
        print("Expected browser cache dir:", cache, file=sys.stderr)
        print("Cache dir exists:", cache.exists(), file=sys.stderr)
        if cache.exists():
            for entry in cache.iterdir():
                print("  found:", entry, file=sys.stderr)
        print("=" * 60, file=sys.stderr)
    except Exception as diag_err:
        print(f"playwright_diagnostic_failed: {diag_err!r}", file=sys.stderr)


def _capture_one(playwright, url: str, width: int, height: int, path: str, attempts: int = 5) -> None:
    """Launches a fresh browser for this single viewport, captures the
    screenshot, and closes the browser before returning. Retries transient
    failures (network hiccups, slow-rendering pages) up to `attempts`
    times; a non-transient environment error (missing binary/shared libs)
    raises immediately since retrying it cannot help."""
    last_err: Exception | None = None

    for attempt in range(attempts):
        browser = None
        try:
            browser = playwright.chromium.launch(headless=True, args=LAUNCH_ARGS)
            context = browser.new_context()
            page = context.new_page()
            page.set_viewport_size({"width": width, "height": height})

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_load_state("load")
            page.wait_for_timeout(2500)

            page.evaluate(
                """
                async () => {
                    if (document.fonts)
                        await document.fonts.ready;
                }
                """
            )

            # Trigger lazy-loaded elements, same as the original implementation.
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(500)
            page.evaluate("window.scrollTo(0,0)")
            page.wait_for_timeout(500)

            page.screenshot(path=path, full_page=True, animations="disabled")

            context.close()
            browser.close()
            browser = None

            if not os.path.exists(path) or os.path.getsize(path) == 0:
                raise RuntimeError(f"Screenshot file was not written or is empty: {path}")

            return

        except Exception as e:
            last_err = e
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass

            msg = str(e)
            if any(marker in msg for marker in _NON_TRANSIENT_MARKERS):
                print("non_transient_env_error — not retrying", file=sys.stderr)
                raise

            print(f"capture_attempt_failed ({attempt + 1}/{attempts}): {e!r}", file=sys.stderr)
            if attempt == attempts - 1:
                raise
            time.sleep(2)

    if last_err:
        raise last_err


def main() -> int:
    if len(sys.argv) != 5:
        print(json.dumps({
            "status": "error",
            "error": "usage: screenshot_worker.py <url> <desktop_path> <tablet_path> <mobile_path>",
        }))
        return 2

    url, desktop_path, tablet_path, mobile_path = sys.argv[1:5]
    path_by_name = {"desktop": desktop_path, "tablet": tablet_path, "mobile": mobile_path}

    _diagnose_env()

    try:
        with sync_playwright() as p:
            for name, width, height in _SHOTS:
                _capture_one(p, url, width, height, path_by_name[name])
                print(f"screenshot_captured: {name}", file=sys.stderr)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"status": "error", "error": str(e)}))
        return 1

    print(json.dumps({"status": "ok"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
