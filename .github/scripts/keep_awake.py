"""keep_awake.py — opens the live app in a real browser so Streamlit doesn't put it to sleep.

A plain HTTP request only gets an empty page: the app starts a session only once
JavaScript has run and opened a WebSocket. So this uses a headless browser.
It never asks a question, so it doesn't use Groq.
"""

import os
import re
import sys
import time

from playwright.sync_api import Error, sync_playwright

URL = os.environ.get("APP_URL", "https://5msfnrnhjjfvrtqmrfwcwq.streamlit.app/")
MAX_WAIT = int(os.environ.get("MAX_WAIT", "480"))  # seconds; waking up can take several minutes
READY_TEXT = "Ask a question about SEC filings"  # the app's main heading
WAKE_BUTTON = re.compile("get this app back up", re.IGNORECASE)


def app_is_ready(page) -> bool:
    """Click the wake-up button if it is showing. True once the app has loaded."""
    for frame in page.frames:  # Streamlit Cloud shows the app inside a frame
        try:
            button = frame.get_by_role("button", name=WAKE_BUTTON)
            if button.count() and button.first.is_visible():
                print("The app was asleep. Clicking the wake-up button.", flush=True)
                button.first.click()
            if frame.get_by_text(READY_TEXT).count():
                return True
        except Error:
            pass  # the frame was still loading, so look again next time round
    return False


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
        deadline = time.time() + MAX_WAIT
        while time.time() < deadline:
            if app_is_ready(page):
                page.wait_for_timeout(10_000)  # stay a little, like a real visitor
                print("The app is awake and loaded.")
                return 0
            page.wait_for_timeout(5_000)
        print(f"The app didn't load within {MAX_WAIT} seconds.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
