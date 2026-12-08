import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from zipfile import ZipFile

import pytest

playwright = pytest.importorskip("playwright.sync_api")
pytest.importorskip("espeakng_loader")


@pytest.fixture(scope="module")
def address(tmp_path_factory):
    folder = tmp_path_factory.mktemp("editor")
    archive = folder / "demo.zip"
    repo = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(repo / "tools/package_demo.py"), str(archive)], check=True)
    with ZipFile(archive) as z:
        z.extractall(folder / "demo")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(folder / "demo"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("width,height", [(1280, 820), (390, 844)])
def test_play_edit_reload_search_export_and_restore(address, width, height, tmp_path):
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("MEETING_BROWSER") or None)
        try:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(address)
            row = page.locator(".row").nth(2)
            row.wait_for()
            page.wait_for_function("Number.isFinite(document.querySelector('audio').duration)")
            row.click()
            original = page.locator("#text").input_value()
            assert page.locator("audio").evaluate("a => a.currentTime") > 2
            page.get_by_role("button", name="Play recording").click()
            page.wait_for_function("!document.querySelector('audio').paused")
            page.get_by_role("button", name="Pause recording").click()
            page.locator("#speed").select_option("1.5")
            assert page.locator("audio").evaluate("a => a.playbackRate") == 1.5
            page.locator("#text").fill("Revised sound check")
            page.locator("#speaker").fill("Producer")
            page.get_by_role("button", name="Save edit").click()
            page.get_by_text("Edit saved.", exact=True).wait_for()
            page.reload()
            page.locator("#search").fill("Producer")
            assert page.locator(".row").count() == 1
            page.locator(".row").click()
            assert page.locator("#text").input_value() == "Revised sound check"
            with page.expect_download() as download:
                page.get_by_role("button", name="Export transcript").click()
            dest = tmp_path / "export.json"
            download.value.save_as(dest)
            item = json.loads(dest.read_text(encoding="utf-8"))["segments"][2]
            assert item["text"] == "Revised sound check" and item["original_text"] == original
            page.get_by_role("button", name="Restore original").click()
            page.get_by_text("Original restored.", exact=True).wait_for()
            assert page.locator("#text").input_value() == original
            assert not errors
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        finally:
            browser.close()
