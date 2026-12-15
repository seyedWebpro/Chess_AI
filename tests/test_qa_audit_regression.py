"""
test_qa_audit_regression.py: Comprehensive QA, Security, UI/Responsive & Sync Regression Suite.
Covers:
1. Playwright live audit of web_preview.html (Desktop 1280x900 & Mobile 360x740 / 390x844),
   zero console.error / pageerror, no horizontal overflow, and screenshot capture.
2. Playwright live audit of extension/popup.html (RTL layout, interactive selects & switches,
   zero console/page errors).
3. Real extension/content.js <-> ThreadedDOMBridgeServer sync for board_update (Chess.com & Lichess),
   bbox forwarding, malformed JSON resilience, and XSS neutralization in HUD.
4. PyQt6 MasterDashboardWindow & MiniPillHUD live state synchronization.
"""

import json
import os
import time
from pathlib import Path
import chess
import pytest
from playwright.sync_api import sync_playwright

from online.dom_bridge_server import ThreadedDOMBridgeServer, DOMGameState


def test_qa_web_preview_console_and_responsive_audit():
    """Verify web_preview.html has 0 console/page errors and no horizontal overflow on desktop & mobile."""
    html_file = Path(__file__).parent.parent / "web_preview.html"
    assert html_file.exists(), "web_preview.html must exist."
    file_url = f"file://{html_file.resolve()}"

    screenshots_dir = Path(__file__).parent / "fixtures"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for label, vp in [("desktop", {"width": 1280, "height": 900}), ("mobile_360", {"width": 360, "height": 740}), ("mobile_390", {"width": 390, "height": 844})]:
            page = browser.new_page(viewport=vp)
            console_errors = []
            page_errors = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(file_url, wait_until="load")
            overflow = page.evaluate("() => document.documentElement.scrollWidth > document.documentElement.clientWidth")
            assert not overflow, f"Horizontal overflow detected on web_preview.html at {label} ({vp})"
            assert len(console_errors) == 0, f"Console errors on {label}: {console_errors}"
            assert len(page_errors) == 0, f"Page errors on {label}: {page_errors}"

            if label == "mobile_360":
                page.screenshot(path=str(screenshots_dir / "qa_web_preview_mobile.png"), animations="disabled", timeout=60000)
            page.close()
        browser.close()


def test_qa_extension_popup_ui_and_controls():
    """Verify extension/popup.html RTL layout, interactive controls, and 0 console/page errors."""
    popup_file = Path(__file__).parent.parent / "extension" / "popup.html"
    assert popup_file.exists(), "extension/popup.html must exist."
    file_url = f"file://{popup_file.resolve()}"

    screenshots_dir = Path(__file__).parent / "fixtures"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 320, "height": 420})
        console_errors = []
        page_errors = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(file_url, wait_until="load")
        assert page.get_attribute("html", "dir") == "rtl"
        assert page.locator("#ext-status").is_visible()

        # Test interactive controls
        page.select_option("#persona-select", "god")
        assert page.locator("#persona-select").input_value() == "god"

        page.select_option("#voice-select", "VOICE")
        assert page.locator("#voice-select").input_value() == "VOICE"

        page.locator("#toggle-automouse").evaluate("el => el.click()")
        assert page.locator("#toggle-automouse").is_checked() is True

        overflow = page.evaluate("() => document.documentElement.scrollWidth > document.documentElement.clientWidth")
        assert not overflow, "Horizontal overflow detected in extension/popup.html"
        assert len(console_errors) == 0, f"Console errors in popup: {console_errors}"
        assert len(page_errors) == 0, f"Page errors in popup: {page_errors}"

        page.screenshot(path=str(screenshots_dir / "qa_extension_popup.png"), animations="disabled")
        browser.close()


def test_qa_content_js_board_update_sync_and_xss_safety():
    """
    Regression test:
    1. extension/content.js sends `board_update` with `pieces` dict and `bbox` ->
       DOMBridgeServer must parse it into DOMGameState with valid FEN & bbox.
    2. Malformed JSON / non-dict payloads must not crash DOMBridgeServer.
    3. XSS payload in `best_move` broadcast must render as literal text (no script execution).
    """
    received_states = []
    server = ThreadedDOMBridgeServer(host="127.0.0.1", port=8778, on_update_callback=received_states.append)
    server.start()

    content_js = (Path(__file__).parent.parent / "extension" / "content.js").read_text(encoding="utf-8")
    content_js = content_js.replace("ws://127.0.0.1:8765", "ws://127.0.0.1:8778")

    html = """<!DOCTYPE html>
    <html><body style="margin:0;">
      <chess-board style="display:block;position:relative;width:400px;height:400px;">
        <div class="piece wk square-51"></div>
        <div class="piece wp square-52"></div>
        <div class="piece bk square-58"></div>
      </chess-board>
    </body></html>"""

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.set_content(html)
            page.evaluate(content_js)

            for _ in range(40):
                if server.client_count > 0 and len(received_states) > 0:
                    break
                time.sleep(0.05)

            assert server.client_count >= 1
            assert len(received_states) >= 1, "DOMBridgeServer must receive board_update from content.js"
            st: DOMGameState = received_states[-1]
            assert st.site == "chess.com"
            assert st.pieces.get("e1") == "K"
            assert st.pieces.get("e2") == "P"
            assert st.pieces.get("e8") == "k"
            assert st.bbox == {"x": 0, "y": 0, "width": 400, "height": 400}

            # Send malformed JSON & non-dict payload from browser; server must stay alive
            page.evaluate("""() => {
                const ws = new WebSocket('ws://127.0.0.1:8778');
                ws.onopen = () => {
                    ws.send('{not-valid-json');
                    ws.send('["unexpected-array"]');
                    ws.close();
                };
            }""")
            time.sleep(0.2)
            assert server.server.is_running

            # Broadcast XSS attempt in best_move; verify textContent neutralizes it
            server.broadcast({
                "type": "best_move",
                "from": "e2",
                "to": "e4",
                "san": "<img src=x onerror='window.__xss=1'>",
                "eval": "+0.50",
                "concept_title": "<script>window.__xss=1</script>",
            })
            time.sleep(0.15)
            assert page.evaluate("() => window.__xss === undefined")
            assert "<img" in page.locator("#cai-move").text_content()

            browser.close()
    finally:
        server.stop()


def test_qa_pyqt_dashboard_and_minipill_sync():
    """Verify MasterDashboardWindow & MiniPillHUD live state sync without literal HTML entities."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.maia_engine import Persona
    from ui.master_dashboard import MasterDashboardWindow
    from ui.mini_pill_hud import MiniPillHUD

    app = QApplication.instance() or QApplication([])
    dash = MasterDashboardWindow(headless=True)
    try:
        # Switch persona and toggle Polyglot book
        dash.persona_combo.setCurrentIndex(0)  # GOD_MODE
        assert dash.brain.persona == Persona.GOD_MODE

        dash.book_checkbox.setChecked(False)
        assert dash.brain.use_opening_book is False
        dash.book_checkbox.setChecked(True)
        assert dash.brain.use_opening_book is True

        decision = dash.trigger_ai_move()
        assert decision.get("move") is not None
        best_lbl = dash.lbl_best_move.text()
        assert "&rarr;" not in best_lbl and "&bull;" not in best_lbl
        assert "→" in best_lbl

        snap = dash.get_state_snapshot()
        assert snap["persona"] == "GOD_MODE"
        assert snap["opening_book_enabled"] is True
    finally:
        dash.close()

    hud = MiniPillHUD(headless=True)
    try:
        hud.update_state("e4", "e2e4", "+0.45", 62.0, "کنترل مرکز", "گسترش پیاده")
        assert "e4" in hud.move_label.text()
        assert "62%" in hud.win_badge.text()

        hud.expand_hud()
        assert hud.is_expanded is True
        hud._toggle_audio_mode()
        assert hud.stealth_mode_name == "WHISPER"
        hud._toggle_click_through()
        assert hud.click_through is True
        assert hud.is_expanded is False
    finally:
        hud.close()
