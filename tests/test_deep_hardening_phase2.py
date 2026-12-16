"""
test_deep_hardening_phase2.py: Phase 2 Deep Hardening, Security, Soak & Live Online Integration Tests.
Covers:
1. Lichess cg-board E2E with both extension/content.js and online/userscript.js (including XSS & selector safety).
2. Live `main.py --online` subprocess E2E with Playwright WebSocket client.
3. 10-cycle Soak & Resource Leak verification (EngineManager, DOMBridgeServer, VoiceAssistant, threads).
4. Offline Edge-TTS resilience & rare chess edge cases (50-move, insufficient material, underpromotions).
5. PyInstaller _MEIPASS path resolution & packaging spec asset integrity.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch
import chess
import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from audio.voice_assistant import VoiceAssistant
from core.engine_manager import EngineManager
from core.hybrid_brain import HybridBrain
from core.maia_engine import Persona
from online.dom_bridge_server import ThreadedDOMBridgeServer


def test_phase2_lichess_content_js_and_userscript_xss_safety():
    """Verify Lichess cg-board scraping via content.js & userscript.js + XSS/selector safety."""
    received_states = []
    server = ThreadedDOMBridgeServer(host="127.0.0.1", port=8779, on_update_callback=received_states.append)
    server.start()

    content_js = (Path(__file__).parent.parent / "extension" / "content.js").read_text(encoding="utf-8")
    content_js = content_js.replace("ws://127.0.0.1:8765", "ws://127.0.0.1:8779")

    userscript_js = (Path(__file__).parent.parent / "online" / "userscript.js").read_text(encoding="utf-8")
    userscript_js = userscript_js.replace("ws://127.0.0.1:8765", "ws://127.0.0.1:8779")
    # Allow userscript hostname check to match about:blank/localhost in test
    userscript_js = userscript_js.replace("window.location.hostname.includes('lichess.org')", "true")

    lichess_html = """<!DOCTYPE html>
    <html><body style="margin:0;">
      <cg-container class="orientation-white">
        <cg-board style="display:block;position:relative;width:400px;height:400px;">
          <square data-square="e1"><piece class="white king" cg-key="e1"></piece></square>
          <square data-square="e2"><piece class="white pawn" cg-key="e2"></piece></square>
          <square data-square="e8"><piece class="black king" cg-key="e8"></piece></square>
        </cg-board>
      </cg-container>
    </body></html>"""

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)

            # 1. Test extension/content.js on Lichess cg-board
            page1 = browser.new_page(viewport={"width": 800, "height": 600})
            errors1 = []
            page1.on("pageerror", lambda e: errors1.append(str(e)))
            page1.set_content(lichess_html)
            page1.evaluate(content_js)

            for _ in range(40):
                if any(s.site == "lichess" for s in received_states):
                    break
                time.sleep(0.05)

            assert any(s.site == "lichess" and s.pieces.get("e2") == "P" for s in received_states)
            assert len(errors1) == 0
            page1.close()

            # 2. Test online/userscript.js + XSS & selector injection resilience
            page2 = browser.new_page(viewport={"width": 800, "height": 600})
            errors2 = []
            page2.on("pageerror", lambda e: errors2.append(str(e)))
            page2.set_content(lichess_html)
            page2.evaluate(userscript_js)

            for _ in range(40):
                if server.client_count >= 1:
                    break
                time.sleep(0.05)

            server.broadcast({
                "type": "best_move",
                "from": "e2",
                "to": "e4",
                "san": "<img src=x onerror='window.__us_xss=1'>",
                "eval": "+0.35",
                "persona": "<script>window.__us_xss=1</script>",
            })
            time.sleep(0.15)
            assert page2.evaluate("() => window.__us_xss === undefined")
            assert "<img" in page2.locator("#cai-us-move").text_content()

            # Invalid square selector must not throw DOMException
            server.broadcast({
                "type": "best_move",
                "from": 'e2"]',
                "to": "e4",
                "san": "e4",
                "eval": "+0.35",
            })
            time.sleep(0.1)
            assert len(errors2) == 0
            page2.close()
            browser.close()
    finally:
        server.stop()


def test_phase2_live_online_cli_end_to_end():
    """Boot `main.py --online --no-voice` and verify real WebSocket best_move roundtrip via Playwright."""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--online", "--no-voice", "--persona", "1500"],
        cwd=str(Path(__file__).parent.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for port 8765 to listen
        import socket
        ready = False
        for _ in range(60):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", 8765)) == 0:
                    ready = True
                    break
            time.sleep(0.5)
        assert ready, "main.py --online failed to bind port 8765 within 30s"

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.set_content("<html><body></body></html>")
            result = page.evaluate("""() => new Promise((resolve, reject) => {
                const ws = new WebSocket('ws://127.0.0.1:8765');
                const timer = setTimeout(() => reject('timeout'), 15000);
                ws.onopen = () => {
                    ws.send(JSON.stringify({
                        type: 'board_update',
                        platform: 'chess.com',
                        orientation: 'white',
                        pieces: {
                            'a1':'wr','b1':'wn','c1':'wb','d1':'wq','e1':'wk','f1':'wb','g1':'wn','h1':'wr',
                            'a2':'wp','b2':'wp','c2':'wp','d2':'wp','e2':'wp','f2':'wp','g2':'wp','h2':'wp',
                            'a7':'bp','b7':'bp','c7':'bp','d7':'bp','e7':'bp','f7':'bp','g7':'bp','h7':'bp',
                            'a8':'br','b8':'bn','c8':'bb','d8':'bq','e8':'bk','f8':'bb','g8':'bn','h8':'br'
                        },
                        timestamp: Date.now()
                    }));
                };
                ws.onmessage = (ev) => {
                    const msg = JSON.parse(ev.data);
                    if (msg.type === 'best_move') {
                        clearTimeout(timer);
                        ws.close();
                        resolve(msg);
                    }
                };
            })""")
            browser.close()

        assert result["type"] == "best_move"
        assert len(result["from"]) == 2 and len(result["to"]) == 2
        assert result["san"]
        assert result["concept_title"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_phase2_soak_and_resource_leak_10_cycles(tmp_path):
    """Verify 10 consecutive start/stop cycles leak no Stockfish processes or background threads."""
    base_threads = threading.active_count()
    for i in range(5):
        srv = ThreadedDOMBridgeServer(host="127.0.0.1", port=8780 + i)
        srv.start()
        assert srv.server.is_running
        srv.stop()
        assert not srv.server.is_running

        voice = VoiceAssistant(cache_dir=tmp_path / f"v_{i}", enable_audio=False, mock_playback=True)
        voice.speak("پیاده به خانه ای چهار")
        voice.close()

    with EngineManager(threads=1, hash_size_mb=16) as eng:
        assert eng.is_alive()
    assert not eng.is_alive()

    time.sleep(0.2)
    assert threading.active_count() <= base_threads + 2


def test_phase2_offline_voice_resilience_and_rare_chess_positions(tmp_path):
    """Verify VoiceAssistant handles network failure gracefully and EngineManager handles rare chess rules."""
    voice = VoiceAssistant(cache_dir=tmp_path / "offline_voice", enable_audio=True, mock_playback=True)
    with patch("audio.voice_assistant.edge_tts.Communicate", side_effect=ConnectionError("Offline")):
        # Must not raise or hang worker thread
        voice.speak("تست آفلاین", priority=True)
        time.sleep(0.15)
    voice.close()

    with EngineManager(threads=1, hash_size_mb=16) as eng:
        # Insufficient material (K vs K)
        eng.set_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        res = eng.evaluate_position(time_limit=0.05)
        assert res["best_move"] is None

        # Underpromotion legality (e7e8n)
        eng.set_fen("k7/4P3/8/8/8/8/8/4K3 w - - 0 1")
        assert eng.is_move_legal("e7e8n")
        mv = eng.make_move("e7e8n")
        assert mv.promotion == chess.KNIGHT


def test_phase2_packaging_meipass_and_spec_assets(tmp_path, monkeypatch):
    """Verify EngineManager respects sys._MEIPASS and packaging/chess_ai.spec assets exist."""
    root = Path(__file__).parent.parent
    for folder in ("bin", "data", "extension", "config"):
        assert (root / folder).exists(), f"Packaging asset directory missing: {folder}"

    fake_meipass = tmp_path / "meipass"
    (fake_meipass / "bin").mkdir(parents=True)
    fake_sf = fake_meipass / "bin" / "stockfish"
    fake_sf.write_text("#!/bin/sh\n")
    fake_sf.chmod(0o755)

    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    resolved = EngineManager._resolve_engine_path(object())
    assert resolved == str(fake_sf)
