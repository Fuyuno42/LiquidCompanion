"""Network-level diagnostics use only a loopback fixture and synthetic images."""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
import socket
import ssl

import cv2
import numpy as np
import pytest
from liquidcompanion import providers
from liquidcompanion.api_errors import explain
from liquidcompanion.cognition import reason, usage
from liquidcompanion.control import initial_options, SettingsDialog
from liquidcompanion.credentials import Credentials
from liquidcompanion.diagnostics import diagnose
from liquidcompanion.runtime import StateStore

KEY = "synthetic-diagnostic-credential"


@pytest.fixture
def store(tmp_path):
    db = StateStore(tmp_path / "state.sqlite3")
    yield db
    db.close()


def test_connection_and_visual_probe_over_http(store, monkeypatch):
    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer " + KEY
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parts = body["messages"][0]["content"]
            answer = "OK"
            if len(parts) == 2:
                jpeg = base64.b64decode(parts[1]["image_url"]["url"].split(",", 1)[1])
                b, g, r = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)[0, 0]
                answer = (
                    "YELLOW"
                    if r > 200 and g > 200
                    else ("BLUE", "GREEN", "RED")[int(np.argmax([b, g, r]))]
                )
            calls.append((body["model"], answer))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {"choices": [{"message": {"content": answer}}], "usage": {"total_tokens": 12}}
                ).encode()
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    real_post = providers.post

    def local(url, body, headers, timeout):
        assert url == "https://api.openai.com/v1/chat/completions"
        return real_post(
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions", body, headers, timeout
        )

    monkeypatch.setattr(providers, "post", local)
    options = initial_options()
    creds = Credentials(store.path.parent)
    try:
        assert diagnose(store.path, options, creds, key=KEY).ok
        assert diagnose(store.path, options, creds, key=KEY, visual=True).ok
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert calls[0] == (options["openai_model"], "OK") and calls[1][0] == options["vision_model"]
    assert usage(store.db)[1][:2] == (2, 24)


@pytest.mark.parametrize("code", [400, 401, 403, 404, 429, 500])
def test_actionable_redacted_error(store, monkeypatch, code):
    count = []

    def fail(*args):
        count.append(1)
        body = {"error": {"code": "bad_model", "message": "model rejected " + KEY}}
        raise HTTPError(
            "https://example.invalid",
            code,
            "error",
            {"Retry-After": "80"},
            io.BytesIO(json.dumps(body).encode()),
        )

    monkeypatch.setattr(providers, "post", fail)

    def ask():
        return reason(
            store.path,
            initial_options(),
            "question",
            "unknown",
            [0.1] * 8,
            [dict(key="a", text="private memory")],
            key_override=KEY,
        )

    result = ask()
    assert not result.ok and result.source == "openai"
    assert (
        f"HTTP {code}" in result.text
        and "bad_model" in result.text
        and "model rejected" in result.text
    )
    assert (
        KEY not in result.text
        and "private memory" not in result.text
        and "注意力" not in result.text
    )
    if code == 429:
        assert "80" in ask().text and len(count) == 1


def test_preflight_and_both_rate_limits(store, monkeypatch):
    from liquidcompanion.providers import Reply

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    opts = {**initial_options(), "requests_per_minute": 3}

    def ask(**kw):
        return reason(store.path, opts, "test", "unknown", [0.2] * 8, **kw)

    assert "API Key" in ask().text and usage(store.db)[1][0] == 0

    class Good:
        def generate(self, prompt, jpeg):
            return Reply("ok", 0.4, 1, "openai")

    assert ask(provider=Good(), proactive=True).ok
    assert "自主建议冷却" in ask(provider=Good(), proactive=True).text
    assert ask(provider=Good()).ok and ask(provider=Good()).ok
    assert "每分钟" in ask(provider=Good()).text
    assert "DNS" in explain(URLError(socket.gaierror("host not found")))
    assert "TLS" in explain(URLError(ssl.SSLError("certificate verify failed")))


def test_settings_save_and_diagnostics(app, store, monkeypatch):
    from pathlib import Path
    from liquidcompanion.desktop import Pet
    from liquidcompanion.runtime import Brain
    from liquidcompanion.settings import Settings

    cfg = Settings.load(Path(__file__).resolve().parents[1] / "config/default.toml")
    pet = Pet(Brain(cfg.weights), store, cfg)
    dialog = SettingsDialog(pet)
    assert dialog.fields["provider"].currentText() == "openai"
    dialog.model.setCurrentText("gpt-4o")
    dialog.secret.setText(KEY)
    monkeypatch.setattr(providers, "post", lambda *a: {"choices": [{"message": {"content": "OK"}}]})
    dialog.test_service(False)
    assert dialog.diagnostic_job.result(timeout=5).ok
    dialog.show_diagnosis()
    assert "正常" in dialog.outcome.text() and not pet.chat.history
    dialog.apply()
    assert store.preferences.get("openai_model") == "gpt-4o"
    assert pet.chat.credentials.read("openai", {}) == KEY
    assert KEY not in str(store.db.execute("SELECT * FROM preferences").fetchall())
    import sys

    if sys.platform == "win32":
        assert Credentials(store.path.parent).read("openai", {}) == KEY
        blob = next(store.path.parent.glob("*.dpapi")).read_bytes()
        assert KEY.encode() not in blob
    dialog = SettingsDialog(pet)
    assert dialog.model.currentText() == "gpt-4o" and dialog.secret.text() == ""
    pet.close()
