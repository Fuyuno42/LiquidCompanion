import json
import pytest
from liquidcompanion.cognition import eligible, reason, usage
from liquidcompanion.providers import HTTPProvider, Reply
from liquidcompanion.runtime import StateStore


def opts(provider):
    return dict(
        provider=provider,
        gemini_model="test",
        openai_model="test",
        ollama_model="test",
        compatible_model="test",
        max_output=32,
        daily_tokens=9000,
        daily_calls=3,
        timeout_s=2,
        min_interval_s=10,
        share_memory=False,
    )


@pytest.mark.parametrize("name", ["openai", "compatible", "gemini", "ollama"])
def test_wire_adapters(monkeypatch, name):
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "test-only")
    monkeypatch.setenv("COMPAT_BASE_URL", "https://example.invalid/v1")
    result = json.dumps(dict(answer="hi", insight=0.8))

    def transport(url, body, headers, timeout):
        assert timeout == 2 and "aW1hZ2U=" in json.dumps(body)
        return dict(
            choices=[dict(message=dict(content=result))],
            candidates=[dict(content=dict(parts=[dict(text=result)]))],
            message=dict(content=result),
        )

    assert HTTPProvider(name, opts(name), transport).generate("hello", b"image").insight == 0.8


def test_budget_consent_memory_and_fallback(tmp_path):
    store = StateStore(tmp_path / "db")
    calls = []

    class Mock:
        def generate(self, prompt, image):
            calls.append(prompt)
            if len(calls) == 1:
                raise TimeoutError
            return Reply("ok", 0.8, 20, "mock")

    config = opts("openai")

    def ask(**kw):
        return reason(
            store.path,
            config,
            "当前状态",
            "reading",
            [0.5] * 8,
            [dict(key="x", text="private fact")],
            provider=Mock(),
            **kw,
        )

    assert "尚未获准" in ask(jpeg=b"image").text and not calls
    assert ask(jpeg=b"image", consent=True, proactive=True).source == "mock" and len(calls) == 2
    assert "private fact" not in calls[-1]
    assert usage(store.db)[1][0] == 2 and "冷却" in ask(proactive=True).text
    config.update(share_memory=True)
    assert ask().source == "mock" and "private fact" in calls[-1]
    assert "预算" in ask().text
    config.update(provider="offline")
    assert "private fact" in ask().text and len(calls) == 3
    assert eligible([1] * 8) and not eligible([0] * 8)
    store.close()


def test_token_limit_and_permanent_failure(tmp_path):
    store = StateStore(tmp_path / "db")

    class Bad:
        def generate(self, *args):
            raise TimeoutError()

    c = opts("compatible")

    def ask():
        return reason(store.path, c, "?", "work", [0.2] * 8, provider=Bad())

    c["daily_tokens"] = 10
    assert "预算" in ask().text and usage(store.db)[1][0] == 0
    c["daily_tokens"] = 9000
    reply = ask()
    assert not reply.ok and reply.source == "compatible" and "超时" in reply.text
    assert usage(store.db)[1][0] == 2
    store.close()
