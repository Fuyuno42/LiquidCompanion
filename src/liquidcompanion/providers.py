"""Text/image adapters. No tool calls or executable actions are exposed to providers."""

import base64
import json
import math
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class Reply:
    text: str
    insight: float = 0.5
    tokens: int = 0
    source: str = "offline"


class Provider(Protocol):
    name: str

    def generate(self, prompt: str, jpeg: bytes | None) -> Reply: ...


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(url, body, headers, timeout):
    request = Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers}
    )
    with build_opener(NoRedirect).open(request, timeout=timeout) as response:
        return json.loads(response.read(2_000_000))


def decode(text, tokens, source):
    try:
        obj = json.loads(text)
        answer = str(obj["answer"])
        insight = float(obj.get("insight", 0.5))
        if not math.isfinite(insight):
            insight = 0.5
    except (ValueError, KeyError, TypeError):
        answer, insight = str(text), 0.5
    return Reply(answer[:4000], min(1.0, max(0.0, insight)), max(0, int(tokens)), source)


class HTTPProvider:
    def __init__(self, name, options, transport=post):
        if name not in ("gemini", "openai", "compatible", "ollama"):
            raise ValueError("Unknown provider")
        self.name, self.options, self.transport = name, options, transport

    def generate(self, prompt, jpeg=None):
        name, opt = self.name, self.options
        encoded = base64.b64encode(jpeg).decode() if jpeg else None
        model = opt[name + "_model"]
        headers = {}
        prompt += '\nReturn a JSON object with "answer" (text) and "insight" (0 to 1).'
        if name == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + quote(model, safe="")
                + ":generateContent"
            )
            headers["x-goog-api-key"] = os.environ["GEMINI_API_KEY"]
            parts = [{"text": prompt}]
            if encoded:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": encoded}})
            body = {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "maxOutputTokens": opt["max_output"],
                    "responseMimeType": "application/json",
                },
            }
        elif name == "ollama":
            url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
            message = {"role": "user", "content": prompt}
            if encoded:
                message["images"] = [encoded]
            body = {
                "model": model,
                "messages": [message],
                "stream": False,
                "format": "json",
                "options": {"num_predict": opt["max_output"]},
            }
        else:
            base = (
                "https://api.openai.com/v1" if name == "openai" else os.environ["COMPAT_BASE_URL"]
            )
            url = base.rstrip("/") + "/chat/completions"
            key = os.environ["OPENAI_API_KEY"] if name == "openai" else os.getenv("COMPAT_API_KEY")
            if key:
                headers["Authorization"] = "Bearer " + key
            content = [{"type": "text", "text": prompt}]
            if encoded:
                content.append(
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}
                )
            body = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": opt["max_output"],
            }
        addr = urlsplit(url)
        local = addr.hostname in ("localhost", "127.0.0.1", "::1")
        if addr.username or addr.password or addr.query or addr.fragment:
            raise ValueError("Invalid endpoint")
        if (addr.scheme != "https" and not (local and addr.scheme == "http")) or (
            name == "ollama" and not local
        ):
            raise ValueError("Endpoint must use HTTPS or local loopback")
        raw = self.transport(url, body, headers, opt["timeout_s"])
        if name == "gemini":
            text = "".join(p.get("text", "") for p in raw["candidates"][0]["content"]["parts"])
            tokens = raw.get("usageMetadata", {}).get("totalTokenCount", 0)
        elif name == "ollama":
            text = raw["message"]["content"]
            tokens = raw.get("prompt_eval_count", 0) + raw.get("eval_count", 0)
        else:
            text = raw["choices"][0]["message"]["content"]
            tokens = raw.get("usage", {}).get("total_tokens", 0)
        return decode(text, tokens, name)
