"""Text/image adapters. No tool calls or executable actions are exposed to providers."""

import base64
import json
import math
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote, urlsplit

from .api_errors import RequestProblem, hide_secrets
from .credentials import ENV_KEYS
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class Reply:
    text: str
    insight: float = 0.5
    tokens: int = 0
    source: str = "offline"
    ok: bool = True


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
    if not isinstance(text, str) or not text.strip():
        raise RequestProblem("响应格式错误 · 服务没有返回回答文本。")
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    answer, insight = text, 0.5
    if isinstance(obj, dict):
        answer = obj.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise RequestProblem("响应格式错误 · 服务返回的 answer 不是有效文本。")
        try:
            insight = float(obj.get("insight", 0.5))
        except (ValueError, TypeError):
            insight = 0.5
        if not math.isfinite(insight):
            insight = 0.5
    return Reply(answer[:4000], min(1.0, max(0.0, insight)), max(0, int(tokens)), source)


def validate_endpoint(url, name):
    try:
        addr = urlsplit(url)
        local = addr.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            not addr.hostname
            or addr.username
            or addr.password
            or addr.query
            or addr.fragment
            or not (addr.scheme == "https" or (local and addr.scheme == "http"))
            or (name == "ollama" and not local)
        ):
            raise ValueError
        _ = addr.port
    except ValueError:
        raise RequestProblem(
            "无效服务地址。使用 HTTPS 或本机回环 HTTP，凭据请填入独立 Key 输入框。"
        ) from None


class HTTPProvider:
    def __init__(self, name, options, transport=None, *, key=None):
        if name not in ("gemini", "openai", "compatible", "ollama"):
            raise ValueError("Unknown provider")
        self.name, self.options, self.transport = name, options, transport or post
        self.key = (
            os.getenv(ENV_KEYS.get(name, ""), "")
            if key is None and name in ENV_KEYS
            else (key or "")
        )

    def validate(self):
        if self.name in ("openai", "gemini") and not self.key.strip():
            raise RequestProblem(f"缺少 {self.name} API Key，请打开统一设置输入并保存。")
        if not self.options.get(self.name + "_model", "").strip():
            raise RequestProblem("未选择模型，请打开统一设置。")
        if self.key and (
            not self.key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in self.key)
        ):
            raise RequestProblem("API Key 含有非法字符，请重新粘贴。")
        if self.name == "compatible" and not self.options.get(
            "compatible_url", os.getenv("COMPAT_BASE_URL", "")
        ):
            raise RequestProblem("缺少兼容服务的 API 根地址，请在设置中填写。")

        if self.name == "compatible":
            validate_endpoint(
                self.options.get("compatible_url", os.getenv("COMPAT_BASE_URL", "")), self.name
            )
        elif self.name == "ollama":
            validate_endpoint(
                self.options.get("ollama_url", os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")),
                self.name,
            )

    def generate(self, prompt, jpeg=None):
        self.validate()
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
            headers["x-goog-api-key"] = self.key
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
            url = (
                opt.get("ollama_url", os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip(
                    "/"
                )
                + "/api/chat"
            )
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
                "https://api.openai.com/v1"
                if name == "openai"
                else opt.get("compatible_url", os.getenv("COMPAT_BASE_URL", ""))
            )
            url = base.rstrip("/") + "/chat/completions"
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            content = [{"type": "text", "text": prompt}]
            if encoded:
                content.append(
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}
                )
            body = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                ("max_completion_tokens" if name == "openai" else "max_tokens"): opt["max_output"],
            }
        validate_endpoint(url, name)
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
        return decode(hide_secrets(text, self.key) if isinstance(text, str) else text, tokens, name)
