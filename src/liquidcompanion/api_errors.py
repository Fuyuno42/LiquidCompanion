"""Present a bounded upstream error without dumping request headers, URLs or bodies."""

import json
import re
import socket
import ssl
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError


class RequestProblem(ValueError):
    """A configuration or local admission error with a user-facing message."""


def hide_secrets(text, key=""):
    text = str(text)
    if key:
        text = text.replace(key, "[已隐藏]")
    text = re.sub(r"(?i)\b(?:sk-[\w*-]{4,}|AIza[\w-]{8,}|Bearer\s+[^\s,;]+)", "[已隐藏]", text)
    text = re.sub(
        r"(?i)((?:api[_ -]?key|authorization|access_token)\s*[:=]\s*)[^\s,;&]+", r"\1[已隐藏]", text
    )
    return text


def redact(text, key=""):
    return " ".join(hide_secrets(text, key).split())[:450]


def retry_seconds(headers, now):
    val = headers.get("Retry-After", "") if headers else ""
    try:
        return max(1, int(val))
    except ValueError:
        try:
            return max(1, int(parsedate_to_datetime(val).timestamp() - now) + 1)
        except (ValueError, TypeError, OverflowError):
            return 60


def explain(error, key=""):
    if isinstance(error, HTTPError):
        labels = {
            400: "请求参数或模型能力不匹配",
            401: "认证失败，请检查 API Key",
            403: "权限不足",
            404: "端点或模型不存在",
            413: "图片或请求过大",
            429: "服务端限流或额度不足",
        }
        detail = ""
        try:
            obj = json.loads(error.read(8192)).get("error")
            if isinstance(obj, dict):
                detail = " · ".join(str(obj[k]) for k in ("code", "type", "message") if obj.get(k))
            elif isinstance(obj, str):
                detail = obj
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return redact(
            f"HTTP {error.code} · {labels.get(error.code, '服务端请求失败')} · {detail or error.reason}",
            key,
        )
    if isinstance(error, URLError):
        return (
            explain(error.reason, key)
            if isinstance(error.reason, Exception)
            else "网络连接失败 · " + redact(error.reason, key)
        )
    if isinstance(error, (TimeoutError, socket.timeout)):
        return "请求超时 · 服务在配置的超时时间内未响应"
    if isinstance(error, ssl.SSLError):
        return "TLS 验证或握手失败 · " + redact(error, key)
    if isinstance(error, socket.gaierror):
        return "DNS 解析失败 · " + redact(error, key)
    if isinstance(error, RequestProblem):
        return redact(error, key)
    if isinstance(error, (KeyError, IndexError, TypeError, json.JSONDecodeError)):
        return f"响应格式错误 · {type(error).__name__} · " + redact(error, key)
    return f"{type(error).__name__} · " + redact(error, key)
