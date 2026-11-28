"""Explicit API probes. The visual fixture is generated locally and contains no desktop data."""

import secrets

import cv2
import numpy as np

from .cognition import reason
from .providers import Reply

VISION_MODELS = ("gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "gpt-4.1")
MODEL_CHOICES = {
    "openai": VISION_MODELS,
    "gemini": ("gemini-2.5-flash",),
    "ollama": ("llava",),
    "compatible": ("local-model",),
}


def diagnose(path, options, credentials, *, key=None, visual=False, provider=None):
    jpeg = None
    expected = "OK"
    question = "For a connection diagnostic, return exactly OK in the answer field."
    if visual:
        choices = {
            "RED": (0, 0, 255),
            "GREEN": (0, 255, 0),
            "BLUE": (255, 0, 0),
            "YELLOW": (0, 255, 255),
        }
        expected = secrets.choice(tuple(choices))
        tile = np.full((80, 80, 3), choices[expected], dtype=np.uint8)
        jpeg = cv2.imencode(".jpg", tile)[1].tobytes()
        question = "Inspect the image. Return just its color in English (RED, GREEN, BLUE or YELLOW) in the answer field."
    reply = reason(
        path,
        options,
        question,
        "",
        [],
        jpeg=jpeg,
        consent=True,
        credentials=credentials,
        key_override=key,
        provider=provider,
        diagnostic=True,
    )
    if not reply.ok:
        return reply
    if reply.text.strip().upper().rstrip(".!") != expected:
        return Reply(
            "已连接，但模型未正确回答"
            + ("合成色块视觉题" if visual else "连接探针")
            + "。请核对模型能力。",
            source=reply.source,
            ok=False,
        )
    return Reply(
        ("视觉理解测试通过（合成色块）" if visual else "API 连接和模型响应正常")
        + f" · {reply.tokens} Token",
        tokens=reply.tokens,
        source=reply.source,
    )
