"""Bounded requests, conservative reservations and explicit per-image authorization."""

import json
import sqlite3
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError

from .providers import HTTPProvider, Reply


def eligible(output):
    return len(output) >= 8 and 0.6 * output[1] + 0.4 * output[7] >= 0.47


def usage(db, now=None):
    day = (
        datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).date().isoformat()
    )
    row = db.execute("SELECT calls,tokens,last FROM usage WHERE day=?", (day,)).fetchone()
    return day, row or (0, 0, 0.0)


def reserve(db, opt, amount, now, retry=False):
    db.execute("BEGIN IMMEDIATE")
    try:
        day, (calls, tokens, last) = usage(db, now)
        if calls >= opt["daily_calls"] or tokens + amount > opt["daily_tokens"]:
            raise ValueError("今日调用或 Token 预算已用尽")
        if calls and not retry and now - last < opt["min_interval_s"]:
            raise ValueError("调用冷却中")
        db.execute(
            "INSERT OR REPLACE INTO usage VALUES(?,?,?,?)", (day, calls + 1, tokens + amount, now)
        )
        db.commit()
        return day
    except BaseException:
        db.rollback()
        raise


def reason(
    path, opt, question, scene, outputs, memories=(), jpeg=None, consent=False, provider=None
):
    name = opt["provider"]
    facts = [(r["key"], r["text"]) for r in memories[:4]]
    local = f"本地观察：{scene}。当前注意力 {outputs[0]:.2f}，交互意愿 {outputs[4]:.2f}。"
    if facts:
        local += " 相关记忆：" + str(facts[0][1])[:180]
    fallback = Reply(local, float(outputs[1]), source="offline")
    if name == "offline":
        return fallback
    if jpeg and name != "ollama" and not consent:
        return Reply("此图片尚未获准发送。", source="offline")
    prompt = json.dumps(
        dict(
            question=question[:2000],
            activity=scene,
            state=outputs,
            memory=facts if name == "ollama" or opt["share_memory"] else [],
        ),
        ensure_ascii=False,
    )
    # Charge a conservative input bound, output allowance and protocol overhead per attempt.
    estimate = len(prompt.encode()) + 4 * ((len(jpeg or b"") + 2) // 3) + opt["max_output"] + 256
    provider = provider or HTTPProvider(name, opt)
    db = sqlite3.connect(path)
    try:
        for attempt in range(2):
            day = reserve(db, opt, estimate, time.time(), retry=bool(attempt))
            try:
                reply = provider.generate(prompt, jpeg)
                if reply.tokens:
                    with db:
                        db.execute(
                            "UPDATE usage SET tokens=tokens+? WHERE day=?",
                            (reply.tokens - estimate, day),
                        )
                return reply
            except HTTPError as error:
                if error.code not in (408, 500, 502, 503, 504) or attempt:
                    raise
            except (TimeoutError, URLError):
                if attempt:
                    raise
        return fallback
    except (OSError, ValueError, KeyError, IndexError, TypeError, sqlite3.Error) as error:
        why = (
            str(error)
            if isinstance(error, ValueError)
            and str(error) in ("今日调用或 Token 预算已用尽", "调用冷却中")
            else "服务不可用"
        )
        return Reply(f"{why}。{fallback.text}", fallback.insight)
    finally:
        db.close()
