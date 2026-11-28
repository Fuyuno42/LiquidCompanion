"""Shared API limits for all requests; invitation spacing applies only to proactive cognition."""

import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError

from .api_errors import RequestProblem, explain, retry_seconds
from .providers import HTTPProvider, Reply


def eligible(output):
    return len(output) >= 8 and 0.6 * output[1] + 0.4 * output[7] >= 0.47


def usage(db, now=None):
    day = (
        datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).date().isoformat()
    )
    row = db.execute("SELECT calls,tokens,last FROM usage WHERE day=?", (day,)).fetchone()
    return day, row or (0, 0, 0.0)


def read_limit(db, key, default):
    row = db.execute("SELECT value FROM preferences WHERE name=?", ("api_limit/" + key,)).fetchone()
    return json.loads(row[0]) if row else default


def write_limit(db, key, value):
    db.execute(
        "INSERT OR REPLACE INTO preferences VALUES(?,?)", ("api_limit/" + key, json.dumps(value))
    )


def reserve(db, opt, amount, now, proactive, retry):
    db.execute("BEGIN IMMEDIATE")
    try:
        day, (calls, tokens, _) = usage(db, now)
        name = opt["provider"]
        until = read_limit(db, name + "/until", 0)
        if until > now:
            raise RequestProblem(f"HTTP 429 · 服务端限流，请在 {math.ceil(until - now)} 秒后重试。")
        if calls >= opt["daily_calls"] or tokens + amount > opt["daily_tokens"]:
            raise RequestProblem(
                f"今日 API 预算不足 · 已用 {calls}/{opt['daily_calls']} 次、"
                f"{tokens}/{opt['daily_tokens']} Token，本次预留 {amount} Token。"
            )
        recent = [t for t in read_limit(db, name + "/minute", []) if t > now - 60]
        if len(recent) >= opt.get("requests_per_minute", 8):
            raise RequestProblem(
                f"本地 API 每分钟限流 · 请在 {math.ceil(recent[0] + 60 - now)} 秒后重试。"
            )
        if proactive and not retry:
            if now - read_limit(db, "last_proactive", 0) < opt["min_interval_s"]:
                raise RequestProblem("自主建议冷却中")
            write_limit(db, "last_proactive", now)
        write_limit(db, name + "/minute", recent + [now])
        db.execute(
            "INSERT OR REPLACE INTO usage VALUES(?,?,?,?)", (day, calls + 1, tokens + amount, now)
        )
        db.commit()
        return day
    except BaseException:
        db.rollback()
        raise


def estimate_tokens(opt, prompt, jpeg):
    amount = len(prompt.encode()) + opt["max_output"] + 256
    if not jpeg:
        return amount
    if opt["provider"] == "openai":
        # Bound patch/tile charges for the shipped GPT presets and <=1280px local JPEG.
        model = opt["openai_model"]
        if model.startswith("gpt-4.1-mini"):
            return amount + 2600
        if model.startswith("gpt-4o-mini"):
            return amount + 55000
        if model.startswith(("gpt-4.1", "gpt-4o")):
            return amount + 3000
    return amount + 4 * ((len(jpeg) + 2) // 3)


def reason(
    path,
    opt,
    question,
    scene,
    outputs,
    memories=(),
    jpeg=None,
    consent=False,
    provider=None,
    *,
    proactive=False,
    credentials=None,
    key_override=None,
    diagnostic=False,
):
    name = opt["provider"]
    facts = [(r["key"], r["text"]) for r in memories[:4]]
    if name == "offline":
        if diagnostic:
            return Reply("离线模式没有 API 连接，请先选择在线或本地模型。", source=name, ok=False)
        if question.strip() in ("当前状态", "状态", "本地摘要") and not jpeg:
            summary = f"当前活动：{scene}。注意力 {outputs[0]:.2f}，交互意愿 {outputs[4]:.2f}。"
            if facts:
                summary += " 相关记忆：" + str(facts[0][1])[:180]
            return Reply(summary, float(outputs[1]), source=name)
        return Reply("当前为离线模式。请选择 OpenAI 或本地 Ollama 后提问。", source=name, ok=False)
    if jpeg and name != "ollama" and not consent:
        return Reply("此图片尚未获准发送。", source=name, ok=False)
    opt = dict(opt)
    if name == "openai" and jpeg:
        opt["openai_model"] = opt.get("vision_model", "gpt-4.1-mini")
    prompt = (
        question
        if diagnostic
        else json.dumps(
            dict(
                question=question[-4000:],
                activity=scene,
                state=outputs,
                memory=facts if name == "ollama" or opt["share_memory"] else [],
            ),
            ensure_ascii=False,
        )
    )
    key = key_override
    db = None
    first_error = None
    try:
        if provider is None:
            if key is None and credentials:
                key = credentials.read(name, opt)
            provider = HTTPProvider(name, opt, key=key)
            key = provider.key
            provider.validate()
        amount = estimate_tokens(opt, prompt, jpeg)
        db = sqlite3.connect(path)
        for attempt in range(2):
            day = reserve(db, opt, amount, time.time(), proactive, bool(attempt))
            try:
                reply = provider.generate(prompt, jpeg)
                if reply.tokens:
                    with db:
                        db.execute(
                            "UPDATE usage SET tokens=tokens+? WHERE day=?",
                            (reply.tokens - amount, day),
                        )
                return reply
            except HTTPError as error:
                with db:
                    if 400 <= error.code < 500 and error.code != 408:
                        db.execute("UPDATE usage SET tokens=tokens-? WHERE day=?", (amount, day))
                    if error.code == 429:
                        until = time.time() + retry_seconds(error.headers, time.time())
                        write_limit(
                            db, name + "/until", max(until, read_limit(db, name + "/until", 0))
                        )
                if error.code not in (408, 500, 502, 503, 504) or attempt:
                    raise
                first_error = explain(error, key)
            except (TimeoutError, URLError) as error:
                if attempt:
                    raise
                first_error = explain(error, key)
    except Exception as error:
        message = explain(error, key)
        if isinstance(error, RequestProblem) and first_error:
            message = first_error + "；重试受限：" + message
        return Reply(message, source=name, ok=False)
    finally:
        if db:
            db.close()
