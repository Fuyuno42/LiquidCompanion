"""Coordinate explicit feedback and validated swaps on the desktop thread."""

import math
from concurrent.futures import ThreadPoolExecutor

from .learning import Learner


class Adaptation:
    def __init__(self, pet, base_path):
        self.pet = pet
        self.learner = Learner(pet.store, base_path)
        if (
            pet.brain.identity == self.learner.family
            and self.learner.active() != self.learner.family
        ):
            pet.brain = self.learner.checkout()
            pet.store.restore(pet.brain)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="incremental")
        self.future = None
        self.epoch = 0
        self.status = "就绪"
        self.next_idle = 0.0
        self.invitation = None
        self.bias = pet.store.preferences.get("adapted_outgoing", 0.0)

    def snapshot(self):
        b = self.pet.brain
        if b.inputs is None or b.network.outputs != 8:
            return None
        return b.hidden[0].tolist(), b.output[0].tolist()

    def feedback(self, kind, correction=None):
        pending = self.invitation
        self.invitation = None
        sample = pending or self.snapshot()
        if sample is None:
            return
        self.learner.record(kind, *sample, correction=correction)
        if self.learner.enabled and kind in ("positive", "active", "negative", "refused"):
            delta = 0.025 if kind in ("positive", "active") else -0.035
            self.bias = min(0.2, max(-0.2, self.bias + delta))
            self.pet.store.preferences.set("adapted_outgoing", self.bias)

    def start(self):
        l = self.learner
        if (
            self.future
            or not l.enabled
            or self.pet.resources.pressure
            or self.pet.brain.network.outputs != 8
        ):
            self.status = "学习暂停、资源忙或已有任务"
            return
        rows = l.samples()
        if sum(r[3] > 0 for r in rows) < l.options["minimum_samples"]:
            self.status = "有效反馈不足"
            return
        self.job_epoch = self.epoch
        self.future = self.pool.submit(l.prepare, self.pet.brain.identity, rows)
        self.status = "候选模型训练中"

    def tick(self, now, idle):
        if self.future and self.future.done():
            try:
                proposal = self.future.result()
                new = None
                if self.epoch == self.job_epoch and not self.pet.resources.pressure:
                    new = self.learner.activate(proposal)
                self.status = (
                    proposal[2]["reason"] if new or not proposal[2]["accepted"] else "候选已撤回"
                )
                if new:
                    self.pet.brain = new
            except Exception:
                self.status = "更新失败，继续使用稳定权重"
            self.future = None
        if self.invitation and now >= self.pet.social.until:
            self.feedback("ignored")
        if (
            self.learner.enabled
            and self.learner.idle
            and now >= self.next_idle
            and idle >= self.learner.options["idle_seconds"]
        ):
            self.next_idle = now + 600
            self.start()

    def step(self, features, seconds, context):
        brain = self.pet.brain
        try:
            values = brain.step(features, seconds, context)
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Non-finite live output")
            return values
        except (RuntimeError, ValueError):
            if brain.identity == self.learner.family or brain.network.outputs != 8:
                raise
            self.learner.rollback(brain.identity)
            self.pet.brain = self.learner.checkout()
            self.status = "运行异常，已回滚"
            return self.pet.brain.step(features, seconds, context)

    def reset(self):
        self.epoch += 1
        self.invitation = None
        self.pet.brain = self.learner.reset()
        self.status = "已恢复初始权重"

    def shutdown(self):
        self.epoch += 1
        self.pool.shutdown(wait=False, cancel_futures=True)
