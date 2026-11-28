import math
import tomllib
from pathlib import Path


class Social:
    def __init__(self, prefs):
        with (Path(__file__).resolve().parents[2]/"config/social.toml").open("rb") as f:
            defaults = tomllib.load(f)
        for key, default in defaults.items():
            setattr(self, key, prefs.get(key, default))
        self.rejection = self.familiar = 0.
        self.preference = self.insight = .5
        self.until = self.next = 0.

    def context(self, env, label, seconds, clicks=0):
        self.rejection *= math.exp(-seconds / 180)
        self.familiar = min(1., self.familiar * math.exp(-seconds / 1800) + .12 * clicks)
        busy = max(env[1], .9 if label in ("coding","work","game","video") else 0.)
        return [busy, self.outgoing, self.rejection, self.familiar, self.preference, self.insight]

    def respond(self, accepted):
        self.until = 0.
        if accepted:
            self.familiar = min(1., self.familiar + .08)
        else:
            self.rejection = 1.

    def decide(self, output, now):
        if len(output) < 8 or not self.proactive or self.dnd or now < self.next:
            return False
        score = .72 * output[4] + .16 * output[5] + .12 * output[7]
        if score < .58:
            return False
        self.until = now + 8
        self.next = now + self.cooldown_s
        return True
