"""Local screen summaries. Raw images exist only during capture/explicit visual queries."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mss
import numpy as np

LABELS = ("work", "reading", "coding", "video", "game", "idle")
APP_HINTS = {
    "winword.exe": "work",
    "excel.exe": "work",
    "acrord32.exe": "reading",
    "code.exe": "coding",
    "devenv.exe": "coding",
    "vlc.exe": "video",
}
MODEL = Path(__file__).resolve().parents[2] / "models/vision-v02.npz"


def descriptor(frame):
    small = cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA)[:, :, :3]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    channels = [gray, hsv[:, :, 1], cv2.Canny(gray, 40, 120)]
    return np.concatenate(
        [cv2.resize(c, (6, 4), interpolation=cv2.INTER_AREA).ravel() for c in channels]
    ).astype(np.float32) / 255, gray


@dataclass(frozen=True)
class Scene:
    label: str = "unknown"
    confidence: float = 0
    change: float = 0
    texture: float = 0

    def fuse(self, env):
        data = list(env)
        # Preserve the V0.1 channel contract by fusing normalized motion and attention cues.
        data[0] = max(data[0], self.change)
        data[1] = max(data[1], self.confidence * 0.55 if self.label in ("coding", "work") else 0)
        data[4] = max(data[4], self.change * self.texture)
        return data


class Encoder:
    def __init__(self, model=MODEL):
        with np.load(model, allow_pickle=False) as weights:
            self.mean, self.basis, self.centers = (weights[k] for k in ("mean", "basis", "centers"))

    def analyze(self, frame, last, app, idle):
        vector, gray = descriptor(frame)
        embedding = (vector - self.mean) @ self.basis.T
        distances = np.linalg.norm(self.centers - embedding, axis=1)
        index = int(distances.argmin())
        closest, second = np.sort(distances)[:2]
        confidence = float(np.clip(1 - closest / max(float(second), 0.001), 0, 1))
        label = LABELS[index] if confidence >= 0.20 and closest <= 1.6 else "unknown"
        hint = APP_HINTS.get(app.lower())
        if hint and (label == "unknown" or label == hint):
            label, confidence = hint, max(confidence, 0.65)
        change = 0.0 if last is None else float(cv2.absdiff(last, gray).mean() / 255)
        if idle >= 180 and change < .035 and label not in ("video", "game"):
            label, confidence = "idle", 1.0
        return Scene(label, confidence, change, float(vector[48:].mean())), gray


class Screens:
    def grab(self, monitor):
        with mss.mss() as source:
            if not 1 <= monitor < len(source.monitors):
                raise ValueError("Selected monitor is unavailable")
            return np.asarray(source.grab(source.monitors[monitor]))


class Perception:
    def __init__(self, options, foreground, screens=None, sensitive_visible=None):
        self.options, self.foreground = options, foreground
        self.screens = screens or Screens()
        self.sensitive_visible = sensitive_visible or (lambda excluded: False)
        self.encoder = Encoder()
        self.next = 0.0
        self.clear()

    def clear(self):
        self.scene, self.last, self.window = Scene(), None, None

    def allowed(self):
        if not self.options["vision"]:
            return None
        window = self.foreground()
        if not window or window[1].lower() in self.options["excluded"]:
            return None
        return window

    def capture(self):
        window = self.allowed()
        if not window or self.sensitive_visible(self.options["excluded"]):
            self.clear()
            return None
        frame = self.screens.grab(self.options["monitor"])
        if window != self.allowed() or self.sensitive_visible(self.options["excluded"]):
            self.clear()
            return None
        return window, frame

    def poll(self, now, idle):
        window = self.allowed()
        if window != self.window:
            self.clear()
            self.next = now
        if not window or now < self.next:
            return self.scene
        try:
            item = self.capture()
            if item:
                self.window, frame = item
                self.scene, self.last = self.encoder.analyze(frame, self.last, self.window[1], idle)
        except (OSError, ValueError, mss.exception.ScreenShotError):
            self.clear()
        delay = self.options["fast_s"] if self.scene.change > 0.035 else self.options["slow_s"]
        self.next = now + delay
        return self.scene
