import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    weights: Path
    kind: str
    width: int
    inference_ms: int
    animation_ms: int

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as stream:
            raw = tomllib.load(stream)
        model, desktop = raw["model"], raw["desktop"]
        weights = Path(path).resolve().parent.parent / model["weights"]
        settings = cls(weights, model["kind"], model["hidden_size"],
                       desktop["inference_ms"], desktop["animation_ms"])
        if settings.kind not in ("ltc", "gru", "fixed") or settings.width not in (32, 64):
            raise ValueError("Expected ltc/gru/fixed with 32 or 64 hidden units")
        if not (100 <= settings.inference_ms <= 10000 and 50 <= settings.animation_ms <= 2000):
            raise ValueError("Invalid desktop timer interval")
        return settings
