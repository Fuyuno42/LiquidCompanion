"""Fit a compact PCA appearance encoder and class centroids to synthetic desktop layouts."""

import cv2
import numpy as np

from liquidcompanion.vision import LABELS, MODEL, descriptor


def frame(label, rng):
    base = dict(
        work=(237, 235, 222),
        reading=(248, 249, 250),
        coding=(45, 40, 38),
        video=(115, 90, 140),
        game=(63, 140, 62),
        idle=(85, 85, 80),
    )[label]
    im = np.full((128, 192, 3), base, np.uint8)
    if label in ("work", "reading", "coding"):
        for y in range(12, 125, int(rng.integers(6, 10))):
            color = (160, 192, 160) if label == "coding" else (90, 86, 90)
            cv2.line(im, (12, y), (int(rng.integers(70, 182)), y), color)
        if label == "work":
            im[:15] = (140, 90, 50)
            im[:, :24] = (190, 190, 190)
    elif label in ("game", "video"):
        for _ in range(10):
            x, y = rng.integers([0, 0], [192, 128])
            cv2.circle(
                im, (x, y), int(rng.integers(4, 15)), tuple(map(int, rng.integers(0, 255, 3))), -1
            )
        if label == "video":
            im[:16] = im[-16:] = 10
    noise = rng.normal(0, 4, im.shape) + rng.uniform(-12, 12)
    return np.clip(im.astype(float) + noise, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    rng = np.random.default_rng(201)
    groups = np.array([[descriptor(frame(k, rng))[0] for _ in range(50)] for k in LABELS])
    x = groups.reshape(-1, groups.shape[-1])
    mean = x.mean(0)
    _, _, basis = np.linalg.svd(x - mean, full_matrices=False)
    basis = basis[:12]
    np.savez(MODEL, mean=mean, basis=basis, centers=((groups - mean) @ basis.T).mean(1))
