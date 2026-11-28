"""Time real OpenCV/PCA/LTC processing on synthetic 1080p BGRA frames, without capturing a desktop."""

import csv
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
import torch
from liquidcompanion.runtime import Brain
from liquidcompanion.vision import Encoder, LABELS
from train_vision import frame


def main():
    torch.set_num_threads(1)
    enc = Encoder()
    net = Brain(Path("models/ltc-social-v03.pt"))
    proc = psutil.Process()
    rng = np.random.default_rng(4206)
    last = None
    rows = []
    for i in range(120):
        label = LABELS[(i // 5) % len(LABELS)]
        image = cv2.cvtColor(cv2.resize(frame(label, rng), (1920, 1080)), cv2.COLOR_BGR2BGRA)
        cpu, wall = time.process_time_ns(), time.perf_counter_ns()
        scene, last = enc.analyze(image, last, "", 0.0)
        net.step(scene.fuse([0.1] * 7), 1.0)
        rows.append(
            (
                i,
                label,
                scene.label,
                (time.perf_counter_ns() - wall) / 1e6,
                (time.process_time_ns() - cpu) / 1e6,
                proc.memory_info().rss / 2**20,
            )
        )
    with Path("reports/vision-1080p.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("step", "layout", "classified", "wall_ms", "cpu_ms", "rss_mib"))
        w.writerows(rows)
    values = np.array([r[3:] for r in rows[10:]])
    print(
        f"1080p OpenCV/PCA + LTC：P50 {np.median(values[:, 0]):.2f} ms，"
        f"P95 {np.percentile(values[:, 0], 95):.2f} ms，平均 CPU {np.mean(values[:, 1]):.2f} ms/帧，"
        f"最大采样 RSS {max(values[:, 2]):.1f} MiB。"
    )


if __name__ == "__main__":
    main()
