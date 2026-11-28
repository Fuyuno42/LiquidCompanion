"""One fresh CPU process per checkpoint; time only batch-one online Brain.step."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import psutil
import torch

from liquidcompanion.runtime import Brain


def measure(path):
    torch.set_num_threads(1)
    process = psutil.Process()
    brain = Brain(path)
    latencies = []
    samples = []
    for step in range(1100):
        features = [(math.sin(step * .02 + index) + 1) / 2 for index in range(7)]
        start = time.perf_counter_ns()
        brain.step(features, .5 + step % 5 * .25)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if step >= 100:
            latencies.append(elapsed)
            if step % 10 == 0:
                samples.append(process.memory_info().rss / 2**20)
    return dict(median_ms=statistics.median(latencies), p95_ms=sorted(latencies)[949],
                max_sampled_rss_mib=max(samples), samples=len(latencies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    print(json.dumps(measure(parser.parse_args().weights)))
