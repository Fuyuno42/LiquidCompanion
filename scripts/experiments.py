"""Regenerate the held-out evaluation, controlled probes, CSVs, plot and report."""
import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from liquidcompanion.behavior import ANCHORS, NAMES, choose
from liquidcompanion.features import STATES
from liquidcompanion.networks import KINDS, load_network
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.synthetic import CONTEXTS, dataset

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEEDS = (17, 29, 43)
TEST_SEEDS = (7103, 7121, 7159)


def write_csv(name, rows):
    with (REPORTS / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def categories(values):
    return torch.cdist(values, torch.tensor(ANCHORS)).argmin(-1)


@torch.inference_mode()
def evaluate(net, seed):
    env, dt, target = dataset(seed, 96, 40)
    output = net.rollout(env, dt)
    mse = (output - target).square()
    return dict(mse=mse.mean().item(),
                behavior_accuracy=(categories(output) == categories(target)).float().mean().item(),
                **{name: v for name, v in zip(STATES, mse.mean((0, 1)).tolist())})


def context(mode, rng):
    act = CONTEXTS[mode].copy()
    act[:3] = np.clip(act[:3] + rng.normal(0, .015, 3), 0, 1)
    act[3:] = (act[3:] >= .5)
    return [*act, .5, .1]


def rms(left, right):
    return (left - right).square().mean().sqrt().item()


@torch.inference_mode()
def probes(path, seed):
    brain = Brain(path)
    net = brain.network
    rng = np.random.default_rng(seed)
    base, shock, social, sleeping = [context(mode, rng) for mode in (0, 2, 3, 4)]
    # Clamp the five feedback channels on both sides of each controlled comparison.
    matched = torch.tensor([[*base, *([.5] * 5)]], dtype=torch.float32)
    histories = []
    for past in (social, sleeping):
        brain.reset()
        for _ in range(12):
            brain.step(past, 1)
        histories.append(net(matched, brain.hidden, torch.tensor([[.35]]))[0])
    encoded = [choose(h[0].tolist()) for h in histories]
    clocks = []
    for delta in (.3, 2.0):
        hidden, _ = net.initial()
        for env in (social, base, sleeping, shock):
            x = torch.tensor([[*env, *([.5] * 5)]], dtype=torch.float32)
            y, hidden = net(x, hidden, torch.tensor([[delta]]))
        clocks.append(y)
    brain.reset()
    trace = []
    for i, env in enumerate([base] * 24 + [shock] * 8 + [base] * 32):
        y = brain.step(env, 1)
        trace.append(dict(t=i, phase="base" if i < 24 else "shock" if i < 32 else "recovery",
                          behavior=brain.behavior, **dict(zip(STATES, y))))
        if i == 23:
            baseline = brain.output.clone()
        if i == 31:
            excursion = rms(brain.output, baseline)
    residual = rms(brain.output, baseline)

    with tempfile.TemporaryDirectory() as tmp:
        store = StateStore(Path(tmp) / "check.sqlite3")
        store.save(brain)
        brain.step(shock, .75)
        expected, expected_h = brain.output.clone(), brain.hidden.clone()
        resumed = Brain(path)
        assert store.restore(resumed)
        resumed.step(shock, .75)
        store.close()
    # Repeat after reloading the checkpoint; stress with a longer independent stream.
    env, dt, _ = dataset(seed + 8000, 1, 1024)
    first = net.rollout(env, dt)
    second = load_network(path).rollout(env, dt)
    return dict(history_rms=rms(*histories), history_a=encoded[0], history_b=encoded[1],
                interval_rms=rms(*clocks), shock_rms=excursion, recovery_rms=residual,
                resume_max_error=max((resumed.output - expected).abs().max().item(),
                                     (resumed.hidden - expected_h).abs().max().item()),
                repeat_max_error=(first - second).abs().max().item(),
                all_finite=bool(torch.isfinite(first).all())), trace


def plot(scores, traces, speed):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for i, kind in enumerate(KINDS):
        rows = [row for row in scores if row["kind"] == kind]
        axes[0].scatter([i + .06 * (TEST_SEEDS.index(r["test_seed"]) - 1)
                         for r in rows], [r["mse"] for r in rows], alpha=.7)
        b = [r["median_ms"] for r in speed if r["kind"] == kind]
        axes[2].scatter([i] * len(b), b)
    for ax in (axes[0], axes[2]):
        ax.set_xticks(range(3), [s.upper() for s in KINDS])
        ax.grid(axis="y", alpha=.25)
    axes[0].set_title("Held-out trajectories")
    axes[0].set_ylabel("Mean squared error")
    selected = [r for r in traces if r["kind"] == "ltc" and r["seed"] == SEEDS[0]
                and r["test_seed"] == TEST_SEEDS[0]]
    for name in STATES:
        axes[1].plot([r[name] for r in selected], label=name)
    axes[1].axvspan(24, 31, alpha=.13, color="black")
    axes[1].set(title="LTC response to window exploration", xlabel="Step (1 s)", ylim=(0, 1))
    axes[1].legend(fontsize=7, ncol=2)
    axes[2].set(title="Single-stream inference", ylabel="Median latency (ms)")
    fig.savefig(REPORTS / "experiments.png", dpi=150)
    plt.close(fig)


def report(scores, checks, speed, width):
    lines = ["# LiquidCompanion V0.1 合成时序实验", "",
             f"环境为 {platform.system()} {platform.machine()}，Python {platform.python_version()}，"
             f"PyTorch {torch.__version__}，单 CPU 线程。每种架构使用 {width} 个隐藏单元。",
             "", "![模型误差、LTC 动态响应与 CPU 延迟](experiments.png)", "",
             "## 独立测试集", "",
             "每种架构训练 3 次（17、29、43）。每组训练使用 512 条 20 步序列，验证集为 96 条 24 步序列。"
             "每隔 30 次更新按验证 MSE 选模。各架构使用同一生成器、批次大小、优化器和更新预算。"
             "正式评估使用种子 7103、7121、7159 各生成 96 条 40 步的新序列，每个网络闭环回馈自己的五项输出。"
             "行为准确率是预测和教师五维向量各自最近的行为原型一致的比例。", "",
             "|模型|可训练参数|测试 MSE（均值 ± 样本 SD）|行为准确率|中位延迟 ms¹|P95 ms¹|进程 RSS MiB²|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for kind in KINDS:
        rows = [r for r in scores if r["kind"] == kind]
        b = [r for r in speed if r["kind"] == kind]
        mses = [r["mse"] for r in rows]
        lines.append(f"|{kind}|{rows[0]['parameters']}|{statistics.mean(mses):.5f} ± "
                     f"{statistics.stdev(mses):.5f}|{statistics.mean(r['behavior_accuracy'] for r in rows):.1%}|"
                     f"{statistics.mean(r['median_ms'] for r in b):.3f}|"
                     f"{statistics.mean(r['p95_ms'] for r in b):.3f}|"
                     f"{max(r['max_sampled_rss_mib'] for r in b):.1f}|")
    lines += ["", "¹ 每个权重在新进程预热 100 步，再测 1000 次 batch=1 的 Brain.step 墙钟时间。"
              "表内延迟取三次运行对应分位数的均值。² RSS 是这三次运行的最大采样值，包含 Python、PyTorch 和模型，"
              "不含 Qt 窗口。完整桌面进程的独立测量见 [桌面测试](desktop.md)。",
              "", "## 控制变量与恢复", "",
              "先分别经历 12 步主动互动或睡眠，再对同一完整输入（含相同历史反馈通道）推理一步。"
              "间隔实验从零状态运行完全相同的四步输入，分别令 Δt 为 0.3 和 2.0 秒。"
              "突变实验先稳定 24 步，切入高鼠标活动与焦点切换 8 步，再恢复 32 步。"
              "下表列出五项输出的 RMS 差异，按九组组合取均值。", "",
              "|模型|历史差异|历史导致不同行为（组）|间隔差异|突变偏离|恢复残差|",
              "|---|---:|---:|---:|---:|---:|"]
    for kind in KINDS:
        rows = [r for r in checks if r["kind"] == kind]
        avg = lambda key: statistics.mean(r[key] for r in rows)
        different = sum(r["history_a"] != r["history_b"] for r in rows)
        lines.append(f"|{kind}|{avg('history_rms'):.4f}|{different}/{len(rows)}|"
                     f"{avg('interval_rms'):.4f}|{avg('shock_rms'):.4f}|{avg('recovery_rms'):.2e}|")
    lines += ["", f"SQLite 恢复后继续同一步，隐藏状态和输出的最大绝对差为 "
              f"{max(r['resume_max_error'] for r in checks):.3g}。重新加载相同权重，各运行 1024 步，"
              f"输出最大绝对差为 {max(r['repeat_max_error'] for r in checks):.3g}，"
              f"全部有限的组合为 {sum(r['all_finite'] for r in checks)}/{len(checks)}。", "",
              "## 解释与局限", "",
              "训练标签来自人为设计的六种上下文和五个平滑目标。测试更换了轨迹和随机种子，仍共享教师、采样机制和行为原型。"
              "这些数字衡量对该教师的拟合程度。真实用户活动、长时间离线、个体差异、主观陪伴体验及电池续航仍需单独研究。"
              "三种模型的参数量不同，固定 τ RNN 使用 3 秒常数，GRU 额外接收 log(1+Δt)，结果受超参数和训练预算影响。"
              "汇总中的九组结果复用三个权重和三个测试集，标准差仅描述离散程度。单机 CPU 测量受调度影响。", "",
              "原始数据见 [预测误差](heldout.csv)、[控制实验](probes.csv)、[完整轨迹](traces.csv)、"
              "[资源采样汇总](benchmark.csv) 与各权重对应的 train-*.csv。"]
    (REPORTS / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(width):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scores, checks, traces, speed = [], [], [], []
    for kind in KINDS:
        for seed in SEEDS:
            path = ROOT / f"models/{kind}-{width}-{seed}.pt"
            net = load_network(path)
            meta = dict(kind=kind, seed=seed)
            data = subprocess.check_output([sys.executable, str(ROOT / "scripts/benchmark.py"), str(path)])
            speed.append({**meta, **json.loads(data)})
            for test_seed in TEST_SEEDS:
                ids = dict(**meta, test_seed=test_seed)
                parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
                scores.append({**ids, "parameters": parameters, **evaluate(net, test_seed)})
                metrics, trace = probes(path, test_seed)
                checks.append({**ids, **metrics})
                traces.extend({**ids, **r} for r in trace)
    for name, rows in (("heldout", scores), ("probes", checks), ("traces", traces), ("benchmark", speed)):
        write_csv(name + ".csv", rows)
    plot(scores, traces, speed)
    report(scores, checks, speed, width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, choices=(32, 64), default=32)
    main(parser.parse_args().hidden_size)
