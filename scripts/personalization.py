"""Four policies share users, environment streams, feedback budgets and retention gates."""

import csv
import statistics
import time
from pathlib import Path
import numpy as np
import psutil
import torch
from liquidcompanion.curriculum import social_data
from liquidcompanion.learning import defaults, example, fit, retention
from liquidcompanion.networks import load_network

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"quiet": -0.19, "balanced": 0.0, "sociable": 0.19}
ARMS = ("static-ltc", "preference-ltc", "incremental-ltc", "incremental-gru")


def stream(seed, count, offset):
    rng = np.random.default_rng(seed)
    for i in range(count):
        busy = float((i // 12) % 2)
        idle = float(rng.uniform(0.45, 1.0) if not busy else rng.uniform(0, 0.22))
        mouse = float(rng.uniform(0, 0.6))
        env = [mouse, busy * rng.uniform(0.5, 1.0), idle, 0.0, 0.0, 0.55, 0.4]
        # Simulated external preference, independent of predictions or architecture.
        want = (0.42 + 0.32 * idle - 0.33 * busy + 0.12 * mouse + offset) > 0.60
        yield env, busy, want


@torch.inference_mode()
def step(net, env, busy, pref, hidden, prev):
    x = torch.tensor([[*env, busy, 0.55, 0.0, 0.4, pref, 0.5]], dtype=torch.float32)
    y, h = net(torch.cat((x, prev), -1), hidden, torch.ones(1, 1))
    return y, h


def evaluate(net, profile, seed, pref):
    hidden, prev = net.initial()
    tp = fp = tn = fn = switches = 0
    last = None
    for env, busy, want in stream(seed, 480, PROFILES[profile]):
        prev, hidden = step(net, env, busy, pref, hidden, prev)
        y = prev[0].tolist()
        invite = 0.72 * y[4] + 0.16 * y[5] + 0.12 * y[7] >= 0.58
        tp += int(invite and want)
        fp += int(invite and not want)
        tn += int(not invite and not want)
        fn += int(not invite and want)
        switches += int(last is not None and last != invite)
        last = invite
    return dict(
        accuracy=(tp + tn) / 480,
        accepted=tp,
        invited=tp + fp,
        acceptance=tp / (tp + fp) if tp + fp else None,
        false_interrupt=fp / max(1, fp + tn),
        switches_per_100=switches / 4.8,
    )


def run(arm, profile, seed):
    kind = "gru" if arm.endswith("gru") else "ltc"
    path = ROOT / f"models/{kind}-social-v03.pt"
    base = load_network(path)
    net = load_network(path)
    opt = defaults()
    replay = []
    pref = 0.5
    prior = 0
    neutral = social_data(9902, 32, 24)
    base_error = retention(base, neutral)
    rows = []
    for budget in (0, 24, 48, 96):
        h, y = net.initial()
        for env, busy, want in stream(seed + prior, budget - prior, PROFILES[profile]):
            y, h = step(net, env, busy, pref, h, y)
            replay.append(example("positive" if want else "negative", h[0].tolist(), y[0].tolist()))
            if arm != "static-ltc":
                pref = 0.94 * pref + 0.06 * want
        cpu = time.process_time()
        wall = time.perf_counter()
        updated = False
        if arm.startswith("incremental") and budget:
            candidate, metrics = fit(net, base, replay, opt)
            if candidate is not None:
                net = candidate
                updated = True
        cpu_ms = (time.process_time() - cpu) * 1000
        wall_ms = (time.perf_counter() - wall) * 1000
        # Sample resource use after training; this is not an allocator high-water mark.
        rss = psutil.Process().memory_info().rss / 2**20
        metrics = evaluate(net, profile, seed + 10000, pref)
        rows.append(
            dict(
                arm=arm,
                user=profile,
                seed=seed,
                feedback=budget,
                promoted=updated,
                cpu_ms=cpu_ms,
                wall_ms=wall_ms,
                rss_mib=rss,
                forgetting=retention(net, neutral) - base_error,
                **metrics,
            )
        )
        prior = budget
    if arm.startswith("incremental") and profile == "balanced" and seed == 741:
        folder = ROOT / "models/research"
        folder.mkdir(exist_ok=True)
        torch.save(
            dict(
                format=2,
                kind=kind,
                hidden_size=32,
                input_size=21,
                outputs=8,
                weights=net.state_dict(),
            ),
            folder / f"{kind}-v06-balanced-741.pt",
        )
    return rows


def main():
    torch.set_num_threads(1)
    rows = [
        r
        for arm in ARMS
        for profile in PROFILES
        for seed in (620, 741, 853)
        for r in run(arm, profile, seed)
    ]
    out = ROOT / "reports"
    with (out / "v06-comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for arm in ARMS:
        for ax, key, title in zip(
            axes, ("accuracy", "false_interrupt"), ("Decision accuracy", "False interruption rate")
        ):
            budgets = (0, 24, 48, 96)
            values = [
                statistics.mean(r[key] for r in rows if r["arm"] == arm and r["feedback"] == b)
                for b in budgets
            ]
            ax.plot(budgets, values, marker="o", label=arm)
            ax.set(title=title, xlabel="Feedback observations", xticks=budgets)
            ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.savefig(out / "v06-adaptation.png", dpi=150)
    plt.close(fig)
    lines = [
        "# V0.6 持续学习对照",
        "",
        "![四种方法随反馈预算变化的决策准确率与误打扰率](v06-adaptation.png)",
        "",
        "可复现示例权重保存在 models/research/（balanced，种子 741）。桌面默认加载未个性化的稳定权重。",
        "",
        "四组使用相同的三类模拟用户、三个种子、反馈预算 0/24/48/96。训练和测试流使用不相交种子。"
        "每个测试流 480 步。预测任务为发起或暂缓邀请，用同一八维读出评分。"
        "评估测量原始意愿，关闭 UI 冷却。模拟接受标签由空闲程度、忙碌度与用户常量产生。"
        "静态组固定权重与偏好，偏好组仅更新接受率估计；两个增量组同时更新偏好并使用完全相同的回放、"
        "小批量优化和晋级门槛。",
        "",
        "|方案|0/24/48/96 条反馈下准确率（%）|96 条时接受率|误打扰率¹|遗忘 ΔMSE²|每百步意愿切换|训练 CPU ms³|采样 RSS MiB|晋级次数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        last = [r for r in group if r["feedback"] == 96]
        accuracies = [
            statistics.mean(r["accuracy"] for r in group if r["feedback"] == b) * 100
            for b in (0, 24, 48, 96)
        ]
        accepted = sum(r["accepted"] for r in last)
        invited = sum(r["invited"] for r in last)
        acc = f"{accepted / invited:.1%}" if invited else "无邀请"
        avg = lambda k: statistics.mean(r[k] for r in last)
        lines.append(
            f"|{arm}|{' / '.join(f'{v:.1f}' for v in accuracies)}|{acc} ({accepted}/{invited})|"
            f"{avg('false_interrupt'):.1%}|{avg('forgetting'):+.5f}|{avg('switches_per_100'):.1f}|"
            f"{avg('cpu_ms'):.1f}|{max(r['rss_mib'] for r in last):.1f}|"
            f"{sum(r['promoted'] for r in group)}/27|"
        )
    lines += [
        "",
        "¹ 在模拟用户不希望互动的时间步中发起邀请的比例。² 相对初始权重的原任务 MSE 变化，"
        "使用独立于晋级门槛的种子 9902。³ 96 条反馈时本轮候选训练和验证的平均 CPU 时间。"
        "RSS 为同一 Python 进程的阶段采样，包含库与前次分配，不能解释成各模型的独立峰值。",
        "",
        "每一行的预算曲线描述有限反馈下的适应速度。接受率和切换率同时受产生邀请的数量影响。"
        "本实验没有使用真实用户、长周期漂移或真实打扰标签；行为稳定性仅反映 480 步模拟。"
        "有限种子和固定参数不能支持架构普遍优越的结论。详见 [144 组原始测量](v06-comparison.csv)。",
    ]
    (out / "v06-comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
