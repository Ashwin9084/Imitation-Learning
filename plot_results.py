"""Make results/results.png from the training logs in results/logs/.

Run with:  uv run plot_results.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

LOG_DIR = Path("results/logs")
OUT_PATH = Path("results/results.png")

MSE_COLOR = "#257de0"   # blue
FLOW_COLOR = "#f47230"  # orange
TEXT_GREY = "#666666"


def read_log(name: str) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return (loss points, eval points) as lists of (step, value).

    Loss rows and eval rows are separate lines in log.csv, so each column
    is read on its own and empty cells are skipped.
    """
    loss, reward = [], []
    with (LOG_DIR / f"{name}.csv").open() as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if row.get("train/loss"):
                loss.append((step, float(row["train/loss"])))
            if row.get("eval/mean_reward"):
                reward.append((step, float(row["eval/mean_reward"])))
    return loss, reward


def last_eval_before(reward: list[tuple[int, float]], max_step: int) -> float:
    """Eval reward at the last evaluation at or before max_step."""
    return [r for s, r in reward if s <= max_step][-1]


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT_GREY)
    ax.set_ylabel(ylabel, color=TEXT_GREY)
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    mse_loss, mse_reward = read_log("mse_K8")
    flow_loss, flow_reward = read_log("flow_K8")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    # 1. Eval reward over training, MSE vs flow.
    ax = axes[0]
    for pts, color, label in [(mse_reward, MSE_COLOR, "MSE"), (flow_reward, FLOW_COLOR, "Flow matching")]:
        steps, values = zip(*pts)
        ax.plot([s / 1000 for s in steps], values, color=color, linewidth=2, marker="o", markersize=5, label=label)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    style(ax, "Eval reward (100 episodes)", "training steps (thousands)", "mean max coverage reward")

    # 2. Training loss. The two losses measure different things (an action error
    #    vs a velocity error), so read each curve on its own, not against the other.
    ax = axes[1]
    for pts, color, label in [(mse_loss, MSE_COLOR, "MSE loss"), (flow_loss, FLOW_COLOR, "Flow loss")]:
        steps, values = zip(*pts)
        ax.plot([s / 1000 for s in steps], values, color=color, linewidth=1.2, alpha=0.85, label=label)
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper right")
    style(ax, "Training loss (one batch per point)", "training steps (thousands)", "loss (log scale)")

    # 3 + 4. MSE chunk-size sweep. The K=1/4/16 runs used 200 epochs, so every K
    #        is read at the last evaluation by 40k steps to compare like with like.
    ks = [1, 4, 8, 16]
    rewards, final_losses = [], []
    for k in ks:
        loss, reward = read_log(f"mse_K{k}")
        rewards.append(last_eval_before(reward, 40_000))
        final_losses.append([v for s, v in loss if s <= 40_000][-1])

    labels = [f"K={k}" for k in ks]
    ax = axes[2]
    bars = ax.bar(labels, rewards, color=MSE_COLOR, width=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, 1)
    style(ax, "MSE: eval reward vs chunk size", "action chunk size K", "mean reward at ~40k steps")

    ax = axes[3]
    bars = ax.bar(labels, final_losses, color=MSE_COLOR, width=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    style(ax, "MSE: training loss vs chunk size", "action chunk size K", "loss at ~40k steps (one batch)")

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=130)
    print(f"Saved {OUT_PATH}")
    print("K sweep reward:", dict(zip(ks, [round(r, 3) for r in rewards])))
    print("K sweep loss:  ", dict(zip(ks, [round(v, 4) for v in final_losses])))


if __name__ == "__main__":
    main()
