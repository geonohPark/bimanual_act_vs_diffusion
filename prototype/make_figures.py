#!/usr/bin/env python3
"""Draw the figures the write-up needs.

Every number here is measured, and each is cited in RESULTS.md / RESULTS_TASK2.md. Nothing is
recomputed from checkpoints -- these are the reported results, drawn.

Usage:  python make_figures.py [--outdir figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Only the JP variant of Noto Sans CJK is registered on this machine, but the CJK families share
# glyph coverage, so Korean renders correctly from it. Without this every label becomes a box.
KO = "Noto Sans CJK JP"
if KO in {f.name for f in fm.fontManager.ttflist}:
    plt.rcParams["font.family"] = KO
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["figure.constrained_layout.use"] = True

INK = "#1a1a1a"
GRID = "#d8d8d8"
BAR = "#3d6f9e"
BAR_DIM = "#a8bdd1"
WARN = "#b0563a"


def style(ax) -> None:
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#888")
    ax.tick_params(colors=INK, length=3)


def fig_task1_ablation(out: Path) -> None:
    """Task 1: what each observation block is worth, 250 rollouts per condition."""
    labels = ["A\n전체\n(40차원)", "B\n시간 제거\n(34차원)", "C\n물체위치 제거\n(34차원)",
              "D\n둘 다 제거\n(28차원)"]
    vals = [94.4, 67.2, 42.8, 0.0]
    colors = [BAR, BAR_DIM, BAR_DIM, WARN]

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
    # Drops relative to A are the actual finding, so annotate them rather than leaving the
    # reader to subtract.
    for b, v in zip(bars[1:], vals[1:]):
        # A zero-height bar has no inside to write in, so that one's drop goes above the value.
        inside = v > 12
        ax.text(b.get_x() + b.get_width() / 2, v / 2 if inside else v + 9,
                f"−{94.4 - v:.1f}%p", ha="center", va="center", fontsize=9.5,
                color="white" if inside else WARN, fontweight="bold")
    ax.set_ylabel("성공률 (250회)")
    ax.set_ylim(0, 108)
    ax.set_title("Task 1 — 관측 항목별 기여도", fontsize=12, pad=8)
    style(ax)
    fig.savefig(out / "fig1_task1_ablation.png")
    plt.close(fig)


def fig_position_sensitivity(out: Path) -> None:
    """The blind policy drifts to the training mean; the informed one does not."""
    dist = [0.27, 1.5, 3.21]
    c_vals = [72.4, 42.8, 11.6]
    names = ["demo_6\n0.27cm", "무작위 ±2cm\n(평균 1.5cm)", "demo_0\n3.21cm"]

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.plot(dist, c_vals, "o-", color=WARN, linewidth=2.2, markersize=8,
            label="C — 물체 위치 모름")
    ax.plot([0.27, 1.5], [99.6, 94.4], "s--", color=BAR, linewidth=2.2, markersize=7,
            label="A — 물체 위치 앎")
    for x, y in zip(dist, c_vals):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=10, color=WARN, fontweight="bold")
    for x, y in ((0.27, 99.6), (1.5, 94.4)):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, -17),
                    ha="center", fontsize=10, color=BAR, fontweight="bold")
    ax.set_xticks(dist)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_xlabel("평가 위치가 학습 데이터 평균에서 떨어진 거리")
    ax.set_ylabel("성공률 (250회)")
    ax.set_ylim(0, 115)
    ax.set_title("위치 민감도 — 같은 모델이 평가 위치에 따라 6배 갈림", fontsize=12, pad=8)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    style(ax)
    fig.savefig(out / "fig2_position_sensitivity.png")
    plt.close(fig)


def fig_data_vs_epochs(out: Path) -> None:
    """Samples move validation loss; epochs do not. Two independent measurements say so."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6))

    # Left: task 1, data held fixed, epochs doubled.
    ax1.bar(["528\nepoch", "1057\nepoch"], [0.0829, 0.0829], color=[BAR, BAR_DIM], width=0.55)
    for i, v in enumerate([0.0829, 0.0829]):
        ax1.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 0.10)
    ax1.set_ylabel("검증 오차 (chunk L1)")
    ax1.set_title("데이터 고정, epoch 2배\n→ 변화 없음", fontsize=10.5)
    style(ax1)

    # Right: task 2, epochs raised while samples were halved.
    ax2.bar(["라운드 1\n45,717 샘플\n532 epoch", "라운드 2\n23,812 샘플\n645 epoch"],
            [0.0186, 0.0690], color=[BAR, WARN], width=0.55)
    for i, v in enumerate([0.0186, 0.0690]):
        ax2.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 0.10)
    ax2.set_title("샘플 절반, epoch 증가\n→ 3.7배 악화", fontsize=10.5)
    style(ax2)

    # The right pair is indicative, not a controlled measurement: the two rounds trained on
    # different datasets and therefore held out different validation episodes. Saying so on the
    # figure keeps it from being read as a like-for-like number, which this project's own rule
    # ("val is comparable only within one validation set") forbids.
    ax2.text(0.5, -0.42, "※ 두 라운드는 검증셋이 달라 정확한 비교는 아님 (경향으로만 읽을 것)",
             transform=ax2.transAxes, ha="center", fontsize=7.8, color="#666")
    fig.suptitle("성능을 움직이는 것은 epoch이 아니라 데이터", fontsize=12)
    fig.savefig(out / "fig3_data_vs_epochs.png")
    plt.close(fig)


def fig_action_horizon(out: Path) -> None:
    """Round 2's all-zero table was an inference setting, not the model."""
    # k=25 was also measured (2/4) but four trials cannot rank against sixteen, and drawing it
    # would put a taller bar next to k=50 for no reason the data supports. The claim here is
    # "zero becomes non-zero", not an optimum, so only the two adequately-sampled points are shown.
    ks = ["k = 1\n(기존 설정)", "k = 50"]
    rate = [0.0, 37.5]
    note = ["0 / 8", "6 / 16"]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bars = ax.bar(ks, rate, color=[WARN, BAR], width=0.45)
    for b, v, n in zip(bars, rate, note):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%  ({n})",
                ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("큐브를 중계대에 올린 비율")
    ax.set_ylim(0, 52)
    ax.set_title("실행 지평(action horizon)이 동작 여부를 가름\n같은 체크포인트, 추론 설정만 변경",
                 fontsize=11, pad=8)
    ax.text(0.5, -0.30, "진단 목적의 소규모 실행 (8~16회). 최종 평가는 250회.",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#666")
    style(ax)
    fig.savefig(out / "fig4_action_horizon.png")
    plt.close(fig)


def fig_spread(out: Path) -> None:
    """Why round 1's three conditions tied: the manipulation was inside the gripper's tolerance."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    conds = ["라운드 1\n(중계대 2cm)", "라운드 3\n(중계대 8cm)"]
    spread = [1.2, 3.3]
    bars = ax.bar(conds, spread, color=[WARN, BAR], width=0.5)
    for b, v in zip(bars, spread):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}cm",
                ha="center", fontsize=10.5, fontweight="bold")
    ax.axhline(2.0, color="#666", linestyle="--", linewidth=1.6)
    ax.text(1.45, 2.08, "그리퍼 파지 허용 오차 (x ±2cm)", fontsize=9,
            color="#444", ha="right")
    ax.set_ylabel("왼팔이 놓은 위치의 편차")
    ax.set_ylim(0, 4.4)
    ax.set_title("산포가 허용 오차 안에 있으면 조작이 무력해짐", fontsize=11.5, pad=8)
    style(ax)
    fig.savefig(out / "fig5_placement_spread.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(exist_ok=True)

    fig_task1_ablation(out)
    fig_position_sensitivity(out)
    fig_data_vs_epochs(out)
    fig_action_horizon(out)
    fig_spread(out)

    for f in sorted(out.glob("*.png")):
        print(f"  {f}")


if __name__ == "__main__":
    main()
