#!/usr/bin/env python3
"""Draw the charts for the thesis PDF, in the style the existing document uses.

Dark grey bars, value labels above, 0-100 axis with 25-unit gridlines. Every number here is a
measured success rate cited in the body; nothing is recomputed from checkpoints.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Only the JP variant of Noto Sans CJK is registered here, but the CJK families share glyph
# coverage so Korean renders from it. Without this every label becomes a box.
for cand in ("Noto Sans CJK JP", "Noto Sans CJK KR", "NanumGothic"):
    if cand in {f.name for f in fm.fontManager.ttflist}:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["figure.constrained_layout.use"] = True

DARK, LIGHT, GRID = "#3f3f3f", "#b6b6b6", "#d5d5d5"
OUT = Path("figures/thesis"); OUT.mkdir(parents=True, exist_ok=True)


def frame(ax):
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=9)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.xaxis.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#888"); ax.spines["bottom"].set_color("#888")
    ax.tick_params(labelsize=8.5, length=0)


def bars(name, labels, values, sublabels=None, figsize=(6.6, 3.0), color=DARK):
    fig, ax = plt.subplots(figsize=figsize)
    xs = range(len(values))
    ax.bar(xs, values, width=0.52, color=color)
    for x, v in zip(xs, values):
        ax.text(x, v + 2.4, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)
    if sublabels:
        for x, s in zip(xs, sublabels):
            ax.text(x, -11, s, ha="center", fontsize=7.6, color="#555")
    frame(ax)
    fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)
    print(" ", OUT / name)


# Figure 2 -- execution mode. The 1.6% bar is the whole point: same weights, same query rate,
# only the mixing differs.
bars("fig2_execution.png",
     ["시간 앙상블", "50걸음 실행", "25걸음 실행", "혼합 없음"],
     [94.4, 86.4, 85.6, 1.6],
     ["과거 예측과 평균", "묶음 전체 실행", "묶음 일부 실행", "매 시점 단독"])

# Figure 3 / 5 -- the two ablation tables, drawn.
bars("fig3_task1_ablation.png",
     ["위치 + 시점", "위치만", "시점만", "모두 제거"],
     [94.4, 67.2, 42.8, 0.0],
     ["모두 제공", "시점 제거", "위치 제거", ""])
bars("fig5_task2_ablation.png",
     ["위치 + 시점", "위치만", "시점만", "모두 제거"],
     [78.4, 12.0, 9.6, 0.0],
     ["모두 제공", "시점 제거", "위치 제거", ""])

# Figure 7 -- the comparison that carries the first claim.
fig, ax = plt.subplots(figsize=(6.8, 3.2))
labels = ["위치 + 시점", "위치만", "시점만", "모두 제거"]
t1, t2 = [94.4, 67.2, 42.8, 0.0], [78.4, 12.0, 9.6, 0.0]
xs = range(len(labels)); w = 0.34
ax.bar([x - w/2 for x in xs], t1, width=w, color=DARK, label="Task 1")
ax.bar([x + w/2 for x in xs], t2, width=w, color=LIGHT, label="Task 2")
for x, v in zip(xs, t1): ax.text(x - w/2, v + 2.4, f"{v:.1f}", ha="center", fontsize=8.8, fontweight="bold")
for x, v in zip(xs, t2): ax.text(x + w/2, v + 2.4, f"{v:.1f}", ha="center", fontsize=8.8, fontweight="bold")
ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=9)
for x, s in zip(xs, ["모두 제공", "시점 제거", "위치 제거", ""]):
    ax.text(x, -11, s, ha="center", fontsize=7.6, color="#555")
frame(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
fig.savefig(OUT / "fig7_task_comparison.png", bbox_inches="tight"); plt.close(fig)
print(" ", OUT / "fig7_task_comparison.png")

# Figure 9 -- the substitution result, drawn against the ceiling it is measured from.
fig, ax = plt.subplots(figsize=(5.8, 3.2))
vals = [78.4, 62.4, 9.6]
cols = [LIGHT, DARK, LIGHT]
ax.bar(range(3), vals, width=0.5, color=cols)
ax.errorbar(1, 62.4, yerr=[[6.1], [5.8]], fmt="none", ecolor="#222", capsize=4, lw=1.1)
# The middle bar carries an error bar, so its label has to clear the upper cap rather than
# the bar top; otherwise the two overlap.
for x, v, pad in zip(range(3), vals, [2.4, 8.4, 2.4]):
    ax.text(x, v + pad, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(range(3))
ax.set_xticklabels(["물체 위치 제공", "파트너 자세로부터\n예측한 위치", "위치 미제공"], fontsize=8.8)
for x, s in zip(range(3), ["카메라 필요", "공짜", "—"]):
    ax.text(x, -15, s, ha="center", fontsize=7.8, color="#555")
ax.annotate("", xy=(1.42, 78.4), xytext=(1.42, 9.6),
            arrowprops=dict(arrowstyle="<->", color="#666", lw=0.9))
ax.text(1.50, 44, "격차의 76.7% 회복\n[67.9, 85.2]", fontsize=8.2, color="#333", va="center")
frame(ax)
fig.savefig(OUT / "fig9_substitution.png", bbox_inches="tight"); plt.close(fig)
print(" ", OUT / "fig9_substitution.png")

# Figure 10 -- where the approximation stops being good enough. The flat region matters as much
# as the drop: below 1.5cm the error simply does not predict the outcome.
fig, ax = plt.subplots(figsize=(6.0, 3.0))
lab = ["0.0~0.5", "0.5~1.0", "1.0~1.5", "1.5~2.0", "2.0 초과"]
val = [62.4, 74.0, 68.0, 40.0, 18.8]
nn  = [125, 73, 25, 10, 16]
cols = [DARK]*3 + ["#8c4a3a"]*2
ax.bar(range(5), val, width=0.55, color=cols)
for x, (v, n) in enumerate(zip(val, nn)):
    ax.text(x, v + 2.4, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax.text(x, -11, f"n={n}", ha="center", fontsize=7.6, color="#555")
ax.axvline(2.5, color="#8c4a3a", lw=0.9, ls="--")
ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=8.8)
ax.set_xlabel("정기구학 예측 오차 (cm)", fontsize=9)
frame(ax)
fig.savefig(OUT / "fig10_fk_error.png", bbox_inches="tight"); plt.close(fig)
print(" ", OUT / "fig10_fk_error.png")
