#!/usr/bin/env python3
"""과제 1·2 × Diffusion·ACT 롤아웃을 한 파일로 정리한다.

성공률만으로는 결론을 못 낸다. 250회 표본의 95% 신뢰구간이 ±6%p 라서, 두 방법이 10%p
차이나도 우연과 구분되지 않는다 (검정력 80%를 채우려면 조건당 671회가 필요하다). 그래서
같은 시드로 같은 초기 상태를 두 방법에 똑같이 준 것을 활용해 쌍대 비교(McNemar)를 함께 낸다 --
"같은 상황에서 한쪽만 성공한" 경우를 세면 훨씬 적은 표본으로 차이를 잡는다.

시행별 성패는 로그에서 복원한다. 플레이어는 롤아웃마다 "step=0000" 으로 시작하고 성공하면
"success at step=" 을 찍으므로, 그 사이에 성공 줄이 있었는지로 각 시행의 성패가 정해진다.

사용:  python3 analyze_p55.py [--out RESULTS_P55.md]
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

CELLS = [
    ("과제1", "Diffusion", "last", "results/rollout_t1_diff_last_250.log"),
    ("과제1", "Diffusion", "best", "results/rollout_t1_diff_best_250.log"),
    ("과제1", "ACT",       "last", "results/rollout_t1_act_last_250.log"),
    ("과제1", "ACT",       "best", "results/rollout_t1_act_best_250.log"),
    ("과제2", "Diffusion", "last", "results/rollout_diff_p55_diffusion_last_250.log"),
    ("과제2", "Diffusion", "best", "results/rollout_diff_p55_diffusion_best_250.log"),
    ("과제2", "ACT",       "last", "results/rollout_act_p55_act_last_250.log"),
    ("과제2", "ACT",       "best", "results/rollout_act_p55_act_best_250.log"),
]


def trials(path: str) -> list[bool] | None:
    """각 시행의 성패. 로그가 없거나 시행이 하나도 없으면 None."""
    p = Path(path)
    if not p.exists():
        return None
    out, started = [], False
    for line in p.read_text(errors="ignore").splitlines():
        if "step=0000" in line:
            if started:
                out.append(False)      # 앞 시행이 성공 줄 없이 끝났다
            started = True
        elif "success at step=" in line and started:
            out.append(True)
            started = False
    if started:
        out.append(False)
    return out or None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """쌍대 비교. 짧은 쪽 길이까지만 짝지어 센다."""
    n = min(len(a), len(b))
    b01 = sum(1 for i in range(n) if a[i] and not b[i])
    b10 = sum(1 for i in range(n) if b[i] and not a[i])
    tot = b01 + b10
    if tot == 0:
        return b01, b10, 1.0
    # 이항검정 양측. 불일치가 적을 때 카이제곱 근사는 못 믿는다.
    k = min(b01, b10)
    p = 2 * sum(math.comb(tot, i) for i in range(k + 1)) / (2 ** tot)
    return b01, b10, min(p, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="RESULTS_P55.md")
    args = ap.parse_args()

    data = {}
    lines = ["# 과제 1·2 × Diffusion·ACT", "",
             "모든 칸이 같은 조건이다 — 스크립트 데모 90개, 55cm 기하, 단일 정책(obs 40 / act 14),",
             "시간 앙상블(감쇠 0.01), seed 2026, 250 회. 남는 차이는 과제 구조와 정책 종류뿐이다.", ""]

    lines += ["## 성공률", "",
              "| 과제 | 방법 | 체크포인트 | 성공률 | 95% 신뢰구간 | 시행 |",
              "|---|---|---|---|---|---|"]
    for task, method, ck, path in CELLS:
        t = trials(path)
        if t is None:
            lines.append(f"| {task} | {method} | {ck} | — | 미측정 | — |")
            continue
        data[(task, method, ck)] = t
        k, n = sum(t), len(t)
        lo, hi = wilson(k, n)
        done = "" if n >= 250 else f" (진행 {n}/250)"
        lines.append(f"| {task} | {method} | {ck} | **{k/n*100:.1f}%**{done} | "
                     f"[{lo*100:.1f}, {hi*100:.1f}] | {k}/{n} |")

    lines += ["", "## 쌍대 비교 (McNemar)", "",
              "같은 시드로 같은 초기 상태를 두 방법에 똑같이 주었으므로 시행을 짝지어 비교할 수 있다.",
              "표본이 250회뿐이라 독립 비교로는 20%p 이상 차이라야 갈리지만, 쌍대로는 훨씬 민감하다.", "",
              "| 과제 | 체크포인트 | Diffusion만 성공 | ACT만 성공 | p |",
              "|---|---|---|---|---|"]
    for task in ("과제1", "과제2"):
        for ck in ("last", "best"):
            d = data.get((task, "Diffusion", ck))
            a = data.get((task, "ACT", ck))
            if not d or not a:
                lines.append(f"| {task} | {ck} | — | — | 미측정 |")
                continue
            b01, b10, p = mcnemar(d, a)
            mark = " **유의**" if p < 0.05 else ""
            lines.append(f"| {task} | {ck} | {b01} | {b10} | {p:.4f}{mark} |")

    lines += ["", "## 읽는 법", "",
              "- 신뢰구간이 겹치면 두 방법의 차이를 단정할 수 없다. 그때는 쌍대 비교의 p 값을 본다.",
              "- last 와 best 가 크게 다르면 학습이 덜 수렴한 것이다. 과제 2 ACT 는 둘 다 81.2% 로 같았다.",
              "- 성공률은 재현 오차가 ±1~2%p 있다. 그 정도 차이는 차이가 아니다.", ""]

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()
