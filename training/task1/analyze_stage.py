#!/usr/bin/env python3
"""eval_stage.sh 가 저장한 큐브 궤적(stage/*.npz)으로 실패가 어느 단계에서 났는지 센다.

과제 2 (큐브 하나): 첫 집기 -> 중계대에 놓기 -> 다시 집기 -> 바구니
  첫 집기 실패      : 큐브가 시작 높이보다 2 cm 이상 들린 적이 없다
  중계대 놓기 실패  : 들렸지만 중계대 위에 멈춘 적이 없다 (운반 중 낙하, 엉뚱한 곳에 놓음)
  다시 집기 실패    : 중계대 위에 멈췄지만 거기서 다시 2 cm 이상 들린 적이 없다
  바구니 넣기 실패  : 중계대에서 다시 들렸지만 성공 판정이 안 났다
과제 1 (큐브 둘, 팔마다 하나): 팔(큐브)별로 집기 / 바구니 넣기를 따로 보고,
  두 팔이 서로 독립이라면 기대되는 성공률 p_왼 x p_오 와 실제 성공률을 비교한다.

자동 리셋된(종료된) 회차의 마지막 프레임은 리셋 뒤 위치라 버린다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "stage"
LIFT = 0.02          # 들렸다고 보는 높이 (m)
REST_V = 0.001       # 멈춰 있다고 보는 걸음당 이동 (m)

# 과제 2 장면 (task_handover_platform_basket.py 상수, env 원점 기준)
_SX = ((-0.004937560014069642 - 0.6205521224017949) - (-0.089346 - 0.639346)) * 0.5
PLAT_C = (-0.36430 + _SX, 0.32500)
PLAT_H = (0.145 / 2 + 0.01, 0.185 / 2 + 0.01)       # 가장자리 1 cm 여유
PLAT_TOP = -0.07255 + 0.049
# 과제 1 바구니 (play_t1_tele30_lerobot.py BASKET_XY, 성공 판정 half_x/half_y)
T1_BASKET = (-0.28978, 0.32167)
T1_HALF = (0.058, 0.043)


def valid(traj, end, succ):
    """회차별로 쓸 수 있는 프레임 (T, 큐브, 3). traj[t+1] = step t 직후 위치."""
    out = []
    for tr, e, s in zip(traj, end, succ):
        if e < 0:                                # 끝까지 감
            last = np.flatnonzero(~np.isnan(tr[:, 0, 0]))[-1]
        else:                                    # 성공: step e 직후까지 / 종료: 그 프레임은 리셋 뒤 위치라 버림
            last = e + 1 if s else e
        out.append(tr[: last + 1])
    return out


def task2(name):
    z = np.load(D / f"{name}.npz")
    succ = z["success"]
    cats = {"성공": 0, "첫 집기 실패": 0, "중계대 놓기 실패": 0, "다시 집기 실패": 0, "바구니 넣기 실패": 0}
    for tr, s in zip(valid(z["traj"], z["end_step"], succ), succ):
        p = tr[:, 0]
        if s:
            cats["성공"] += 1
            continue
        lifted = np.flatnonzero(p[:, 2] > p[0, 2] + LIFT)
        if len(lifted) == 0:
            cats["첫 집기 실패"] += 1
            continue
        v = np.r_[np.inf, np.linalg.norm(np.diff(p, axis=0), axis=1)]
        on = ((np.abs(p[:, 0] - PLAT_C[0]) < PLAT_H[0]) & (np.abs(p[:, 1] - PLAT_C[1]) < PLAT_H[1])
              & (p[:, 2] > PLAT_TOP) & (p[:, 2] < PLAT_TOP + 0.04) & (v < REST_V))
        on[: lifted[0]] = False
        if not on.any():
            cats["중계대 놓기 실패"] += 1
            continue
        tp = np.flatnonzero(on)[0]
        if not (p[tp:, 2] > p[tp, 2] + LIFT).any():
            cats["다시 집기 실패"] += 1
        else:
            cats["바구니 넣기 실패"] += 1
    return len(succ), cats


def task1(name):
    z = np.load(D / f"{name}.npz")
    succ = z["success"]
    n = len(succ)
    arm = {"왼팔(노랑)": [0, 0, 0], "오른팔(초록)": [0, 0, 0]}   # 넣음, 집었지만 못 넣음, 못 집음
    both_fail = one_fail = 0
    ins = np.zeros((n, 2), bool)
    for k, (tr, s) in enumerate(zip(valid(z["traj"], z["end_step"], succ), succ)):
        for c, key in enumerate(arm):
            p = tr[:, c]
            inside = s or (abs(p[-1, 0] - T1_BASKET[0]) < T1_HALF[0] and abs(p[-1, 1] - T1_BASKET[1]) < T1_HALF[1])
            ins[k, c] = inside
            if inside:
                arm[key][0] += 1
            elif (p[:, 2] > p[0, 2] + LIFT).any():
                arm[key][1] += 1
            else:
                arm[key][2] += 1
    pl, pr = ins[:, 0].mean(), ins[:, 1].mean()
    return n, succ.sum(), arm, pl, pr, ins


def main():
    for m in ("act", "diff"):
        f = D / f"stage_t1_{m}.npz"
        if not f.exists():
            print(f"(없음) {f}"); continue
        n, s, arm, pl, pr, ins = task1(f"stage_t1_{m}")
        print(f"\n[과제 1 {m}] 성공 {s}/{n} = {s / n:.1%}")
        for key, (a, b, c) in arm.items():
            print(f"  {key}: 바구니 {a} / 집었지만 못 넣음 {b} / 못 집음 {c}  -> 팔 성공률 {a / n:.1%}")
        print(f"  두 팔 독립 가정 기대 성공률 {pl:.1%} x {pr:.1%} = {pl * pr:.1%}  (실제 {s / n:.1%})")
        print(f"  한 팔만 실패 {int((ins.sum(1) == 1).sum())}, 두 팔 다 실패 {int((ins.sum(1) == 0).sum())}")
    for m in ("act", "diff"):
        f = D / f"stage_t2_{m}.npz"
        if not f.exists():
            print(f"(없음) {f}"); continue
        n, cats = task2(f"stage_t2_{m}")
        print(f"\n[과제 2 {m}] " + ", ".join(f"{k} {v}" for k, v in cats.items()) + f"  (총 {n})")


if __name__ == "__main__":
    main()
