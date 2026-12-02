#!/usr/bin/env python3
"""diag_c128.sh 기록(diag/t{1,2}_diag.npz)으로 실패 원인을 나눈다.

판단 재료 (모두 시뮬 기록에서 직접 측정):
  그리퍼 명령   : 정책 행동의 그리퍼 값 (왼팔 5번, 오른팔 12번). 시범에서 열림 ≈ 2.8, 닫힘 ≈ 0 → 1.4 미만이면 '닫기'
  쥐었는가      : 닫기 명령 0.5초(25걸음) 뒤 손가락 관절각. 큐브가 끼어 있으면 손가락이 덜 닫혀 0.10 rad 이상에서 멈춘다
                  (태스크 파일 LeftPoseAtRelease 와 같은 기준)
  손 위치       : 손가락 두 링크(link6, link7) 중점과 큐브 중심의 거리 (닫는 순간)
  들어올림      : 쥔 뒤 큐브가 2 cm 이상 올라갔는가

팔마다 실패 원인:
  집기 시도 없음      : 그 팔이 큐브를 집으려고 그리퍼를 닫은 적이 없다
  헛잡음 (위치 오차)  : 닫았지만 손가락 사이에 큐브가 없었다 → 손이 큐브에서 어긋난 곳에서 닫음
  쥐고 못 들어올림    : 큐브를 쥐었지만 들리지 않았다
  운반 중 낙하        : 들어올렸다가 놓기 전에 떨어뜨렸다
  놓는 위치 오차      : 제대로 옮겨 놓았지만 목표 영역 밖이었다
행동 이상 지표: 걸음 사이 행동 변화가 시범의 99% 값의 2배를 넘는 걸음 수, 마지막 5초 동안 팔이 거의 안 움직였는가(멈춤)
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

import os
D = Path(os.environ.get("DIAG_DIR", str(Path(__file__).resolve().parent / "diag")))
CLOSE = 1.4
HOLD_Q = 0.10
SETTLE = 25
LIFT = 0.02
GRIP_IDX = {"robot_left": 5, "robot_right": 12}
DEMO = {"t1": Path.home() / "lerobot_task1/data/t1_teleop30_0720.hdf5",
        "t2": Path("/home/user/basket_put_diffusion_policy/data/teleop/handover_teleop30_1008.hdf5")}
_SX = ((-0.004937560014069642 - 0.6205521224017949) - (-0.089346 - 0.639346)) * 0.5
PLAT_C, PLAT_H, PLAT_TOP = (-0.36430 + _SX, 0.32500), (0.145 / 2 + 0.01, 0.185 / 2 + 0.01), -0.07255 + 0.049
BASKET = {"t1": ((-0.28978, 0.32167), (0.058, 0.043)), "t2": ((-0.44660 + _SX, 0.55), (0.058, 0.043))}


def demo_jump_p99(task: str) -> np.ndarray:
    f = h5py.File(DEMO[task], "r")
    a = [f["data/" + k]["actions"][:] for k in f["data"]]
    return np.percentile(np.concatenate([np.abs(np.diff(x, axis=0)) for x in a]), 99, axis=0)


def valid_len(d, i) -> int:
    """기록이 있는 걸음 수 (종료 회차는 마지막 리셋 프레임 제외)."""
    T = int(np.flatnonzero(~np.isnan(d["cube"][i, :, 0, 0]))[-1])
    e = int(d["end_step"][i]) if len(d["end_step"]) else -1
    if e >= 0 and not d["success"][i]:
        T = min(T, e)
    return T


def in_rect(p, c, h) -> bool:
    return abs(p[0] - c[0]) < h[0] and abs(p[1] - c[1]) < h[1]


def arm_story(d, i, arm: str, ci: int, t0: int, t1: int) -> dict:
    """[t0, t1) 구간에서 팔 arm 이 큐브 ci 를 다룬 기록."""
    g = d["action"][i, :, GRIP_IDX[arm]]
    q = d[f"{arm}_q"][i, :, 5]
    body = d[f"{arm}_body"][i]
    tip = 0.5 * (body[:, 6] + body[:, 7])
    cube = d["cube"][i, :, ci]
    t1 = min(t1, len(g))
    closed = g < CLOSE
    ev = [t for t in range(max(t0, 1), t1) if closed[t] and not closed[t - 1]]
    if t0 == 0 and closed[0]:
        ev = [0] + ev
    MIN_CLOSE = 10                                     # 10걸음(0.2초) 미만으로 닫혔다 열린 깜빡임은 집기 시도로 안 친다
    tries = []
    for t in ev:
        opened = next((u for u in range(t, t1) if not closed[u]), t1)       # 다시 연 걸음
        if opened - t < MIN_CLOSE:
            continue
        ts = min(t + SETTLE, opened - 1)
        hold = bool(q[ts] > HOLD_Q)
        z0 = cube[t, 2]
        lifted = bool(np.nanmax(cube[t:opened + 1, 2]) > z0 + LIFT) if opened > t else False
        dxy = float(np.linalg.norm(tip[t, :2] - cube[t, :2]))
        dz = float(tip[t, 2] - cube[t, 2])
        tries.append({"t": t, "open": opened, "hold": hold, "lifted": lifted, "dxy": dxy, "dz": dz,
                      "release_xy": cube[min(opened, t1 - 1), :2], "release_z": float(cube[min(opened, t1 - 1), 2])})
    return {"tries": tries}


def reason(story: dict, place_ok) -> str:
    tr = story["tries"]
    if not tr:
        return "집기 시도 없음"
    if not any(x["hold"] for x in tr):
        return "헛잡음 (위치 오차)"
    if not any(x["lifted"] for x in tr):
        return "쥐고 못 들어올림"
    last = [x for x in tr if x["lifted"]][-1]
    # 들린 큐브를 놓은 위치가 목표 안이었는가
    if place_ok(last):
        return "목표에 놓음"
    return "운반 중 낙하" if last["drop"] else "놓는 위치 오차"


def mark_drop(d, i, arm, ci, story):
    """들어올린 뒤 그리퍼를 열기 전에 큐브가 손에서 빠졌는가: 닫기 명령 중인데 손가락이 끝까지 닫힘 (각 < 0.10 rad)."""
    q = d[f"{arm}_q"][i, :, 5]
    for x in story["tries"]:
        seg = q[x["t"] + SETTLE:x["open"]]
        x["drop"] = bool(x["lifted"] and len(seg) and (seg < HOLD_Q).any())
    return story


def action_flags(d, i, T, p99):
    a = d["action"][i, :T]
    j = np.abs(np.diff(a, axis=0)) / p99
    big = int((j > 2.0).any(axis=1).sum())
    ql = np.concatenate([d["robot_left_q"][i, :T + 1, :5], d["robot_right_q"][i, :T + 1, :5]], 1)
    tail = ql[max(0, T - 250):T + 1]
    still = bool(T > 300 and np.abs(np.diff(tail, axis=0)).sum(0).max() < 0.05)
    return big, still


def analyze(task: str):
    d = np.load(D / f"{task}_diag.npz")
    n = len(d["success"])
    p99 = demo_jump_p99(task)
    rows = []
    for i in range(n):
        T = valid_len(d, i)
        big, still = action_flags(d, i, T, p99)
        r = {"i": i, "ok": bool(d["success"][i]), "T": T, "big_jumps": big, "stall": still}
        if task == "t1":
            for arm, ci, name in (("robot_left", 0, "왼팔"), ("robot_right", 1, "오른팔")):
                c, h = BASKET["t1"]
                st = mark_drop(d, i, arm, ci, arm_story(d, i, arm, ci, 0, T + 1))
                end_in = in_rect(d["cube"][i, T, ci], c, h)
                r[name] = "성공" if (r["ok"] or end_in) else reason(st, lambda x: in_rect(x["release_xy"], c, h))
                r[name + "_story"] = st
        else:
            # 왼팔: 큐브를 중계대에 놓기, 오른팔: 중계대에서 집어 바구니에
            sl = mark_drop(d, i, "robot_left", 0, arm_story(d, i, "robot_left", 0, 0, T + 1))
            on_plat = lambda x: in_rect(x["release_xy"], PLAT_C, PLAT_H) and x["release_z"] > PLAT_TOP - 0.005
            rl = reason(sl, on_plat)
            r["왼팔"] = "성공" if rl == "목표에 놓음" else rl
            if r["왼팔"] == "성공":
                lastL = [x for x in sl["tries"] if x["lifted"]][-1]
                tp = lastL["open"]
                r["handover_xy"] = d["cube"][i, min(tp + 25, T), 0, :2]
                sr = mark_drop(d, i, "robot_right", 0, arm_story(d, i, "robot_right", 0, tp, T + 1))
                c, h = BASKET["t2"]
                rr = reason(sr, lambda x: in_rect(x["release_xy"], c, h))
                r["오른팔"] = "성공" if (r["ok"] or rr == "목표에 놓음") else rr
                r["오른팔_story"] = sr
            else:
                r["오른팔"] = "-"
            r["왼팔_story"] = sl
        rows.append(r)
    return rows


def first_try_stats(rows, arm):
    ok = [r[arm + "_story"]["tries"][0] for r in rows if arm + "_story" in r and r[arm + "_story"]["tries"]
          and r[arm] == "성공"]
    bad = [r[arm + "_story"]["tries"][0] for r in rows if arm + "_story" in r and r[arm + "_story"]["tries"]
           and r[arm] == "헛잡음 (위치 오차)"]
    f = lambda L, k: (np.median([x[k] for x in L]) * 1000 if L else float("nan"))
    return len(ok), f(ok, "dxy"), f(ok, "dz"), len(bad), f(bad, "dxy"), f(bad, "dz")


def report(task: str):
    rows = analyze(task)
    n = len(rows)
    s = sum(r["ok"] for r in rows)
    print(f"\n===== 과제 {task[1]}: 성공 {s}/{n} =====")
    for arm in ("왼팔", "오른팔"):
        cnt = {}
        for r in rows:
            if not r["ok"]:
                cnt[r[arm]] = cnt.get(r[arm], 0) + 1
        print(f"  [실패 {n - s}회 중 {arm}] " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])))
        a, okx, okz, b, bx, bz = first_try_stats(rows, arm)
        print(f"     첫 닫기 순간 손끝-큐브 거리 (중앙값): 성공한 팔 {a}개 수평 {okx:.1f}mm 높이 {okz:+.1f}mm"
              f" / 헛잡음 {b}개 수평 {bx:.1f}mm 높이 {bz:+.1f}mm")
        tries = [len(r[arm + "_story"]["tries"]) for r in rows if arm + "_story" in r]
        print(f"     그리퍼 닫기 횟수 평균: {np.mean(tries):.2f}")
    if task == "t2":
        ok = np.array([r["handover_xy"] for r in rows if r["오른팔"] == "성공"])
        if len(ok):
            ref = np.median(ok, axis=0)
            dev = lambda L: np.median([np.linalg.norm(r["handover_xy"] - ref) * 1000 for r in L]) if L else float("nan")
            groups = {}
            for r in rows:
                if "handover_xy" in r:
                    groups.setdefault(r["오른팔"], []).append(r)
            print(f"  왼팔이 중계대에 놓은 위치: 오른팔 성공 회차들의 중앙 위치에서 벗어난 거리 (중앙값)")
            for k, L in groups.items():
                far = sum(np.linalg.norm(r["handover_xy"] - ref) > 0.02 for r in L)
                print(f"     오른팔 {k} {len(L)}회: {dev(L):.1f}mm, 2cm 넘게 벗어남 {far}회")
    for k, name in (("big_jumps", "시범의 2배 넘는 행동 급변 걸음 수 (평균)"), ):
        print(f"  {name}: 성공 {np.mean([r[k] for r in rows if r['ok']]):.1f} / 실패 {np.mean([r[k] for r in rows if not r['ok']]):.1f}")
    print(f"  마지막 5초 멈춤: 성공 {sum(r['stall'] for r in rows if r['ok'])} / 실패 {sum(r['stall'] for r in rows if not r['ok'])}")
    return rows


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["t1", "t2"]):
        if (D / f"{t}_diag.npz").exists():
            report(t)
