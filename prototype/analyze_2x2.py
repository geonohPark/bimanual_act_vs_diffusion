#!/usr/bin/env python3
"""Read the round-8 2x2 out of the rollout logs and say what it means.

Three questions, none of which the success rates answer on their own.

1. Is each gap real? 250 rollouts sounds like a lot until the gap is 6 points wide. Round 8's
   time gap (77.2 vs 71.2) came out at p = 0.124 -- worth reporting, not worth calling a finding.
   Every pair here gets the same two-proportion test rather than an eyeball.

2. Is the interaction there? On task 1 the two ablations cost 27.2 and 51.6 points separately but
   94.4 together, i.e. dropping both is far worse than the sum -- one cue substitutes for the
   other until neither is left. Whether that holds here is a separate fact from the main effects.

3. Does the cube-position ablation measure anything at all? This is the one the round hinges on.
   The cube lands with a spread of 2.5 cm in x and a blind grasp tolerates 4 cm, so a policy that
   aims at the platform centre may catch it anyway. The [PLACEONE] lines pair each trial's
   placement with its outcome, so the answer is direct: if the blind conditions' success falls
   away with distance from centre, the spread does exceed the tolerance somewhere and the
   ablation is measuring something. If it is flat, no number of rollouts will separate the cells
   and the geometry has to change before chapter 2 can stand.

Usage:  python analyze_2x2.py            # round 8's four cells
        python analyze_2x2.py NAME ...   # any run names
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

CELLS = [
    ("h8_A_cube",    "모든 정보 제공",      "큐브위치+시간"),
    ("h8_A_cube_nt", "시간 차원만 뺌",      "큐브위치"),
    ("h8_C_none",    "큐브 위치 차원만 뺌", "시간"),
    ("h8_C_none_nt", "다 뺌",               "없음"),
]
LOG = "results/rollout_{}_250.log"


def read(name: str):
    p = Path(LOG.format(name))
    if not p.exists():
        return None
    text = p.read_text(errors="ignore")
    rate = re.findall(r"Success rate: ([0-9.]+)", text)
    trials = re.findall(r"Trial Results: \[([^\]]*)\]", text)
    ok = sum(t.count("True") for t in trials)
    total = sum(t.count("True") + t.count("False") for t in trials)
    place = [(float(x), float(y), int(s))
             for x, y, s in re.findall(r"\[PLACEONE\] ([-+0-9.]+) ([-+0-9.]+) ([01])", text)]
    if not rate:
        return None
    return {"rate": float(rate[-1]), "ok": ok, "n": total, "place": place}


def two_proportion(k1, n1, k2, n2):
    """z-test on two independent proportions; returns (diff_pp, p_value, lo_pp, hi_pp)."""
    if not n1 or not n2:
        return None
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se_pool if se_pool else 0.0
    pval = math.erfc(abs(z) / math.sqrt(2))
    se_un = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = (p1 - p2) * 100
    return d, pval, d - 1.96 * se_un * 100, d + 1.96 * se_un * 100


def main() -> None:
    names = sys.argv[1:]
    cells = [(n, n, "") for n in names] if names else CELLS
    got = {name: read(name) for name, _, _ in cells}

    print("=" * 74)
    print("  과제 2 라운드 8 — 관측 조건별 성공률")
    print("=" * 74)
    print(f"  {'관측 조건':<22s} {'오른팔이 받는 것':<16s} {'성공':>9s} {'성공률':>8s}")
    for name, label, cue in cells:
        r = got[name]
        if r is None:
            print(f"  {label:<22s} {cue:<16s} {'—':>9s} {'미완료':>8s}")
        else:
            print(f"  {label:<22s} {cue:<16s} {r['ok']:>4d}/{r['n']:<4d} {r['rate']*100:>7.1f}%")

    done = {n: r for n, r in got.items() if r}
    if len(done) < 2:
        print("\n  비교할 칸이 부족합니다 — 롤아웃이 더 끝나야 합니다.")
        return

    print("\n" + "=" * 74)
    print("  차이가 실제인가 (두 비율 z 검정, 95% 신뢰구간)")
    print("=" * 74)
    pairs = [
        ("h8_A_cube", "h8_A_cube_nt", "시간 정보의 효과 (큐브위치 있을 때)"),
        ("h8_C_none", "h8_C_none_nt", "시간 정보의 효과 (큐브위치 없을 때)"),
        ("h8_A_cube", "h8_C_none",    "큐브 위치의 효과 (시간 있을 때)"),
        ("h8_A_cube_nt", "h8_C_none_nt", "큐브 위치의 효과 (시간 없을 때)"),
        ("h8_A_cube", "h8_C_none_nt", "둘 다 뺐을 때의 총 손실"),
    ]
    for a, b, label in pairs:
        ra, rb = got.get(a), got.get(b)
        if not (ra and rb):
            continue
        d, pval, lo, hi = two_proportion(ra["ok"], ra["n"], rb["ok"], rb["n"])
        mark = "유의함" if pval < 0.05 else "유의하지 않음"
        print(f"  {label:<36s} {d:+6.1f}%p   p={pval:.3f}  [{lo:+.1f}, {hi:+.1f}]  {mark}")

    # Interaction: does dropping both cost more than the two separate costs added up?
    if all(k in done for k in ("h8_A_cube", "h8_A_cube_nt", "h8_C_none", "h8_C_none_nt")):
        a = got["h8_A_cube"]["rate"] * 100
        b = got["h8_A_cube_nt"]["rate"] * 100
        c = got["h8_C_none"]["rate"] * 100
        d_ = got["h8_C_none_nt"]["rate"] * 100
        expected = a - (a - b) - (a - c)
        print("\n" + "=" * 74)
        print("  상호작용 — 둘 다 빼면 각각의 손실을 더한 것보다 나쁜가")
        print("=" * 74)
        print(f"  시간만 뺐을 때 손실       {a - b:+6.1f}%p")
        print(f"  큐브위치만 뺐을 때 손실   {a - c:+6.1f}%p")
        print(f"  단순 합산이면 예상        {expected:6.1f}%")
        print(f"  실제 다 뺌                {d_:6.1f}%")
        print(f"  초과 손실 (상호작용)      {expected - d_:+6.1f}%p")
        print("    과제 1에서는 예상 15.6%에 실제 0%로, 초과 손실 15.6%p였습니다.")
        print("    하나가 없으면 다른 하나로 버티지만 둘 다 없으면 단서가 없다는 뜻입니다.")

    # The question the round hinges on: does distance from centre predict failure?
    print("\n" + "=" * 74)
    print("  큐브가 멀리 놓일수록 실패하는가 (산포 2.5cm 대 관용도 4cm)")
    print("=" * 74)
    any_place = False
    for name, label, _ in cells:
        r = got.get(name)
        if not r or not r["place"]:
            continue
        any_place = True
        # Distance along x only: that is the axis the tolerance is tight on (4 cm vs y's >=5 cm).
        bands = [(0.0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 99.0)]
        cols = []
        for lo, hi in bands:
            sel = [s for x, _, s in r["place"] if lo <= abs(x) < hi]
            cols.append(f"{100*sum(sel)/len(sel):5.1f}% ({len(sel):3d})" if sel else f"{'—':>6s} ({0:3d})")
        print(f"  {label:<22s} " + "  ".join(cols))
    if any_place:
        print(f"  {'중심에서 x 거리':<22s} " +
              "  ".join(f"{s:>12s}" for s in ("0–1.5cm", "1.5–3cm", "3–4.5cm", "4.5cm+")))
        print("\n    눈을 가린 조건(큐브 위치 차원만 뺌 / 다 뺌)에서 거리가 멀어질수록 성공률이")
        print("    떨어지면, 산포가 관용도를 넘는 구간이 실제로 있다는 뜻입니다.")
        print("    평평하면 관용도가 산포를 통째로 흡수하는 것이고, 롤아웃을 아무리 늘려도")
        print("    칸이 갈리지 않습니다. 그때는 기하를 바꿔야 합니다.")
    else:
        print("  [PLACEONE] 기록이 없습니다 — 이 기능을 넣기 전에 돈 롤아웃입니다.")
        print("  오늘 밤 도는 큐브위치만 뺌 / 다 뺌 두 칸부터 기록됩니다.")


if __name__ == "__main__":
    main()
