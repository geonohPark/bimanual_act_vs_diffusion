#!/usr/bin/env python3
"""4.9cm 중계대 재학습 진행: step/ETA, 그리고 3cm 대응 런 + 라운드 10 전 셀과의 검증 곡선 대조.

The curve comparison is the whole point of reporting progress at all -- a step count says nothing
on its own. Round 10's five cells are the only yardstick that exists for these two, so they are
printed every time, at whichever step marks both runs have reached.

Read it with the caveat that chunk_l1 does NOT rank success on this task: r10_C_none sits three
times better than r10_A_cube_nt and scores lower (9.6% vs 12.0%). Within one family the ordering
is more trustworthy than across families.
"""
from __future__ import annotations

import datetime
import re
import subprocess
from pathlib import Path

TOTAL = 325891
NEW = [("p49_right", "4.9cm 오른팔", None), ("p49_left", "4.9cm 왼팔", None)]
# 3cm 대응 런이 이번 대조의 본체. r10_left 는 단독 성공률이 없다 -- 오른팔과 짝을 이뤄야
# 과제가 성립하고, 그 짝의 성공률이 78.4% 다.
REF = [("r10_A_cube", "3cm 오른팔", 0.784), ("r10_left", "3cm 왼팔", None),
       ("hb2_partner_xyz", "예측위치+시간", 0.624), ("r10_C_none", "시간만", 0.096),
       ("r10_A_cube_nt", "큐브참값,시간X", 0.120), ("r10_C_none_nt", "없음", 0.000)]
# eval_every is 1000, so any round number has a value. Kept dense up to 100k -- that is where the
# round-10 families separate, and where the running pair currently sits -- then coarser.
MARKS = [1000, 10000, 20000, 30000, 40000, 50000, 60000, 80000, 100000, 150000, 200000, 250000, 300000]
# Ground truth above its free stand-in, with time then without, so the pair that matters reads as
# two adjacent rows; the remaining baselines follow in descending strength.
# 짝끼리 붙인다: 4.9cm 대 3cm 를 오른팔/왼팔 각각. 나머지는 라운드 10 참고용.
ORDER = ["p49_right", "r10_A_cube",
         "p49_left", "r10_left",
         "hb2_partner_xyz", "r10_A_cube_nt", "r10_C_none", "r10_C_none_nt"]


def curve(name: str) -> dict[int, float]:
    path = Path(f"results/{name}_train.log")
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        m = re.search(r"step (\d+)/\d+.*?\"chunk_l1\": ([0-9.]+)", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def main() -> None:
    curves = {n: curve(n) for n, _, _ in NEW + REF}
    labels = {n: l for n, l in [(a, b) for a, b, _ in NEW + REF]}
    rates = {n: r for n, _, r in NEW + REF}

    el = subprocess.run(
        "ps -eo etime,args | grep train_basket_put_diffusion | grep -v grep | head -1 | awk '{print $1}'",
        shell=True, capture_output=True, text=True).stdout.strip()
    # ps etime is [[DD-]HH:]MM:SS -- past 24h it grows a "1-" day field, which a naive
    # split misread as 60 seconds and made every ETA nonsense.
    secs = 0
    if el:
        days, _, rest = el.rpartition("-")
        parts = [int(x) for x in rest.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        secs = parts[0] * 3600 + parts[1] * 60 + parts[2]
        if days:
            secs += int(days) * 86400

    print(f"진행  (경과 {el or '—'})")
    live = []
    for n, _, _ in NEW:
        c = curves[n]
        cur = max(c) if c else 0
        live.append(cur)
        eta = ""
        if secs and cur:
            rem = datetime.timedelta(seconds=int((TOTAL - cur) / (cur / secs)))
            eta = f"  남은 {rem}  완료 {(datetime.datetime.now() + rem).strftime('%m-%d %H:%M')}"
        print(f"  {n:22s} {cur:6d}/{TOTAL} ({cur/TOTAL*100:4.1f}%){eta}")

    # Completed cells print their whole curve to 300k; the running pair simply shows "-" past the
    # step it has reached. Truncating the finished cells to the new run's progress throws away the
    # part that matters -- where the round-10 families separated and by how much.
    marks = MARKS

    print(f"\n검증 chunk_l1 — 3cm 대응 런 + 라운드 10 전 셀 (완료 셀은 끝까지)")
    print(f"  {'셀':20s} {'관측':14s}" + "".join(f"{m//1000:>6d}k" for m in marks)
          + f"{'best':>8s}{'성공률':>8s}")
    for n in ORDER:
        c = curves.get(n, {})
        row = "".join(f"{c[m]:7.4f}" if m in c else f"{'-':>7s}" for m in marks)
        best = min(c.values()) if c else None
        sr = rates[n]
        tail = (f"{best:8.4f}" if best is not None else f"{'-':>8s}")
        tail += f"{sr*100:7.1f}%" if sr is not None else f"{'진행중':>6s}"
        print(f"  {n:22s} {labels[n]:15s}{row}{tail}")
    print("  (낮을수록 적합이 좋음. 단 chunk_l1 은 이 과제의 성공률 순위를 대변하지 못한다 —")
    print("   r10_C_none 은 r10_A_cube_nt 보다 3배 좋은데 성공률은 낮다. 계열 안 비교가 더 믿을 만하다.)")


if __name__ == "__main__":
    main()
