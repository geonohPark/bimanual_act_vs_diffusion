#!/usr/bin/env python3
"""단일 정책 중계대 높이 대조(4.9cm 대 3.0cm)의 진행: step/ETA 와 검증 곡선.

표에는 act=14(단일 정책) 런만 넣는다. chunk_l1 은 행동 차원으로 나눈 평균이라
팔별 분리(act=7)와 눈금이 달라 나란히 놓으면 크기 비교가 성립하지 않는다.
r10 계열 전 셀을 배경으로 깔던 이전 형식은 그래서 폐기했다.

r11_A_cube 는 p30_single 과 같은 데이터셋·같은 인자의 act=14 런이다(277k 에서 중단).
p30_single 이 이 곡선을 따라가는지가 설정 복제가 제대로 됐는지의 검산이다.

주의: 같은 계열 안에서도 chunk_l1 순위가 성공률 순위를 대변하지 못한다.
최종 판단은 롤아웃 250회의 성공률로 한다.
"""
from __future__ import annotations

import datetime
import re
import subprocess
from pathlib import Path

TOTAL = 325891

#            런 이름          라벨                성공률
NEW = [("p49_single", "4.9cm 단일", None),
       ("p30_single", "3.0cm 단일", None)]
REF = [("r11_A_cube", "3.0cm 단일 (277k 중단)", None)]
ORDER = [n for n, _, _ in NEW + REF]

MARKS = [1000, 10000, 20000, 30000, 40000, 50000, 60000, 80000,
         100000, 150000, 200000, 250000, 300000]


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


def elapsed_seconds() -> tuple[str, int]:
    el = subprocess.run(
        "ps -eo etime,args | grep train_basket_put_diffusion | grep -v grep "
        "| head -1 | awk '{print $1}'",
        shell=True, capture_output=True, text=True).stdout.strip()
    if not el:
        return "", 0
    # ps etime 은 [[DD-]HH:]MM:SS -- 24시간을 넘기면 "1-" 일 필드가 붙는데,
    # 단순 split 은 그걸 60초로 읽어 ETA 를 망가뜨린다.
    days, _, rest = el.rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    secs = parts[0] * 3600 + parts[1] * 60 + parts[2]
    if days:
        secs += int(days) * 86400
    return el, secs


def main() -> None:
    rows = NEW + REF
    curves = {n: curve(n) for n, _, _ in rows}
    label = {n: l for n, l, _ in rows}
    rate = {n: r for n, _, r in rows}

    el, secs = elapsed_seconds()
    print(f"진행  (경과 {el or '—'})")
    for n, _, _ in NEW:
        c = curves[n]
        cur = max(c) if c else 0
        eta = ""
        # 스텝 1 에서 외삽하면 ETA 가 1000일씩 나온다. 표본이 쌓인 뒤에만 낸다.
        if secs and cur >= 1000:
            rem = datetime.timedelta(seconds=int((TOTAL - cur) / (cur / secs)))
            done = (datetime.datetime.now() + rem).strftime("%m-%d %H:%M")
            eta = f"  남은 {rem}  완료 {done}"
        elif cur:
            eta = "  (ETA 는 1k 스텝부터)"
        print(f"  {n:14s} {cur:6d}/{TOTAL} ({cur / TOTAL * 100:4.1f}%){eta}")

    print("\n검증 chunk_l1  —  단일 정책(obs 40 / act 14) 끼리만")
    head = (f"  {'런':16s}{'중계대':24s}"
            + "".join(f"{m // 1000:>6d}k" for m in MARKS)
            + f"{'best':>8s}{'성공률':>8s}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for n in ORDER:
        c = curves.get(n, {})
        row = "".join(f"{c[m]:7.4f}" if m in c else f"{'-':>7s}" for m in MARKS)
        best = min(c.values()) if c else None
        tail = f"{best:8.4f}" if best is not None else f"{'-':>8s}"
        r = rate[n]
        tail += f"{r * 100:7.1f}%" if r is not None else f"{'미측정':>6s}"
        print(f"  {n:16s}{label[n]:25s}{row}{tail}")
    print("\n  낮을수록 적합이 좋다. 단 chunk_l1 순위는 성공률 순위를 대변하지 못하므로")
    print("  최종 판단은 학습이 끝난 뒤 롤아웃 250회로 한다.")


if __name__ == "__main__":
    main()
