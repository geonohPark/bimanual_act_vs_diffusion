#!/usr/bin/env python3
"""Read the H-B' rollouts against round 10 and say what they mean.

The thesis claim is "how much of the vision gap does free information recover", so the headline
number is a RECOVERY RATIO, not a raw success rate -- the ceiling is 78.4%, not 100%, and a bare
percentage hides that. Confidence intervals are printed because a 250-trial rate at p~0.6 carries
about +-6pp, wide enough to swallow a threshold argument; see the run-to-run variation note.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

N = 250
UPPER = ("r10_A_cube", 0.784)      # cube ground truth + time -- needs a camera
LOWER = ("r10_C_none", 0.096)      # every free signal EXCEPT partner information

REFERENCE = [
    ("r10_A_cube",       "큐브참값+시간",  "카메라 필요"),
    ("r10_C_none",       "시간만",         "공짜"),
    ("r10_A_cube_nt",    "큐브참값,시간X", "카메라 필요"),
    ("r10_B_partner_nt", "관절각5,시간X",  "공짜"),
    ("r10_C_none_nt",    "없음",           "공짜"),
]
NEW = [
    ("hb2_partner_xyz",    "예측위치+시간",  "공짜"),
    ("hb2_partner_xyz_nt", "예측위치,시간X", "공짜"),
]


def rate(name: str) -> tuple[int, int] | None:
    path = Path(f"results/rollout_{name}_{N}.log")
    if not path.exists():
        return None
    m = None
    for m in re.finditer(r"Successful trials: (\d+), out of (\d+)", path.read_text()):
        pass
    return (int(m.group(1)), int(m.group(2))) if m else None


def ci(k: int, n: int) -> tuple[float, float]:
    """Wilson interval -- the normal approximation misbehaves near 0, and several cells sit there."""
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def recovery(p: float) -> float:
    return (p - LOWER[1]) / (UPPER[1] - LOWER[1])


def placement_diagnostics(name: str) -> str:
    """How far the fitted map's guess sat from where the cube actually came to rest."""
    path = Path(f"results/rollout_{name}_{N}.log")
    if not path.exists():
        return ""
    text = path.read_text()
    # [FKERR] dx dy dist success -- predicted minus actual, right-arm root frame, cm.
    rows = [(float(a), float(b), float(c), int(d)) for a, b, c, d in
            re.findall(r"\[FKERR\] ([-+0-9.]+) ([-+0-9.]+) ([0-9.]+) (\d)", text)]
    if not rows:
        return "  (예측 오차 기록 없음 — partner_xyz 셀이 아니거나 옛 플레이어로 돌았다)"
    err = [r[2] for r in rows]
    ok = [r[2] for r in rows if r[3]]
    bad = [r[2] for r in rows if not r[3]]
    err_s = sorted(err)
    out = [f"  롤아웃 예측 오차(cm): n={len(err)}  평균 {sum(err)/len(err):.3f}  "
           f"중앙 {err_s[len(err_s)//2]:.3f}  p90 {err_s[int(len(err_s)*0.9)]:.3f}  최대 {max(err):.3f}",
           f"    학습 홀드아웃은 0.589 — 크게 벗어나면 롤아웃 왼팔 자세가 회귀의 근사 구간 밖이다"]
    if ok and bad:
        out.append(f"  성공 시행 평균 {sum(ok)/len(ok):.3f}cm (n={len(ok)})  vs  "
                   f"실패 시행 평균 {sum(bad)/len(bad):.3f}cm (n={len(bad)})")
        out.append("    실패 쪽이 뚜렷이 크면 예측 오차가 실패의 원인, 비슷하면 다른 원인")
    return "\n".join(out)


def main() -> None:
    print(f"  {'셀':22s} {'관측':16s} {'비용':10s} {'성공률':>8s} {'95% CI':>16s} {'회복률':>8s}")
    for name, label, cost in REFERENCE + NEW:
        got = rate(name)
        if got is None:
            print(f"  {name:22s} {label:16s} {cost:10s} {'진행중':>8s}")
            continue
        k, n = got
        p = k / n
        lo, hi = ci(k, n)
        print(f"  {name:22s} {label:16s} {cost:10s} {p:8.3f} [{lo:6.3f},{hi:6.3f}] "
              f"{recovery(p):7.1%}")

    print(f"\n  상한 {UPPER[0]} {UPPER[1]:.1%} (카메라) · 하한 {LOWER[0]} {LOWER[1]:.1%} (파트너 정보 없는 공짜 구성)")
    print(f"  회복률 = (측정 − {LOWER[1]:.3f}) / ({UPPER[1]:.3f} − {LOWER[1]:.3f})")

    for name, label, _ in NEW:
        if rate(name):
            print(f"\n[{name}] {label}")
            diag = placement_diagnostics(name)
            if diag:
                print(diag)


if __name__ == "__main__":
    main()
