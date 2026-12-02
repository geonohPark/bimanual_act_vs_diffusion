#!/usr/bin/env python3
"""Tell the left arm where it is supposed to put the cube.

Every demo carries `obs/yellow_target_position` as the left arm's goal, and in the handover env
that field was pinned to the platform centre -- the same value in all 70 demos. The demos do not
place there: the generator draws a random release offset each episode, so the cube actually lands
with a standard deviation of about 4cm in each axis. The policy therefore sees one instruction
paired with seventy different answers, and that contradiction reaches back into the pick: how the
arm approaches the cube depends on where it will carry it.

This rewrites that field to the position each demo actually placed at, recovered from the recorded
cube pose. The instruction becomes "put it here" instead of "put it in the middle", which is the
role the same field already plays in task 1 (there it carries the basket position).

Nothing else changes. The spread stays, so the right arm faces exactly the problem it faced
before, and the H-A/H-B/H-C comparison is untouched -- the right arm reads
`green_target_position`, which stays fixed on the basket.

Usage:  python inject_placement_goal.py IN.hdf5 OUT.hdf5
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

import h5py
import numpy as np

# These used to be hand-copied from task_handover_platform_basket.py, because this module runs
# without the sim app and so cannot import the task. On 2026-09-02 the geometry moved to the 60cm
# rig and the copies did not: the stale basket centre broke the env-origin recovery, every demo
# failed the "came to rest on the platform" test, and 93 of 93 were skipped. Training then ran for
# 14 hours on a placement goal that correlated -0.15 with where the cube actually landed.
#
# So read them out of the task source instead. Text parsing, not import -- no sim app needed, and
# the values cannot drift apart again.
_TASK = Path("/home/user/IsaacLab/scripts/imitation_learning/robomimic/task_handover_platform_basket.py")


def _consts() -> dict:
    src = _TASK.read_text()

    def num(name: str) -> float:
        m = re.search(rf"^{name} = (-?[0-9.]+)$", src, re.M)
        if not m:
            raise SystemExit(f"{name} 을 {_TASK.name} 에서 못 찾았다")
        return float(m.group(1))

    def pair(name: str) -> tuple[float, float]:
        m = re.search(rf"^{name} = \((-?[0-9.]+), (-?[0-9.]+)\)$", src, re.M)
        if not m:
            raise SystemExit(f"{name} 을 {_TASK.name} 에서 못 찾았다")
        return float(m.group(1)), float(m.group(2))

    # 태스크 쪽에서 환경변수로 덮어쓸 수 있게 돼 있으므로 같은 규칙을 따른다.
    m = re.search(r'HANDOVER_PLATFORM_HEIGHT"\) or "([0-9.]+)"', src)
    height = float(os.environ.get("HANDOVER_PLATFORM_HEIGHT") or (m.group(1) if m else "0.030"))
    return dict(TABLE_TOP_Z=num("TABLE_TOP_Z"), PLATFORM_HEIGHT=height,
                BASKET_CENTER_XY=pair("BASKET_CENTER_XY"),
                PLATFORM_CENTER_XY=pair("PLATFORM_CENTER_XY"),
                PLATFORM_HALF=tuple(v / 2.0 for v in pair("PLATFORM_SIZE_XY")),
                BASKET_BOTTOM=num("BASKET_BOTTOM_THICKNESS"))


_C = _consts()
TABLE_TOP_Z = _C["TABLE_TOP_Z"]
PLATFORM_HEIGHT = _C["PLATFORM_HEIGHT"]
CUBE_HALF_H = 0.030950719487814925 / 2.0
BASKET_CENTER_XY = _C["BASKET_CENTER_XY"]
BASKET_ROOT_Z = TABLE_TOP_Z + _C["BASKET_BOTTOM"] * 0.5
PLATFORM_CENTER_XY = _C["PLATFORM_CENTER_XY"]
PLATFORM_HALF = _C["PLATFORM_HALF"]


def placement_of(demo: h5py.Group) -> np.ndarray | None:
    """Where the cube first came to rest on the platform, in env-local coordinates.

    Only world poses are recorded, so the env origin is recovered from the basket, whose env-local
    pose is fixed and known.
    """
    rigid = demo["states"]["rigid_object"]
    cube = np.asarray(rigid["yellow_cube"]["root_pose"])[:, :3]
    basket = np.asarray(rigid["basket"]["root_pose"])[:, :3]
    origin = basket - np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1], BASKET_ROOT_Z])
    pos = cube - origin
    speed = np.linalg.norm(np.asarray(rigid["yellow_cube"]["root_velocity"])[:, :3], axis=1)
    rest_z = TABLE_TOP_Z + PLATFORM_HEIGHT + CUBE_HALF_H
    ok = (
        (np.abs(pos[:, 0] - PLATFORM_CENTER_XY[0]) < PLATFORM_HALF[0])
        & (np.abs(pos[:, 1] - PLATFORM_CENTER_XY[1]) < PLATFORM_HALF[1])
        & (np.abs(pos[:, 2] - rest_z) < 0.012)
        & (speed < 0.01)
    )
    hits = np.flatnonzero(ok)
    return pos[hits[0]] if hits.size else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()

    dst = Path(args.dst)
    if dst.exists():
        dst.unlink()
    shutil.copy(args.src, dst)

    offsets, skipped = [], []
    with h5py.File(dst, "r+") as f:
        for name in sorted(f["data"], key=lambda s: int(s.split("_")[-1])):
            demo = f["data"][name]
            target = demo["obs"]["yellow_target_position"]
            place = placement_of(demo)
            if place is None:
                skipped.append(name)
                continue
            # Only x/y move: the goal's z is the hover height the demo aims for, not the cube's
            # resting height, and the orientation columns stay as recorded.
            arr = np.asarray(target)
            arr[:, 0] = place[0]
            arr[:, 1] = place[1]
            target[...] = arr
            offsets.append(place[:2] - np.array(PLATFORM_CENTER_XY))

    print(f"주입 완료: {len(offsets)}개   건너뜀: {len(skipped)}개 {skipped if skipped else ''}")
    # 건너뛴다는 것은 "큐브가 중계대에 안착한 순간을 못 찾았다" 는 뜻이고, 그 원인은 대개
    # 기하 상수가 실제 환경과 어긋난 것이다. 예전에는 여기서 그냥 넘어가 주입되지 않은
    # 데이터로 학습이 돌았다 -- 목표 관측이 실제 안착 위치와 상관 0 인 잡음이 된다.
    if len(skipped) > 0.1 * (len(offsets) + len(skipped)):
        raise SystemExit(
            f"안착을 못 찾은 데모가 {len(skipped)}개 -- 기하 상수를 의심하라. "
            f"중계대 {PLATFORM_CENTER_XY} 높이 {PLATFORM_HEIGHT}, 바구니 {BASKET_CENTER_XY}")
    off = np.array(offsets) * 100.0
    print(f"목표 지점 분포 (중계대 중심 기준, cm)")
    print(f"  x  평균 {off[:, 0].mean():+.2f}  편차 {off[:, 0].std():.2f}  "
          f"범위 [{off[:, 0].min():+.2f}, {off[:, 0].max():+.2f}]")
    print(f"  y  평균 {off[:, 1].mean():+.2f}  편차 {off[:, 1].std():.2f}  "
          f"범위 [{off[:, 1].min():+.2f}, {off[:, 1].max():+.2f}]")
    print(f"\n→ {dst}")


if __name__ == "__main__":
    main()
