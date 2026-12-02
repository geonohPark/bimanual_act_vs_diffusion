#!/usr/bin/env python3
"""두 로봇이 초기 자세에서 월드 x 로 실제 어디까지 차지하는지 잰다.

베이스 판 좌표만 보면 5.00/5.00 으로 대칭인데 화면은 왼쪽이 꽉 차 보인다. 판은 대칭이어도
베이스가 서로 180도 돌아가 있어 브래킷과 팔이 뻗는 쪽이 반대이므로, 눈에 보이는 범위는
비대칭일 수 있다. 링크 몸체의 월드 위치를 직접 읽어 확인한다.
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
sys.path.insert(0, "/home/user/IsaacLab/scripts/imitation_learning/robomimic")
import numpy as np
from pathlib import Path
import gymnasium as gym
import torch
import task_handover_platform_basket as handover  # noqa: F401

env = gym.make("handover-platform-basket-rand-cube-2cm-v0", cfg=handover.make_env_cfg()).unwrapped
env.reset()
for _ in range(30):
    env.step(torch.zeros((env.num_envs, 14), device=env.device))

import re, struct
_URDF = Path("/home/user/isaac_omx_portable/omx_f.urdf")
MESH = {}
for _n, _b in re.findall(r'<link name="([^"]+)">(.*?)</link>', _URDF.read_text(), re.S):
    _m = re.search(r'<mesh filename="([^"]+)"', _b)
    if not _m:
        continue
    _f = Path("/home/user/isaac_omx_portable") / _m.group(1)
    if not _f.exists():
        continue
    with open(_f, "rb") as _fh:
        _fh.read(80); _cnt = struct.unpack("<I", _fh.read(4))[0]
        _pts = []
        for _ in range(_cnt):
            _d = struct.unpack("<12fH", _fh.read(50))
            for _k in range(3):
                _pts.append(_d[3+_k*3:6+_k*3])
    _p = np.array(_pts) / 1000.0
    MESH[_n] = (_p.min(0), _p.max(0))

origin = env.scene.env_origins[0, :3]
tw, td = 0.70, 0.50
tc = (-0.364346, 0.480)
x0, x1 = tc[0] - tw / 2, tc[0] + tw / 2

print("\n" + "=" * 72)
print(f"테이블 x  {x0:+.4f} ~ {x1:+.4f}   (폭 {tw*100:.0f} cm)")
print("=" * 72)
import numpy as np
def quat_to_R(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

for key in ("robot_left", "robot_right"):
    art = env.scene[key]
    p = (art.data.body_pos_w[0] - origin).cpu().numpy()
    root = (art.data.root_pos_w[0] - origin).cpu().numpy()
    rq = art.data.root_quat_w[0].cpu().numpy()
    lo, hi = p[:, 0].min(), p[:, 0].max()
    names = art.body_names
    print(f"\n{key}   베이스 x {root[0]:+.4f}   쿼터니언 {np.round(rq,4)}")
    print(f"  링크 월드 x  {lo:+.4f} ~ {hi:+.4f}"
          f"   (테이블 밖: 왼 {max(0,(x0-lo))*100:.2f} / 오른 {max(0,(hi-x1))*100:.2f} cm)")
    # 링크 원점만으로는 실제 끝을 모른다. 각 링크의 메시 AABB 를 월드로 옮겨 합친다.
    bq = art.data.body_quat_w[0].cpu().numpy()
    mlo, mhi = [], []
    for i, n in enumerate(names):
        b = MESH.get(n)
        if b is None:
            mlo.append(p[i, 0]); mhi.append(p[i, 0]); continue
        Rb = quat_to_R(bq[i])
        lo3, hi3 = b
        corners = np.array([[x, y, z] for x in (lo3[0], hi3[0])
                                       for y in (lo3[1], hi3[1])
                                       for z in (lo3[2], hi3[2])])
        w = corners @ Rb.T + p[i]
        mlo.append(w[:, 0].min()); mhi.append(w[:, 0].max())
    print(f"  {'링크':10s}{'원점 x':>10s}{'메시 x 최소':>13s}{'메시 x 최대':>13s}")
    for i, n in enumerate(names):
        print(f"  {n:10s}{p[i,0]:+10.4f}{mlo[i]:+13.4f}{mhi[i]:+13.4f}")
    LO, HI = min(mlo), max(mhi)
    print(f"  === 메시 포함 실제 범위  {LO:+.4f} ~ {HI:+.4f}   (폭 {(HI-LO)*100:.2f} cm)")
    print(f"      베이스 기준  {(LO-root[0])*100:+.2f} ~ {(HI-root[0])*100:+.2f} cm")
    print(f"      테이블 밖:  왼 {max(0,(x0-LO))*100:.2f}  오른 {max(0,(HI-x1))*100:.2f} cm")
print("\n(링크 원점 기준이므로 메시 두께는 빠져 있다. 좌우 비교에는 충분하다.)")
simulation_app.close()
