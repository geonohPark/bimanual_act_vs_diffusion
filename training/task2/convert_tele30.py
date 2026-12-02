#!/usr/bin/env python3
"""과제 2 텔레옵 30개 HDF5 -> LeRobot 데이터셋 (영상 없음, 50fps).

observation.state             : 관절각 14개 (기본 자세 대비 상댓값, 왼팔 7 + 오른팔 7) — 기존 학습과 같은 관측
observation.environment_state : 고정된 물체 위치 6개 (큐브 시작 xy, 중계대 xy, 바구니 xy). 모든 프레임에서 상수라
                                정보는 없다. LeRobot Diffusion/ACT 가 이미지 또는 environment_state 를 요구해서 넣는다.
action                        : 시뮬이 받는 정책 출력 14개 (목표각 = 기본자세 + 0.25 * action)
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SRC = "/home/user/basket_put_diffusion_policy/data/teleop/handover_teleop30_1008.hdf5"
ROOT = Path.home() / "lerobot_task2/data/omx_task2_tele30"
ENV_STATE = np.array([-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55], np.float32)
JOINTS = [f"{s}_{j}" for s in ("left", "right")
          for j in ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint_1", "gripper_joint_2")]

if ROOT.exists():
    if "--overwrite" not in sys.argv:
        sys.exit(f"{ROOT} 가 이미 있다. 지우고 다시 만들려면 --overwrite")
    shutil.rmtree(ROOT)

features = {
    "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINTS},
    "observation.environment_state": {"dtype": "float32", "shape": (6,),
                                      "names": ["cube_x", "cube_y", "platform_x", "platform_y", "basket_x", "basket_y"]},
    "action": {"dtype": "float32", "shape": (14,), "names": JOINTS},
}
ds = LeRobotDataset.create(repo_id="local/omx_task2_tele30", fps=50, features=features, root=ROOT,
                           robot_type="omx_dual", use_videos=False)
with h5py.File(SRC, "r") as f:
    names = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    for name in names:
        g = f["data"][name]
        obs = np.concatenate([g["obs/left_joint_pos"][:], g["obs/right_joint_pos"][:]], 1).astype(np.float32)
        act = g["actions"][:].astype(np.float32)
        for t in range(len(act)):
            ds.add_frame({"observation.state": obs[t], "observation.environment_state": ENV_STATE,
                          "action": act[t], "task": "handover the cube via the platform into the basket"})
        ds.save_episode()
ds.finalize()
print("에피소드", ds.meta.total_episodes, "프레임", ds.meta.total_frames, "->", ROOT)
