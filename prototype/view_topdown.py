#!/usr/bin/env python3
"""핸드오버 환경을 바로 위에서 내려다보며 띄운다.

비스듬한 기본 시점에서는 원근 때문에 좌우 여백을 눈으로 못 가린다 -- 테이블 앞쪽이
오른팔 옆의 여백처럼 보인다. 카메라를 테이블 중심 바로 위에 두면 그 착시가 사라진다.
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
sys.path.insert(0, "/home/user/IsaacLab/scripts/imitation_learning/robomimic")
import gymnasium as gym
import torch
import task_handover_platform_basket as handover  # noqa: F401

cfg = handover.make_env_cfg()
# 기본 num_envs 는 학습용이라 수십 개가 깔린다. 배치를 보는 데는 하나면 된다.
cfg.scene.num_envs = 1
TC = (-0.364346, 0.480)
# 완전한 수직은 up 벡터가 퇴화하므로 y 로 아주 조금만 비켜 세운다.
cfg.viewer.eye = (TC[0], TC[1] - 0.02, 1.30)
cfg.viewer.lookat = (TC[0], TC[1], -0.07)

env = gym.make("handover-platform-basket-rand-cube-2cm-v0", cfg=cfg).unwrapped
env.reset()
print("\n위에서 내려다보는 시점. 테이블 70 x 50 cm.\n")
while simulation_app.is_running():
    env.step(torch.zeros((env.num_envs, 14), device=env.device))
simulation_app.close()
