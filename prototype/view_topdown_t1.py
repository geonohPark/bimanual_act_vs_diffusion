#!/usr/bin/env python3
"""과제 1 (독립 병렬) 환경을 바로 위에서 내려다보며 띄운다.

핸드오버용 view_topdown.py 의 과제 1 판본. 비스듬한 기본 시점에서는 원근 때문에 좌우
여백을 눈으로 못 가리므로 카메라를 테이블 중심 바로 위에 둔다.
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
import task_double_put_black_green_table_basket as t1  # noqa: F401

cfg = t1.make_env_cfg()
cfg.scene.num_envs = 1                 # 기본값은 학습용이라 수십 개가 깔린다
TC = (-0.364346, 0.480)
cfg.viewer.eye = (TC[0], TC[1] - 0.02, 1.30)
cfg.viewer.lookat = (TC[0], TC[1], -0.07)

ids = [k for k in gym.registry if "double-put" in k and "Play" not in k]
task_id = ids[0] if ids else None
print(f"\n과제 1 태스크: {task_id}\n")
env = gym.make(task_id, cfg=cfg).unwrapped
env.reset()
print("위에서 내려다보는 시점. 테이블 70 x 50 cm.\n")
while simulation_app.is_running():
    env.step(torch.zeros((env.num_envs, 14), device=env.device))
simulation_app.close()
