#!/usr/bin/env python3
"""11-04 시험 (포스터에 반영 안 함): 시범 앞부분의 '준비 자세에서 가만히 있는 구간'을 잘라낸 LeRobot 데이터셋.

관측·행동 정의는 원본 변환(convert_t1.py / convert_tele30.py)과 똑같다. 다른 점은 각 시범에서
  [준비 자세 도착(6걸음) ... 두 팔 관절 1~5 중 하나라도 준비 자세에서 0.05 rad 넘게 움직이기 2걸음 전]
프레임을 빼는 것뿐이다. 원본 데이터셋은 건드리지 않는다.

  python convert_trim.py --task t1 | t2
"""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["t1", "t2"], required=True)
ap.add_argument("--settle", type=int, default=6)
ap.add_argument("--th", type=float, default=0.05)
ap.add_argument("--keep_before", type=int, default=2)
args = ap.parse_args()

JOINTS = [f"{s}_{j}" for s in ("left", "right")
          for j in ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint_1", "gripper_joint_2")]
CFG = {
    "t1": dict(src="/home/user/lerobot_task1/data/t1_teleop30_0720.hdf5",
               root=Path.home() / "lerobot_task1/data_trim/omx_task1_trim", repo="local/omx_task1_trim",
               env=[-0.156908, 0.393451, -0.387259, 0.477005, -0.28978, 0.32167],
               env_names=["yellow_x", "yellow_y", "green_x", "green_y", "basket_x", "basket_y"],
               text="put both cubes into the basket"),
    "t2": dict(src="/home/user/basket_put_diffusion_policy/data/teleop/handover_teleop30_1008.hdf5",
               root=Path.home() / "lerobot_task2/data/omx_task2_trim", repo="local/omx_task2_trim",
               env=[-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55],
               env_names=["cube_x", "cube_y", "platform_x", "platform_y", "basket_x", "basket_y"],
               text="handover the cube via the platform into the basket"),
}[args.task]
ENV = np.array(CFG["env"], np.float32)
ROOT = CFG["root"]
if ROOT.exists():
    shutil.rmtree(ROOT)
features = {
    "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINTS},
    "observation.environment_state": {"dtype": "float32", "shape": (6,), "names": CFG["env_names"]},
    "action": {"dtype": "float32", "shape": (14,), "names": JOINTS},
}
ds = LeRobotDataset.create(repo_id=CFG["repo"], fps=50, features=features, root=ROOT, robot_type="omx_dual", use_videos=False)
cut, total, lens = [], 0, []
with h5py.File(CFG["src"], "r") as f:
    names = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    names = [n for n in names if bool(f["data"][n].attrs.get("success", True))]
    for n in names:
        g = f["data"][n]
        obs = np.concatenate([g["obs/left_joint_pos"][:], g["obs/right_joint_pos"][:]], 1).astype(np.float32)
        act = g["actions"][:].astype(np.float32)
        arm = obs[:, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]]
        S = args.settle
        tg = next(t for t in range(S, len(arm)) if np.abs(arm[t] - arm[S]).max() > args.th)
        drop = set(range(S, max(S, tg - args.keep_before)))
        keep = [t for t in range(len(act)) if t not in drop]
        cut.append(len(drop)); total += len(act); lens.append(len(keep))
        for t in keep:
            ds.add_frame({"observation.state": obs[t], "observation.environment_state": ENV,
                          "action": act[t], "task": CFG["text"]})
        ds.save_episode()
ds.finalize()
meta = {"task": args.task, "source": CFG["src"], "episodes": len(names), "frames_before": total,
        "frames_after": int(sum(lens)), "cut_per_episode": cut, "cut_median": float(np.median(cut)),
        "rule": f"drop frames [{args.settle}, first t with |q-q[{args.settle}]|>{args.th} rad (joints1-5) - {args.keep_before})",
        "env_state": CFG["env"], "episode_len_max": int(max(lens))}
(ROOT.parent / f"meta_{args.task}_trim.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: v for k, v in meta.items() if k != "cut_per_episode"}, indent=2))
