#!/usr/bin/env python3
"""과제 1 고정 위치 스크립트 데모(30개) HDF5 -> LeRobot 데이터셋 (영상 없음, 50fps). 과제 2 의 convert_tele30.py 와 같은 형식.

observation.state             : 관절각 14개 (기본 자세 대비 상댓값, 왼팔 7 + 오른팔 7)
observation.environment_state : 고정된 물체 위치 6개 상수 (노란 큐브 xy, 초록 큐브 xy, 바구니 xy; 월드 좌표).
                                모든 프레임·데모에서 같은 값이라 정보는 없다 (LeRobot 입력 요건). 데모마다 다르면 중단한다.
action                        : 시뮬이 받는 정책 출력 14개 (목표각 = 기본자세 + 0.25 * action)
마지막에 정책 서버용 --env_state 값과 평가용 --horizon(가장 긴 데모 길이)을 출력하고 meta_t1.json 에 저장한다.

  python convert_t1.py --src data/t1_fixed30.hdf5 [--overwrite]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--root", default=str(Path.home() / "lerobot_task1/data/omx_task1_fixed"))
ap.add_argument("--overwrite", action="store_true")
ap.add_argument("--allow_object_spread", action="store_true",
                help="큐브 시작 위치가 데모마다 달라도 진행한다 (텔레옵 데이터). environment_state 상수는 평균 위치")
ap.add_argument("--repo_id", default="local/omx_task1_fixed")
ap.add_argument("--max_episodes", type=int, default=0,
                help="앞에서부터 이 개수만 쓴다 (0 = 전부). 생성기가 묶음 단위(24개)로 저장해 요청보다 많이 나올 수 있다")
args = ap.parse_args()
ROOT = Path(args.root)
JOINTS = [f"{s}_{j}" for s in ("left", "right")
          for j in ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper_joint_1", "gripper_joint_2")]

with h5py.File(args.src, "r") as f:
    names = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    names = [n for n in names if bool(f["data"][n].attrs.get("success", True))]
    total_available = len(names)
    if args.max_episodes > 0:
        names = names[: args.max_episodes]
    pos = {o: np.array([f["data"][n][f"initial_state/rigid_object/{o}/root_pose"][0][:2] for n in names])
           for o in ("yellow_cube", "green_cube", "basket")}
    spread = {o: float(p.std(0).max()) for o, p in pos.items()}
    if max(spread.values()) > 1e-5 and not args.allow_object_spread:
        sys.exit(f"물체 시작 위치가 데모마다 다르다 (고정 데이터가 아니다): {spread}")
    env_state = np.concatenate([pos["yellow_cube"].mean(0), pos["green_cube"].mean(0), pos["basket"].mean(0)]).astype(np.float32)
    lens = [f["data"][n]["actions"].shape[0] for n in names]
    o0 = np.concatenate([f["data"][names[0]]["obs/left_joint_pos"][0], f["data"][names[0]]["obs/right_joint_pos"][0]])
    if np.abs(o0).max() > 1e-4:
        sys.exit(f"첫 관측이 0 이 아니다 — 관절각이 기본 자세 대비 상댓값이 아닐 수 있다: {o0}")

    if ROOT.exists():
        if not args.overwrite:
            sys.exit(f"{ROOT} 가 이미 있다. 다시 만들려면 --overwrite")
        shutil.rmtree(ROOT)
    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINTS},
        "observation.environment_state": {"dtype": "float32", "shape": (6,),
                                          "names": ["yellow_x", "yellow_y", "green_x", "green_y", "basket_x", "basket_y"]},
        "action": {"dtype": "float32", "shape": (14,), "names": JOINTS},
    }
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=50, features=features, root=ROOT,
                               robot_type="omx_dual", use_videos=False)
    for n in names:
        g = f["data"][n]
        obs = np.concatenate([g["obs/left_joint_pos"][:], g["obs/right_joint_pos"][:]], 1).astype(np.float32)
        act = g["actions"][:].astype(np.float32)
        for t in range(len(act)):
            ds.add_frame({"observation.state": obs[t], "observation.environment_state": env_state,
                          "action": act[t], "task": "put both cubes into the basket"})
        ds.save_episode()
    ds.finalize()

meta = {"source": str(Path(args.src).resolve()), "episodes": len(names), "episodes_available": total_available,
        "episode_names": [names[0], names[-1]], "frames": int(sum(lens)),
        "episode_len_min": int(min(lens)), "episode_len_max": int(max(lens)),
        "env_state": [round(float(v), 6) for v in env_state], "object_start_spread_m": spread}
(ROOT.parent / "meta_t1.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print("ENV_STATE_ARG=" + ",".join(f"{v:.6f}" for v in env_state))
print(f"HORIZON={max(lens)}")
