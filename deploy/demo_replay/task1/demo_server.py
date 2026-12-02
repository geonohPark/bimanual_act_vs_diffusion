#!/usr/bin/env python3
"""텔레옵 시범 재생 서버 — 정책 서버와 같은 TCP 프로토콜(omx-policy-tcp/1)로, 정책 대신 기록된 시범 행동을 한 걸음씩 돌려준다.

  python demo_server.py --demo 0 --port 7002            # 0~29 번 시범
  python demo_server.py --list                          # 시범 목록과 길이

ROS 브리지는 정책 서버를 쓸 때와 똑같이 붙이면 된다:
  → {"cmd":"reset"}                     재생 위치를 처음으로
  → {"cmd":"step", "observation_state":[14], "observation_environment_state":[6]}
  ← {"ok":true, "action":[14], ...}       기록된 행동 (정책 출력과 같은 단위: 역정규화된 raw action)
서보 목표각 = 기본자세 + 0.25 × action → 관절제한으로 클립 (hw_spec.json, 정책 서버와 같은 변환). 50 Hz 로 보낸다.
관측은 형식만 확인하고 행동에는 쓰지 않는다 (개루프 재생). 시범이 끝나면 마지막 행동을 계속 돌려주고 "done": true.
torch 불필요 (numpy 만).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common.server import add_server_args, serve  # noqa: E402


class DemoRuntime:
    name = "demo_replay"
    device = "cpu"
    default_seed = 0

    def __init__(self, demo: int):
        d = np.load(HERE / "demos.npz", allow_pickle=False)
        self.names = [str(x) for x in d["names"]]
        if not 0 <= demo < len(self.names):
            raise SystemExit(f"--demo 는 0 ~ {len(self.names) - 1}")
        self.demo = demo
        self.actions = d[f"actions_{demo:02d}"].astype(np.float32)
        self.spec = json.loads((HERE / "hw_spec.json").read_text(encoding="utf-8"))
        self.policy_step = 0

    def warmup(self, n):
        return {"first_ms": 0.0, "warm_ms": 0.0}

    def reset(self, seed=0):
        self.policy_step = 0

    def _check(self, state, env):
        if len(state) != 14 or len(env) != 6:
            raise ValueError(f"observation_state 14개, observation_environment_state 6개가 필요하다 (받음 {len(state)}, {len(env)})")

    def step(self, state, env):
        self._check(state, env)
        t = min(self.policy_step, len(self.actions) - 1)
        out = {"action": self.actions[t].tolist(), "new_inference": False, "policy_step": self.policy_step,
               "inference_ms": 0.0, "queue_remaining": max(0, len(self.actions) - 1 - self.policy_step),
               "done": self.policy_step >= len(self.actions) - 1}
        self.policy_step += 1
        return out

    def predict_chunk(self, state, env, seed=0):
        self._check(state, env)
        t = min(self.policy_step, len(self.actions) - 1)
        return {"chunk": self.actions[t:t + 16].tolist(), "executed_indices": [0, 16]}

    def health(self):
        return {"policy": "demo_replay", "runtime": "standalone", "uses_lerobot": False, "demo": self.demo,
                "demo_name": self.names[self.demo], "length_steps": int(len(self.actions)),
                "seconds": round(len(self.actions) / 50.0, 2), "control_rate_hz": 50, "obs_dim": 20, "action_dim": 14,
                "device": "cpu", "policy_step": self.policy_step}


def main():
    ap = argparse.ArgumentParser(description="텔레옵 시범 재생 서버 (정책 서버와 같은 TCP 프로토콜)")
    ap.add_argument("--demo", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    add_server_args(ap)
    if "--list" in sys.argv:
        d = np.load(HERE / "demos.npz")
        for i, n in enumerate(d["names"]):
            print(f"{i:2d}  {n}  {len(d[f'actions_{i:02d}'])} steps ({len(d[f'actions_{i:02d}']) / 50:.1f} s)")
        return
    args = ap.parse_args()
    serve(DemoRuntime(args.demo), args)


if __name__ == "__main__":
    main()
