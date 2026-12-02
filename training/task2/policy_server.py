#!/usr/bin/env python3
"""LeRobot 정책 서버 (conda env `act`, Python 3.12).

Isaac Sim(isaaclab51, Python 3.11)은 lerobot 을 불러올 수 없어서, 정책은 이 프로세스에서 돌리고
관측·행동만 로컬 소켓으로 주고받는다. 정책 쪽 처리는 lerobot-eval 과 같다:
  preprocessor(관측) -> policy.select_action -> postprocessor(행동)
관측 큐(n_obs_steps)와 행동 큐(n_action_steps)는 LeRobot 정책이 내부에서 관리한다.

사용:
  python policy_server.py --policy runs/diffusion/checkpoints/last/pretrained_model
  python policy_server.py --policy runs/act/checkpoints/last/pretrained_model --temporal_ensemble_coeff 0.01
"""
from __future__ import annotations

import argparse
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

AUTHKEY = b"omx-task2"
ENV_STATE = np.array([-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55], np.float32)  # convert_tele30.py 와 같은 상수 (과제 2)
# 과제 1 처럼 다른 데이터셋으로 학습한 정책은 --env_state 로 그 데이터셋의 상수를 준다 (변환 스크립트가 출력한 값)


def load(path: str, device: str, temporal_ensemble_coeff: float | None, n_action_steps: int | None,
         ddim_steps: int | None = None):
    path = str(Path(path).expanduser().resolve())
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.device = device
    if temporal_ensemble_coeff is not None:          # ACT 원 논문의 시간 앙상블 (매 걸음 예측)
        cfg.temporal_ensemble_coeff = temporal_ensemble_coeff
        cfg.n_action_steps = 1
    elif n_action_steps is not None:
        cfg.n_action_steps = n_action_steps
    if ddim_steps is not None:                       # Diffusion 전용: 원 논문 실물 실험 방식 (DDPM 100 학습 -> DDIM 추론)
        cfg.noise_scheduler_type = "DDIM"
        cfg.num_inference_steps = ddim_steps
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--temporal_ensemble_coeff", type=float, default=None)
    ap.add_argument("--n_action_steps", type=int, default=None)
    ap.add_argument("--ddim_steps", type=int, default=None,
                    help="Diffusion 전용. 주면 추론을 DDIM N단계로 (원 논문 실물 실험은 10). 기본은 학습과 같은 DDPM 100단계")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--env_state", type=str, default=None,
                    help="쉼표로 구분한 6개 값. 학습 데이터의 observation.environment_state 상수 (기본: 과제 2 값)")
    args = ap.parse_args()
    global ENV_STATE
    if args.env_state:
        ENV_STATE = np.array([float(v) for v in args.env_state.split(",")], np.float32)
        assert ENV_STATE.shape == (6,), ENV_STATE

    torch.manual_seed(args.seed)
    policy, pre, post, cfg = load(args.policy, args.device, args.temporal_ensemble_coeff, args.n_action_steps,
                                  args.ddim_steps)
    desc = (f"type={cfg.type} n_obs_steps={cfg.n_obs_steps} n_action_steps={cfg.n_action_steps} "
            f"temporal_ensemble_coeff={getattr(cfg, 'temporal_ensemble_coeff', None)} "
            f"scheduler={getattr(cfg, 'noise_scheduler_type', None)} inference_steps={getattr(cfg, 'num_inference_steps', None)}")
    print(f"[SERVER] {desc}", flush=True)
    print(f"[SERVER] environment_state = {ENV_STATE.tolist()}", flush=True)

    with Listener(("127.0.0.1", args.port), authkey=AUTHKEY) as listener:
        print(f"[SERVER] 대기 중 127.0.0.1:{args.port}", flush=True)
        while True:
            with listener.accept() as conn:
                print("[SERVER] 클라이언트 연결", flush=True)
                conn.send({"desc": desc})
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        print("[SERVER] 클라이언트 종료", flush=True)
                        break
                    if msg[0] == "reset":
                        policy.reset()
                        conn.send("ok")
                    elif msg[0] == "act":
                        state = np.asarray(msg[1], np.float32)
                        obs = {"observation.state": torch.from_numpy(state)[None],
                               "observation.environment_state": torch.from_numpy(ENV_STATE)[None]}
                        with torch.no_grad():
                            action = post(policy.select_action(pre(obs)))
                        # numpy 배열을 그대로 보내면 numpy 1.x(isaaclab51)가 numpy 2.x 피클을 못 푼다 -> 리스트로 보낸다
                        conn.send(action[0].detach().cpu().float().tolist())
                    elif msg[0] == "act_batch":
                        # env N 개를 한 번에: (N, 14) 관측 -> (N, 14) 행동. LeRobot 정책의 관측·행동 큐는 배치 축을 그대로 다룬다
                        state = torch.as_tensor(np.asarray(msg[1], np.float32))
                        env_state = torch.from_numpy(ENV_STATE)[None].expand(state.shape[0], -1).contiguous()
                        with torch.no_grad():
                            action = post(policy.select_action(pre({"observation.state": state,
                                                                    "observation.environment_state": env_state})))
                        conn.send(action.detach().cpu().float().tolist())


if __name__ == "__main__":
    main()
