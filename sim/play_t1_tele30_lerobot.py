#!/usr/bin/env python3
"""과제 1 (독립 병렬) 을 텔레옵 데이터의 장면 (61.6cm 배치, robomimic_tele30) 에서 LeRobot 정책으로 롤아웃한다.

robomimic/play_t1_lerobot.py (55cm 판) 와 같은 클라이언트이고 장면만 다르다:
  - 장면: 이 폴더의 task_double_put_black_green_table_basket.py (텔레옵 30개를 모은 PC 의 장면, 바구니 (-0.290, 0.322))
  - 큐브 두 개를 --yellow_xy / --green_xy 위치에 고정한다 (텔레옵 데이터의 평균 시작 위치). 리셋 무작위 범위는 0.
  - 관측: 관절각 14 (기본 자세 대비 상댓값). environment_state 상수는 정책 서버가 --env_state 로 넣는다.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="LeRobot policy rollout (task 1, basket put, 61.6cm teleop scene).")
parser.add_argument("--yellow_xy", type=str, required=True, help="노란 큐브 고정 위치 x,y (월드, m)")
parser.add_argument("--green_xy", type=str, required=True, help="초록 큐브 고정 위치 x,y (월드, m)")
parser.add_argument("--cube_xy_range", type=float, default=0.0,
                    help="두 큐브의 시작 위치에 x, y 각각 ±이 값(m)의 균일 오차 (큐브마다 독립). 회차 번호로 시드를 정해 "
                         "모든 정책이 같은 위치들로 평가된다. 0 이면 고정")
parser.add_argument("--task", type=str, default="double-put-black-green-table-basket-rand-cubes-2cm-Play-v0")
parser.add_argument("--num_rollouts", type=int, default=1)
parser.add_argument("--num_envs", type=int, default=1, help="한 묶음에 동시에 돌릴 env 수")
parser.add_argument("--horizon", type=int, required=True, help="가장 긴 데모 길이 (convert_t1.py 출력값)")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--port", type=int, default=6010)
parser.add_argument("--print_every", type=int, default=100)
parser.add_argument("--obs_noise_ticks", type=float, default=0.0,
                    help="관절각 관측에 더하는 균일 잡음 (Dynamixel 엔코더 틱 단위, 1틱 = 2*pi/4096 rad). 0 이면 끔")
parser.add_argument("--diag_out", type=str, default="",
                    help="주면 회차마다 매 걸음 행동·관절각·양팔 링크 위치·큐브 위치를 이 npz 에 저장 (실패 원인 분석용, 동작에는 영향 없음)")
parser.add_argument("--traj_out", type=str, default="",
                    help="주면 회차마다 매 걸음 큐브 위치(env 원점 기준, m)를 이 npz 에 저장한다 (단계별 실패 분석용, 동작에는 영향 없음)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task_double_put_black_green_table_basket  # noqa: F401,E402  (61.6cm 텔레옵 과제 1 장면 등록)

assert Path(task_double_put_black_green_table_basket.__file__).resolve().parent == HERE
sys.path.insert(0, str(HERE.parent / "double_put_lowdim_act"))
from common import build_flat_observation_from_env  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TICK_RAD = 2.0 * np.pi / 4096.0  # Dynamixel X 시리즈 엔코더 1틱
# 텔레옵 데이터 initial_state 의 로봇 베이스 위치 (과제 2 텔레옵 장면 task_handover_platform_basket.py 와 같은 값)
ROBOT_LEFT_POS = (-0.004937560014069642, 0.30000000447034836, -0.06959827387137413)
ROBOT_RIGHT_POS = (-0.6205521224017949, 0.30000000447034836, -0.0648997224475224)
BASKET_XY = (-0.28978, 0.32167)


def check_layout(env, yxy, gxy) -> None:
    """리셋 직후 env 0 의 로봇·큐브·바구니 위치가 데이터와 1mm 안에서 같은지 확인하고, 아니면 중단한다."""
    o = env.scene.env_origins[0].cpu().numpy()
    want = {"robot_left": ROBOT_LEFT_POS[:2], "robot_right": ROBOT_RIGHT_POS[:2], "yellow_cube": yxy,
            "green_cube": gxy, "basket": BASKET_XY}
    for name, w in want.items():
        got = env.scene[name].data.root_pos_w[0].cpu().numpy()[:2] - o[:2]
        err = float(np.abs(got - np.asarray(w)).max())
        print(f"[LAYOUT] {name:12s} {np.round(got, 4)}  기대 {np.round(w, 4)}  차 {err * 1000:.2f} mm", flush=True)
        if err > 1e-3:
            raise SystemExit(f"장면 배치가 데이터와 다르다: {name} {err * 1000:.1f} mm")


def observe(obs_dict, n: int, step: int) -> np.ndarray:
    """학습 데이터(convert_t1.py)와 같은 14차원 x n: [왼팔 관절각 7, 오른팔 관절각 7], 기본 자세 대비 상댓값."""
    def col(key: str) -> np.ndarray:
        return obs_dict["policy"][key].detach().cpu().numpy().astype(np.float32).reshape(n, -1)
    state = np.concatenate([col("left_joint_pos"), col("right_joint_pos")], axis=1)
    if n == 1:   # 기존 1개 플레이어와 같은 관측인지 확인
        ref = build_flat_observation_from_env(
            obs_dict, "state_no_vel_phase_sincos_targets", step, args_cli.horizon,
            drop_phase=True, drop_cube=True, drop_target=True, right_arm_view=None, arm=None)
        assert np.array_equal(state[0], ref.astype(np.float32)), "관측 구성이 기존 플레이어와 다르다"
    return state


def make_obs_noise(trial_ids, horizon: int) -> np.ndarray | None:
    """(n, horizon, 14) 관측 잡음. 회차 번호마다 고정된 시드라 정책·실행 방식과 무관하게 같은 값이 나온다."""
    a = float(args_cli.obs_noise_ticks) * TICK_RAD
    if a <= 0:
        return None
    return np.stack([np.random.default_rng([int(args_cli.seed), 7, int(t)]).uniform(-a, a, size=(horizon, 14))
                     for t in trial_ids]).astype(np.float32)


def cube_xy(env, name: str) -> np.ndarray:
    return (env.scene[name].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).cpu().numpy()


def place_cube(env, name: str, offsets_xy: np.ndarray) -> None:
    """리셋 직후 큐브를 '고정 위치 + 미리 정한 오차' 에 직접 놓는다 (리셋 난수에 맡기면 정책마다 위치가 어긋날 수 있다)."""
    cube = env.scene[name]
    state = cube.data.default_root_state.clone()
    state[:, :3] += env.scene.env_origins
    state[:, :2] += torch.as_tensor(offsets_xy, dtype=state.dtype, device=state.device)
    cube.write_root_state_to_sim(state)


TRAJ_CUBES = ("yellow_cube", "green_cube")


def cube_pos(env) -> np.ndarray:
    """(n, 큐브 수, 3) 큐브 위치, env 원점 기준."""
    return np.stack([(env.scene[c].data.root_pos_w[:, :3] - env.scene.env_origins[:, :3]).detach().cpu().numpy()
                     for c in TRAJ_CUBES], axis=1)


def diag_frame(env, n: int) -> dict:
    """한 걸음의 진단 값 (env 원점 기준 위치)."""
    o = env.scene.env_origins[:, None, :3]
    out = {}
    for arm in ("robot_left", "robot_right"):
        r = env.scene[arm]
        out[f"{arm}_q"] = r.data.joint_pos.detach().cpu().numpy()
        out[f"{arm}_body"] = (r.data.body_pos_w[:, :, :3] - o).detach().cpu().numpy()
    out["cube"] = cube_pos(env)
    return out


def run_batch(env, conn, success_term, n: int, noise: np.ndarray | None = None, offsets=None):
    obs_dict, _ = env.reset()
    if offsets is not None:
        place_cube(env, "yellow_cube", offsets[0])
        place_cube(env, "green_cube", offsets[1])
    conn.send(("reset",)); conn.recv()
    if not getattr(run_batch, "_checked", False) and offsets is None:
        check_layout(env, [float(v) for v in args_cli.yellow_xy.split(",")], [float(v) for v in args_cli.green_xy.split(",")])
        run_batch._checked = True
    y0, g0 = cube_xy(env, "yellow_cube"), cube_xy(env, "green_cube")
    success = np.zeros(n, bool)
    finished = np.zeros(n, bool)          # 성공 또는 실패가 확정된 env
    traj = np.full((n, int(args_cli.horizon) + 1, len(TRAJ_CUBES), 3), np.nan, np.float32) if args_cli.traj_out else None
    end_step = np.full(n, -1, np.int32)
    H = int(args_cli.horizon)
    diag = None
    if args_cli.diag_out:
        f0 = diag_frame(env, n)
        diag = {k: np.full((n, H + 1) + v.shape[1:], np.nan, np.float32) for k, v in f0.items()}
        diag['action'] = np.full((n, H, 14), np.nan, np.float32)
        for k, v in f0.items():
            diag[k][:, 0] = v
    if traj is not None:
        traj[:, 0] = cube_pos(env)
    for step in range(int(args_cli.horizon)):
        state = observe(obs_dict, n, step)
        if noise is not None:
            state = state + noise[:, step]
        conn.send(("act_batch", state.tolist()))   # 두 env 의 numpy 버전이 달라 배열 대신 리스트로 주고받는다
        action = np.asarray(conn.recv(), np.float32).reshape(n, 14)
        obs_dict, _, terminated, truncated, _ = env.step(torch.from_numpy(action).to(env.device))

        if diag is not None:
            lv = ~finished
            diag['action'][lv, step] = action[lv]
            for k, v in diag_frame(env, n).items():
                diag[k][lv, step + 1] = v[lv]
        if traj is not None:
            live = ~finished
            traj[live, step + 1] = cube_pos(env)[live]
        ok = success_term.func(env, **success_term.params).detach().cpu().numpy().astype(bool).reshape(n)
        newly = ok & ~finished
        success |= newly
        finished |= newly
        ended = (terminated | truncated).detach().cpu().numpy().astype(bool).reshape(n) & ~finished
        end_step[(newly | ended) & (end_step < 0)] = step
        finished |= ended                  # 자동 리셋된 env 는 실패로 확정
        for i in np.flatnonzero(newly):
            print(f"[PLAY] env {i} success at step={step}", flush=True)
        for i in np.flatnonzero(ended):
            print(f"[PLAY] env {i} terminated at step={step}", flush=True)
        if int(args_cli.print_every) > 0 and step % int(args_cli.print_every) == 0:
            print(f"[PLAY] step={step:04d} success={int(success.sum())}/{n} finished={int(finished.sum())}/{n}", flush=True)
        if finished.all():
            break
    run_batch.last = (traj, end_step)
    run_batch.diag = diag
    return success.tolist(), y0, g0


def main() -> None:
    n = int(args_cli.num_envs)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    # 로봇 베이스를 텔레옵 데이터를 모은 배치(61.6cm)로. 이 폴더의 과제 1 장면은 바구니만 61.6cm 이고
    # 로봇은 omx_dual 기본값(55cm)이라, 지정하지 않으면 왼팔이 8.4cm 어긋난다 (verify_t1_tele30_env.py 로 확인).
    env_cfg.scene.robot_left.init_state.pos = ROBOT_LEFT_POS
    env_cfg.scene.robot_right.init_state.pos = ROBOT_RIGHT_POS
    # 큐브 두 개를 텔레옵 데이터의 평균 시작 위치에 고정 (리셋 무작위 범위 0)
    for name, xy in (("yellow", args_cli.yellow_xy), ("green", args_cli.green_xy)):
        x, y = (float(v) for v in xy.split(","))
        ev = getattr(env_cfg.events, f"reset_{name}_cube_position")
        pr = dict(ev.params.get("pose_range", {}))
        pr.update({"x": (0.0, 0.0), "y": (0.0, 0.0)})
        ev.params["pose_range"] = pr
        cube = getattr(env_cfg.scene, f"{name}_cube")
        cube.init_state.pos = (x, y, float(cube.init_state.pos[2]))
    success_term = env_cfg.terminations.success
    env_cfg.terminations.success = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)
    env.seed(args_cli.seed)

    conn = Client(("127.0.0.1", args_cli.port), authkey=b"omx-task2")
    print(f"[INFO] policy server: {conn.recv()['desc']}", flush=True)
    print(f"[INFO] task1 num_envs={n} num_rollouts={args_cli.num_rollouts} horizon={args_cli.horizon} "
          f"yellow={args_cli.yellow_xy} green={args_cli.green_xy} "
          f"obs_noise=±{args_cli.obs_noise_ticks} ticks (±{args_cli.obs_noise_ticks * TICK_RAD:.5f} rad)", flush=True)

    results: list[bool] = []
    trajs, ends = [], []
    diags = []
    batches = math.ceil(int(args_cli.num_rollouts) / n)
    r = float(args_cli.cube_xy_range)
    off_y = np.random.default_rng([int(args_cli.seed), 21]).uniform(-r, r, size=(batches * n, 2)).astype(np.float32)
    off_g = np.random.default_rng([int(args_cli.seed), 22]).uniform(-r, r, size=(batches * n, 2)).astype(np.float32)
    print(f"[INFO] cube_xy_range=±{r * 1000:.1f}mm (두 큐브 독립, 시드 {args_cli.seed})", flush=True)
    for b in range(batches):
        t0 = time.time()
        noise = make_obs_noise(range(b * n, (b + 1) * n), int(args_cli.horizon))
        offs = (off_y[b * n:(b + 1) * n], off_g[b * n:(b + 1) * n]) if r > 0 else None
        res, y0, g0 = run_batch(env, conn, success_term, n, noise, offs)
        res = res[: int(args_cli.num_rollouts) - len(results)]
        if args_cli.traj_out:
            k = len(res)
            trajs.append(run_batch.last[0][:k]); ends.append(run_batch.last[1][:k])
        if args_cli.diag_out:
            diags.append({kk: vv[:len(res)] for kk, vv in run_batch.diag.items()})
        for ok, yy, gg in zip(res, y0, g0):
            print(f"[INFO] Trial {len(results)}: {ok}  yellow0=({yy[0]:.5f},{yy[1]:.5f}) green0=({gg[0]:.5f},{gg[1]:.5f})",
                  flush=True)
            results.append(bool(ok))
        print(f"[INFO] batch {b + 1}/{batches}: {sum(res)}/{len(res)} 성공 ({time.time() - t0:.0f}s), "
              f"누적 {results.count(True)}/{len(results)}", flush=True)

    if args_cli.diag_out:
        bn = {a: list(env.scene[a].body_names) for a in ('robot_left', 'robot_right')}
        jn = {a: list(env.scene[a].joint_names) for a in ('robot_left', 'robot_right')}
        np.savez_compressed(args_cli.diag_out, success=np.asarray(results),
                            end_step=np.concatenate(ends) if ends else np.asarray([]),
                            body_names_left=np.asarray(bn['robot_left']), body_names_right=np.asarray(bn['robot_right']),
                            joint_names=np.asarray(jn['robot_left']), cubes=np.asarray(TRAJ_CUBES),
                            **{kk: np.concatenate([d[kk] for d in diags]) for kk in diags[0]})
        print(f'[INFO] 진단 기록 저장: {args_cli.diag_out}', flush=True)
    if args_cli.traj_out:
        np.savez_compressed(args_cli.traj_out, traj=np.concatenate(trajs), end_step=np.concatenate(ends),
                            success=np.asarray(results), cubes=np.asarray(TRAJ_CUBES))
        print(f"[INFO] 큐브 궤적 저장: {args_cli.traj_out}", flush=True)
    print(f"Successful trials: {results.count(True)}, out of {len(results)}", flush=True)
    print(f"Success rate: {results.count(True) / max(len(results), 1)}", flush=True)
    print(f"Trial Results: {results}", flush=True)
    conn.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
