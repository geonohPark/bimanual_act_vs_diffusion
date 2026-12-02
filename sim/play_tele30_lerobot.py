#!/usr/bin/env python3
"""텔레옵 30개(61.6cm 배치) 핸드오버 장면에서 LeRobot 정책(Diffusion / ACT)을 롤아웃한다.

lerobot 은 Python 3.12 이상이라 이 env(isaaclab51, 3.11)에서 불러올 수 없다. 정책은
~/lerobot_task2/policy_server.py (conda env act) 가 돌리고, 이 스크립트는 관측(관절각 14개)을 보내고
행동(14개)을 받아 env.step 에 넣는다.

--num_envs N 이면 env N 개를 한 묶음으로 동시에 돌린다 (정책도 N 개 관측을 한 번에 추론).
묶음은 함께 리셋하고, 각 env 는 처음 성공한 순간을 성공으로 기록한다. 그 뒤로는 계속 움직여도 결과에 쓰지 않는다.
도중에 env 가 종료(큐브 낙하 등)되면 Isaac Lab 이 그 env 만 자동 리셋해 정책의 관측 이력과 어긋나므로 실패로 확정한다.

순서: 1) 다른 터미널에서 policy_server.py 실행  2) 이 스크립트 실행
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="LeRobot policy rollout (tele30 handover).")
parser.add_argument("--task", type=str, default="handover-platform-basket-rand-cube-2cm-Play-v0")
parser.add_argument("--num_rollouts", type=int, default=1)
parser.add_argument("--num_envs", type=int, default=1, help="한 묶음에 동시에 돌릴 env 수")
parser.add_argument("--horizon", type=int, default=796, help="가장 긴 데모 길이")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--port", type=int, default=6010)
parser.add_argument("--print_every", type=int, default=100)
parser.add_argument("--cube_xy_range", type=float, default=0.0,
                    help="큐브 시작 위치에 x, y 각각 ±이 값(m)의 균일 무작위 오차. 0 이면 고정 (데이터 수집 조건)")
parser.add_argument("--obs_noise_ticks", type=float, default=0.0,
                    help="관절각 관측에 더하는 균일 잡음의 크기 (Dynamixel 엔코더 틱 단위, 1틱 = 2*pi/4096 rad). "
                         "회차·걸음·관절마다 독립. 회차 번호로 시드를 정해 모든 정책이 같은 잡음을 받는다. 0 이면 끔")
parser.add_argument("--dump_scene", action="store_true",
                    help="첫 묶음 리셋 직후 env 마다 USD 장면의 모든 물체 위치(env 원점 기준)를 비교해 다른 것을 찍는다")
parser.add_argument("--trace_every", type=int, default=0,
                    help="N 걸음마다 env 간 큐브 위치·관절각의 최대 차이와 env 별 큐브 위치를 찍는다 (0 = 끔)")
parser.add_argument("--debug", action="store_true", help="env 별 관측·큐브 위치를 주기적으로 찍는다")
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
import task_handover_platform_basket  # noqa: F401,E402  (61.6cm 배치 등록)

assert Path(task_handover_platform_basket.__file__).resolve().parent == HERE
sys.path.insert(0, str(HERE.parent / "double_put_lowdim_act"))
from common import build_flat_observation_from_env  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def observe(obs_dict, n: int, step: int) -> np.ndarray:
    """학습 데이터(convert_tele30.py)와 같은 14차원 x n: [왼팔 관절각 7, 오른팔 관절각 7], 기본 자세 대비 상댓값."""
    def col(key: str) -> np.ndarray:
        return obs_dict["policy"][key].detach().cpu().numpy().astype(np.float32).reshape(n, -1)
    state = np.concatenate([col("left_joint_pos"), col("right_joint_pos")], axis=1)
    if n == 1:   # 기존 1개 플레이어와 같은 관측인지 확인
        ref = build_flat_observation_from_env(
            obs_dict, "state_no_vel_phase_sincos_targets", step, args_cli.horizon,
            drop_phase=True, drop_cube=True, drop_target=True, right_arm_view="none", arm=None)
        assert np.array_equal(state[0], ref.astype(np.float32)), "관측 구성이 기존 플레이어와 다르다"
    return state


def place_cube(env, offsets_xy: np.ndarray) -> None:
    """리셋 직후 큐브를 '기준 위치 + 미리 정한 오차' 에 직접 놓는다.

    리셋 이벤트의 난수에 맡기면, 도중에 종료돼 자동 리셋되는 env 가 난수를 더 써서 정책마다 다음 묶음의
    큐브 위치가 달라진다. 오차 목록을 시드로 미리 만들어 두면 모든 정책이 같은 위치들로 평가된다.
    """
    cube = env.scene["yellow_cube"]
    state = cube.data.default_root_state.clone()
    state[:, :3] += env.scene.env_origins
    state[:, :2] += torch.as_tensor(offsets_xy, dtype=state.dtype, device=state.device)
    cube.write_root_state_to_sim(state)


TICK_RAD = 2.0 * np.pi / 4096.0  # Dynamixel X 시리즈 엔코더 1틱


def make_obs_noise(trial_ids, horizon: int) -> np.ndarray | None:
    """(n, horizon, 14) 관측 잡음. 회차 번호마다 고정된 시드라 정책·실행 방식과 무관하게 같은 값이 나온다."""
    a = float(args_cli.obs_noise_ticks) * TICK_RAD
    if a <= 0:
        return None
    return np.stack([np.random.default_rng([int(args_cli.seed), 7, int(t)]).uniform(-a, a, size=(horizon, 14))
                     for t in trial_ids]).astype(np.float32)


def dump_scene(env, n: int) -> None:
    """env 0 을 기준으로 모든 env 의 USD 물체 위치(env 원점 기준)와 관절·물체 상태를 비교한다."""
    import omni.usd
    from pxr import Usd, UsdGeom
    stage = omni.usd.get_context().get_stage()
    origins = env.scene.env_origins.detach().cpu().numpy()
    def poses(i):
        root = stage.GetPrimAtPath(f"/World/envs/env_{i}")
        out = {}
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Xformable):
                continue
            rel = str(prim.GetPath())[len(f"/World/envs/env_{i}"):]
            if rel.count("/") > 3:
                continue
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = np.array(m.ExtractTranslation(), dtype=np.float64) - origins[i]
            out[rel] = t
        return out
    ref = poses(0)
    print(f"[SCENE] env0 prims={len(ref)} origins span x[{origins[:,0].min():.2f},{origins[:,0].max():.2f}] "
          f"y[{origins[:,1].min():.2f},{origins[:,1].max():.2f}]", flush=True)
    worst = {}
    for i in range(1, n):
        pi = poses(i)
        for k in set(ref) | set(pi):
            if k not in ref or k not in pi:
                worst[k] = max(worst.get(k, 0), 9.99); continue
            worst[k] = max(worst.get(k, 0), float(np.abs(pi[k] - ref[k]).max()))
    bad = sorted(((v, k) for k, v in worst.items() if v > 1e-5), reverse=True)
    print(f"[SCENE] USD prim 위치 env 간 최대 차이 > 1e-5 m: {len(bad)}개", flush=True)
    for v, k in bad[:40]:
        print(f"[SCENE]   {v:.6f} m  {k}", flush=True)
    for name in env.scene.keys():
        a = env.scene[name]
        if hasattr(a, "data") and hasattr(a.data, "root_pos_w"):
            rp = (a.data.root_pos_w - env.scene.env_origins).detach().cpu().numpy()
            msg = f"[SCENE] {name} root_pos 최대 차이 {np.abs(rp - rp[0]).max():.2e}"
            if hasattr(a.data, "joint_pos"):
                jp = a.data.joint_pos.detach().cpu().numpy()
                msg += f"  joint_pos 최대 차이 {np.abs(jp - jp[0]).max():.2e}"
            print(msg, flush=True)


def trace(env, n: int, step: int, state: np.ndarray, action: np.ndarray) -> None:
    cube = (env.scene["yellow_cube"].data.root_pos_w - env.scene.env_origins).detach().cpu().numpy()
    np.set_printoptions(precision=4, suppress=True, linewidth=250)
    print(f"[TRACE] step={step} obs차 {np.abs(state - state[0]).max():.2e} act차 {np.abs(action - action[0]).max():.2e} "
          f"cube차 {np.abs(cube - cube[0]).max():.2e}", flush=True)
    print(f"[TRACE] step={step} cube_xyz(mm, env0 대비) " + " ".join(
        f"{i}:{(cube[i]-cube[0])[0]*1000:+.1f},{(cube[i]-cube[0])[1]*1000:+.1f},{(cube[i]-cube[0])[2]*1000:+.1f}" for i in range(n)), flush=True)


TRAJ_CUBES = ("yellow_cube",)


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


def run_batch(env, conn, success_term, n: int, offsets_xy: np.ndarray, noise: np.ndarray | None = None) -> list[bool]:
    obs_dict, _ = env.reset()
    if np.any(offsets_xy != 0):   # 오차 0 이면 리셋 이벤트가 놓은 그대로 둔다 (데모 수집 조건과 똑같이)
        place_cube(env, offsets_xy)
    conn.send(("reset",)); conn.recv()
    if args_cli.dump_scene and not getattr(run_batch, "_dumped", False):
        dump_scene(env, n); run_batch._dumped = True
    cube0 = (env.scene["yellow_cube"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).cpu().numpy()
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
        assert state.shape == (n, 14), state.shape
        conn.send(("act_batch", state.tolist()))   # 두 env 의 numpy 버전이 달라 배열 대신 리스트로 주고받는다
        action = np.asarray(conn.recv(), np.float32).reshape(n, 14)
        if args_cli.trace_every and step % int(args_cli.trace_every) == 0:
            trace(env, n, step, state, action)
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
        if args_cli.debug and step % 100 == 0:
            cube = (env.scene["yellow_cube"].data.root_pos_w[:, :3] - env.scene.env_origins[:, :3]).cpu().numpy()
            np.set_printoptions(precision=4, suppress=True, linewidth=200)
            for i in range(n):
                print(f"[DBG] step={step} env={i} obs={state[i, :7]} act={action[i, :7]} cube={cube[i]}", flush=True)
        if int(args_cli.print_every) > 0 and step % int(args_cli.print_every) == 0:
            print(f"[PLAY] step={step:04d} success={int(success.sum())}/{n} finished={int(finished.sum())}/{n}", flush=True)
        if finished.all():
            break
    run_batch.last = (traj, end_step)
    run_batch.diag = diag
    return success.tolist(), cube0


def main() -> None:
    n = int(args_cli.num_envs)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    r = float(args_cli.cube_xy_range)
    # 리셋 이벤트는 고정 위치 그대로 두고(태스크 기본값), 오차는 place_cube 가 미리 정한 목록대로 넣는다
    success_term = env_cfg.terminations.success
    env_cfg.terminations.success = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)
    env.seed(args_cli.seed)

    conn = Client(("127.0.0.1", args_cli.port), authkey=b"omx-task2")
    print(f"[INFO] policy server: {conn.recv()['desc']}", flush=True)
    print(f"[INFO] num_envs={n} num_rollouts={args_cli.num_rollouts} cube_xy_range=±{r * 1000:.1f}mm "
          f"obs_noise=±{args_cli.obs_noise_ticks} ticks (±{args_cli.obs_noise_ticks * 2 * np.pi / 4096:.5f} rad)", flush=True)

    results: list[bool] = []
    trajs, ends = [], []
    diags = []
    batches = math.ceil(int(args_cli.num_rollouts) / n)
    offsets = np.random.default_rng(args_cli.seed).uniform(-r, r, size=(batches * n, 2)).astype(np.float32)
    for b in range(batches):
        t0 = time.time()
        noise = make_obs_noise(range(b * n, (b + 1) * n), int(args_cli.horizon))
        res, cube0 = run_batch(env, conn, success_term, n, offsets[b * n:(b + 1) * n], noise)
        res = res[: int(args_cli.num_rollouts) - len(results)]   # 마지막 묶음에서 넘치는 env 는 버린다
        if args_cli.traj_out:
            k = len(res)
            trajs.append(run_batch.last[0][:k]); ends.append(run_batch.last[1][:k])
        if args_cli.diag_out:
            diags.append({kk: vv[:len(res)] for kk, vv in run_batch.diag.items()})
        for ok, (cx, cy) in zip(res, cube0):
            print(f"[INFO] Trial {len(results)}: {ok}  cube0=({cx:.5f},{cy:.5f})", flush=True)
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
