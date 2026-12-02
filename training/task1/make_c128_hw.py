#!/usr/bin/env python3
"""가벼운 Diffusion (U-Net 128/256/512) 두 개를 실물 이식 꾸러미 한 폴더로 묶는다 (학습 PC, conda env act).

  python make_c128_hw.py                      # 학습 끝난 c128 모델 -> ~/diffusion_c128_hw
  python make_c128_hw.py --no_reference ...   # LeRobot 기준 출력(GPU 필요) 없이 묶기만 (구성 시험용)

과제 2 standalone_deploy (~/task2_final/standalone_deploy, LeRobot 없이 torch+numpy+safetensors 로 실행) 와
같은 실행 코드를 쓰고, 과제마다 다른 것만 바꾼다:
  - common/spec.py 의 TRAINING_ENV_STATE (학습 데이터의 environment_state 상수)
  - diffusion/ 의 가중치·정규화·model_config.json·hw_spec.json·demo_check.npz
  - tests/reference_diffusion_seed2026*.npz (LeRobot 0.6.1 출력, 대상 PC 에서 수치 비교용)
원본 체크포인트는 읽기만 한다.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
SRC_DEPLOY = HOME / "task2_final/standalone_deploy"
sys.path.insert(0, str(HOME / "task2_final/export_tools"))
import export_from_lerobot as X  # noqa: E402

DEFAULT = {"joint1": 1.5738643407821655, "joint2": -1.7410682439804077, "joint3": 1.6613011360168457,
           "joint4": 1.2210487127304077, "joint5": -0.04448544234037399, "gripper_joint_1": 0.0, "gripper_joint_2": 0.0}

TASKS = {
    "task2": {
        "name": "과제 2 (순차 협력, 중계대 핸드오버)",
        "pm": HOME / "lerobot_task2/runs/diffusion_c128/checkpoints/last/pretrained_model",
        "env_state": [-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55],
        "env_names": ["cube_x", "cube_y", "platform_x", "platform_y", "basket_x", "basket_y"],
        "hw_template": HOME / "task2_final/diffusion_5000ep/hw_spec.json",
        "demo": HOME / "task2_final/diffusion_5000ep/demo_check.npz",
        "data": "handover_teleop30_1008.hdf5 → LeRobot 데이터셋 (30개, 19,540프레임, 50fps)",
        "sim": "±1mm 평가 결과는 학습·평가 후 README 에 적는다",
    },
    "task1": {
        "name": "과제 1 (독립 병렬, 두 큐브를 한 바구니에)",
        "pm": HOME / "lerobot_task1/runs_teleop/diffusion_c128/checkpoints/last/pretrained_model",
        "env_state": [-0.156908, 0.393451, -0.387259, 0.477005, -0.28978, 0.32167],
        "env_names": ["yellow_cube_x", "yellow_cube_y", "green_cube_x", "green_cube_y", "basket_x", "basket_y"],
        "hdf5": HOME / "lerobot_task1/data/t1_teleop30_0720.hdf5",
        "data": "t1_teleop30_0720.hdf5 → LeRobot 데이터셋 (30개, 16,200프레임, 50fps, 큐브 시작 위치 ±2cm)",
        "episode_len": 708,
    },
}


def task1_demo(path: Path, out: Path) -> None:
    """demo_0: q_abs = 관측(기본자세 대비) + 기본자세, target_abs = processed_actions (= 기본자세 + 0.25*action)."""
    import h5py
    d = h5py.File(path, "r")["data/demo_0"]
    dflt = np.array(list(DEFAULT.values()) * 2, np.float32)
    rel = np.concatenate([d["obs/left_joint_pos"][:], d["obs/right_joint_pos"][:]], 1).astype(np.float32)
    assert np.abs(rel[0]).max() == 0.0, "관측이 기본자세 대비 상댓값이 아니다"
    pa = d["processed_actions"][:].astype(np.float32)
    assert np.allclose(pa - 0.25 * d["actions"][:], dflt, atol=1e-6), "기본자세가 과제 2 와 다르다"
    np.savez_compressed(out, q_abs=rel + dflt, target_abs=pa,
                        note=np.array("task1 teleop demo_0: q_abs = obs + default pose, target_abs = processed_actions"))


def hw_spec(key: str, t: dict, pm: Path) -> dict:
    cfg = json.loads((pm / "config.json").read_text())
    from safetensors.torch import load_file
    n_params = int(sum(v.numel() for v in load_file(str(pm / "model.safetensors")).values()))
    spec = json.loads(TASKS["task2"]["hw_template"].read_text(encoding="utf-8"))
    spec = copy.deepcopy(spec)
    assert spec["기본자세_rad"] == DEFAULT
    if key == "task1":
        g = spec["고정기하_m"]
        spec["고정기하_m"] = {k: g[k] for k in ("좌표계", "왼팔베이스", "오른팔베이스", "팔간격", "왼팔베이스_회전",
                                               "오른팔베이스_회전", "테이블상면z", "큐브한변")}
        spec["고정기하_m"].update({"노랑큐브시작(왼팔)": t["env_state"][0:2], "초록큐브시작(오른팔)": t["env_state"][2:4],
                                 "바구니중심": t["env_state"][4:6],
                                 "설명": "큐브 시작 위치는 텔레옵 30개의 평균 (데이터에서는 ±2cm 흩어짐). 시뮬 평가는 이 위치 ±1mm"})
        spec["에피소드"] = {"길이_걸음": t["episode_len"], "초": t["episode_len"] / 50,
                          "설명": "가장 긴 데모 길이. 데모 길이는 440~708"}
    spec["학습데이터"] = t["data"]
    spec["환경상태_상수"] = {"값": t["env_state"], "이름": t["env_names"],
                         "의미": "observation.environment_state 로 매 걸음 같은 값을 넣는다. 정보는 없고 LeRobot 입력 요건 때문"}
    spec["정책"] = {"종류": "Diffusion Policy (LeRobot 0.6.1 공식 구현, 원 논문 저차원 설정, 가벼운 U-Net)",
                  "U-Net 채널": cfg["down_dims"], "파라미터": n_params,
                  "원본": str(pm),
                  "학습": "배치 64 x 100,000스텝 (640만 샘플), 시드 1000",
                  "관측프레임": cfg["n_obs_steps"], "예측걸음": cfg["horizon"], "실행걸음": cfg["n_action_steps"],
                  "잡음제거": "학습 DDPM 100단계, 추론 DDIM 10단계"}
    spec["실행방식"] = {"방법": "관측 2프레임으로 16걸음 예측(DDIM 10단계), 그 중 8걸음 실행 (8걸음마다 예측 1회)"}
    spec.pop("추론시간", None)
    spec.pop("시뮬결과", None)
    return spec


def patch_spec_py(path: Path, env_state: list, names: list) -> None:
    s = path.read_text(encoding="utf-8")
    old_e = "TRAINING_ENV_STATE = np.array([-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55], np.float32)"
    old_n = 'ENV_STATE_NAMES = ["cube_x", "cube_y", "platform_x", "platform_y", "basket_x", "basket_y"]'
    assert old_e in s and old_n in s
    s = s.replace(old_e, f"TRAINING_ENV_STATE = np.array({env_state}, np.float32)")
    s = s.replace(old_n, f"ENV_STATE_NAMES = {names}")
    path.write_text(s, encoding="utf-8")


PARITY = '''#!/usr/bin/env python3
"""standalone Diffusion vs LeRobot 0.6.1 기준 출력 (demo_check). lerobot/diffusers import 는 막아 둔다.

  python tests/run_parity.py                         # 기본 수치 (평가 때와 같음)
  python tests/run_parity.py --numerics strict-fp32  # TF32 끔: 기준과 비트 단위로 같아야 한다
"""
import argparse
import importlib.abc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("lerobot", "diffusers", "einops", "torchvision")


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"standalone runtime must not import {name}")
        return None


sys.meta_path.insert(0, _Block())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from common.spec import HwSpec  # noqa: E402
from _parity_core import compare  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--numerics", default="pytorch-default", choices=["pytorch-default", "strict-fp32"])
args = ap.parse_args()
from diffusion.policy import DiffusionRuntime  # noqa: E402
sfx = "" if args.numerics == "pytorch-default" else "_strict-fp32"
r = compare("diffusion", DiffusionRuntime(device=args.device, numerics=args.numerics),
            np.load(ROOT / f"tests/reference_diffusion_seed2026{sfx}.npz"), HwSpec(ROOT / "diffusion/hw_spec.json"), (7, 8))
print(json.dumps({k: r[k] for k in ("pass", "raw_action_max_abs_err", "raw_action_mae", "first_step_over_tol",
                                    "new_inference_flags_identical", "reset_reproducible_max_abs_diff")}, indent=2))
'''


def build(key: str, root: Path, reference: bool) -> dict:
    t = TASKS[key]
    pm = t["pm"]
    if not (pm / "model.safetensors").exists():
        raise SystemExit(f"{key}: 학습된 모델이 없다: {pm}")
    dst = root / f"{key}_diffusion"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    # 실행 코드: common + diffusion 의 .py, 라이선스
    shutil.copytree(SRC_DEPLOY / "common", dst / "common", ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "diffusion").mkdir()
    for f in (SRC_DEPLOY / "diffusion").glob("*.py"):
        shutil.copy2(f, dst / "diffusion" / f.name)
    shutil.copytree(SRC_DEPLOY / "third_party_licenses", dst / "third_party_licenses")
    shutil.copy2(SRC_DEPLOY / "THIRD_PARTY_NOTICES.md", dst / "THIRD_PARTY_NOTICES.md")
    patch_spec_py(dst / "common/spec.py", t["env_state"], t["env_names"])
    # 과제별 hw_spec, demo_check (export_diffusion 이 src_dir 에서 복사해 간다)
    stage = dst / "_stage"
    stage.mkdir()
    (stage / "hw_spec.json").write_text(json.dumps(hw_spec(key, t, pm), indent=2, ensure_ascii=False), encoding="utf-8")
    if key == "task1":
        task1_demo(t["hdf5"], stage / "demo_check.npz")
    else:
        shutil.copy2(t["demo"], stage / "demo_check.npz")
    info = {"export": X.export_diffusion(pm, dst / "diffusion", stage)}
    shutil.rmtree(stage)
    mc = json.loads((dst / "diffusion/model_config.json").read_text())
    mc["source"] = f"LeRobot 0.6.1 DiffusionPolicy, {pm}"
    (dst / "diffusion/model_config.json").write_text(json.dumps(mc, indent=2))
    # 원본 LeRobot 체크포인트도 같이 (기록·재변환용)
    shutil.copytree(pm, dst / "original_lerobot_pretrained_model")
    # 시험
    (dst / "tests").mkdir()
    core = (SRC_DEPLOY / "tests/run_parity.py").read_text(encoding="utf-8")
    core = core[core.index("TOL = 1e-5"):core.index("def main():")]
    (dst / "tests/_parity_core.py").write_text("from __future__ import annotations\n\nimport numpy as np\n\n" + core, encoding="utf-8")
    (dst / "tests/run_parity.py").write_text(PARITY, encoding="utf-8")
    if reference:
        X.TRAINING_ENV_STATE = np.array(t["env_state"], np.float32)
        for mode, sfx in (("pytorch-default", ""), ("strict-fp32", "_strict-fp32")):
            info[f"reference{sfx}"] = X.make_reference("diffusion", pm, dst / "diffusion",
                                                       dst / f"tests/reference_diffusion_seed2026{sfx}.npz", mode)
    info.update({"task": key, "exported_at": time.strftime("%F %T"), "down_dims": mc["down_dims"],
                 "original_sha256": {p.name: X.sha256(p) for p in sorted(pm.iterdir()) if p.is_file()}})
    (dst / "tests/export_provenance.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    return info


README = """# 가벼운 Diffusion Policy 실물 이식 꾸러미 (과제 1, 과제 2)

U-Net 채널 **128 / 256 / 512** 로 다시 학습한 Diffusion Policy 두 개입니다 (기존 모델은 256 / 512 / 1024).
채널 외의 조건(배치 64 x 100,000스텝, 관측 2프레임, 16걸음 예측 중 8걸음 실행, DDIM 10단계)은 기존과 같습니다.

| 폴더 | 과제 | 환경상태 상수 (environment_state) |
|---|---|---|
| `task1_diffusion/` | 과제 1 독립 병렬 (두 큐브 → 한 바구니) | {e1} |
| `task2_diffusion/` | 과제 2 순차 협력 (중계대 핸드오버) | {e2} |

두 폴더는 실행 방법이 기존 `task2_final/standalone_deploy` 의 diffusion 과 **완전히 같습니다** (LeRobot 불필요,
torch + numpy + safetensors 만). 다른 것은 가중치와 환경상태 상수뿐이므로, **과제에 맞는 폴더의 서버를 띄우는 것**만 주의하면 됩니다.
상수가 다른 관측이 들어오면 서버가 거부합니다 (과제 2 서버에 과제 1 상수를 보내는 실수 방지).

## 대상 PC 에서

```bash
conda activate env_isaaclab            # Python 3.11, torch, numpy, safetensors
cd <USB>/diffusion_c128_hw/task1_diffusion      # 과제 2 는 task2_diffusion

python diffusion/dry_run.py             # 로봇 없이 몇 걸음
python diffusion/check_demo.py          # 데모 관절각을 넣어 출력이 데모와 비슷한지 (도 단위 평균 오차)
python tests/run_parity.py              # 학습 PC 의 LeRobot 출력과 수치 비교 (pass: true 이면 OK)
python tests/run_parity.py --numerics strict-fp32

python diffusion/server.py --port 7002 --host 127.0.0.1    # ROS 브리지가 붙는 서버 (GPU 필요)
```

- 관측: 관절각 14개 (기본자세 대비 상댓값) + 환경상태 상수 6개. 출력: 역정규화된 14D 행동,
  서보 목표각 = 기본자세 + 0.25 x 행동 (관절제한으로 클립). 기본자세·관절제한·순서는 각 폴더의 `diffusion/hw_spec.json`.
- TCP 프로토콜은 기존과 같습니다 (`{{"cmd":"step","observation_state":[14],"observation_environment_state":[6]}}`).
- `original_lerobot_pretrained_model/` 은 LeRobot 원본 체크포인트(기록·재변환용)이고, 실행에는 쓰지 않습니다.

## 학습 PC 에서 확인한 것

{checks}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HOME / "diffusion_c128_hw"))
    ap.add_argument("--no_reference", action="store_true", help="LeRobot 기준 출력(GPU) 생략 — 구성 시험용")
    ap.add_argument("--tasks", default="task1,task2")
    args = ap.parse_args()
    root = Path(args.out).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    infos = {k: build(k, root, not args.no_reference) for k in args.tasks.split(",")}
    checks = "\n".join(f"- {k}: down_dims {v['down_dims']}, 텐서 {v['export']['kept_tensors']}개" for k, v in infos.items())
    (root / "README.md").write_text(README.format(e1=TASKS["task1"]["env_state"], e2=TASKS["task2"]["env_state"],
                                                  checks=checks), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "original_sha256"} for k, v in infos.items()},
                     indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
