#!/usr/bin/env python3
"""관절각만 보는 14차원 관측(--drop_target)과 큐브 스폰 고정 스위치를 설치본에 적용한다.

USB install.sh 가 파일을 제자리에 놓은 뒤 실행한다. 이미 적용돼 있으면 건너뛴다(여러 번 돌려도 안전).

사용:  python3 patch_joint_only.py [프로젝트루트] [IsaacLab루트]
"""
import sys
from pathlib import Path

PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "basket_put_diffusion_policy")
IL = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / "IsaacLab2")
S = IL / "scripts" / "imitation_learning"
T = IL / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/omx_dual"

NOTE = ("# 0 으로 두면 큐브가 항상 같은 자리에서 시작한다 (비전 없는 하드웨어 조건).\n"
        "# 기본값은 기존 실험과 같은 2cm 이므로, 환경 변수를 주지 않으면 동작이 바뀌지 않는다.\n")
HELP = ('    parser.add_argument("--drop_target", action="store_true", '
        'help="Ablation switch: drop the target-position block (basket / placement goal). '
        'With every position fixed this block is a constant the hardware can hardcode, so '
        'removing it leaves a joint-angle-only observation.")\n')
GUARD_OLD = """    if drop_cube:
        raise ValueError(
            "drop_cube and right_arm_view are two different ablations of the same signal; """
GUARD_NEW = """    if drop_cube and right_arm_view != "none":
        # right_arm_view='none' already blinds the right arm, so the two switches do not collide;
        # the pair is how the left arm gets blinded too (joint-angle-only hardware condition).
        raise ValueError(
            "drop_cube and right_arm_view are two different ablations of the same signal; """

def edit(path: Path, pairs, marker: str):
    if not path.exists():
        print(f"  없음  {path}"); return False
    s = path.read_text(encoding="utf-8")
    if marker in s:
        print(f"  이미  {path.name}"); return True
    for old, new, cnt in pairs:
        n = s.count(old)
        assert n == cnt, f"{path}: {n}!={cnt} :: {old[:60]!r}"
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8"); print(f"  적용  {path.name}"); return True

print("[1] 관측 생성부 (학습용·롤아웃용 common.py)")
for p in [PROJ / "common.py", S / "double_put_lowdim_diffusion/common.py"]:
    if not p.exists():
        print(f"  없음  {p}"); continue
    s = p.read_text(encoding="utf-8")
    edit(p, [("    drop_cube: bool = False,\n",
              "    drop_cube: bool = False,\n    drop_target: bool = False,\n",
              s.count("    drop_cube: bool = False,\n")),
             ("if obs_mode in state_target_modes:",
              "if obs_mode in state_target_modes and not drop_target:",
              s.count("if obs_mode in state_target_modes:")),
             (GUARD_OLD, GUARD_NEW, 1)], "drop_target")

print("[2] 롤아웃 플레이어")
edit(S / "double_put_lowdim_diffusion/play_lowdim_diffusion.py", [
    ("                                  partner_fk: dict | None = None) -> np.ndarray:",
     "                                  partner_fk: dict | None = None,\n"
     "                                  drop_target: bool = False) -> np.ndarray:", 1),
    ("    if obs_mode in state_target_modes:",
     "    if obs_mode in state_target_modes and not drop_target:", 1),
    ('            a["drop_phase"], a["drop_cube"], a["right_arm_view"], arm=arm,\n            partner_fk=a.get("partner_fk"),',
     '            a["drop_phase"], a["drop_cube"], a["right_arm_view"], arm=arm,\n'
     '            partner_fk=a.get("partner_fk"), drop_target=a["drop_target"],', 1),
    ('        "drop_cube": bool(d.get("drop_cube", False)),',
     '        "drop_cube": bool(d.get("drop_cube", False)),\n'
     '        "drop_target": bool(d.get("drop_target", False)),', 1),
    ('    drop_cube = bool(run_config["data"].get("drop_cube", False))',
     '    drop_cube = bool(run_config["data"].get("drop_cube", False))\n'
     '    drop_target = bool(run_config["data"].get("drop_target", False))', 2),
    ("obs_batch = build_flat_observations_batch(gated_obs, obs_mode, step, phase_ref, n, drop_phase, drop_cube, right_arm_view, partner_fk=partner_fk)",
     "obs_batch = build_flat_observations_batch(gated_obs, obs_mode, step, phase_ref, n, drop_phase, drop_cube, right_arm_view, partner_fk=partner_fk, drop_target=drop_target)", 1),
    ("obs_flat = build_flat_observation_from_env(cube_gate.apply(obs_dict, step), obs_mode, step, phase_ref, drop_phase=drop_phase, drop_cube=drop_cube, right_arm_view=right_arm_view, partner_fk=partner_fk)",
     "obs_flat = build_flat_observation_from_env(cube_gate.apply(obs_dict, step), obs_mode, step, phase_ref, drop_phase=drop_phase, drop_cube=drop_cube, right_arm_view=right_arm_view, partner_fk=partner_fk, drop_target=drop_target)", 1),
], "drop_target")
edit(S / "double_put_lowdim_act/play_lowdim_act.py", [
    ('    drop_cube = bool(run_config["data"].get("drop_cube", False))',
     '    drop_cube = bool(run_config["data"].get("drop_cube", False))\n'
     '    drop_target = bool(run_config["data"].get("drop_target", False))', 1),
    ("            obs_dict, obs_mode, step, phase_ref, drop_phase=drop_phase, drop_cube=drop_cube,",
     "            obs_dict, obs_mode, step, phase_ref, drop_phase=drop_phase, drop_cube=drop_cube,\n"
     "            drop_target=drop_target,", 1),
    ("""          f"drop_cube={bool(run_config['data'].get('drop_cube', False))} \"""",
     """          f"drop_cube={bool(run_config['data'].get('drop_cube', False))} "
          f"drop_target={bool(run_config['data'].get('drop_target', False))} \"""", 1),
], "drop_target")

print("[3] 학습 스크립트")
for f in ["train_basket_put_diffusion.py", "train_basket_put_act.py"]:
    edit(PROJ / f, [
        ("    drop_phase: bool = False, drop_cube: bool = False, right_arm_view: str | None = None,",
         "    drop_phase: bool = False, drop_cube: bool = False, drop_target: bool = False,\n"
         "    right_arm_view: str | None = None,", 1),
        ("                        group, obs_mode, raw_length, drop_phase=drop_phase, drop_cube=drop_cube,",
         "                        group, obs_mode, raw_length, drop_phase=drop_phase, drop_cube=drop_cube,\n"
         "                        drop_target=drop_target,", 1),
        ('drop each arm\'s cube position from the observation (the no-vision hardware condition -- evaluate such a policy with the cube FIXED).")\n',
         'drop each arm\'s cube position from the observation (the no-vision hardware condition -- evaluate such a policy with the cube FIXED).")\n' + HELP, 1),
        ("        drop_phase=args.drop_phase, drop_cube=args.drop_cube, right_arm_view=args.right_arm_view,",
         "        drop_phase=args.drop_phase, drop_cube=args.drop_cube, drop_target=args.drop_target,\n"
         "        right_arm_view=args.right_arm_view,", 2),
        ('            "drop_cube": bool(args.drop_cube),',
         '            "drop_cube": bool(args.drop_cube),\n            "drop_target": bool(args.drop_target),', 1),
    ], "drop_target")

print("[4] 큐브 스폰 고정 스위치 (OMX_CUBE_SPAWN_HALF_M)")
for f, old in [("task_double_put_black_green_table.py", "RANDOM_XY_HALF_RANGE_M = 0.02"),
               ("task_handover_platform_basket.py", "CUBE_RANDOM_XY_HALF_RANGE_M = 0.02")]:
    p = S / "robomimic" / f
    if not p.exists():
        print(f"  없음  {p}"); continue
    s = p.read_text(encoding="utf-8")
    if "OMX_CUBE_SPAWN_HALF_M" in s:
        print(f"  이미  {f}"); continue
    if "import os" not in s:
        s = s.replace("import gymnasium as gym", "import os\n\nimport gymnasium as gym", 1)
    name = old.split(" = ")[0]
    s = s.replace(old, NOTE + f'{name} = float(os.environ.get("OMX_CUBE_SPAWN_HALF_M") or "0.02")', 1)
    p.write_text(s, encoding="utf-8"); print(f"  적용  {f}")
print("완료")
