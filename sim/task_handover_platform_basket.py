"""Bimanual handover-via-platform task for the black-robot / green-table OMX pair.

Unlike the basket-put task -- where the two arms work in parallel on separate cubes and
never exchange information -- this task is *sequentially coupled*:

    1. a single black cube spawns at the original basket task's yellow-cube position
    2. the LEFT arm picks it and places it on a shared platform at the midpoint
    3. the RIGHT arm picks it off the platform and drops it in the basket
    4. success = that cube ends up inside the basket

The right arm physically cannot reach the spawn zone, so the task is impossible without
the handover.  The spawn is fixed for repeatable physical teleoperation; the left arm can
still release the cube at different platform locations, so the right arm must condition on *where the
cube actually ended up*, which is exactly what the H-A / H-B / H-C observation ablation
measures (see ABLATION notes in the project README).

Geometry was validated against the OMX planar-3R reach model before being committed
here; every pose below carries more margin than the tightest pose that demonstrably
works in the existing 94.4% basket-put task.  See `reach_probe.py` in the scratchpad.

This module registers new Gym task ids and leaves every existing environment intact.
"""

from __future__ import annotations

import os

import gymnasium as gym
import torch

from task_double_put_black_green_table_basket import (
    _basket_materials,
    _static_basket_wall,
    two_cubes_in_basket,
)
from task_double_put_black_green_table import _apply_black_robots_and_green_table


# --- geometry (all metres, world frame) -------------------------------------------
TABLE_TOP_Z = -0.07255

# Align the robot roots with the workstation's established basket tasks.  The
# USB layout had a different arm separation, so the two roots do not share one
# exact translation.  Shared scene geometry is translated by the robot-pair
# midpoint displacement to keep the platform/table centred between the arms.
USB_LEFT_ROBOT_POS = (-0.089346, 0.30000000447034836, -0.06959827387137413)
USB_RIGHT_ROBOT_POS = (-0.639346, 0.30000000447034836, -0.0648997224475224)
EXISTING_LEFT_ROBOT_POS = (-0.004937560014069642, 0.30000000447034836, -0.06959827387137413)
EXISTING_RIGHT_ROBOT_POS = (-0.6205521224017949, 0.30000000447034836, -0.0648997224475224)
SCENE_TRANSLATION_X = (
    (EXISTING_LEFT_ROBOT_POS[0] + EXISTING_RIGHT_ROBOT_POS[0])
    - (USB_LEFT_ROBOT_POS[0] + USB_RIGHT_ROBOT_POS[0])
) * 0.5

# Match the original basket task's fixed yellow-cube origin.  This task keeps
# that spawn deterministic so every reset reproduces the same physical layout.
_ORIGINAL_CUBE_SPAWN_XY = (-0.15548 + SCENE_TRANSLATION_X, 0.39542)
# Teleop: push the spawn radially away from the left arm's base (13.7 cm -> 18.7 cm).
CUBE_SPAWN_EXTRA_REACH = 0.05
_cube_dx = _ORIGINAL_CUBE_SPAWN_XY[0] - EXISTING_LEFT_ROBOT_POS[0]
_cube_dy = _ORIGINAL_CUBE_SPAWN_XY[1] - EXISTING_LEFT_ROBOT_POS[1]
_cube_scale = 1.0 + CUBE_SPAWN_EXTRA_REACH / (_cube_dx**2 + _cube_dy**2) ** 0.5
CUBE_SPAWN_XY = (
    EXISTING_LEFT_ROBOT_POS[0] + _cube_dx * _cube_scale,
    EXISTING_LEFT_ROBOT_POS[1] + _cube_dy * _cube_scale,
)

# Midpoint between the two joint-1 axes -> minimises the worse of the two arms' reach.
#
# Sized and placed so the release point can vary by +-6 cm and still be reachable. The first
# version used a 12x10 cm plate with +-3 cm of spread, and every ablation variant scored 90%+
# because a blind grasp tolerates +-2 cm in x and +-4 cm in y (measured) -- the spread never
# exceeded the gripper's own slop, so knowing the cube's position bought nothing.
#
# Reaching a +-6 cm box needs two changes: pull the platform 6 cm toward the robots, and raise
# it to 8 cm. Height helps because at long reach the arm approaches near-horizontally, and a
# pedestal removes the downward extension that was eating the margin. Checked at every corner:
# left slack +0.0285, right +0.0283, both above the +0.0264 of the tightest pose that works in
# the running task.
PLATFORM_CENTER_XY = (-0.36430 + SCENE_TRANSLATION_X, 0.32500)
# 실물 중계대의 실측 규격 (18.5 x 14.5 x 4.9 cm). 긴 변을 두 팔을 잇는 방향(x)에 둔다 --
# 놓는 자리의 산포가 x 쪽이 넓고, 테이블 깊이가 50cm 뿐이라 y 를 아껴야 한다.
PLATFORM_SIZE_XY = (0.145, 0.185)
# Height sets the grasp tolerance, and the tolerance is what decides whether the cube-position
# ablation can measure anything at all. Measured on the right arm's pick, cube offset from where
# the hand aims, 3 trials each:
#
#     platform 8cm -> tolerance 4cm      platform 3cm -> tolerance 2cm
#     platform 5cm -> tolerance 3cm      table    0cm -> tolerance 1cm   (task 1's pick)
#
# Nearly linear, and the mechanism is visible on screen: high up the arm arrives almost horizontal
# at long extension and the fingers sweep the cube in sideways; low down it descends from above and
# a sideways miss lands the fingers beside the cube.
#
# 8cm was chosen for reach -- a +-6cm release box at long extension needed the pedestal to remove
# the downward extension eating the margin. It also made the tolerance 4cm, which swallowed the
# 2.62cm placement spread whole: round 8 measured the cube position as worth 2.0pp (p=0.60) where
# task 1 measured 51.6pp. Ratio of spread to tolerance is 0.66 there against task 1's 1.24.
#
# 3cm brings the ratio to 1.31, matching task 1, without touching the placement distribution or
# the reach envelope. Reach was re-checked by generating demos at this height: 7/20 in the first
# batch, against round 8's 31% baseline -- the pedestal was not carrying the reach after all.
# Overridable so one export reaches every consumer at once. generate/verify/teleop/the env all
# read this module attribute, and verify_handover_demos.py has no flag of its own -- generating at
# a new height while the verifier still assumed 3 cm rejected every demo, because its
# plat_rest_z sat 1.9 cm below where the cube actually came to rest. Unset means 3 cm, so the
# existing setup and its trained policies are untouched.
#
#     HANDOVER_PLATFORM_HEIGHT=0.049 ./collect_until.sh ...
#
# 4.9 cm is a real object measured for the hardware stage (18.5 x 14.5 x 4.9 cm). Per the
# tolerance table above it buys 3 cm of grasp tolerance against 3 cm's 2 cm.
PLATFORM_HEIGHT = float(os.environ.get("HANDOVER_PLATFORM_HEIGHT") or "0.049")

# Moved to the right arm's side: only the right arm needs it now, and keeping it off
# the left arm's path to the platform removes a collision hazard during teleop.
#
# Pushed out to y=0.55 once the platform grew to 20 cm: at y=0.49 only 3.7 cm separated the
# two, and a cube released on the platform's far corner sat close enough to the basket rim to
# wedge between them while the right arm lifted it. 9.8 cm of clearance removes that, and the
# right arm still reaches with +0.074 of slack (well past the +0.0264 reference).
BASKET_CENTER_XY = (-0.44660 + SCENE_TRANSLATION_X, 0.55000)
BASKET_OUTER_SIZE_XY = (0.135, 0.105)
BASKET_WALL_THICKNESS = 0.007
BASKET_BOTTOM_THICKNESS = 0.006
BASKET_WALL_HEIGHT = 0.060

HANDOVER_CUBE = "yellow_cube"


def _apply_basket_robot_and_table_geometry(cfg):
    """Match the established basket task's robot roots and green table."""
    cfg.scene.robot_left.init_state.pos = EXISTING_LEFT_ROBOT_POS
    cfg.scene.robot_right.init_state.pos = EXISTING_RIGHT_ROBOT_POS
    return _apply_black_robots_and_green_table(cfg)


def cube_on_platform(
    env,
    object_name: str,
    center_xy: tuple[float, float],
    half_x: float,
    half_y: float,
    min_z: float,
    max_z: float,
) -> torch.Tensor:
    """Diagnostic: is the cube resting on the platform?

    Not wired into terminations -- ending the episode here would cut the task in half.
    The rollout script uses it to split failures into "left arm never delivered" versus
    "right arm never collected", which is the distinction the ablation cares about.
    """
    obj = env.scene[object_name]
    pos_w = obj.data.root_pos_w[:, :3]
    origin = env.scene.env_origins[:, :3]
    rel = pos_w - origin
    return (
        (torch.abs(rel[:, 0] - center_xy[0]) < half_x)
        & (torch.abs(rel[:, 1] - center_xy[1]) < half_y)
        & (rel[:, 2] > min_z)
        & (rel[:, 2] < max_z)
    )


_LEFT_POSE_TERM_CLS = None


def _left_pose_at_release_cls():
    """Build the latched-pose term lazily.

    `isaaclab.managers` pulls in `omni`, which only exists once the simulator app is running.
    The play wrappers import this module *before* launching the app, so a module-level import
    here crashes every rollout with ModuleNotFoundError. Everything else in this file already
    imports isaaclab inside functions for the same reason.
    """
    global _LEFT_POSE_TERM_CLS
    if _LEFT_POSE_TERM_CLS is not None:
        return _LEFT_POSE_TERM_CLS

    from isaaclab.managers import ManagerTermBase

    class LeftPoseAtRelease(ManagerTermBase):
        """The left arm's joint angles at the moment it let go of the cube.

        This is the H-B channel, and it has to be latched rather than read live. The right arm
        only starts moving once the left arm has already retreated, and the policy is memoryless --
        it sees one observation, not a history -- so by the time the right arm needs to know where
        the cube was put, the left arm is parked and its live joint angles say nothing. Measured on
        the first dataset: at the right arm's grasp step the left arm's joints varied by only
        0.01-0.05 rad, and H-B scored *below* the blind variant.

        Latching rule, from proprioception alone so it ports to hardware unchanged: while the
        gripper is commanded shut but is being held open by something between the fingers, the arm
        is carrying the cube -- keep overwriting the stored pose. The instant it opens, updates
        stop, so the stored value is the pose at release.

        Reading "gripper opened" alone would be wrong: the gripper also opens on the way *to* the
        cube, which would latch the spawn pose instead of the release pose.
        """

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            robot = env.scene[cfg.params["robot_name"]]
            self._arm_ids = robot.find_joints(["joint[1-5]"])[0]
            self._grip_id = robot.find_joints(["gripper_joint_1"])[0][0]
            self._robot_name = cfg.params["robot_name"]
            self._latched = torch.zeros((env.num_envs, len(self._arm_ids)), device=env.device)

        def reset(self, env_ids=None):
            if env_ids is None:
                self._latched[:] = 0.0
            else:
                self._latched[env_ids] = 0.0

        def __call__(self, env, robot_name: str, shut_command_max: float,
                     held_joint_min: float) -> torch.Tensor:
            robot = env.scene[robot_name]
            action = env.action_manager.action
            # left arm's gripper command sits at index 5 of the 14-D action vector
            cmd = action[:, 5] if action is not None and action.shape[-1] == 14 else None
            joint = robot.data.joint_pos[:, self._grip_id]

            if cmd is not None:
                holding = (cmd < shut_command_max) & (joint > held_joint_min)
                if bool(holding.any()):
                    idx = torch.nonzero(holding, as_tuple=False).squeeze(-1)
                    self._latched[idx] = robot.data.joint_pos[idx][:, self._arm_ids]
            return self._latched.clone()

    _LEFT_POSE_TERM_CLS = LeftPoseAtRelease
    return _LEFT_POSE_TERM_CLS


def _apply_platform(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    px, py = PLATFORM_CENTER_XY
    sx, sy = PLATFORM_SIZE_XY

    platform_visual = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.80, 0.74), roughness=0.65)
    platform_physics = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.6,
        dynamic_friction=1.2,
        restitution=0.0,
    )
    platform_collision = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)

    cfg.scene.handover_platform = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/HandoverPlatform",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(px, py, TABLE_TOP_Z + PLATFORM_HEIGHT * 0.5),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, PLATFORM_HEIGHT),
            collision_props=platform_collision,
            physics_material=platform_physics,
            visual_material=platform_visual,
        ),
    )
    return cfg


def _apply_basket(cfg):
    """Same open-top cuboid basket as the basket-put task, at the new centre."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

    cx, cy = BASKET_CENTER_XY
    outer_x, outer_y = BASKET_OUTER_SIZE_XY
    wall_t = BASKET_WALL_THICKNESS
    bottom_t = BASKET_BOTTOM_THICKNESS
    wall_h = BASKET_WALL_HEIGHT
    bottom_center_z = TABLE_TOP_Z + bottom_t * 0.5
    wall_center_z = TABLE_TOP_Z + bottom_t + wall_h * 0.5

    basket_visual, basket_physics, basket_collision = _basket_materials()
    basket_rigid_props = RigidBodyPropertiesCfg(
        kinematic_enabled=True,
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=1,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        max_depenetration_velocity=5.0,
        disable_gravity=True,
    )

    cfg.scene.paper_cup = None
    cfg.scene.basket = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BasketBottom",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(cx, cy, bottom_center_z), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(outer_x, outer_y, bottom_t),
            rigid_props=basket_rigid_props,
            collision_props=basket_collision,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.015),
            physics_material=basket_physics,
            visual_material=basket_visual,
        ),
    )
    cfg.scene.basket_wall_x_neg = _static_basket_wall(
        "BasketWallXNeg", (cx - outer_x * 0.5 + wall_t * 0.5, cy, wall_center_z), (wall_t, outer_y, wall_h)
    )
    cfg.scene.basket_wall_x_pos = _static_basket_wall(
        "BasketWallXPos", (cx + outer_x * 0.5 - wall_t * 0.5, cy, wall_center_z), (wall_t, outer_y, wall_h)
    )
    cfg.scene.basket_wall_y_neg = _static_basket_wall(
        "BasketWallYNeg", (cx, cy - outer_y * 0.5 + wall_t * 0.5, wall_center_z), (outer_x, wall_t, wall_h)
    )
    cfg.scene.basket_wall_y_pos = _static_basket_wall(
        "BasketWallYPos", (cx, cy + outer_y * 0.5 - wall_t * 0.5, wall_center_z), (outer_x, wall_t, wall_h)
    )
    return cfg


def _apply_single_cube(cfg):
    """Drop the green cube; this task moves exactly one object end to end.

    Every manager term that names `green_cube` has to go with it, or the managers will
    fail to resolve the asset at startup.  BC never reads the reward terms, but the
    RL env still builds a RewardManager, so they cannot simply be left dangling.
    """
    import isaaclab.sim as sim_utils

    cfg.scene.green_cube = None
    cfg.events.reset_green_cube_position = None

    cfg.rewards.right_reaching_green_cube = None
    cfg.rewards.green_cube_lifted = None
    cfg.rewards.green_cube_goal_tracking = None

    cfg.terminations.cube_dropping.params["object_names"] = (HANDOVER_CUBE,)

    cfg.scene.yellow_cube.init_state.pos = (CUBE_SPAWN_XY[0], CUBE_SPAWN_XY[1], -0.05707)
    # Keep the historical entity name for observation and dataset compatibility,
    # but render the handover object as a black cube.
    cfg.scene.yellow_cube.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.02, 0.02, 0.02),
        roughness=0.58,
    )

    pose_range = dict(cfg.events.reset_yellow_cube_position.params.get("pose_range", {}))
    pose_range.update({"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)})
    cfg.events.reset_yellow_cube_position.params["pose_range"] = pose_range
    return cfg


def _apply_handover_observations(cfg):
    """Right arm's view of the cube.

    The recorded HDF5 keeps `left_joint_pos` and `right_joint_pos` regardless, so the
    H-B (cross-arm) variant needs no env change at all -- it is selected downstream in
    `common.py`.  What *does* need adding here is the H-A oracle term: the cube's
    position expressed in the RIGHT arm's root frame.  The old
    `green_cube_position_right_root` term is dropped along with the green cube.
    """
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_tasks.manager_based.manipulation.lift import mdp

    cfg.observations.policy.green_cube_position_right_root = None
    cfg.observations.policy.handover_cube_position_right_root = ObsTerm(
        func=mdp.object_position_in_robot_root_frame,
        params={
            "robot_cfg": SceneEntityCfg("robot_right"),
            "object_cfg": SceneEntityCfg(HANDOVER_CUBE),
        },
    )
    # H-B's channel. Recorded in every demo regardless of which variant is trained -- the
    # variants are selected downstream in common.py, so one dataset serves all three.
    cfg.observations.policy.left_pose_at_release = ObsTerm(
        func=_left_pose_at_release_cls(),
        params={
            "robot_name": "robot_left",
            "shut_command_max": 0.5,   # gripper action below this means "close"
            "held_joint_min": 0.10,    # but the joint stalls near 0.33 with a cube in the way
        },
    )
    return cfg


# Where the left arm is told to put the cube, as an offset from the platform centre (m).
#
# This range was pinned to a single point (the centre) while the demo generator drew a random
# release offset every episode, so all 70 demos carried the identical instruction "place in the
# middle" alongside seventy different answers. A policy cannot learn that, and the contradiction
# reaches back into the pick: how the arm approaches the cube depends on where it will carry it.
#
# The bounds are the measured span of where the demos actually placed, not the generator's nominal
# +-6cm. The scripted arm places with a systematic bias (x -2.35cm, y +3.23cm mean) and lands as
# far as 10cm out, so sampling the nominal box would command goals -- x = +6cm, say -- that appear
# nowhere in training. Recompute these with inject_placement_goal.py if the demo set changes.
PLACEMENT_GOAL_X = (-0.0668, 0.0549)
PLACEMENT_GOAL_Y = (-0.0653, 0.0726)


def _apply_handover_commands(cfg):
    """Retarget each arm's goal marker to the stage it is responsible for.

    Left arm's goal is the platform (stage 1); right arm's goal is the basket (stage 2).
    The attribute names stay `yellow_cube_pose` / `green_cube_pose` because they are
    keyed by arm downstream -- yellow == left, green == right.

    The left goal varies per episode, the right one does not. That asymmetry is the experiment:
    the spread on the platform is what forces the right arm to know where the cube is, and the
    right arm reads `green_target_position`, which stays on the basket -- so telling the left arm
    its goal cannot leak the answer to the blind variant.
    """
    px, py = PLATFORM_CENTER_XY
    bx, by = BASKET_CENTER_XY

    lr = cfg.commands.yellow_cube_pose.ranges
    lr.pos_x = (px + PLACEMENT_GOAL_X[0], px + PLACEMENT_GOAL_X[1])
    lr.pos_y = (py + PLACEMENT_GOAL_Y[0], py + PLACEMENT_GOAL_Y[1])
    lr.pos_z = (TABLE_TOP_Z + PLATFORM_HEIGHT + 0.04, TABLE_TOP_Z + PLATFORM_HEIGHT + 0.04)

    rr = cfg.commands.green_cube_pose.ranges
    rr.pos_x = (bx, bx)
    rr.pos_y = (by, by)
    rr.pos_z = (TABLE_TOP_Z + BASKET_WALL_HEIGHT + 0.04, TABLE_TOP_Z + BASKET_WALL_HEIGHT + 0.04)
    return cfg


def _apply_success_and_horizon(cfg):
    from isaaclab.managers import TerminationTermCfg as DoneTerm

    cfg.terminations.success = DoneTerm(
        func=two_cubes_in_basket,  # generic over the object tuple; one entry here
        params={
            "basket_name": "basket",
            "object_names": (HANDOVER_CUBE,),
            "half_x": 0.058,
            "half_y": 0.043,
            "min_relative_height": 0.004,
            "max_relative_height": 0.095,
        },
    )

    # Must exceed the longest demonstration, or evaluation cuts episodes off mid-task.
    #
    # 16.0 s (800 steps at 50 Hz) was an early guess made before any demo existed. The
    # generated demos came out at 1354-1409 steps, so evaluation was terminating the episode
    # roughly 100 steps before the policy reached the basket -- whole rounds scored 0/8 not
    # because the policy failed but because the clock ran out. 32 s = 1600 steps leaves
    # ~14% headroom over the longest demo.
    cfg.episode_length_s = 40.0
    return cfg


def _build(cfg):
    _apply_basket_robot_and_table_geometry(cfg)
    _apply_basket(cfg)
    _apply_platform(cfg)
    _apply_single_cube(cfg)
    _apply_handover_observations(cfg)
    _apply_handover_commands(cfg)
    _apply_success_and_horizon(cfg)

    # The source OMX USD retains an incomplete PhysX mimic API on gripper
    # joint 2.  Use the existing non-destructive runtime copy so both gripper
    # joints remain independently commandable in the 14-D teleop action.
    from omx_runtime_patch import patch_omx_env_cfg_for_play

    patch_omx_env_cfg_for_play(cfg)
    return cfg


def make_env_cfg():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2,
    )

    return _build(OmxDualTwoCubeLiftEnvCfg2())


def make_env_cfg_play():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2_PLAY,
    )

    return _build(OmxDualTwoCubeLiftEnvCfg2_PLAY())


TRAIN_TASK_ID = "handover-platform-basket-rand-cube-2cm-v0"
PLAY_TASK_ID = "handover-platform-basket-rand-cube-2cm-Play-v0"


def _register() -> None:
    bc_cfg_ep = (
        "isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.agents:"
        "robomimic/bc_two_cube.json"
    )

    for task_id, entry in ((TRAIN_TASK_ID, make_env_cfg), (PLAY_TASK_ID, make_env_cfg_play)):
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                kwargs={
                    "env_cfg_entry_point": entry,
                    "robomimic_bc_cfg_entry_point": bc_cfg_ep,
                },
                disable_env_checker=True,
            )


_register()
