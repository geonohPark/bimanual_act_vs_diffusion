"""Basket variant of the black-robot, green-table double-put task.

This registers a new task id and leaves the original cup environments intact.
The basket is built from simple cuboid colliders so objects can physically land
inside it instead of passing through a decorative mesh.
"""

from __future__ import annotations

import gymnasium as gym
import torch

from task_double_put_black_green_table import _apply_black_robots_and_green_table, _apply_cube_xy_randomization


BASKET_CENTER_XY = (-0.28978, 0.32167)
TABLE_TOP_Z = -0.07255
BASKET_OUTER_SIZE_XY = (0.135, 0.105)
BASKET_WALL_THICKNESS = 0.007
BASKET_BOTTOM_THICKNESS = 0.006
BASKET_WALL_HEIGHT = 0.060

# Absolute joint-position targets observed in the union of the successful
# basket-put datasets used by MAT: 30 live teleop demonstrations and 887
# Mimic demonstrations.  These are deliberately *target* limits, measured
# from ``processed_actions`` after the action-scale/default-offset transform;
# they are not the raw, network-facing actions stored under ``actions``.
#
# Do not add a margin here.  This task is an exact data-envelope ablation: all
# recorded successful targets remain executable, while targets outside the
# dataset envelope are clipped.  The original basket task keeps the broader
# OMX specification limits and is unchanged.
BASKET_TELEOP_MIMIC_TARGET_LIMITS = {
    "left": {
        "joint1": (0.3690098524093628, 2.0697245597839355),
        "joint2": (-2.0943949222564697, 1.1180349588394165),
        "joint3": (-1.2542686462402344, 1.570796012878418),
        "joint4": (-0.8703180551528931, 1.7453290224075317),
        "joint5": (-1.3558024168014526, 0.5293136835098267),
        "gripper_joint_1": (0.0, 0.7199998497962952),
        "gripper_joint_2": (-0.7199998497962952, 0.0),
    },
    "right": {
        "joint1": (-0.6886411905288696, 3.7745261192321777),
        "joint2": (-2.0943949222564697, 1.1803876161575317),
        "joint3": (-1.4184167385101318, 1.570796012878418),
        "joint4": (-1.2150474786758423, 1.7453290224075317),
        "joint5": (-2.5458953380584717, 2.021669626235962),
        "gripper_joint_1": (0.0, 0.7399998307228088),
        "gripper_joint_2": (-0.7399998307228088, 0.0),
    },
}


def two_cubes_in_basket(
    env,
    basket_name: str,
    object_names: tuple[str, str],
    half_x: float,
    half_y: float,
    min_relative_height: float,
    max_relative_height: float,
) -> torch.Tensor:
    basket = env.scene[basket_name]
    basket_pos_w = basket.data.root_pos_w[:, :3]
    reached = []
    for object_name in object_names:
        obj = env.scene[object_name]
        obj_pos_w = obj.data.root_pos_w[:, :3]
        rel = obj_pos_w - basket_pos_w
        reached.append(
            (torch.abs(rel[:, 0]) < half_x)
            & (torch.abs(rel[:, 1]) < half_y)
            & (rel[:, 2] > min_relative_height)
            & (rel[:, 2] < max_relative_height)
        )
    return torch.stack(reached, dim=0).all(dim=0)


def _basket_materials():
    import isaaclab.sim as sim_utils

    basket_visual = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.96, 0.96, 0.92), roughness=0.72)
    basket_physics = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.6,
        dynamic_friction=1.2,
        restitution=0.0,
    )
    basket_collision = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)
    return basket_visual, basket_physics, basket_collision


def _static_basket_wall(name: str, pos: tuple[float, float, float], size: tuple[float, float, float]):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    basket_visual, basket_physics, basket_collision = _basket_materials()
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=basket_collision,
            physics_material=basket_physics,
            visual_material=basket_visual,
        ),
    )


def _apply_basket(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.managers import TerminationTermCfg as DoneTerm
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

    # Remove the inherited paper-cup object and replace it with an open-top basket.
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
        "BasketWallXNeg",
        (cx - outer_x * 0.5 + wall_t * 0.5, cy, wall_center_z),
        (wall_t, outer_y, wall_h),
    )
    cfg.scene.basket_wall_x_pos = _static_basket_wall(
        "BasketWallXPos",
        (cx + outer_x * 0.5 - wall_t * 0.5, cy, wall_center_z),
        (wall_t, outer_y, wall_h),
    )
    cfg.scene.basket_wall_y_neg = _static_basket_wall(
        "BasketWallYNeg",
        (cx, cy - outer_y * 0.5 + wall_t * 0.5, wall_center_z),
        (outer_x, wall_t, wall_h),
    )
    cfg.scene.basket_wall_y_pos = _static_basket_wall(
        "BasketWallYPos",
        (cx, cy + outer_y * 0.5 - wall_t * 0.5, wall_center_z),
        (outer_x, wall_t, wall_h),
    )

    cfg.terminations.success = DoneTerm(
        func=two_cubes_in_basket,
        params={
            "basket_name": "basket",
            "object_names": ("yellow_cube", "green_cube"),
            "half_x": 0.058,
            "half_y": 0.043,
            "min_relative_height": 0.004,
            "max_relative_height": 0.095,
        },
    )
    return cfg


def _apply_cube_colors(cfg):
    import isaaclab.sim as sim_utils

    cfg.scene.green_cube.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.02, 0.32, 0.08),
        roughness=0.58,
    )
    return cfg


def make_env_cfg():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2,
    )

    cfg = OmxDualTwoCubeLiftEnvCfg2()
    _apply_black_robots_and_green_table(cfg)
    _apply_basket(cfg)
    _apply_cube_colors(cfg)
    return _apply_cube_xy_randomization(cfg)


def make_env_cfg_play():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2_PLAY,
    )

    cfg = OmxDualTwoCubeLiftEnvCfg2_PLAY()
    _apply_black_robots_and_green_table(cfg)
    _apply_basket(cfg)
    _apply_cube_colors(cfg)
    return _apply_cube_xy_randomization(cfg)


def _apply_teleop_mimic_target_limits(cfg):
    """Apply the successful Teleop+Mimic joint-target envelope to basket only."""
    cfg.actions.left_arm_action.clip = dict(BASKET_TELEOP_MIMIC_TARGET_LIMITS["left"])
    cfg.actions.right_arm_action.clip = dict(BASKET_TELEOP_MIMIC_TARGET_LIMITS["right"])
    return cfg


def make_env_cfg_teleop_mimic_limits():
    """2 cm basket task with only successful Teleop+Mimic targets allowed."""
    return _apply_teleop_mimic_target_limits(make_env_cfg())


def make_env_cfg_teleop_mimic_limits_play():
    """Play variant of the exact successful Teleop+Mimic target envelope."""
    return _apply_teleop_mimic_target_limits(make_env_cfg_play())


def _register() -> None:
    train_id = "double-put-black-green-table-basket-rand-cubes-2cm-v0"
    play_id = "double-put-black-green-table-basket-rand-cubes-2cm-Play-v0"
    limits_train_id = "double-put-black-green-table-basket-rand-cubes-2cm-teleop-mimic-limits-v0"
    limits_play_id = "double-put-black-green-table-basket-rand-cubes-2cm-teleop-mimic-limits-Play-v0"
    bc_cfg_ep = (
        "isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.agents:"
        "robomimic/bc_two_cube.json"
    )

    if train_id not in gym.registry:
        gym.register(
            id=train_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={
                "env_cfg_entry_point": make_env_cfg,
                "robomimic_bc_cfg_entry_point": bc_cfg_ep,
            },
            disable_env_checker=True,
        )

    if play_id not in gym.registry:
        gym.register(
            id=play_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={
                "env_cfg_entry_point": make_env_cfg_play,
                "robomimic_bc_cfg_entry_point": bc_cfg_ep,
            },
            disable_env_checker=True,
        )

    if limits_train_id not in gym.registry:
        gym.register(
            id=limits_train_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={
                "env_cfg_entry_point": make_env_cfg_teleop_mimic_limits,
                "robomimic_bc_cfg_entry_point": bc_cfg_ep,
            },
            disable_env_checker=True,
        )

    if limits_play_id not in gym.registry:
        gym.register(
            id=limits_play_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={
                "env_cfg_entry_point": make_env_cfg_teleop_mimic_limits_play,
                "robomimic_bc_cfg_entry_point": bc_cfg_ep,
            },
            disable_env_checker=True,
        )


_register()
