"""Double-put cup task variant with black OMX robots and a green table.

Importing this module registers new Gym task ids.  It reuses the existing
double-put cup environment and only changes scene appearance plus optional
cube reset randomization, leaving the original environment files untouched.
"""

from __future__ import annotations

import gymnasium as gym


RANDOM_XY_HALF_RANGE_M = 0.02


def _apply_cube_xy_randomization(cfg, half_range_m: float = RANDOM_XY_HALF_RANGE_M):
    pose_range = {"x": (-half_range_m, half_range_m), "y": (-half_range_m, half_range_m), "z": (0.0, 0.0)}

    yellow_pose_range = dict(cfg.events.reset_yellow_cube_position.params.get("pose_range", {}))
    yellow_pose_range.update(pose_range)
    cfg.events.reset_yellow_cube_position.params["pose_range"] = yellow_pose_range

    green_pose_range = dict(cfg.events.reset_green_cube_position.params.get("pose_range", {}))
    green_pose_range.update(pose_range)
    cfg.events.reset_green_cube_position.params["pose_range"] = green_pose_range
    return cfg


def _apply_black_robots_and_green_table(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    black_robot_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.005, 0.005, 0.005),
        roughness=0.62,
        metallic=0.0,
    )
    for robot_cfg in (cfg.scene.robot_left, cfg.scene.robot_right):
        robot_cfg.spawn.visual_material = black_robot_material
        robot_cfg.spawn.visual_material_path = "black_robot_material"

    table_top_z = -0.07255
    table_thickness = 0.025
    cfg.scene.green_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GreenTable",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(-0.31, 0.37, table_top_z - table_thickness * 0.5),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.82, 0.54, table_thickness),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.8,
                dynamic_friction=1.4,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.05, 0.45, 0.16),
                roughness=0.78,
            ),
        ),
    )

    # Keep the original floor out of the visible workspace; the green table is
    # the contact surface for the cubes in this variant.
    cfg.scene.plane.init_state.pos = (-0.01374785005836007, 0.30765039474886624, -0.18)
    return cfg


def make_env_cfg():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2,
    )

    cfg = OmxDualTwoCubeLiftEnvCfg2()
    _apply_black_robots_and_green_table(cfg)
    return _apply_cube_xy_randomization(cfg)


def make_env_cfg_play():
    from isaaclab_tasks.manager_based.manipulation.lift.config.omx_dual.dual_arm_first_task import (
        OmxDualTwoCubeLiftEnvCfg2_PLAY,
    )

    cfg = OmxDualTwoCubeLiftEnvCfg2_PLAY()
    _apply_black_robots_and_green_table(cfg)
    return _apply_cube_xy_randomization(cfg)


def _register() -> None:
    train_id = "double-put-black-green-table-rand-cubes-2cm-v0"
    play_id = "double-put-black-green-table-rand-cubes-2cm-Play-v0"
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


_register()
