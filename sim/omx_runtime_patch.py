"""Runtime helpers for OMX assets without modifying original source USD files.

This module creates a patched copy of the OMX USD (under this script directory)
and updates env cfg to use the copied USD.

Current patch behavior:
- disable PhysX mimic on ``gripper_joint_2`` in the copied USD, so the two
  gripper joints remain independently commanded (matching the demo action format).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pxr import PhysxSchema, Usd


def _ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_omx_mimic_disabled_usd_copy(source_usd_path: str) -> str:
    """Create / update a copied OMX USD with mimic disabled on gripper_joint_2.

    The original source USD is never edited.
    """
    source_path = Path(source_usd_path).resolve()
    copied_path = (
        Path(__file__).resolve().parent
        / "assets"
        / source_path.name.replace(".usd", "_mimic_disabled.usd")
    )
    _ensure_parent(copied_path)

    if (not copied_path.exists()) or (copied_path.stat().st_mtime < source_path.stat().st_mtime):
        shutil.copyfile(source_path, copied_path)

    stage = Usd.Stage.Open(str(copied_path))
    if not stage:
        raise RuntimeError(f"Failed to open copied USD: {copied_path}")

    gripper_2 = stage.GetPrimAtPath("/omx_f/joints/gripper_joint_2")
    if not gripper_2 or not gripper_2.IsValid():
        raise RuntimeError(f"Missing /omx_f/joints/gripper_joint_2 in copied USD: {copied_path}")

    # Remove mimic API+properties so gripper_joint_2 is independent.
    # This matches demo trajectories where joint_1 and joint_2 are provided separately.
    gripper_2.RemoveProperty("physxMimicJoint:rotZ:referenceJoint")
    gripper_2.RemoveProperty("physxMimicJoint:rotZ:gearing")
    gripper_2.RemoveProperty("physxMimicJoint:rotZ:offset")
    gripper_2.RemoveProperty("physxMimicJoint:rotZ:referenceJointAxis")
    gripper_2.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotZ")

    stage.GetRootLayer().Save()
    return str(copied_path)


def patch_omx_env_cfg_for_play(env_cfg):
    """Patch OMX env cfg to use copied USD with mimic disabled."""
    scene = getattr(env_cfg, "scene", None)
    if scene is None:
        return None

    patched_usd = None
    for robot_name in ("robot_left", "robot_right"):
        robot_cfg = getattr(scene, robot_name, None)
        if robot_cfg is None:
            continue

        spawn_cfg = getattr(robot_cfg, "spawn", None)
        usd_path = getattr(spawn_cfg, "usd_path", None)
        if isinstance(usd_path, str) and "omx" in usd_path.lower() and usd_path.endswith(".usd"):
            patched_usd = ensure_omx_mimic_disabled_usd_copy(usd_path)
            spawn_cfg.usd_path = patched_usd

    return patched_usd
