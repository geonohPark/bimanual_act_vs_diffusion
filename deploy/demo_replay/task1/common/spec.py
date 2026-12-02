"""Robot-side constants shared by both policies (read from each model folder's hw_spec.json).

raw policy action (14D, de-normalized, canonical simulator convention)
    -> q_target_sim = default_joint_position + 0.25 * action
    -> clip to the simulator joint limits (hw_spec.json "관절제한_rad")
The policy servers return only the raw action. This module exists so the dry-run / parity tools can
show the absolute target too; the ROS bridge must apply the same formula itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

JOINT_ORDER = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5",
    "left_gripper_joint_1", "left_gripper_joint_2",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5",
    "right_gripper_joint_1", "right_gripper_joint_2",
]
ENV_STATE_NAMES = ['yellow_cube_x', 'yellow_cube_y', 'green_cube_x', 'green_cube_y', 'basket_x', 'basket_y']
# Constant used for every frame of the training dataset (convert_tele30.py / policy_server.py).
TRAINING_ENV_STATE = np.array([-0.156908, 0.393451, -0.387259, 0.477005, -0.28978, 0.32167], np.float32)
ACTION_SCALE = 0.25
CONTROL_HZ = 50


class HwSpec:
    def __init__(self, path: Path):
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        order = spec["관절순서"]
        if order != JOINT_ORDER:
            raise ValueError(f"hw_spec joint order differs from the contract: {order}")
        names = [j.split("_", 1)[1] for j in order]
        self.default = np.array([spec["기본자세_rad"][n] for n in names], np.float32)
        self.limit_lo = np.array([spec["관절제한_rad"][n][0] for n in names], np.float32)
        self.limit_hi = np.array([spec["관절제한_rad"][n][1] for n in names], np.float32)
        self.scale = float(spec["행동"]["스케일"])
        self.hz = int(spec["행동"]["제어주기_Hz"])
        if self.scale != ACTION_SCALE or self.hz != CONTROL_HZ:
            raise ValueError("hw_spec scale/rate differ from the contract")

    def relative(self, q_abs: np.ndarray) -> np.ndarray:
        return (np.asarray(q_abs, np.float32) - self.default).astype(np.float32)

    def target(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """raw action (..., 14) -> (clipped absolute target, bool mask of clipped entries)."""
        unclipped = self.default + np.float32(self.scale) * np.asarray(action, np.float32)
        clipped = np.clip(unclipped, self.limit_lo, self.limit_hi)
        return clipped.astype(np.float32), clipped != unclipped
