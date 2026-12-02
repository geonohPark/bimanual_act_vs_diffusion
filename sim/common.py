
"""Shared utilities for low-dimensional ACT-style double-put experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_DATASET = (
    "/home/user/IsaacLab/hardware/datasets/robomimic_ready/"
    "05_21_double_put_live_30_perdim_normalized_phase.hdf5"
)
DEFAULT_ACTION_NORM = (
    "/home/user/IsaacLab/hardware/datasets/robomimic_ready/"
    "05_21_double_put_live_30_perdim_action_norm.json"
)
SUCCESS25_DEMO_INDICES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29]


def demo_sort_key(name: str) -> tuple[int, int | str]:
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


def as_float32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def pad_or_truncate(x: np.ndarray, length: int) -> np.ndarray:
    if x.shape[0] == length:
        return as_float32(x)
    if x.shape[0] > length:
        return as_float32(x[:length])
    if x.shape[0] == 0:
        raise ValueError("Cannot pad an empty trajectory.")
    pad = np.repeat(x[-1:], length - x.shape[0], axis=0)
    return as_float32(np.concatenate([x, pad], axis=0))


def read_key(group: h5py.Group, key: str) -> np.ndarray:
    cur: Any = group
    for part in [p for p in key.split("/") if p]:
        cur = cur[part]
    return np.asarray(cur)


def cube_obs_transform(x: np.ndarray, *, hold: bool = False, visible_steps: int = 0) -> np.ndarray:
    """Restrict how *often* the cube's position may be read, without changing the obs layout.

    This is not an ablation of the signal (that is `drop_cube`) but of its refresh rate, and it
    exists because the hardware has no camera. Measured on the 30 teleop demos, the cube moves
    less than 1cm (mean 0.64) until 17.6% into the episode, while the demo-to-demo spread of its
    starting position is 1.2cm -- so during the whole reach-and-grasp phase, the value read once
    at t=0 and the live value are the same input. A single measurement at placement time is free
    on real hardware; continuous tracking is what needs a camera.

    hold=True         freeze the channel at its t=0 value for the whole episode.
    visible_steps=k   zero the channel after step k (k<=0 disables).

    The two compose: hold + visible_steps=k means "measured once, and only remembered for k steps".
    """
    if not hold and visible_steps <= 0:
        return as_float32(x)
    out = np.array(x, dtype=np.float32, copy=True)
    if hold:
        out[:] = out[0]
    if 0 < visible_steps < out.shape[0]:
        out[visible_steps:] = 0.0
    return out


def concat_obs(group: h5py.Group, keys: list[str], length: int, cube_transform=None) -> np.ndarray:
    arrays = []
    for key in keys:
        arr = pad_or_truncate(read_key(group, key), length)
        # Applied after padding so the step index means the same thing here as it does at rollout.
        if cube_transform is not None and "cube_position" in key:
            arr = cube_transform(arr)
        arrays.append(arr)
    return as_float32(np.concatenate(arrays, axis=-1))


def _raw_len(group: h5py.Group | None) -> int | None:
    """This demo's own step count, read from its actions; None when unavailable."""
    try:
        return int(group["actions"].shape[0])
    except Exception:
        return None


def phase_features_from_group(group: h5py.Group, length: int,
                              raw_length: int | None = None) -> np.ndarray:
    """Elapsed-progress features, computed from the row index (no stored "obs/phase" field).

    `raw_length` is this demo's own number of steps; `length` is the padded array width shared by
    the whole dataset. Progress is measured against the demo's own length, so phase 0.5 means
    "halfway through this episode" in every demo.

    Dividing by the padded width instead -- which is what this did originally -- only agrees with
    that when all demos are the same length, as they were on the basket-put task. On the handover
    task demos run 800 to 1541 steps, and the moment the cube reaches the platform (where the right
    arm's job begins) landed anywhere between phase 0.223 and 0.592. The same input carried
    contradictory targets, the model took the clock as a shortcut over the cube position, and the
    right arm closed its gripper on schedule instead of on arrival: 2.4% success with the feature
    against 24% without it. Per-demo normalization cuts the spread of that moment by half
    (std 0.103 -> 0.049).

    At rollout the episode's length is not known in advance, so the caller passes a typical length
    (the training mean). The scale is then approximate, but the *meaning* is consistent, which the
    padded-width version never was.
    """
    del group  # kept for call-site compatibility, unused now that phase is computed not read
    steps = np.arange(length, dtype=np.float32)
    denom = float(max((raw_length if raw_length else length) - 1, 1))
    phase = np.clip(steps / denom, 0.0, 1.0)[:, None]
    angle = 2.0 * np.pi * phase
    return as_float32(np.concatenate([phase, np.sin(angle), np.cos(angle)], axis=-1))


def phase_sincos(step: int, horizon: int) -> np.ndarray:
    denom = float(max(int(horizon) - 1, 1))
    phase = np.asarray([min(max(float(step) / denom, 0.0), 1.0)], dtype=np.float32)
    angle = 2.0 * np.pi * phase
    return as_float32(np.concatenate([phase, np.sin(angle), np.cos(angle)]))


# --- handover task: what the RIGHT arm is allowed to know about the cube ------------
# In the handover task the cube is delivered to a shared platform by the left arm, so the
# right arm's problem is "where did it actually end up?".  These three settings are the
# H-A / H-B / H-C ablation:
#   "cube"    (H-A) ground-truth cube position -- equivalent to a perfect camera, upper bound
#   "partner" (H-B) the left arm's joint angles AT THE MOMENT IT RELEASED the cube -- the
#                   placement is recoverable from the pose that made it, and encoders are free
#                   on real hardware. It has to be the latched release pose, not the live one:
#                   the right arm only moves after the left has retreated, and the policy has
#                   no memory, so the live joints are parked and say nothing. Reading them live
#                   scored *below* the blind variant (89.2% vs 98.8%).
#   "none"    (H-C) nothing -- the policy can only aim at the average placement, lower bound
# The LEFT arm always keeps its own cube position; it is not what we are ablating.
RIGHT_ARM_VIEWS = ("cube", "partner", "partner_xyz", "none")


def partner_fk_predict(pose: np.ndarray, fk: dict) -> np.ndarray:
    """Map the partner arm's latched release joint angles to a placement POSITION.

    H-B fed the right arm five raw joint angles and scored 2.4%, against 78.4% for the true cube
    coordinates -- yet those angles correlate 0.99 with where the cube lands. What was missing is
    joint space -> task space, i.e. forward kinematics. That is a fixed function of the robot's
    geometry, not something each policy should have to rediscover from 81 demos, so we apply it
    here and hand the policy a position in the same form the H-A condition gets.

    The input is still only the partner's encoders, so this stays free on hardware; `fk` holds the
    coefficients fitted once by fit_partner_fk.py and carried in the checkpoint's run_config so
    training and evaluation cannot use different ones.

    `pose` is (..., in_dim); the result is (..., out_dim).
    """
    weights = np.asarray(fk["coefficients"], dtype=np.float32)     # (1 + in_dim, out_dim)
    expected = weights.shape[0] - 1
    if pose.shape[-1] != expected:
        raise ValueError(f"partner_fk expects {expected} inputs, got {pose.shape[-1]}")
    flat = np.asarray(pose, dtype=np.float32).reshape(-1, expected)
    ones = np.ones((flat.shape[0], 1), dtype=np.float32)
    out = np.concatenate([ones, flat], axis=1) @ weights
    return out.reshape(*pose.shape[:-1], weights.shape[1]).astype(np.float32)


def check_obs_switches(
    obs_mode: str, drop_phase: bool, drop_cube: bool, right_arm_view: str | None = None,
    cube_obs_hold: bool = False, cube_obs_visible_steps: int = 0,
    partner_fk: dict | None = None,
) -> None:
    """Guard against switch combinations that would leave nothing meaningful in the observation."""
    if drop_phase and obs_mode in {"phase", "phase_sincos"}:
        raise ValueError(f"drop_phase=True removes everything from obs_mode={obs_mode!r}.")
    if (drop_phase or drop_cube) and not obs_mode.startswith("state"):
        raise ValueError(f"drop_phase/drop_cube only apply to 'state*' obs modes, got {obs_mode!r}.")
    if drop_cube and (cube_obs_hold or cube_obs_visible_steps > 0):
        raise ValueError(
            "drop_cube removes the cube channel entirely; cube_obs_hold / cube_obs_visible_steps "
            "restrict how often that same channel refreshes. Combining them is contradictory."
        )
    if right_arm_view is None:
        return
    if right_arm_view not in RIGHT_ARM_VIEWS:
        raise ValueError(f"right_arm_view must be one of {RIGHT_ARM_VIEWS}, got {right_arm_view!r}.")
    if right_arm_view == "partner_xyz" and not partner_fk:
        raise ValueError("right_arm_view='partner_xyz' needs the fitted map; see fit_partner_fk.py.")
    if not obs_mode.startswith("state"):
        raise ValueError(f"right_arm_view only applies to 'state*' obs modes, got {obs_mode!r}.")
    if drop_cube and right_arm_view != "none":
        # right_arm_view='none' already blinds the right arm, so the two switches do not collide;
        # the pair is how the left arm gets blinded too (joint-angle-only hardware condition).
        raise ValueError(
            "drop_cube and right_arm_view are two different ablations of the same signal; "
            "use right_arm_view='none' to blind the right arm on the handover task."
        )


def stack_agents(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Stack per-arm features into (T, 2, D), zero-padding the shorter arm.

    The handover ablation deliberately gives the two arms different-width views (H-B feeds
    the right arm 7 partner joints where the left arm carries a 3-D cube position), but every
    caller immediately flattens (T, 2, D) to (T, 2*D). A padded column is constant, so
    normalization's `active` mask forces it to exactly 0 -- the model never sees the padding
    as signal, and the flat layout stays fixed between training and rollout.
    """
    width = max(left.shape[-1], right.shape[-1])

    def pad(a: np.ndarray) -> np.ndarray:
        if a.shape[-1] == width:
            return a
        filler = np.zeros((*a.shape[:-1], width - a.shape[-1]), dtype=a.dtype)
        return np.concatenate([a, filler], axis=-1)

    return np.stack([pad(left), pad(right)], axis=-2)


def build_per_agent_observations(
    group: h5py.Group,
    obs_mode: str,
    length: int,
    *,
    drop_phase: bool = False,
    drop_cube: bool = False,
    drop_target: bool = False,
    right_arm_view: str | None = None,
    arm: str | None = None,
    cube_obs_hold: bool = False,
    cube_obs_visible_steps: int = 0,
    partner_fk: dict | None = None,
) -> np.ndarray:
    """Build observations with shape (T, 2, obs_dim), or (T, obs_dim) for a single `arm`.

    THE SINGLE-ARM PATH EXISTS BECAUSE THE TWO-ARM ONE LEAKS.
    Callers flatten (T, 2, D) to (T, 2D) and hand it to one network that emits both arms' actions,
    so "the right arm's observation" was only ever a label on a slice -- the network reads all of
    it. Measured on the handover data, eight columns of the LEFT block correlate with where the
    cube was placed, two of them at exactly 1.000: `yellow_cube_position_left_root` is the same
    cube in the other arm's frame, and `yellow_target_position` is the instruction the left arm was
    given, which inject_placement_goal.py sets to the position it actually placed at. Blinding the
    right arm by editing only its own block therefore removed nothing, which is why round 8 priced
    the cube position at 2.0pp and why validation was LOWER without it -- the three dimensions were
    redundant, so dropping them made the fit easier.

    Passing `arm` returns that arm's block alone, unpadded, so a policy trained on it cannot see
    the other arm's inputs at all. The left arm still gets its goal (without it the landing rate is
    37%); the right arm cannot.

    This mirrors the MAT BC obs modes already used in TRLP02032.

    `drop_phase` / `drop_cube` are ablation switches layered on top of obs_mode: they remove the
    elapsed-progress features and the per-arm cube position respectively, leaving the rest of the
    layout untouched. Dropping the cube makes the policy blind to where the object is, which is the
    hardware condition (no vision) -- such a policy can only be evaluated with the cube fixed.

    `right_arm_view` selects the handover task's H-A/H-B/H-C ablation; see RIGHT_ARM_VIEWS.
    Leave it None for the basket-put task, where each arm simply sees its own cube.

    `cube_obs_hold` / `cube_obs_visible_steps` restrict how often the cube channel refreshes
    rather than whether it exists; see cube_obs_transform.
    """
    check_obs_switches(obs_mode, drop_phase, drop_cube, right_arm_view,
                       cube_obs_hold, cube_obs_visible_steps, partner_fk)
    cube_tf = None
    if cube_obs_hold or cube_obs_visible_steps > 0:
        cube_tf = lambda a: cube_obs_transform(a, hold=cube_obs_hold,
                                               visible_steps=cube_obs_visible_steps)
    if arm is not None and arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left', 'right' or None, got {arm!r}")

    def _select(both: np.ndarray) -> np.ndarray:
        # Padding only exists to keep the two blocks the same width when they are concatenated.
        # A single arm is not concatenated with anything, so return it at its natural width and
        # let obs_dim say what the policy actually sees.
        if arm is None:
            return both
        return both[:, 0 if arm == "left" else 1, :]

    if obs_mode == "phase":
        phase = pad_or_truncate(read_key(group, "obs/phase"), length)
        return _select(np.repeat(phase[:, None, :], 2, axis=1).astype(np.float32))

    if obs_mode == "phase_sincos":
        features = phase_features_from_group(group, length, _raw_len(group))
        return _select(np.repeat(features[:, None, :], 2, axis=1).astype(np.float32))

    left_local = ["obs/left_joint_pos", "obs/left_joint_vel", "obs/yellow_cube_position_left_root"]
    right_local = ["obs/right_joint_pos", "obs/right_joint_vel", "obs/green_cube_position_right_root"]
    left_no_vel_local = ["obs/left_joint_pos", "obs/yellow_cube_position_left_root"]
    right_no_vel_local = ["obs/right_joint_pos", "obs/green_cube_position_right_root"]

    state_modes = {
        "state",
        "state_targets",
        "state_phase",
        "state_phase_targets",
        "state_phase_sincos",
        "state_phase_sincos_targets",
        "state_no_vel",
        "state_no_vel_targets",
        "state_no_vel_phase",
        "state_no_vel_phase_targets",
        "state_no_vel_phase_sincos",
        "state_no_vel_phase_sincos_targets",
    }
    state_no_vel_modes = {
        "state_no_vel",
        "state_no_vel_targets",
        "state_no_vel_phase",
        "state_no_vel_phase_targets",
        "state_no_vel_phase_sincos",
        "state_no_vel_phase_sincos_targets",
    }
    state_target_modes = {
        "state_targets",
        "state_phase_targets",
        "state_phase_sincos_targets",
        "state_no_vel_targets",
        "state_no_vel_phase_targets",
        "state_no_vel_phase_sincos_targets",
    }
    state_phase_modes = {"state_phase", "state_phase_targets", "state_no_vel_phase", "state_no_vel_phase_targets"}
    state_sincos_modes = {
        "state_phase_sincos",
        "state_phase_sincos_targets",
        "state_no_vel_phase_sincos",
        "state_no_vel_phase_sincos_targets",
    }

    if obs_mode in state_modes:
        left_keys = list(left_no_vel_local if obs_mode in state_no_vel_modes else left_local)
        right_keys = list(right_no_vel_local if obs_mode in state_no_vel_modes else right_local)
        if drop_cube:
            left_keys = [k for k in left_keys if "cube_position" not in k]
            right_keys = [k for k in right_keys if "cube_position" not in k]
        if right_arm_view is not None:
            # The handover env has no green cube; swap that slot for the selected view.
            right_keys = [k for k in right_keys if "green_cube_position_right_root" not in k]
            if right_arm_view == "cube":
                right_keys.append("obs/handover_cube_position_right_root")
            elif right_arm_view == "partner":
                right_keys.append("obs/left_pose_at_release")
            elif right_arm_view == "partner_xyz":
                pass          # appended after concat_obs -- it is computed, not read from a key
        left = concat_obs(group, left_keys, length, cube_tf)
        right = concat_obs(group, right_keys, length, cube_tf)
        if right_arm_view == "partner_xyz":
            pose = pad_or_truncate(read_key(group, str(partner_fk["input_key"])), length)
            right = np.concatenate([right, partner_fk_predict(pose, partner_fk)], axis=-1)
        if obs_mode in state_target_modes and not drop_target:
            left = np.concatenate([left, pad_or_truncate(read_key(group, "obs/yellow_target_position"), length)], axis=-1)
            right = np.concatenate([right, pad_or_truncate(read_key(group, "obs/green_target_position"), length)], axis=-1)
        if obs_mode in state_phase_modes and not drop_phase:
            phase = pad_or_truncate(read_key(group, "obs/phase"), length)
            left = np.concatenate([left, phase], axis=-1)
            right = np.concatenate([right, phase], axis=-1)
        if obs_mode in state_sincos_modes and not drop_phase:
            pfeat = phase_features_from_group(group, length, _raw_len(group))
            left = np.concatenate([left, pfeat], axis=-1)
            right = np.concatenate([right, pfeat], axis=-1)
        if arm is not None:
            # Unpadded: stack_agents only pads so the two blocks concatenate cleanly.
            return (left if arm == "left" else right).astype(np.float32)
        return stack_agents(left, right).astype(np.float32)

    shared_modes = {
        "shared_state",
        "shared_state_targets",
        "shared_state_phase",
        "shared_state_phase_targets",
        "shared_state_phase_sincos",
        "shared_state_phase_sincos_targets",
        "shared_state_no_vel",
        "shared_state_no_vel_targets",
        "shared_state_no_vel_phase",
        "shared_state_no_vel_phase_targets",
        "shared_state_no_vel_phase_sincos",
        "shared_state_no_vel_phase_sincos_targets",
    }
    shared_no_vel_modes = {
        "shared_state_no_vel",
        "shared_state_no_vel_targets",
        "shared_state_no_vel_phase",
        "shared_state_no_vel_phase_targets",
        "shared_state_no_vel_phase_sincos",
        "shared_state_no_vel_phase_sincos_targets",
    }
    shared_target_modes = {
        "shared_state_targets",
        "shared_state_phase_targets",
        "shared_state_phase_sincos_targets",
        "shared_state_no_vel_targets",
        "shared_state_no_vel_phase_targets",
        "shared_state_no_vel_phase_sincos_targets",
    }
    shared_phase_modes = {
        "shared_state_phase",
        "shared_state_phase_targets",
        "shared_state_no_vel_phase",
        "shared_state_no_vel_phase_targets",
    }
    shared_sincos_modes = {
        "shared_state_phase_sincos",
        "shared_state_phase_sincos_targets",
        "shared_state_no_vel_phase_sincos",
        "shared_state_no_vel_phase_sincos_targets",
    }

    if obs_mode in shared_modes:
        keys = ["obs/left_joint_pos", "obs/right_joint_pos"]
        if obs_mode not in shared_no_vel_modes:
            keys.extend(["obs/left_joint_vel", "obs/right_joint_vel"])
        keys.extend(["obs/yellow_cube_position_left_root", "obs/green_cube_position_right_root"])
        if obs_mode in shared_target_modes:
            keys.extend(["obs/yellow_target_position", "obs/green_target_position"])
        shared = concat_obs(group, keys, length, cube_tf)
        if obs_mode in shared_phase_modes:
            shared = np.concatenate([shared, pad_or_truncate(read_key(group, "obs/phase"), length)], axis=-1)
        if obs_mode in shared_sincos_modes:
            shared = np.concatenate([shared, phase_features_from_group(group, length)], axis=-1)
        return _select(np.repeat(shared[:, None, :], 2, axis=1).astype(np.float32))

    raise ValueError(f"Unknown obs_mode: {obs_mode}")


def build_flat_observation_from_env(
    obs_dict: dict,
    obs_mode: str,
    step: int,
    horizon: int,
    *,
    drop_phase: bool = False,
    drop_cube: bool = False,
    drop_target: bool = False,
    right_arm_view: str | None = None,
    arm: str | None = None,
) -> np.ndarray:
    """Build one flattened low-dimensional ACT obs with shape (flat_obs_dim,).

    `arm` must match what the checkpoint was trained with. A per-arm policy fed the concatenated
    two-arm vector reads garbage in every column.

    `drop_phase` / `drop_cube` / `right_arm_view` must mirror whatever the checkpoint was trained
    with -- see build_per_agent_observations. A mismatch silently feeds the policy a
    differently-shaped or differently-ordered observation than it learned on.
    """
    check_obs_switches(obs_mode, drop_phase, drop_cube, right_arm_view)
    if arm is not None and arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left', 'right' or None, got {arm!r}")

    def obs_tensor(key: str) -> np.ndarray:
        value = obs_dict["policy"][key]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value, dtype=np.float32)
        if value.ndim > 0 and value.shape[0] == 1:
            value = value.squeeze(0)
        return value.reshape(-1).astype(np.float32)

    if obs_mode == "phase":
        per_agent = np.repeat(np.asarray([[phase_sincos(step, horizon)[0]]], dtype=np.float32), 2, axis=0)
        return per_agent[0] if arm is not None else per_agent.reshape(-1)

    if obs_mode == "phase_sincos":
        per_agent = np.repeat(phase_sincos(step, horizon)[None, :], 2, axis=0)
        out = per_agent[0] if arm is not None else per_agent.reshape(-1)
        return out.astype(np.float32)

    state_no_vel_modes = {
        "state_no_vel",
        "state_no_vel_targets",
        "state_no_vel_phase",
        "state_no_vel_phase_targets",
        "state_no_vel_phase_sincos",
        "state_no_vel_phase_sincos_targets",
    }
    state_target_modes = {
        "state_targets",
        "state_phase_targets",
        "state_phase_sincos_targets",
        "state_no_vel_targets",
        "state_no_vel_phase_targets",
        "state_no_vel_phase_sincos_targets",
    }
    state_phase_modes = {"state_phase", "state_phase_targets", "state_no_vel_phase", "state_no_vel_phase_targets"}
    state_sincos_modes = {
        "state_phase_sincos",
        "state_phase_sincos_targets",
        "state_no_vel_phase_sincos",
        "state_no_vel_phase_sincos_targets",
    }

    if obs_mode.startswith("state"):
        if obs_mode in state_no_vel_modes:
            left_parts = [obs_tensor("left_joint_pos")]
            right_parts = [obs_tensor("right_joint_pos")]
        else:
            left_parts = [obs_tensor("left_joint_pos"), obs_tensor("left_joint_vel")]
            right_parts = [obs_tensor("right_joint_pos"), obs_tensor("right_joint_vel")]
        if not drop_cube:
            left_parts.append(obs_tensor("yellow_cube_position_left_root"))
            if right_arm_view is None:
                right_parts.append(obs_tensor("green_cube_position_right_root"))
            elif right_arm_view == "cube":
                right_parts.append(obs_tensor("handover_cube_position_right_root"))
            elif right_arm_view == "partner":
                right_parts.append(obs_tensor("left_pose_at_release"))
        if obs_mode in state_target_modes and not drop_target:
            left_parts.append(obs_tensor("yellow_target_position"))
            right_parts.append(obs_tensor("green_target_position"))
        if obs_mode in state_phase_modes and not drop_phase:
            phase = phase_sincos(step, horizon)[:1]
            left_parts.append(phase)
            right_parts.append(phase)
        if obs_mode in state_sincos_modes and not drop_phase:
            pfeat = phase_sincos(step, horizon)
            left_parts.append(pfeat)
            right_parts.append(pfeat)
        if arm is not None:
            parts = left_parts if arm == "left" else right_parts
            return np.concatenate(parts).astype(np.float32)
        per_agent = stack_agents(np.concatenate(left_parts), np.concatenate(right_parts))
        return per_agent.reshape(-1).astype(np.float32)

    if obs_mode.startswith("shared"):
        keys = ["left_joint_pos", "right_joint_pos"]
        if "no_vel" not in obs_mode:
            keys.extend(["left_joint_vel", "right_joint_vel"])
        parts = [obs_tensor(key) for key in keys]
        parts.extend([obs_tensor("yellow_cube_position_left_root"), obs_tensor("green_cube_position_right_root")])
        if "targets" in obs_mode:
            parts.extend([obs_tensor("yellow_target_position"), obs_tensor("green_target_position")])
        if "phase_sincos" in obs_mode:
            parts.append(phase_sincos(step, horizon))
        elif "phase" in obs_mode:
            parts.append(phase_sincos(step, horizon)[:1])
        shared = np.concatenate(parts)
        return np.repeat(shared[None, :], 2, axis=0).reshape(-1).astype(np.float32)

    raise ValueError(f"Unknown obs_mode: {obs_mode}")


def build_flat_actions(group: h5py.Group, action_key: str, length: int) -> np.ndarray:
    actions = pad_or_truncate(read_key(group, action_key), length)
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError(f"Expected {action_key} shape (T, 14), got {actions.shape}")
    return actions.astype(np.float32)


def load_hdf5_as_act_arrays(
    dataset: str | Path,
    *,
    obs_mode: str,
    action_key: str,
    episode_length: int,
    max_demos: int = 0,
    demo_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load HDF5 demos as ACT arrays.

    Returns:
        obs: (T, D, obs_dim_flat)
        actions: (T, D, 14)
        valid_lengths: (D,)
    """
    dataset = Path(dataset).expanduser().resolve()
    with h5py.File(dataset, "r") as f:
        demo_names = sorted(f["data"].keys(), key=demo_sort_key)
        if demo_indices:
            demo_names = [demo_names[i] for i in demo_indices]
        if max_demos > 0:
            demo_names = demo_names[:max_demos]
        if not demo_names:
            raise ValueError("No demos selected.")

        raw_lengths = [int(f["data"][name][action_key].shape[0]) for name in demo_names]
        length = int(episode_length)
        if length <= 0:
            length = max(raw_lengths)

        obs_list = []
        action_list = []
        for name in demo_names:
            group = f["data"][name]
            per_agent_obs = build_per_agent_observations(group, obs_mode, length)
            obs_list.append(per_agent_obs.reshape(length, -1).astype(np.float32))
            action_list.append(build_flat_actions(group, action_key, length))

    obs = np.stack(obs_list, axis=1).astype(np.float32)
    actions = np.stack(action_list, axis=1).astype(np.float32)
    info = {
        "dataset": str(dataset),
        "obs_mode": obs_mode,
        "action_key": action_key,
        "episode_length": int(length),
        "raw_lengths": raw_lengths,
        "selected_demos": demo_names,
        "observations_shape": list(obs.shape),
        "actions_shape": list(actions.shape),
        "obs_min": float(np.min(obs)),
        "obs_max": float(np.max(obs)),
        "action_min": float(np.min(actions)),
        "action_max": float(np.max(actions)),
    }
    return obs, actions, np.asarray(raw_lengths, dtype=np.int64), info


def valid_rows(x: np.ndarray, valid_lengths: np.ndarray) -> np.ndarray:
    max_len = int(x.shape[0])
    chunks = []
    for demo_idx, raw_length in enumerate(valid_lengths):
        length = max(0, min(int(raw_length), max_len))
        if length > 0:
            chunks.append(x[:length, demo_idx])
    if not chunks:
        raise ValueError("No valid rows available.")
    return np.concatenate(chunks, axis=0).astype(np.float32)


def compute_norm_params(x: np.ndarray, valid_lengths: np.ndarray, eps: float) -> dict[str, Any]:
    valid = valid_rows(x, valid_lengths)
    mean = valid.mean(axis=0, dtype=np.float64).astype(np.float32)
    raw_std = valid.std(axis=0, dtype=np.float64).astype(np.float32)
    active = raw_std > float(eps)
    std = np.where(active, raw_std, 1.0).astype(np.float32)
    return {"mean": mean, "std": std, "raw_std": raw_std, "active": active, "epsilon": float(eps)}


def apply_norm(x: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    mean = np.asarray(params["mean"], dtype=np.float32)
    std = np.asarray(params["std"], dtype=np.float32)
    return ((x - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def normalize_one_obs(x: np.ndarray, params: dict[str, Any] | None) -> np.ndarray:
    if params is None:
        return x.astype(np.float32)
    return ((x - np.asarray(params["mean"], dtype=np.float32)) / np.asarray(params["std"], dtype=np.float32)).astype(np.float32)


def save_norm_params(path: str | Path, params: dict[str, Any]) -> None:
    payload = {
        "mean": np.asarray(params["mean"], dtype=np.float32).tolist(),
        "std": np.asarray(params["std"], dtype=np.float32).tolist(),
        "raw_std": np.asarray(params["raw_std"], dtype=np.float32).tolist(),
        "active": np.asarray(params["active"], dtype=bool).tolist(),
        "epsilon": float(params["epsilon"]),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def compute_action_norm_params(actions: np.ndarray, valid_lengths: np.ndarray, eps: float) -> dict[str, Any]:
    valid = valid_rows(actions, valid_lengths)
    action_min = valid.min(axis=0).astype(np.float32)
    action_max = valid.max(axis=0).astype(np.float32)
    action_range = action_max - action_min
    active = action_range > float(eps)
    midpoint = ((action_min + action_max) * 0.5).astype(np.float32)
    return {
        "min": action_min,
        "max": action_max,
        "range": np.where(active, action_range, 1.0).astype(np.float32),
        "active": active,
        "midpoint": midpoint,
        "epsilon": float(eps),
    }


def apply_action_norm(actions: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    action_min = np.asarray(params["min"], dtype=np.float32)
    action_range = np.asarray(params["range"], dtype=np.float32)
    active = np.asarray(params["active"], dtype=bool)
    normalized = ((actions - action_min[None, None, :]) * 2.0 / action_range[None, None, :]) - 1.0
    return np.where(active[None, None, :], normalized, 0.0).astype(np.float32)


def save_action_norm_params(path: str | Path, params: dict[str, Any]) -> None:
    payload = {
        "min": np.asarray(params["min"], dtype=np.float32).tolist(),
        "max": np.asarray(params["max"], dtype=np.float32).tolist(),
        "range": np.asarray(params["range"], dtype=np.float32).tolist(),
        "active": np.asarray(params["active"], dtype=bool).tolist(),
        "midpoint": np.asarray(params["midpoint"], dtype=np.float32).tolist(),
        "epsilon": float(params["epsilon"]),
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_norm_params(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "mean": np.asarray(payload["mean"], dtype=np.float32),
        "std": np.asarray(payload["std"], dtype=np.float32),
        "raw_std": np.asarray(payload.get("raw_std", payload["std"]), dtype=np.float32),
        "active": np.asarray(payload.get("active", np.ones_like(payload["std"], dtype=bool)), dtype=bool),
        "epsilon": float(payload.get("epsilon", 1.0e-6)),
    }


def load_action_norm_params(path: str | Path):
    if not path:
        return None
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    action_min = np.asarray(payload["min"], dtype=np.float32)
    action_max = np.asarray(payload["max"], dtype=np.float32)
    action_range = action_max - action_min
    eps = float(payload.get("epsilon", 1.0e-6))
    active = action_range > eps
    midpoint = (action_min + action_max) * 0.5
    return {"min": action_min, "range": action_range, "active": active, "midpoint": midpoint}


def unnormalize_actions(actions: np.ndarray, params) -> np.ndarray:
    if params is None:
        return actions.astype(np.float32)
    return np.where(
        params["active"],
        ((actions + 1.0) * params["range"]) / 2.0 + params["min"],
        params["midpoint"],
    ).astype(np.float32)
