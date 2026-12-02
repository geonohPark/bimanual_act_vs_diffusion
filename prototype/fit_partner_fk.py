#!/usr/bin/env python3
"""Fit the left arm's release pose -> placement position map (H-B' observation).

Round 10 measured that `left_pose_at_release` correlates 0.99 with where the cube ends up, yet
feeding those five joint angles to the right arm scored 2.4% -- barely above the blind 0.0%. The
missing piece is forward kinematics: joint space to task space. That map is a fixed function of
the robot's geometry, so it does not need to be learned inside the policy from 81 demos. We fit it
once here and feed the right arm the resulting 3D position instead of the raw angles.

The input stays the partner arm's joint angles, so the signal is still free on hardware -- an
encoder read, no camera. On a real robot you would use the exact link parameters rather than this
regression; this stands in for them in simulation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def placement_position(group: h5py.Group) -> np.ndarray | None:
    """Where the cube came to rest ON THE PLATFORM, in the right arm's frame.

    Not the final frame of the episode -- by then the right arm has moved it to the basket. The
    platform rest is the longest motionless stretch after the left arm lets go.
    """
    cube = np.asarray(group["obs/handover_cube_position_right_root"])
    moving = np.linalg.norm(np.diff(cube, axis=0), axis=1) >= 1e-5
    best = None
    i = 0
    while i < len(moving):
        if not moving[i]:
            j = i
            while j < len(moving) and not moving[j]:
                j += 1
            if j - i >= 50 and i > 200:      # i > 200 skips the pre-pickup rest on the table
                if best is None or (j - i) > (best[1] - best[0]):
                    best = (i, j)
            i = j
        else:
            i += 1
    return cube[best[0]] if best is not None else None


def design(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((len(x), 1), dtype=np.float64), x], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/teleop/handover_r9.hdf5")
    ap.add_argument("--latch_step", type=int, default=400,
                    help="Step to read the latched release pose at. Must be after the latch stops "
                         "updating (~342) and before the right arm grasps (~630).")
    ap.add_argument("--out", default="partner_fk_linear.json")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    with h5py.File(args.dataset, "r") as f:
        demos = sorted(f["data"].keys())
        poses, targets, used = [], [], []
        for name in demos:
            group = f["data"][name]
            target = placement_position(group)
            if target is None:
                continue
            poses.append(np.asarray(group["obs/left_pose_at_release"])[args.latch_step])
            targets.append(target)
            used.append(name)
    X = np.asarray(poses, dtype=np.float64)
    Y = np.asarray(targets, dtype=np.float64)
    n = len(X)
    if n < 20:
        raise SystemExit(f"Only {n} usable demos; refusing to fit.")

    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    held = []
    for k in range(args.folds):
        te = order[k::args.folds]
        tr = np.setdiff1d(order, te)
        W, *_ = np.linalg.lstsq(design(X[tr]), Y[tr], rcond=None)
        held.append(np.linalg.norm((design(X[te]) @ W)[:, :2] - Y[te][:, :2], axis=1))
    held = np.concatenate(held) * 100.0

    W, *_ = np.linalg.lstsq(design(X), Y, rcond=None)
    baseline = np.linalg.norm(Y[:, :2] - Y[:, :2].mean(axis=0), axis=1) * 100.0

    out = {
        "input_key": "obs/left_pose_at_release",
        "degree": 1,
        "coefficients": W.tolist(),          # (1 + in_dim, 3), row 0 is the intercept
        "input_dim": int(X.shape[1]),
        "output_dim": int(Y.shape[1]),
        "dataset": args.dataset,
        "latch_step": int(args.latch_step),
        "demos_used": len(used),
        "holdout_error_cm": {
            "mean": float(held.mean()), "median": float(np.median(held)),
            "p90": float(np.percentile(held, 90)), "max": float(held.max()),
        },
        "predict_the_mean_error_cm": {"mean": float(baseline.mean())},
        "placement_std_cm": (Y.std(axis=0) * 100).tolist(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[FK] {len(used)} demos -> {args.out}")
    print(f"[FK] holdout planar error: mean {held.mean():.3f}cm  median {np.median(held):.3f}cm  "
          f"p90 {np.percentile(held, 90):.3f}cm  max {held.max():.3f}cm")
    print(f"[FK] predicting the mean instead would be {baseline.mean():.3f}cm")


if __name__ == "__main__":
    main()
