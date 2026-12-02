#!/usr/bin/env python3
"""Trim each generated demo at the moment it actually finishes.

The generator runs a whole batch of environments in lockstep and stops only when the slowest
one is done, so every episode is recorded at the slowest env's length. A trial that put the
cube in the basket at step 796 still gets 1522 steps written, the last 726 of which are the
arms standing still. That is half the training set spent teaching the policy to do nothing,
and it doubles the number of gradient steps needed to reach a given epoch count.

Success is recomputed here rather than read from a flag: the recorder stores the cube's and
the basket's pose at every step under `states/`, which is all the success criterion needs.

Usage:
    python trim_handover_demos.py IN.hdf5 OUT.hdf5 [--tail 20]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np

# Same thresholds the environment's success term uses.
HALF_X, HALF_Y = 0.058, 0.043
MIN_REL_Z, MAX_REL_Z = 0.004, 0.095

# Platform geometry, for the handover check below.
TABLE_TOP_Z = -0.07255
PLATFORM_CENTER_XY = (-0.3127, 0.300)
PLATFORM_HALF_XY = (0.10, 0.10)
PLATFORM_HEIGHT = 0.080
CUBE_HALF_H = 0.030950719487814925 / 2.0
BASKET_CENTER_XY = (-0.395, 0.550)
BASKET_ROOT_Z = TABLE_TOP_Z + 0.006 * 0.5


def _env_local(demo: h5py.Group) -> tuple[np.ndarray, np.ndarray]:
    """Cube position in env-local coordinates, plus its speed.

    Only world poses are recorded, so the env origin is recovered from the basket, whose
    env-local pose is fixed and known.
    """
    rigid = demo["states"]["rigid_object"]
    cube = np.asarray(rigid["yellow_cube"]["root_pose"])[:, :3]
    basket = np.asarray(rigid["basket"]["root_pose"])[:, :3]
    origin = basket - np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1], BASKET_ROOT_Z])
    speed = np.linalg.norm(np.asarray(rigid["yellow_cube"]["root_velocity"])[:, :3], axis=1)
    return cube - origin, speed


def first_success_step(demo: h5py.Group) -> int | None:
    rigid = demo["states"]["rigid_object"]
    cube = np.asarray(rigid["yellow_cube"]["root_pose"])[:, :3]
    basket = np.asarray(rigid["basket"]["root_pose"])[:, :3]
    rel = cube - basket
    ok = (
        (np.abs(rel[:, 0]) < HALF_X)
        & (np.abs(rel[:, 1]) < HALF_Y)
        & (rel[:, 2] > MIN_REL_Z)
        & (rel[:, 2] < MAX_REL_Z)
    )
    hits = np.flatnonzero(ok)
    return int(hits[0]) if hits.size else None


def platform_rest_step(demo: h5py.Group) -> int | None:
    """First step where the cube is at rest ON the platform, i.e. actually handed over.

    Checking "cube reached the basket" alone accepts trials where the left arm dropped the
    cube on the table and the right arm picked it up off the floor -- 40% of one batch. Those
    are not handovers and their latched release pose is meaningless. Resting matters too: a
    cube merely *carried* through the platform's airspace at the right height is still in the
    gripper, which is how an earlier version of this check passed demos that never let go.
    """
    pos, speed = _env_local(demo)
    rest_z = TABLE_TOP_Z + PLATFORM_HEIGHT + CUBE_HALF_H
    ok = (
        (np.abs(pos[:, 0] - PLATFORM_CENTER_XY[0]) < PLATFORM_HALF_XY[0])
        & (np.abs(pos[:, 1] - PLATFORM_CENTER_XY[1]) < PLATFORM_HALF_XY[1])
        & (np.abs(pos[:, 2] - rest_z) < 0.012)
        & (speed < 0.01)
    )
    hits = np.flatnonzero(ok)
    return int(hits[0]) if hits.size else None


def trim_group(src: h5py.Group, dst: h5py.Group, keep: int) -> None:
    """Copy `src` into `dst`, truncating every time-major dataset to `keep` rows."""
    for key, item in src.items():
        if isinstance(item, h5py.Group):
            trim_group(item, dst.create_group(key), keep)
        else:
            arr = np.asarray(item)
            # initial_state datasets have a leading dim of 1 and must not be touched
            dst.create_dataset(key, data=arr[:keep] if arr.shape[0] > keep else arr)
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="+",
                    help="One or more generator outputs. Generation is sharded across GPUs, so "
                         "the shards are merged here rather than by a separate step.")
    ap.add_argument("dst")
    ap.add_argument("--tail", type=int, default=20,
                    help="Steps to keep after success, so the policy sees the cube settle.")
    ap.add_argument("--max_demos", type=int, default=30,
                    help="Keep at most this many, matching the 30 used on the basket-put task. "
                         "The generator exports whole batches so it overshoots; extra demos "
                         "only add samples, which raises the step count needed for a given "
                         "epoch target without changing the ablation.")
    args = ap.parse_args()

    dst_path = Path(args.dst)
    if dst_path.exists():
        dst_path.unlink()

    with h5py.File(dst_path, "w") as fout:
        data_out = fout.create_group("data")
        kept, dropped, lengths_before, lengths_after = 0, 0, [], []
        total = 0
        pairs = []
        for sp in args.src:
            fin = h5py.File(Path(sp), "r")
            data_in = fin["data"]
            for k, v in data_in.attrs.items():
                if k != "total":
                    data_out.attrs[k] = v
            for nm in sorted(data_in.keys(), key=lambda s: int(s.split("_")[-1])):
                pairs.append((Path(sp).stem, nm, data_in[nm]))

        for shard, name, demo in pairs:
            if args.max_demos > 0 and kept >= args.max_demos:
                break
            n = int(demo["actions"].shape[0])
            step = first_success_step(demo)
            if step is None:
                dropped += 1
                print(f"  {name}: cube never reached the basket -- dropped")
                continue
            plat = platform_rest_step(demo)
            if plat is None or plat > step:
                dropped += 1
                print(f"  {name}: never rested on the platform -- not a handover, dropped")
                continue
            keep = min(n, step + args.tail)
            trim_group(demo, data_out.create_group(f"demo_{kept}"), keep)
            lengths_before.append(n)
            lengths_after.append(keep)
            total += keep
            kept += 1
        data_out.attrs["total"] = total

    b, a = np.array(lengths_before), np.array(lengths_after)
    print("\n" + "=" * 66)
    print(f"  demos kept {kept}   dropped {dropped}")
    print(f"  length before  min {b.min()} mean {b.mean():.0f} max {b.max()}")
    print(f"  length after   min {a.min()} mean {a.mean():.0f} max {a.max()}")
    print(f"  samples {b.sum()} -> {a.sum()}   ({100*a.sum()/b.sum():.0f}% of original)")
    print(f"\n  written to {dst_path}")
    print("=" * 66)


if __name__ == "__main__":
    main()
