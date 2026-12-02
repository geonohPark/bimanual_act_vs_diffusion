#!/usr/bin/env python3
"""How much does a trained policy actually lean on the clock?

Removing the phase feature and retraining answers a different question: the retrained policy finds
substitutes, so a small drop in success rate cannot distinguish "the clock was never used" from
"the clock was used but something else could stand in". This feeds one policy its own recorded
observations with only the phase entries falsified, and measures how far the predicted action
moves. Same weights, one input changed.

The comparison that matters is task 1 against task 2. Task 1 learned from human teleoperation,
where timing varies between attempts; task 2 learned from a waypoint script, where every episode
runs the same motion at the same speed, so joint angles alone nearly determine the stage. If the
script's policy is the less clock-sensitive of the two, that is evidence the demo source -- not the
task structure -- explains why removing time costs 27.2pp on task 1 and about 6pp here.

Usage:  python probe_phase_sensitivity.py RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from common import (build_per_agent_observations, load_action_norm_params,
                    load_norm_params, normalize_one_obs, unnormalize_actions)
from diffusion_model import make_policy_from_config


def phase_slots(obs_dim: int) -> list[int]:
    """Where the three phase entries sit in each arm's block.

    Layout per arm is joints(7) + object(3) + target(7) + phase(3), stacked left then right, so the
    phase triplets are the last three of each half. Reading the width from obs_dim keeps this right
    for the 40-, 42- and 44-wide variants.
    """
    half = obs_dim // 2
    return [half - 3, half - 2, half - 1, obs_dim - 3, obs_dim - 2, obs_dim - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--steps", type=str, default="100,200,300,400,500,600,700")
    ap.add_argument("--shift", type=float, default=0.2,
                    help="How far to move phase, as a fraction of the episode. 0.2 is a fifth of "
                         "the way through -- far enough that a policy reading the clock should "
                         "visibly change its mind about which stage it is in.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'run':22s} {'phase 교란 시 행동 변화':>22s} {'행동 규모':>10s} {'상대':>8s}")

    for rd in args.run_dirs:
        rd = Path(rd)
        cfg = json.loads((rd / "run_config.json").read_text())
        if cfg["data"].get("drop_phase"):
            print(f"{rd.name:22s}  (phase 미사용 조건 — 건너뜀)")
            continue

        state = torch.load(rd / "diffusion_best.pt", map_location=device)
        model = make_policy_from_config(cfg["model"])
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        model.to(device).eval()

        obs_p = load_norm_params(rd / "obs_norm_params.json")
        act_p = load_action_norm_params(rd / "action_norm_params.json")
        horizon = int(cfg["data"]["episode_length"])
        slots = phase_slots(int(cfg["model"]["obs_dim"]))

        with h5py.File(cfg["data"]["teleop_dataset"], "r") as f:
            name = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))[0]
            raw_len = int(f["data"][name]["actions"].shape[0])
            obs = build_per_agent_observations(
                f["data"][name], cfg["data"]["obs_mode"], horizon,
                drop_cube=bool(cfg["data"].get("drop_cube", False)),
                right_arm_view=cfg["data"].get("right_arm_view"),
            ).reshape(horizon, -1).astype(np.float32)

        deltas, scales = [], []
        for step in [int(s) for s in args.steps.split(",") if int(s) < raw_len - 60]:
            true = obs[step].copy()
            # Falsify only the clock: rebuild the (phase, sin, cos) triplet for a shifted time.
            p = float(np.clip(step / max(raw_len - 1, 1) + args.shift, 0.0, 1.0))
            ang = 2.0 * np.pi * p
            fake = true.copy()
            for j, v in zip(slots, [p, np.sin(ang), np.cos(ang)] * 2):
                fake[j] = v

            with torch.no_grad():
                batch = torch.from_numpy(np.stack([
                    normalize_one_obs(true, obs_p), normalize_one_obs(fake, obs_p)])).to(device)
                out = model.predict_action_chunk(batch, num_inference_steps=10).cpu().numpy()
            a_true = unnormalize_actions(out[0], act_p)
            a_fake = unnormalize_actions(out[1], act_p)
            deltas.append(np.abs(a_true - a_fake).mean())
            scales.append(np.abs(a_true).mean())

        d, s = float(np.mean(deltas)), float(np.mean(scales))
        print(f"{rd.name:22s} {d:>22.4f} {s:>10.4f} {100*d/max(s,1e-9):>7.1f}%")

    print(f"\n  phase를 {args.shift:.0%} 앞당겨 넣었을 때 행동이 얼마나 달라지는가.")
    print("  값이 클수록 그 정책이 시계에 의존한다는 뜻입니다.")


if __name__ == "__main__":
    main()
