#!/usr/bin/env python3
"""Does the trained policy reproduce the actions it was trained on?

Everything measured so far -- observation wiring, data integrity, temporal aggregation -- came
back clean, yet the policy fails from a training demo's own initial state. This checks the one
thing left without a simulator in the loop: feed the recorded observations straight in and compare
the predicted action chunk against the recorded one.

If the error here is small, the model learned the mapping and the failure is closed-loop drift.
If it is large, the model never learned it and the validation number is measuring something else.

Usage:  python probe_openloop_fit.py results/h2_A_cube [--demo 0]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--demo", type=int, default=0)
    ap.add_argument("--steps", type=str, default="0,100,200,300,400,500,600,700,800")
    ap.add_argument("--num_inference_steps", type=int, default=10)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(run_dir / "diffusion_best.pt", map_location=device)
    model = make_policy_from_config(cfg["model"])
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    model.to(device).eval()

    obs_p = load_norm_params(run_dir / "obs_norm_params.json")
    act_p = load_action_norm_params(run_dir / "action_norm_params.json")
    chunk_len = int(cfg["model"]["chunk_len"])
    horizon = int(cfg["data"]["episode_length"])

    dataset = cfg["data"]["teleop_dataset"]
    with h5py.File(dataset, "r") as f:
        name = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))[args.demo]
        group = f["data"][name]
        raw_len = int(group["actions"].shape[0])
        obs = build_per_agent_observations(
            group, cfg["data"]["obs_mode"], horizon,
            drop_phase=bool(cfg["data"].get("drop_phase", False)),
            drop_cube=bool(cfg["data"].get("drop_cube", False)),
            right_arm_view=cfg["data"].get("right_arm_view"),
        ).reshape(horizon, -1).astype(np.float32)
        actions = np.asarray(group["actions"], dtype=np.float32)

    print(f"demo={name}  raw_len={raw_len}  obs_dim={obs.shape[1]}  chunk_len={chunk_len}")
    print(f"{'step':>6} {'chunk_L1':>10} {'first_L1':>10} {'|a_true|':>10} {'|a_pred|':>10}")

    for step in [int(s) for s in args.steps.split(",") if int(s) < raw_len - chunk_len]:
        o = normalize_one_obs(obs[step], obs_p)
        with torch.no_grad():
            pred = model.predict_action_chunk(
                torch.from_numpy(o[None, :]).to(device),
                num_inference_steps=args.num_inference_steps,
            ).cpu().numpy()[0]
        pred = unnormalize_actions(pred, act_p)
        true = actions[step:step + chunk_len]
        print(f"{step:>6} {np.abs(pred - true).mean():>10.4f} "
              f"{np.abs(pred[0] - true[0]).mean():>10.4f} "
              f"{np.abs(true).mean():>10.4f} {np.abs(pred).mean():>10.4f}")


if __name__ == "__main__":
    main()
