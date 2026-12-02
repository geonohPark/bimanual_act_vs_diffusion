"""Command-line entry points shared by act/ and diffusion/ (server, dry-run, demo check)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .server import add_server_args, serve
from .spec import TRAINING_ENV_STATE


def build_runtime(kind: str, args):
    if kind == "act":
        from act.policy import ACTRuntime
        return ACTRuntime(device=args.device, allow_env_state_override=getattr(args, "allow_env_state_override", False),
                          numerics=args.numerics)
    from diffusion.policy import DiffusionRuntime
    return DiffusionRuntime(device=args.device, allow_slow_cpu=args.allow_slow_cpu,
                            inference_steps=args.inference_steps,
                            allow_env_state_override=getattr(args, "allow_env_state_override", False),
                            numerics=args.numerics)


def _common_args(ap: argparse.ArgumentParser, kind: str) -> None:
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    ap.add_argument("--numerics", default="pytorch-default", choices=["pytorch-default", "strict-fp32"],
                    help="pytorch-default = TF32 convs as in the LeRobot evaluation; strict-fp32 = reproducible across builds")
    if kind == "diffusion":
        ap.add_argument("--allow-slow-cpu", action="store_true", help="permit CPU (offline tests only)")
        ap.add_argument("--inference-steps", type=int, default=None, help="DDIM steps (default 10, as validated)")


def server_main(kind: str) -> None:
    ap = argparse.ArgumentParser(description=f"standalone {kind} TCP policy server (no LeRobot)")
    _common_args(ap, kind)
    add_server_args(ap)
    args = ap.parse_args()
    serve(build_runtime(kind, args), args)


def dry_run_main(kind: str) -> None:
    ap = argparse.ArgumentParser(description=f"{kind}: a few steps from the default pose, no robot, no network")
    _common_args(ap, kind)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rt = build_runtime(kind, args)
    info = rt.warmup(2)
    rt.reset(args.seed)
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    print(f"[dry-run] {kind} device={rt.device} first_inference_ms={info['first_ms']:.1f} warm_ms={info['warm_ms']:.1f}")
    for _ in range(args.steps):
        r = rt.step([0.0] * 14, TRAINING_ENV_STATE.tolist())
        target, clipped = rt.spec.target(np.array(r["action"], np.float32))
        print(f"step {r['policy_step']:3d} new_inference={r['new_inference']!s:5} {r['inference_ms']:7.2f} ms  "
              f"raw={np.array(r['action'])}  target={target}  clipped={int(clipped.sum())}")


def check_demo_main(kind: str) -> None:
    """Open-loop check on the packaged demo: feed the recorded joint angles, compare targets with the demo."""
    ap = argparse.ArgumentParser(description=f"{kind}: open-loop demo_check (no robot)")
    _common_args(ap, kind)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rt = build_runtime(kind, args)
    rt.warmup(2)
    rt.reset(args.seed)
    demo = np.load(Path(__file__).resolve().parents[1] / kind / "demo_check.npz")
    states = rt.spec.relative(demo["q_abs"])
    raw = np.stack([np.array(rt.step(s.tolist(), TRAINING_ENV_STATE.tolist())["action"], np.float32) for s in states])
    target, _ = rt.spec.target(raw)
    err = np.degrees(np.abs(target - demo["target_abs"]))
    print(json.dumps({"policy": kind, "steps": int(len(raw)), "finite": bool(np.isfinite(raw).all()),
                      "target_vs_demo_mean_deg": round(float(err.mean()), 3),
                      "target_vs_demo_median_deg": round(float(np.median(err)), 3)}, indent=2))
