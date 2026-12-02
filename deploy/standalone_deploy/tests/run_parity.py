#!/usr/bin/env python3
"""Standalone vs LeRobot parity on demo_check (runs WITHOUT lerobot; imports of lerobot/diffusers/einops/
torchvision are blocked so an accidental dependency fails loudly).

  python tests/run_parity.py --label target_like      # writes tests/parity_runs/<label>.json

References (tests/reference_*.npz) were produced on the training PC by export_tools/export_from_lerobot.py
with LeRobot 0.6.1: torch.manual_seed(2026); policy.reset(); then select_action on each demo frame.
"""
from __future__ import annotations

import argparse
import importlib.abc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("lerobot", "diffusers", "einops", "torchvision")


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"standalone runtime must not import {name}")
        return None


sys.meta_path.insert(0, _Block())
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.spec import HwSpec  # noqa: E402

TOL = 1e-5


def run(rt, states, env, seed):
    rt.reset(seed)
    acts, newinf, ms = [], [], []
    for s in states:
        r = rt.step(s.tolist(), env.tolist())
        acts.append(r["action"]); newinf.append(r["new_inference"]); ms.append(r["inference_ms"])
    return np.asarray(acts, np.float32), np.asarray(newinf), np.asarray(ms)


def compare(kind, rt, ref, spec: HwSpec, boundary):
    states, env, seed = ref["state_rel"], ref["env_state"], int(ref["seed"])
    rt.warmup(3)
    raw, newinf, ms = run(rt, states, env, seed)
    raw2, _, _ = run(rt, states, env, seed)
    target, clipped = spec.target(raw)
    err = np.abs(raw - ref["raw_action"])
    terr = np.abs(target - ref["target_abs"])
    bad = np.flatnonzero(err.max(axis=1) > TOL)
    b0, b1 = boundary
    out = {
        "policy": kind, "device": str(rt.device), "load_ok": True,
        "action_shape": list(raw.shape), "reference_shape": list(ref["raw_action"].shape),
        "all_finite": bool(np.isfinite(raw).all()),
        "raw_action_mae": float(err.mean()), "raw_action_max_abs_err": float(err.max()),
        "target_max_abs_err_rad": float(terr.max()),
        "per_joint_max_abs_err": [float(x) for x in err.max(axis=0)],
        "first_step_over_tol": int(bad[0]) if bad.size else None, "steps_over_tol": int(bad.size), "tol": TOL,
        "new_inference_flags_identical": bool(np.array_equal(newinf, ref["new_inference"])),
        "inference_steps": [int(i) for i in np.flatnonzero(newinf)][:12],
        f"queue_boundary_{b0}_{b1}": {
            "new_inference": [bool(newinf[b0]), bool(newinf[b1])],
            "reference_new_inference": [bool(ref["new_inference"][b0]), bool(ref["new_inference"][b1])],
            "max_abs_err": [float(err[b0].max()), float(err[b1].max())]},
        "reset_reproducible_max_abs_diff": float(np.abs(raw - raw2).max()),
        "reference_reset_reproducible_max_abs_diff": float(np.abs(ref["raw_action"] - ref["raw_action_repeat"]).max()),
        "clip_count": int(clipped.sum()), "reference_clip_count": int(ref["clipped"].sum()),
        "standalone_ms_new_inference": {"mean": float(ms[newinf].mean()), "max": float(ms[newinf].max())},
        "standalone_ms_queue_pop": {"mean": float(ms[~newinf].mean()), "max": float(ms[~newinf].max())},
        "reference_ms_new_inference": {"mean": float(ref["step_ms"][ref["new_inference"]].mean()),
                                       "max": float(ref["step_ms"][ref["new_inference"]].max())},
        "reference_ms_queue_pop": {"mean": float(ref["step_ms"][~ref["new_inference"]].mean())},
    }
    if kind == "diffusion":
        sch = rt.scheduler
        sch.set_timesteps(rt.inference_steps)
        out["scheduler_alphas_cumprod_identical"] = bool(np.array_equal(sch.alphas_cumprod.numpy(),
                                                                         ref["diffusers_alphas_cumprod"]))
        out["scheduler_timesteps"] = [int(t) for t in sch.timesteps]
        out["scheduler_timesteps_identical"] = bool(np.array_equal(sch.timesteps.numpy(), ref["diffusers_timesteps"]))
    out["pass"] = bool(out["all_finite"] and out["raw_action_max_abs_err"] <= TOL
                       and out["new_inference_flags_identical"] and out["reset_reproducible_max_abs_diff"] == 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--numerics", default="pytorch-default", choices=["pytorch-default", "strict-fp32"])
    args = ap.parse_args()
    from act.policy import ACTRuntime
    from diffusion.policy import DiffusionRuntime
    res = {"label": args.label, "python": sys.version.split()[0], "torch": torch.__version__,
           "numpy": np.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "blocked_imports": list(BLOCKED), "lerobot_in_sys_modules": "lerobot" in sys.modules,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "numerics": args.numerics,
           "cudnn": torch.backends.cudnn.version()}
    sfx = "" if args.numerics == "pytorch-default" else "_strict-fp32"
    res["act"] = compare("act", ACTRuntime(device=args.device, numerics=args.numerics),
                         np.load(ROOT / f"tests/reference_act{sfx}.npz"), HwSpec(ROOT / "act/hw_spec.json"), (99, 100))
    res["diffusion"] = compare("diffusion", DiffusionRuntime(device=args.device, numerics=args.numerics),
                               np.load(ROOT / f"tests/reference_diffusion_seed2026{sfx}.npz"),
                               HwSpec(ROOT / "diffusion/hw_spec.json"), (7, 8))
    res["lerobot_in_sys_modules_after"] = any(m.split(".")[0] in BLOCKED for m in sys.modules)
    (ROOT / "tests/parity_runs").mkdir(exist_ok=True)
    (ROOT / f"tests/parity_runs/{args.label}.json").write_text(json.dumps(res, indent=2))
    for k in ("act", "diffusion"):
        r = res[k]
        print(f"{k:9s} pass={r['pass']} max_abs_err={r['raw_action_max_abs_err']:.3g} mae={r['raw_action_mae']:.3g} "
              f"first_over_tol={r['first_step_over_tol']} flags_same={r['new_inference_flags_identical']} "
              f"reset_repro={r['reset_reproducible_max_abs_diff']}")


if __name__ == "__main__":
    main()
