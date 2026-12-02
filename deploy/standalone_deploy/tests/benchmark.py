#!/usr/bin/env python3
"""Latency / memory benchmark. Run it on the robot PC too: the numbers depend on the GPU.

  python tests/benchmark.py [--diffusion-runs 300] [--skip-cpu]      # writes tests/benchmark_<gpu>.json

Each model is measured in its own subprocess so that "first CUDA call" really is the first one in the process.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stats(ms):
    import numpy as np
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def worker(kind: str, device: str, numerics: str, runs: int) -> dict:
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch

    from common.spec import TRAINING_ENV_STATE
    cuda = device.startswith("cuda")
    t_load = time.perf_counter()
    if kind == "act":
        from act.policy import ACTRuntime
        rt = ACTRuntime(device=device, numerics=numerics)
    else:
        from diffusion.policy import DiffusionRuntime
        rt = DiffusionRuntime(device=device, numerics=numerics, allow_slow_cpu=not cuda)
    load_s = time.perf_counter() - t_load
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    first = rt.warmup(1)["first_ms"]          # first inference in this process (CUDA init, kernel selection)
    rt.warmup(10)
    infer = []
    for _ in range(runs):
        infer.append(rt.warmup(1)["first_ms"])  # one full chunk inference (ACT 1 forward, Diffusion 10 DDIM steps)
    rt.reset(2026)
    period = rt.n_action_steps
    pops, steps_inf = [], []
    for i in range(period * 6):
        r = rt.step([0.0] * 14, TRAINING_ENV_STATE.tolist())
        (steps_inf if r["new_inference"] else pops).append(r["inference_ms"])
    out = {"policy": kind, "device": device, "numerics": numerics, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if cuda else None, "model_load_s": load_s,
           "first_inference_ms": first, "chunk_inference_ms": stats(infer),
           "step_with_inference_ms": stats(steps_inf), "step_queue_pop_ms": stats(pops),
           "actions_per_inference": period, "budget_ms_per_chunk": period * 1000.0 / 50.0}
    if cuda:
        out["torch_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
        out["torch_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout
            import os
            mine = [int(l.split(",")[1]) for l in q.strip().splitlines() if l.split(",")[0].strip() == str(os.getpid())]
            out["nvidia_smi_process_mb"] = mine[0] if mine else None
        except FileNotFoundError:
            out["nvidia_smi_process_mb"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diffusion-runs", type=int, default=300)
    ap.add_argument("--act-runs", type=int, default=300)
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        kind, device, numerics, runs = args.worker
        print("RESULT " + json.dumps(worker(kind, device, numerics, int(runs))))
        return

    import torch
    jobs = []
    if torch.cuda.is_available():
        jobs += [("act", "cuda", "pytorch-default", args.act_runs), ("diffusion", "cuda", "pytorch-default", args.diffusion_runs),
                 ("diffusion", "cuda", "strict-fp32", args.diffusion_runs)]
    if not args.skip_cpu:
        jobs += [("act", "cpu", "pytorch-default", 50), ("diffusion", "cpu", "pytorch-default", 5)]
    results = []
    for job in jobs:
        p = subprocess.run([sys.executable, __file__, "--worker", *map(str, job)], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            raise RuntimeError(p.stdout + p.stderr)
        r = json.loads(line[0][7:])
        results.append(r)
        c = r["chunk_inference_ms"]
        print(f"{r['policy']:9s} {r['device']:4s} {r['numerics']:15s} first={r['first_inference_ms']:8.1f}ms  "
              f"chunk mean={c['mean']:7.2f} p95={c['p95']:7.2f} p99={c['p99']:7.2f} max={c['max']:7.2f}  "
              f"pop mean={r['step_queue_pop_ms']['mean']:.3f}  budget={r['budget_ms_per_chunk']:.0f}ms  "
              f"vram={r.get('nvidia_smi_process_mb')}MB")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
    (ROOT / f"tests/benchmark_{tag}.json").write_text(json.dumps({"gpu": gpu, "results": results}, indent=2))


if __name__ == "__main__":
    main()
