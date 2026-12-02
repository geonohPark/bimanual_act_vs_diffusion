#!/usr/bin/env python3
"""End-to-end TCP test: starts each server as a subprocess, drives it over the newline-JSON protocol, and checks
the replies against the same runtime called in-process (same machine, same numerics -> must match bitwise).

  python tests/test_tcp.py [--steps 120]          # writes tests/tcp_report.json
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from common.spec import TRAINING_ENV_STATE, HwSpec  # noqa: E402


class Client:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.f = self.sock.makefile("rwb")

    def call(self, **msg) -> dict:
        self.f.write((json.dumps(msg) + "\n").encode())
        self.f.flush()
        return json.loads(self.f.readline())

    def close(self):
        self.f.close()
        self.sock.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(proc, port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(proc.stdout.read())
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return time.time() - t0
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("server did not start")


def test(kind: str, steps: int) -> dict:
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / kind / "server.py"), "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = {"policy": kind}
    try:
        res["startup_s"] = wait_ready(proc, port)
        c = Client(port)
        h = c.call(cmd="health")
        res["health"] = h
        spec = HwSpec(ROOT / kind / "hw_spec.json")
        demo = np.load(ROOT / kind / "demo_check.npz")
        states = spec.relative(demo["q_abs"])[:steps]
        env = TRAINING_ENV_STATE.tolist()

        # error handling must not advance the rollout
        c.call(cmd="reset", seed=2026)
        errs = {
            "short_state": c.call(cmd="step", observation_state=[0.0] * 13, observation_environment_state=env),
            "nan_state": c.call(cmd="step", observation_state=[float("nan")] + [0.0] * 13, observation_environment_state=env),
            "zero_env_state": c.call(cmd="step", observation_state=[0.0] * 14, observation_environment_state=[0.0] * 6),
            "unknown_cmd": c.call(cmd="fly"),
        }
        res["error_replies"] = {k: v.get("error", "NO ERROR")[:120] for k, v in errs.items()}
        res["errors_all_rejected"] = all(v.get("ok") is False for v in errs.values())
        res["policy_step_after_errors"] = c.call(cmd="health")["policy_step"]

        r = c.call(cmd="reset", seed=2026)
        tcp = [c.call(cmd="step", observation_state=s.tolist(), observation_environment_state=env) for s in states]
        chunk = c.call(cmd="predict_chunk", observation_state=states[0].tolist(), observation_environment_state=env, seed=0)
        r2 = c.call(cmd="reset", seed=2026)
        tcp2 = [c.call(cmd="step", observation_state=s.tolist(), observation_environment_state=env)["action"] for s in states]
        c.close()

        if kind == "act":
            from act.policy import ACTRuntime as RT
        else:
            from diffusion.policy import DiffusionRuntime as RT
        rt = RT(device="cuda")
        rt.warmup(3)
        rt.reset(2026)
        local = [rt.step(s.tolist(), env) for s in states]
        a_tcp = np.array([x["action"] for x in tcp], np.float32)
        a_loc = np.array([x["action"] for x in local], np.float32)
        res.update({
            "reset_reply": r, "steps": steps,
            "tcp_vs_inprocess_max_abs_err": float(np.abs(a_tcp - a_loc).max()),
            "tcp_reset_repeat_max_abs_diff": float(np.abs(a_tcp - np.array(tcp2, np.float32)).max()),
            "new_inference_steps": [x["policy_step"] for x in tcp if x["new_inference"]],
            "policy_step_sequence_ok": [x["policy_step"] for x in tcp] == list(range(steps)),
            "predict_chunk_shape": [len(chunk["chunk"]), len(chunk["chunk"][0])],
            "predict_chunk_executed_indices": chunk["executed_indices"],
            "reply_fields": sorted(tcp[0].keys()),
            "example_step_reply": {k: (v[:3] + ["..."] if isinstance(v, list) else v) for k, v in tcp[0].items()},
        })
        res["pass"] = bool(res["errors_all_rejected"] and res["policy_step_after_errors"] == 0
                           and res["tcp_vs_inprocess_max_abs_err"] == 0.0 and res["tcp_reset_repeat_max_abs_diff"] == 0.0
                           and res["policy_step_sequence_ok"] and h.get("uses_lerobot") is False)
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        res["server_log_head"] = out.strip().splitlines()[:3]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()
    rep = {"python": sys.version.split()[0], "act": test("act", args.steps), "diffusion": test("diffusion", args.steps)}
    rep["pass"] = rep["act"]["pass"] and rep["diffusion"]["pass"]
    (ROOT / "tests/tcp_report.json").write_text(json.dumps(rep, indent=2))
    for k in ("act", "diffusion"):
        r = rep[k]
        print(f"{k:9s} pass={r['pass']} startup={r['startup_s']:.1f}s tcp_vs_local={r['tcp_vs_inprocess_max_abs_err']} "
              f"reset_repeat={r['tcp_reset_repeat_max_abs_diff']} new_inference={r['new_inference_steps'][:6]} "
              f"errors_rejected={r['errors_all_rejected']}")
        print("   ", r["server_log_head"][0][:170] if r["server_log_head"] else "")


if __name__ == "__main__":
    main()
