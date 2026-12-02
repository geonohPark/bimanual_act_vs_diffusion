"""Newline-delimited JSON TCP server shared by the ACT and Diffusion runtimes (standard library only).

One JSON object per line in each direction. Commands:
  {"cmd":"health"}
  {"cmd":"reset","seed":2026}
  {"cmd":"step","observation_state":[14 floats],"observation_environment_state":[6 floats]}
  {"cmd":"predict_chunk", ...same observation fields..., "seed":0}   debug only, does not touch rollout state
Errors come back as {"ok":false,"error":"..."} and leave the policy state unchanged.

The server only computes actions. It never publishes ROS topics or talks to motors.
Connections are served one at a time (a second client waits until the first disconnects), so a single
rollout state can never be driven by two clients at once.
"""
from __future__ import annotations

import argparse
import json
import socketserver
import sys
import time
import traceback

PROTOCOL_VERSION = "omx-policy-tcp/1"


def _handle(runtime, msg: dict) -> dict:
    cmd = msg.get("cmd")
    if cmd == "health":
        return {"ok": True, "protocol": PROTOCOL_VERSION, **runtime.health()}
    if cmd == "reset":
        runtime.reset(int(msg.get("seed", runtime.default_seed)))
        return {"ok": True, "policy_step": runtime.policy_step}
    if cmd == "step":
        return {"ok": True, **runtime.step(msg["observation_state"], msg["observation_environment_state"])}
    if cmd == "predict_chunk":
        return {"ok": True, **runtime.predict_chunk(msg["observation_state"], msg["observation_environment_state"],
                                                     int(msg.get("seed", 0)))}
    raise ValueError(f"unknown cmd {cmd!r} (expected health / reset / step / predict_chunk)")


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        runtime = self.server.runtime
        peer = f"{self.client_address[0]}:{self.client_address[1]}"
        print(f"[server] client connected {peer}", flush=True)
        for raw in self.rfile:
            line = raw.strip()
            if not line:
                continue
            try:
                reply = _handle(runtime, json.loads(line))
            except Exception as exc:  # noqa: BLE001 - every failure must reach the client as JSON
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                if self.server.verbose:
                    traceback.print_exc()
            self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))
            self.wfile.flush()
        print(f"[server] client disconnected {peer}", flush=True)


class _Server(socketserver.TCPServer):
    allow_reuse_address = True


def add_server_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept LAN connections")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, default=2026, help="seed applied by the startup reset")
    ap.add_argument("--warmup", type=int, default=3, help="warm-up inferences before accepting requests")
    ap.add_argument("--allow-env-state-override", action="store_true",
                    help="accept an environment_state different from the training constant (not recommended)")
    ap.add_argument("--verbose", action="store_true")


def serve(runtime, args) -> None:
    t0 = time.perf_counter()
    info = runtime.warmup(args.warmup)
    runtime.reset(args.seed)
    print(f"[server] {runtime.name} ready on {args.host}:{args.port}  device={runtime.device}  "
          f"first_inference_ms={info['first_ms']:.1f}  warm_inference_ms={info['warm_ms']:.1f}  "
          f"startup_s={time.perf_counter() - t0:.1f}  reset_seed={args.seed}", flush=True)
    with _Server((args.host, args.port), _Handler) as srv:
        srv.runtime = runtime
        srv.verbose = args.verbose
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("[server] stopped", file=sys.stderr)
