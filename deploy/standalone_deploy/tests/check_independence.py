#!/usr/bin/env python3
"""Checks that the runtime does not need LeRobot, the training directories, or the network.

  python tests/check_independence.py          # writes tests/independence_report.json

1. source scan: no `import lerobot` / `from lerobot` / diffusers / einops / torchvision in runtime sources
2. no absolute paths (/home, /media, /root, C:\\) in runtime sources or packaged json
3. runtime imports with lerobot/diffusers/einops/torchvision blocked, outbound network blocked
   (only 127.0.0.1 allowed), HF_HUB_OFFLINE=1; lists every third-party top-level module that got imported
4. the package is copied to a fresh temp directory and the dry-run executed from there (relative paths only)
5. ACT on CPU works; Diffusion on CPU refuses without --allow-slow-cpu and works with it
"""
from __future__ import annotations

import importlib.abc
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("lerobot", "diffusers", "einops", "torchvision", "huggingface_hub", "transformers")
RUNTIME_DIRS = ("common", "act", "diffusion")


def scan_sources() -> dict:
    imp = re.compile(r"^\s*(import|from)\s+(lerobot|diffusers|einops|torchvision|huggingface_hub)\b", re.M)
    absp = re.compile(r"(/home/|/media/|/root/|[A-Z]:\\\\)")
    hits, paths, files = [], [], []
    for d in RUNTIME_DIRS:
        for f in sorted((ROOT / d).rglob("*")):
            if f.suffix not in (".py", ".json") or "__pycache__" in f.parts:
                continue
            files.append(str(f.relative_to(ROOT)))
            text = f.read_text(encoding="utf-8")
            hits += [f"{f.relative_to(ROOT)}:{m.group(0).strip()}" for m in imp.finditer(text)]
            paths += [f"{f.relative_to(ROOT)}:{m.group(0)}" for m in absp.finditer(text)]
    return {"files_scanned": len(files), "forbidden_import_lines": hits, "absolute_path_hits": paths}


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked import {name}")
        return None


def guarded_import_and_run() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.meta_path.insert(0, _Block())
    real_connect = socket.socket.connect
    attempts = []

    def connect(self, addr):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "localhost", "::1"):
            attempts.append(str(addr))
            raise OSError(f"network blocked by check_independence: {addr}")
        return real_connect(self, addr)

    socket.socket.connect = connect
    before = set(sys.modules)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch

    from act.policy import ACTRuntime
    from common.spec import TRAINING_ENV_STATE
    from diffusion.policy import DiffusionRuntime

    out = {}
    stdlib = set(sys.stdlib_module_names)
    third = sorted({m.split(".")[0] for m in sys.modules if m not in before} - stdlib -
                   {"common", "act", "diffusion", "tests", "__main__"})
    out["third_party_top_level_imported"] = third
    out["direct_runtime_dependencies"] = ["torch", "numpy", "safetensors"]

    act_cpu = ACTRuntime(device="cpu")
    act_cpu.reset(2026)
    r = act_cpu.step([0.0] * 14, TRAINING_ENV_STATE.tolist())
    out["act_cpu_fallback"] = {"ok": bool(np.isfinite(r["action"]).all()), "first_step_ms": r["inference_ms"]}
    try:
        DiffusionRuntime(device="cpu")
        out["diffusion_cpu_without_flag"] = "UNEXPECTEDLY ACCEPTED"
    except RuntimeError as exc:
        out["diffusion_cpu_without_flag"] = f"refused: {exc}"
    d = DiffusionRuntime(device="cpu", allow_slow_cpu=True)
    t0 = time.perf_counter()
    r = d.step([0.0] * 14, TRAINING_ENV_STATE.tolist())
    out["diffusion_cpu_allow_slow"] = {"ok": bool(np.isfinite(r["action"]).all()),
                                       "first_inference_ms": (time.perf_counter() - t0) * 1000.0}
    if torch.cuda.is_available():
        for name, rt in (("act", ACTRuntime(device="cuda")), ("diffusion", DiffusionRuntime(device="cuda"))):
            rt.reset(2026)
            out[f"{name}_cuda_step_ok"] = bool(np.isfinite(rt.step([0.0] * 14, TRAINING_ENV_STATE.tolist())["action"]).all())
    out["blocked_modules_present"] = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    out["outbound_connection_attempts"] = attempts
    socket.socket.connect = real_connect
    return out


def relocated_dry_run() -> dict:
    with tempfile.TemporaryDirectory(prefix="standalone_copy_") as tmp:
        dst = Path(tmp) / "moved_package"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("__pycache__", "parity_runs", "reference_*.npz"))
        res = {}
        for kind in ("act", "diffusion"):
            p = subprocess.run([sys.executable, "-I", str(dst / kind / "dry_run.py"), "--steps", "3"],
                               cwd=tempfile.gettempdir(), capture_output=True, text=True,
                               env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": ""})
            res[kind] = {"returncode": p.returncode, "last_line": (p.stdout.strip().splitlines() or [""])[-1][:160],
                         "stderr_tail": p.stderr.strip()[-300:]}
        return res


def main():
    rep = {"python": sys.version.split()[0], "python_ok_3_11": sys.version_info[:2] >= (3, 11)}
    rep["source_scan"] = scan_sources()
    rep["relocated_dry_run"] = relocated_dry_run()
    rep["guarded_runtime"] = guarded_import_and_run()
    import torch
    rep["torch"] = torch.__version__
    g = rep["guarded_runtime"]
    rep["pass"] = (not rep["source_scan"]["forbidden_import_lines"] and not rep["source_scan"]["absolute_path_hits"]
                   and not g["blocked_modules_present"] and not g["outbound_connection_attempts"]
                   and all(v["returncode"] == 0 for v in rep["relocated_dry_run"].values())
                   and g["act_cpu_fallback"]["ok"] and g["diffusion_cpu_without_flag"].startswith("refused"))
    (ROOT / "tests/independence_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
