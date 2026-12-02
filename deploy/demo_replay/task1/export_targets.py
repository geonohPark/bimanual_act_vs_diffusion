#!/usr/bin/env python3
"""시범 하나를 서보 목표각(rad, 절대값) CSV 로 내보낸다. 브리지 없이 직접 재생할 때 쓴다.
  python export_targets.py --demo 0            → demo_00_targets.csv  (50 Hz, 한 줄 = 한 걸음, 14 열 = hw_spec.json 관절순서)
목표각 = 기본자세 + 0.25 × action, 관절제한으로 클립 (정책 서버를 쓸 때 브리지가 하는 변환과 같다).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--demo", type=int, default=0)
args = ap.parse_args()
spec = json.loads((HERE / "hw_spec.json").read_text(encoding="utf-8"))
order = spec["관절순서"]
names = [j.split("_", 1)[1] for j in order]
default = np.array([spec["기본자세_rad"][n] for n in names], np.float32)
lo = np.array([spec["관절제한_rad"][n][0] for n in names], np.float32)
hi = np.array([spec["관절제한_rad"][n][1] for n in names], np.float32)
a = np.load(HERE / "demos.npz")[f"actions_{args.demo:02d}"]
tgt = np.clip(default + 0.25 * a, lo, hi)
out = HERE / f"demo_{args.demo:02d}_targets.csv"
np.savetxt(out, tgt, delimiter=",", header=",".join(order), comments="", fmt="%.6f")
print(f"{out}  ({len(tgt)} steps, {len(tgt) / 50:.1f} s)")
