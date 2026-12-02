#!/usr/bin/env python3
"""Collect every training run into one table.

Thirty-odd runs sit under results/, each with its settings in run_config.json, its training
outcome in train_summary.json, and its measured success rate in a rollout log somewhere else.
Answering "what did we actually try, and what happened" currently means opening three files per
run. This writes the whole ledger to EXPERIMENTS.md so the write-up can cite it directly.

Epochs are recomputed rather than read: no run stores them, and the same step count means a
different number of passes over the data depending on how many samples the dataset had -- which
is the single fact that explains most of this project's results.

Usage:  python make_experiment_ledger.py [--out EXPERIMENTS.md]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

# Which experiment each run belongs to. Order here is the order of the report.
GROUPS = [
    ("Task 1 — basket-put (본실험)", lambda n: n.startswith("seed") and "teleop30" in n),
    ("Task 1 — 관측 ablation", lambda n: n.startswith("ablation_")),
    ("Task 1 — 탐색 실험", lambda n: n.startswith("seed") and "teleop30" not in n),
    ("Task 2 — 라운드 1 (중계대 2cm, 산포 ±3cm)", lambda n: n.startswith("handover_")),
    ("Task 2 — 라운드 2 (재설계, 데모 30개)", lambda n: n.startswith("h2_")),
    ("Task 2 — 라운드 3 (데모 70개, 실행지평 50)", lambda n: n.startswith("h3_")),
]


def collect_rollouts() -> dict[str, list[tuple[str, float, str]]]:
    """Map each run to its evaluations, keyed by the checkpoint each log says it loaded.

    Log filenames drifted over the project (rollout_B_nophase_250.log evaluates
    ablation_B_nophase_34d), so matching on names silently loses results. Every log prints
    `[INFO] checkpoint=<path>`, and the run is that path's parent directory.
    """
    out: dict[str, list[tuple[str, float, str]]] = {}
    for log in sorted(RESULTS.glob("rollout_*.log")):
        text = log.read_text(errors="ignore")
        ckpt = re.search(r"checkpoint=(\S+)", text)
        rates = re.findall(r"Success rate:\s*([0-9.]+)", text)
        if not ckpt or not rates:
            continue
        trials = re.findall(r"out of\s*(\d+)", text)
        run = Path(ckpt.group(1)).parent.name
        out.setdefault(run, []).append(
            (log.stem.replace("rollout_", ""), float(rates[-1]) * 100,
             trials[-1] if trials else "?"))
    return out


def success_cell(run: str, rollouts: dict) -> str:
    entries = rollouts.get(run, [])
    if not entries:
        return "—"
    # Several runs were evaluated more than once (fixed vs random cube position); show each,
    # since for a blind policy those two numbers differ by a factor of six and collapsing them
    # to one would be the exact mistake this project warns about.
    return "<br>".join(f"{r:.1f}% ({n}회, {tag})" for tag, r, n in entries)


def obs_label(data: dict) -> str:
    bits = []
    view = data.get("right_arm_view")
    if view:
        bits.append({"cube": "큐브위치", "partner": "파트너관절각", "none": "없음"}[view])
    if data.get("drop_cube"):
        bits.append("큐브제거")
    if data.get("drop_phase"):
        bits.append("시간제거")
    return " · ".join(bits) if bits else "전체"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="EXPERIMENTS.md")
    args = ap.parse_args()

    rollouts = collect_rollouts()
    runs = []
    for cfg_path in sorted(RESULTS.glob("*/run_config.json")):
        run = cfg_path.parent.name
        cfg = json.loads(cfg_path.read_text())
        summary_path = cfg_path.parent / "train_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        samples = summary.get("train_samples_available") or 0
        steps = int(cfg.get("cli", {}).get("train_steps") or 0)
        batch = int(cfg.get("cli", {}).get("batch_size") or 128)
        runs.append({
            "run": run,
            "obs": obs_label(cfg.get("data", {})),
            "dim": cfg.get("model", {}).get("obs_dim"),
            "train": summary.get("train_episodes"),
            "val": summary.get("validation_episodes"),
            "samples": samples,
            "steps": steps,
            "epochs": round(steps * batch / samples) if samples else None,
            "best_step": summary.get("best_step"),
            "best_l1": summary.get("best_chunk_l1"),
            "success": success_cell(run, rollouts),
            "done": summary_path.exists(),
        })

    lines = [
        "# 실험 대장",
        "",
        f"자동 생성 · `make_experiment_ledger.py` · 총 {len(runs)}개 실행",
        "",
        "epoch은 저장되지 않아 `step × batch ÷ 학습샘플`로 다시 계산했습니다. "
        "같은 step이라도 데이터 양에 따라 각 샘플을 보는 횟수가 달라지며, "
        "이 프로젝트의 결과 대부분이 그 차이로 설명됩니다.",
        "",
    ]

    seen = set()
    for title, belongs in GROUPS:
        rows = [r for r in runs if belongs(r["run"]) and r["run"] not in seen]
        if not rows:
            continue
        seen.update(r["run"] for r in rows)
        lines += [f"## {title}", "",
                  "| 실행 | 관측 | 차원 | 학습/검증 | 샘플 | step | epoch | 최적 step | 검증오차 | 성공률 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            l1 = f"{r['best_l1']:.4f}" if isinstance(r["best_l1"], float) else "—"
            status = "" if r["done"] else " *(학습중)*"
            lines.append(
                f"| `{r['run']}`{status} | {r['obs']} | {r['dim']} | {r['train']}/{r['val']} | "
                f"{r['samples']:,} | {r['steps']:,} | {r['epochs']} | {r['best_step']} | {l1} | {r['success']} |")
        lines.append("")

    leftover = [r for r in runs if r["run"] not in seen]
    if leftover:
        lines += ["## 기타", "", "| 실행 | 샘플 | step | epoch | 검증오차 |", "|---|---|---|---|---|"]
        for r in leftover:
            l1 = f"{r['best_l1']:.4f}" if isinstance(r["best_l1"], float) else "—"
            lines.append(f"| `{r['run']}` | {r['samples']:,} | {r['steps']:,} | {r['epochs']} | {l1} |")
        lines.append("")

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(runs)}개 실행 → {args.out}")


if __name__ == "__main__":
    main()
