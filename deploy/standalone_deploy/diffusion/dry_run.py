#!/usr/bin/env python3
"""diffusion dry_run — run from anywhere: python diffusion/dry_run.py --help"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # standalone_deploy/ on sys.path

from common.entry import dry_run_main  # noqa: E402

if __name__ == "__main__":
    dry_run_main("diffusion")
