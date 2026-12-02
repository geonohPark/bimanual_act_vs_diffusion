#!/usr/bin/env python3
"""diffusion check_demo — run from anywhere: python diffusion/check_demo.py --help"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # standalone_deploy/ on sys.path

from common.entry import check_demo_main  # noqa: E402

if __name__ == "__main__":
    check_demo_main("diffusion")
