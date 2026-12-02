#!/usr/bin/env python3
"""diffusion server — run from anywhere: python diffusion/server.py --help"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # standalone_deploy/ on sys.path

from common.entry import server_main  # noqa: E402

if __name__ == "__main__":
    server_main("diffusion")
