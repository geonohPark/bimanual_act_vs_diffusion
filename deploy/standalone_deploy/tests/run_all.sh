#!/usr/bin/env bash
# 대상 PC에서 전체 검증을 한 번에: bash tests/run_all.sh   (env_isaaclab 활성화 상태에서)
set -e
cd "$(dirname "$0")/.."
LABEL=${1:-$(hostname)}
python tests/run_parity.py --label "${LABEL}__pytorch-default" --numerics pytorch-default
python tests/run_parity.py --label "${LABEL}__strict-fp32" --numerics strict-fp32
python tests/check_independence.py > /dev/null && echo "independence: see tests/independence_report.json"
python tests/test_tcp.py
python tests/benchmark.py
python tests/make_report.py > /dev/null && echo "report: tests/parity_report.md"
