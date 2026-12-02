#!/usr/bin/env bash
# 병렬 평가 진단 (과제 2 ACT 10만): env 25개 x 2묶음, 장면 비교 + 50걸음마다 env 간 차이.
# (1) GPU 물리  (2) CPU 물리 — 같은 정책·같은 시드. 결과 로그 ~/lr_diag_act_gpu.log, ~/lr_diag_act_cpu.log
set -u
cd $HOME/lerobot_task2
CK=runs/act/checkpoints/last/pretrained_model
NENVS=25 EXTRA="--dump_scene --trace_every 50" ./rollout_batched.sh diag_act_gpu $CK 6101 50
NENVS=25 EXTRA="--dump_scene --trace_every 50 --device cpu" ./rollout_batched.sh diag_act_cpu $CK 6102 50
for k in diag_act_gpu diag_act_cpu; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_$k.log) tb=$(grep -c Traceback $HOME/lr_$k.log)"; done
