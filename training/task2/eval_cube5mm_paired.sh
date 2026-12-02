#!/usr/bin/env bash
# 큐브 시작 위치 ±5mm 무작위, env 25개 묶음, 250회, 시드 2026 — 세 모델을 같은 조건으로 차례로.
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
cd $HOME/lerobot_task2
export EXTRA="--cube_xy_range 0.005"
LOG "1 ACT"
./rollout_batched.sh c5p_act runs/act/checkpoints/last/pretrained_model 6041 250
LOG "  $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_c5p_act.log)"
LOG "2 Diffusion 10만스텝 DDIM10"
./rollout_batched.sh c5p_diff100k runs/diffusion/checkpoints/last/pretrained_model 6042 250 --ddim_steps 10
LOG "  $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_c5p_diff100k.log)"
LOG "3 Diffusion 5000에폭 DDIM10"
./rollout_batched.sh c5p_diff5000 runs/diffusion_5000ep/checkpoints/last/pretrained_model 6043 250 --ddim_steps 10
LOG "  $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_c5p_diff5000.log)"
LOG "ALL_DONE"
