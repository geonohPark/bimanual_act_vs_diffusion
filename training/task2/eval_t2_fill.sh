#!/usr/bin/env bash
# 과제 2 표 채우기: Diffusion 10만 스텝(배치 64, ACT 와 같은 예산), DDIM 10, 큐브 고정, env 25개, 250회, 시드 2026.
# (ACT 10만 스텝의 같은 조건 값 30.0% 는 lr_fix_act_b25_noplace.log — 같은 클라이언트·같은 설정)
set -u
cd $HOME/lerobot_task2
NENVS=25 ./rollout_batched.sh t2_diff100k_b25 runs/diffusion/checkpoints/last/pretrained_model 6083 250 --ddim_steps 10
echo "t2_diff100k_b25 $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_t2_diff100k_b25.log)"
