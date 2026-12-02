#!/usr/bin/env bash
# 과제 2: 관절각 관측에 엔코더 1틱(±2*pi/4096 rad) 균일 잡음, env 25개, 250회, 시드 2026, 큐브 고정. 두 정책 같은 잡음.
set -u
cd $HOME/lerobot_task2
export EXTRA="--obs_noise_ticks 1" NENVS=25
./rollout_batched.sh t2_act_b25_tick1  runs/act/checkpoints/last/pretrained_model 6081 250
./rollout_batched.sh t2_diff_b25_tick1 runs/diffusion_5000ep/checkpoints/last/pretrained_model 6082 250 --ddim_steps 10
for k in t2_act_b25_tick1 t2_diff_b25_tick1; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_$k.log)"; done
