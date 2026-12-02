#!/usr/bin/env bash
# 과제 2 Diffusion (LeRobot, 5000에폭 모델) — 추론만 DDIM 10단계로 바꿔 250회. 원 논문 실물 실험 방식.
set -u
cd $HOME/lerobot_task2
$HOME/anaconda3/envs/act/bin/python policy_server.py --policy runs/diffusion_5000ep/checkpoints/last/pretrained_model \
  --port 6013 --ddim_steps 10 > $HOME/lr_diff5000_ddim10_server.log 2>&1 &
SP=$!
for i in $(seq 60); do grep -q "대기 중" $HOME/lr_diff5000_ddim10_server.log && break; sleep 2; done
export OMNI_KIT_ACCEPT_EULA=YES
cd $HOME/IsaacLab51/scripts/imitation_learning/robomimic_tele30
$HOME/anaconda3/envs/isaaclab51/bin/python -u play_tele30_lerobot.py --port 6013 --num_rollouts 250 --seed 2026 --headless \
  > $HOME/lr_diff5000_ddim10_250.log 2>&1
kill $SP
echo DONE
