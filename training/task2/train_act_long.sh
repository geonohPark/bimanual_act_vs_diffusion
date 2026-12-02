#!/usr/bin/env bash
# 과제 2 ACT — Diffusion 장기 학습(runs/diffusion_5000ep)과 같은 학습 예산: 배치 256, 381,600스텝 (= 9,769만 샘플).
# 나머지는 runs/act 와 같은 LeRobot 기본 설정 (CVAE, chunk 100, kl 10, lr 1e-5). 50,000스텝마다 저장.
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
cd $HOME/lerobot_task2
LOG "ACT 장기 학습 시작 (배치 256, 381,600스텝)"
$HOME/anaconda3/envs/act/bin/lerobot-train \
  --dataset.repo_id=local/omx_task2_tele30 --dataset.root=$HOME/lerobot_task2/data/omx_task2_tele30 \
  --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
  --batch_size=256 --steps=381600 --save_freq=50000 --log_freq=1000 --wandb.enable=false --seed=1000 \
  --output_dir=runs/act_5000ep > logs_act_5000ep.log 2>&1 && LOG "DONE" || LOG "FAILED"
