#!/usr/bin/env bash
# 과제 2 Diffusion — 원 코드(real-stanford/diffusion_policy lowdim)와 같은 학습량: 배치 256, 5000 에폭.
# 19,540프레임 / 256 = 76.3스텝/에폭 -> 5000 에폭 = 381,600스텝. 나머지 설정은 runs/diffusion 과 같다.
# 50,000스텝마다 저장하므로 중간 체크포인트로도 평가할 수 있다.
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
cd $HOME/lerobot_task2
LOG "Diffusion 장기 학습 시작 (배치 256, 381,600스텝)"
$HOME/anaconda3/envs/act/bin/lerobot-train \
  --dataset.repo_id=local/omx_task2_tele30 --dataset.root=$HOME/lerobot_task2/data/omx_task2_tele30 \
  --policy.type=diffusion --policy.push_to_hub=false --policy.device=cuda \
  --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 \
  --policy.down_dims='[256,512,1024]' --policy.diffusion_step_embed_dim=256 \
  --batch_size=256 --steps=381600 --save_freq=50000 --log_freq=1000 --wandb.enable=false --seed=1000 \
  --output_dir=runs/diffusion_5000ep > logs_diffusion_5000ep.log 2>&1 && LOG "DONE" || LOG "FAILED"
