#!/usr/bin/env bash
# 과제 2 텔레옵 30개, 관절각 14차원 — LeRobot 공식 구현으로 Diffusion -> ACT 순차 학습 (GPU 하나당 하나씩).
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
T=$HOME/anaconda3/envs/act/bin/lerobot-train
D="--dataset.repo_id=local/omx_task2_tele30 --dataset.root=$HOME/lerobot_task2/data/omx_task2_tele30"
COMMON="--policy.push_to_hub=false --policy.device=cuda --batch_size=64 --steps=100000 --save_freq=20000 --log_freq=1000 --wandb.enable=false --seed=1000"
cd $HOME/lerobot_task2

LOG "1 — Diffusion (원 논문 저차원 설정: T_o=2, T_p=16, T_a=8, down_dims 256/512/1024)"
if [ -d runs/diffusion/checkpoints/last ]; then LOG "  이미 있음"; else
$T $D $COMMON --policy.type=diffusion --output_dir=runs/diffusion \
  --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 \
  --policy.down_dims='[256,512,1024]' --policy.diffusion_step_embed_dim=256 \
  > logs_diffusion.log 2>&1 || { LOG "FAILED diffusion"; exit 1; }
fi
LOG "  Diffusion 완료"

LOG "2 — ACT (LeRobot 기본 = 원 논문: CVAE, chunk 100, kl 10)"
if [ -d runs/act/checkpoints/last ]; then LOG "  이미 있음"; else
$T $D $COMMON --policy.type=act --output_dir=runs/act > logs_act.log 2>&1 || { LOG "FAILED act"; exit 1; }
fi
LOG "TRAIN_DONE"
