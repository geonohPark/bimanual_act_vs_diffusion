#!/usr/bin/env bash
# 과제 1 텔레옵 30개 (07-20 수집, 61.6cm, 큐브 ±2cm) — 과제 2 와 같은 설정: 관절각 14D + 상수 6D, 배치 64 x 100,000스텝.
# 평가: 큐브 두 개를 데이터 평균 시작 위치에 고정, 250회, 시드 2026, env 1개 / env 25개.
# 데이터는 이미 변환됨 (data_teleop/omx_task1_teleop, meta_t1.json). 사용자 지시 후 실행.
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
T1=$HOME/lerobot_task1; PYA=$HOME/anaconda3/envs/act/bin/python
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
STAGES=${STAGES:-"train_act eval_act train_diff eval_diff"}
META=$T1/data_teleop/meta_t1.json
ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$META'))['env_state']))")
HOR=$($PYA -c "import json;print(json.load(open('$META'))['episode_len_max'])")
YXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[0]:.6f},{e[1]:.6f}')")
GXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[2]:.6f},{e[3]:.6f}')")
D="--dataset.repo_id=local/omx_task1_teleop --dataset.root=$T1/data_teleop/omx_task1_teleop --policy.push_to_hub=false --policy.device=cuda --log_freq=1000 --wandb.enable=false --seed=1000 --batch_size=64 --steps=100000 --save_freq=20000"
mkdir -p $T1/runs_teleop
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then LOG "경고: GPU 를 쓰는 다른 프로세스가 있다"; fi
A=$T1/runs_teleop/act/checkpoints/last/pretrained_model; F=$T1/runs_teleop/diffusion/checkpoints/last/pretrained_model
if [[ $STAGES == *train_act* ]]; then
  if [ -d $T1/runs_teleop/act/checkpoints/last ]; then LOG "ACT: 이미 있음"; else
  LOG "1 ACT 학습 (배치 64 x 100,000스텝)"
  ( cd $T1 && $HOME/anaconda3/envs/act/bin/lerobot-train $D --policy.type=act --output_dir=runs_teleop/act ) > $T1/logs_teleop_act.log 2>&1 || { LOG "FAILED act"; exit 1; }
  fi
fi
if [[ $STAGES == *eval_act* ]]; then
  LOG "2 ACT 평가  env_state=$ENVS horizon=$HOR yellow=$YXY green=$GXY"
  NENVS=1  $T1/rollout_t1_tele30.sh t1tel_act_n1  $A 6091 250 $ENVS $HOR $YXY $GXY
  NENVS=25 $T1/rollout_t1_tele30.sh t1tel_act_b25 $A 6092 250 $ENVS $HOR $YXY $GXY
fi
if [[ $STAGES == *train_diff* ]]; then
  if [ -d $T1/runs_teleop/diffusion/checkpoints/last ]; then LOG "Diffusion: 이미 있음"; else
  LOG "3 Diffusion 학습 (배치 64 x 100,000스텝)"
  ( cd $T1 && $HOME/anaconda3/envs/act/bin/lerobot-train $D --policy.type=diffusion --output_dir=runs_teleop/diffusion \
      --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 \
      --policy.down_dims='[256,512,1024]' --policy.diffusion_step_embed_dim=256 ) > $T1/logs_teleop_diffusion.log 2>&1 || { LOG "FAILED diffusion"; exit 1; }
  fi
fi
if [[ $STAGES == *eval_diff* ]]; then
  LOG "4 Diffusion 평가 (DDIM 10)"
  NENVS=1  $T1/rollout_t1_tele30.sh t1tel_diff_n1  $F 6093 250 $ENVS $HOR $YXY $GXY --ddim_steps 10
  NENVS=25 $T1/rollout_t1_tele30.sh t1tel_diff_b25 $F 6094 250 $ENVS $HOR $YXY $GXY --ddim_steps 10
fi
LOG "PIPELINE_DONE"
