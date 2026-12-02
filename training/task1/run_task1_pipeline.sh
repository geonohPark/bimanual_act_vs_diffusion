#!/usr/bin/env bash
# 과제 1 (55cm, 큐브 고정, 스크립트 데모) — 과제 2 와 같은 LeRobot 설정으로 생성 -> 변환 -> 학습 -> 평가.
# 학습량은 두 정책 모두 배치 64 x 100,000스텝 (2026-10-26 사용자 결정 A안: 같은 학습 예산).
# 이어서 실행 가능: 끝난 단계는 건너뛴다. 사용자 지시 후 실행할 것 (GPU 하나당 작업 하나).
#   bash run_task1_pipeline.sh            # 전 단계
#   STAGES="eval_act eval_diff" bash run_task1_pipeline.sh
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
T1=$HOME/lerobot_task1; IL=$HOME/IsaacLab51/scripts/imitation_learning/robomimic
PYI=$HOME/anaconda3/envs/isaaclab51/bin/python; PYA=$HOME/anaconda3/envs/act/bin/python
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
STAGES=${STAGES:-"gen convert train_act eval_act train_diff eval_diff"}
DATA=$T1/data/t1_fixed30.hdf5   # 과제 2 텔레옵과 같은 30개
mkdir -p $T1/data $T1/runs
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then LOG "경고: GPU 를 쓰는 다른 프로세스가 있다"; fi

if [[ $STAGES == *gen* ]]; then
  if [ -f $DATA ]; then LOG "1 데모 생성: 이미 있음"; else
  LOG "1 데모 생성 (큐브 고정, 30개 — 과제 2 텔레옵 30개와 같은 수)"
  ( cd $IL && OMNI_KIT_ACCEPT_EULA=YES OMX_CUBE_SPAWN_HALF_M=0 $PYI -u generate_basketput_demos.py \
      --num_demos 30 --num_envs 24 --headless --dataset_file $DATA ) > $T1/gen.log 2>&1 || { LOG "FAILED gen"; exit 1; }
  fi
fi
if [[ $STAGES == *convert* ]]; then
  LOG "2 LeRobot 변환"
  $PYA $T1/convert_t1.py --src $DATA --overwrite --max_episodes 30 > $T1/convert.log 2>&1   # 생성기가 48개 저장 -> 앞 30개만 || { LOG "FAILED convert (convert.log)"; exit 1; }
  grep -E "ENV_STATE_ARG|HORIZON|episodes|frames" $T1/convert.log
fi
ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$T1/data/meta_t1.json'))['env_state']))")
HOR=$($PYA -c "import json;print(json.load(open('$T1/data/meta_t1.json'))['episode_len_max'])")
D="--dataset.repo_id=local/omx_task1_fixed --dataset.root=$T1/data/omx_task1_fixed --policy.push_to_hub=false --policy.device=cuda --log_freq=1000 --wandb.enable=false --seed=1000"
if [[ $STAGES == *train_act* ]]; then
  if [ -d $T1/runs/act/checkpoints/last ]; then LOG "3 ACT: 이미 있음"; else
  LOG "3 ACT 학습 (과제 2 와 같음: 배치 64 x 100,000스텝)"
  ( cd $T1 && $HOME/anaconda3/envs/act/bin/lerobot-train $D --policy.type=act --batch_size=64 --steps=100000 \
      --save_freq=20000 --output_dir=runs/act ) > $T1/logs_act.log 2>&1 || { LOG "FAILED act"; exit 1; }
  fi
fi
A=$T1/runs/act/checkpoints/last/pretrained_model; F=$T1/runs/diffusion/checkpoints/last/pretrained_model
if [[ $STAGES == *eval_act* ]]; then
  LOG "5 ACT 평가 (250회, 시드 2026, 큐브 고정)  env_state=$ENVS horizon=$HOR"
  NENVS=1  $T1/rollout_t1.sh t1_act_n1    $A 6071 250 $ENVS $HOR
  NENVS=25 $T1/rollout_t1.sh t1_act_b25   $A 6073 250 $ENVS $HOR
fi
if [[ $STAGES == *train_diff* ]]; then
  if [ -d $T1/runs/diffusion/checkpoints/last ]; then LOG "6 Diffusion: 이미 있음"; else
  LOG "6 Diffusion 학습 (ACT 와 같은 예산: 배치 64 x 100,000스텝)"
  ( cd $T1 && $HOME/anaconda3/envs/act/bin/lerobot-train $D --policy.type=diffusion --batch_size=64 --steps=100000 \
      --save_freq=20000 --output_dir=runs/diffusion \
      --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 \
      --policy.down_dims='[256,512,1024]' --policy.diffusion_step_embed_dim=256 ) > $T1/logs_diffusion.log 2>&1 || { LOG "FAILED diffusion"; exit 1; }
  fi
fi
if [[ $STAGES == *eval_diff* ]]; then
  LOG "7 Diffusion 평가 (DDIM 10, 250회, 시드 2026, 큐브 고정)"
  NENVS=1  $T1/rollout_t1.sh t1_diff_n1   $F 6072 250 $ENVS $HOR --ddim_steps 10
  NENVS=25 $T1/rollout_t1.sh t1_diff_b25  $F 6074 250 $ENVS $HOR --ddim_steps 10
fi
LOG "PIPELINE_DONE"
