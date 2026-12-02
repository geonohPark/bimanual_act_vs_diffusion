#!/usr/bin/env bash
# 11-04: 가벼운 Diffusion (U-Net down_dims 128/256/512) 시험. 사용자 지시 후 실행.
# 기존 모델(256/512/1024)과 다른 것은 down_dims 하나뿐: 배치 64 x 100,000, T_o=2, T_p=16, T_a=8, 시드 1000, DDIM 10 추론.
# 학습: 과제 2 -> 과제 1 순서 (기존 모델은 덮어쓰지 않는다: runs/diffusion_c128, runs_teleop/diffusion_c128)
# 평가: ±1mm 평가(eval_stage.sh)와 같은 조건 (env 1, 250회, 시드 2026, 같은 큐브 위치) + 큐브 궤적 저장. 두 과제 동시에.
set -u
set -f   # down_dims=[128,256,512] 가 파일 이름 패턴으로 펼쳐지지 않게
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
PYA=$HOME/anaconda3/envs/act/bin/python; TR=$HOME/anaconda3/envs/act/bin/lerobot-train
T1=$HOME/lerobot_task1; T2=$HOME/lerobot_task2
COMMON="--policy.push_to_hub=false --policy.device=cuda --batch_size=64 --steps=100000 --save_freq=20000 --log_freq=1000 --wandb.enable=false --seed=1000"
DIFF="--policy.type=diffusion --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 --policy.down_dims=[128,256,512] --policy.diffusion_step_embed_dim=256"
STAGES=${STAGES:-"train_t2 train_t1 pack eval"}
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then LOG "경고: GPU 를 쓰는 다른 프로세스가 있다"; fi

if [[ $STAGES == *train_t2* ]]; then
  if [ -d $T2/runs/diffusion_c128/checkpoints/last ]; then LOG "과제 2 c128: 이미 있음"; else
  LOG "1 과제 2 Diffusion c128 학습"
  ( cd $T2 && $TR --dataset.repo_id=local/omx_task2_tele30 --dataset.root=$T2/data/omx_task2_tele30 $COMMON $DIFF \
      --output_dir=runs/diffusion_c128 ) > $T2/logs_diffusion_c128.log 2>&1 || { LOG "FAILED t2"; exit 1; }
  fi
fi
if [[ $STAGES == *train_t1* ]]; then
  if [ -d $T1/runs_teleop/diffusion_c128/checkpoints/last ]; then LOG "과제 1 c128: 이미 있음"; else
  LOG "2 과제 1 Diffusion c128 학습"
  ( cd $T1 && $TR --dataset.repo_id=local/omx_task1_teleop --dataset.root=$T1/data_teleop/omx_task1_teleop $COMMON $DIFF \
      --output_dir=runs_teleop/diffusion_c128 ) > $T1/logs_teleop_diffusion_c128.log 2>&1 || { LOG "FAILED t1"; exit 1; }
  fi
fi
P2=$T2/runs/diffusion_c128/checkpoints/last/pretrained_model; P1=$T1/runs_teleop/diffusion_c128/checkpoints/last/pretrained_model
for P in $P2 $P1; do
  [ -d $P ] && $PYA -c "
import json,torch;from safetensors.torch import load_file
c=json.load(open('$P/config.json'));w=load_file('$P/model.safetensors')
print('[c128]', '$P'.split('/')[-5], 'down_dims', c['down_dims'], 'params %.1fM' % (sum(v.numel() for v in w.values())/1e6))"
done

if [[ $STAGES == *pack* ]]; then
  LOG "3 실물 이식 꾸러미 -> ~/diffusion_c128_hw (task1_diffusion, task2_diffusion, LeRobot 기준 출력 포함)"
  ( cd $T1 && $PYA make_c128_hw.py --out $HOME/diffusion_c128_hw ) > $T1/make_c128_hw.log 2>&1 || LOG "FAILED pack (make_c128_hw.log)"
  PY11=$HOME/anaconda3/envs/isaaclab51/bin/python   # 대상 PC 와 같은 env (LeRobot 없음) 로 확인
  for t in task1 task2; do
    ( cd $HOME/diffusion_c128_hw/${t}_diffusion && $PY11 tests/run_parity.py && $PY11 tests/run_parity.py --numerics strict-fp32 \
      && $PY11 diffusion/check_demo.py ) > $HOME/diffusion_c128_hw/${t}_check.log 2>&1
    LOG "  $t 확인: $(grep -c '"pass": true' $HOME/diffusion_c128_hw/${t}_check.log)/2 pass, $(grep target_vs_demo_mean_deg $HOME/diffusion_c128_hw/${t}_check.log)"
  done
fi
if [[ $STAGES == *eval* ]]; then
  META=$T1/data_teleop/meta_t1.json
  ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$META'))['env_state']))")
  HOR=$($PYA -c "import json;print(json.load(open('$META'))['episode_len_max'])")
  YXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[0]:.6f},{e[1]:.6f}')")
  GXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[2]:.6f},{e[3]:.6f}')")
  mkdir -p $T1/stage
  LOG "4 평가 (±1mm, env 1, 250회, DDIM 10) 두 과제 동시"
  ( cd $T2 && NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $T1/stage/stage_t2_diff_c128.npz" \
      ./rollout_batched.sh stage_t2_diff_c128 $P2 6121 250 --ddim_steps 10 ) &
  NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $T1/stage/stage_t1_diff_c128.npz" \
      $T1/rollout_t1_tele30.sh stage_t1_diff_c128 $P1 6122 250 $ENVS $HOR $YXY $GXY --ddim_steps 10 &
  wait
  for k in stage_t1_diff_c128 stage_t2_diff_c128; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_$k.log) tb=$(grep -c Traceback $HOME/lr_$k.log)"; done
fi
LOG "C128_DONE"
