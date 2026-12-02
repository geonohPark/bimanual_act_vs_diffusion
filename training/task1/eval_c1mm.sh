#!/usr/bin/env bash
# 사용자 결정 (10-30): 네 모델 모두 큐브 시작 위치 ±1mm (시드 고정, 모든 정책 같은 위치), env 1개, 250회. 두 줄로 동시에.
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
PYA=$HOME/anaconda3/envs/act/bin/python; META=$HOME/lerobot_task1/data_teleop/meta_t1.json
ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$META'))['env_state']))")
HOR=$($PYA -c "import json;print(json.load(open('$META'))['episode_len_max'])")
YXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[0]:.6f},{e[1]:.6f}')")
GXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[2]:.6f},{e[3]:.6f}')")
T2=$HOME/lerobot_task2; T1=$HOME/lerobot_task1
lane_act(){
  ( cd $T2 && NENVS=1 EXTRA="--cube_xy_range 0.001" ./rollout_batched.sh c1mm_t2_act runs/act/checkpoints/last/pretrained_model 6111 250 )
  NENVS=1 EXTRA="--cube_xy_range 0.001" $T1/rollout_t1_tele30.sh c1mm_t1_act $T1/runs_teleop/act/checkpoints/last/pretrained_model 6112 250 $ENVS $HOR $YXY $GXY
}
lane_diff(){
  ( cd $T2 && NENVS=1 EXTRA="--cube_xy_range 0.001" ./rollout_batched.sh c1mm_t2_diff runs/diffusion/checkpoints/last/pretrained_model 6113 250 --ddim_steps 10 )
  NENVS=1 EXTRA="--cube_xy_range 0.001" $T1/rollout_t1_tele30.sh c1mm_t1_diff $T1/runs_teleop/diffusion/checkpoints/last/pretrained_model 6114 250 $ENVS $HOR $YXY $GXY --ddim_steps 10
}
LOG "시작"
lane_act > $T1/eval_c1mm_act.log 2>&1 &
lane_diff > $T1/eval_c1mm_diff.log 2>&1 &
wait
for k in c1mm_t1_act c1mm_t1_diff c1mm_t2_act c1mm_t2_diff; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_$k.log) tb=$(grep -c Traceback $HOME/lr_$k.log)"; done
LOG "C1MM_DONE"
