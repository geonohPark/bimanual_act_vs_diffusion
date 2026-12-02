#!/usr/bin/env bash
# 11-04 사용자 지시: 가벼운 Diffusion(c128) 과제 1·2 각 100회, 실패 원인 분석용 진단 기록 (±1mm 평가와 같은 조건·위치 = c128 평가의 처음 100회)
set -u
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
PYA=$HOME/anaconda3/envs/act/bin/python; T1=$HOME/lerobot_task1; T2=$HOME/lerobot_task2; D=$T1/diag
META=$T1/data_teleop/meta_t1.json
ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$META'))['env_state']))")
HOR=$($PYA -c "import json;print(json.load(open('$META'))['episode_len_max'])")
YXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[0]:.6f},{e[1]:.6f}')")
GXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[2]:.6f},{e[3]:.6f}')")
LOG "시작"
( cd $T2 && NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $D/t2_traj.npz --diag_out $D/t2_diag.npz" \
    ./rollout_batched.sh diag_t2_c128 runs/diffusion_c128/checkpoints/last/pretrained_model 6141 100 --ddim_steps 10 ) &
NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $D/t1_traj.npz --diag_out $D/t1_diag.npz" \
    $T1/rollout_t1_tele30.sh diag_t1_c128 $T1/runs_teleop/diffusion_c128/checkpoints/last/pretrained_model 6142 100 $ENVS $HOR $YXY $GXY --ddim_steps 10 &
wait
for k in t1 t2; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_diag_${k}_c128.log) tb=$(grep -c Traceback $HOME/lr_diag_${k}_c128.log)"; done
LOG "DIAG_DONE"
