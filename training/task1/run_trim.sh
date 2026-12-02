#!/usr/bin/env bash
# 11-04 사용자 지시 (시험, 포스터 반영 안 함): 대기 구간을 자른 시범으로 Diffusion c128 재학습 → 과제별 100회 진단 평가 → 실패 원인 분석
# 비교 기준: diag/ (같은 c128 설정, 원본 데이터, 같은 큐브 위치 100회)
set -u
set -f
LOG(){ echo "[$(date '+%F %H:%M:%S')] $*"; }
export LD_LIBRARY_PATH=$HOME/anaconda3/envs/act/lib:${LD_LIBRARY_PATH:-}
PYA=$HOME/anaconda3/envs/act/bin/python; TR=$HOME/anaconda3/envs/act/bin/lerobot-train
T1=$HOME/lerobot_task1; T2=$HOME/lerobot_task2; D=$T1/diag_trim; mkdir -p $D
COMMON="--policy.push_to_hub=false --policy.device=cuda --batch_size=64 --steps=100000 --save_freq=20000 --log_freq=1000 --wandb.enable=false --seed=1000"
DIFF="--policy.type=diffusion --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 --policy.drop_n_last_frames=7 --policy.down_dims=[128,256,512] --policy.diffusion_step_embed_dim=256"
LOG "0 데이터 변환 (대기 구간 제거)"
( cd $T1 && $PYA convert_trim.py --task t1 && $PYA convert_trim.py --task t2 ) > $D/convert.log 2>&1 || { LOG "FAILED convert"; exit 1; }
grep -E '"(task|frames_before|frames_after|cut_median)"' $D/convert.log
LOG "1 학습 두 과제 동시 (c128, 배치 64 x 100,000)"
( cd $T2 && $TR --dataset.repo_id=local/omx_task2_trim --dataset.root=$T2/data/omx_task2_trim $COMMON $DIFF \
    --output_dir=runs/diffusion_c128_trim ) > $T2/logs_diffusion_c128_trim.log 2>&1 &
P1=$!
( cd $T1 && $TR --dataset.repo_id=local/omx_task1_trim --dataset.root=$T1/data_trim/omx_task1_trim $COMMON $DIFF \
    --output_dir=runs_teleop/diffusion_c128_trim ) > $T1/logs_teleop_diffusion_c128_trim.log 2>&1 &
P2=$!
wait $P1 || { LOG "FAILED train t2"; exit 1; }
wait $P2 || { LOG "FAILED train t1"; exit 1; }
LOG "2 진단 평가 과제별 100회 (±1mm, 원본 평가와 같은 위치·시드·horizon)"
META=$T1/data_teleop/meta_t1.json
ENVS=$($PYA -c "import json;print(','.join(f'{v:.6f}' for v in json.load(open('$META'))['env_state']))")
HOR=$($PYA -c "import json;print(json.load(open('$META'))['episode_len_max'])")
YXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[0]:.6f},{e[1]:.6f}')")
GXY=$($PYA -c "import json;e=json.load(open('$META'))['env_state'];print(f'{e[2]:.6f},{e[3]:.6f}')")
( cd $T2 && NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $D/t2_traj.npz --diag_out $D/t2_diag.npz" \
    ./rollout_batched.sh trim_t2_c128 runs/diffusion_c128_trim/checkpoints/last/pretrained_model 6151 100 --ddim_steps 10 ) &
NENVS=1 EXTRA="--cube_xy_range 0.001 --traj_out $D/t1_traj.npz --diag_out $D/t1_diag.npz" \
    $T1/rollout_t1_tele30.sh trim_t1_c128 $T1/runs_teleop/diffusion_c128_trim/checkpoints/last/pretrained_model 6152 100 $ENVS $HOR $YXY $GXY --ddim_steps 10 &
wait
for k in t1 t2; do echo "$k $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_trim_${k}_c128.log) tb=$(grep -c Traceback $HOME/lr_trim_${k}_c128.log)"; done
LOG "3 실패 원인 분석"
( cd $T1 && DIAG_DIR=$D $PYA analyze_diag.py ) > $D/analysis.txt 2>&1
LOG "TRIM_DONE"
