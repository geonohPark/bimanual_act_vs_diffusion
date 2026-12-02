#!/usr/bin/env bash
# 사용: rollout_t1.sh <이름> <pretrained_model 경로> <포트> <롤아웃 수> <env_state 쉼표6개> <horizon> [서버 추가 옵션...]
# 환경변수: NENVS(기본 25), EXTRA(클라이언트 추가 옵션, 예 "--obs_noise_ticks 1"). 결과 로그: ~/lr_<이름>.log
set -u
NAME=$1; CKPT=$2; PORT=$3; N=$4; ENVSTATE=$5; HOR=$6; shift 6
cd $HOME/lerobot_task2
$HOME/anaconda3/envs/act/bin/python policy_server.py --policy "$CKPT" --port $PORT --env_state="$ENVSTATE" "$@" \
  > $HOME/lr_${NAME}_server.log 2>&1 &
SP=$!
for i in $(seq 90); do grep -q "대기 중" $HOME/lr_${NAME}_server.log && break; sleep 2; done
export OMNI_KIT_ACCEPT_EULA=YES OMX_CUBE_SPAWN_HALF_M=0
cd $HOME/IsaacLab51/scripts/imitation_learning/robomimic
$HOME/anaconda3/envs/isaaclab51/bin/python -u play_t1_lerobot.py --port $PORT --num_envs ${NENVS:-25} --num_rollouts $N \
  --horizon $HOR --seed 2026 --headless ${EXTRA:-} > $HOME/lr_${NAME}.log 2>&1
kill $SP
echo "$NAME $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_${NAME}.log)"
