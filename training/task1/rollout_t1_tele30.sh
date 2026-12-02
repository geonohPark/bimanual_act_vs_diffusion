#!/usr/bin/env bash
# 사용: rollout_t1_tele30.sh <이름> <pretrained_model> <포트> <롤아웃 수> <env_state 6개> <horizon> <yellow x,y> <green x,y> [서버 옵션...]
# NENVS(기본 25). 결과 로그: ~/lr_<이름>.log
set -u
NAME=$1; CKPT=$2; PORT=$3; N=$4; ENVSTATE=$5; HOR=$6; YXY=$7; GXY=$8; shift 8
cd $HOME/lerobot_task2
$HOME/anaconda3/envs/act/bin/python policy_server.py --policy "$CKPT" --port $PORT --env_state="$ENVSTATE" "$@" \
  > $HOME/lr_${NAME}_server.log 2>&1 &
SP=$!
for i in $(seq 90); do grep -q "대기 중" $HOME/lr_${NAME}_server.log && break; sleep 2; done
export OMNI_KIT_ACCEPT_EULA=YES
cd $HOME/IsaacLab51/scripts/imitation_learning/robomimic_tele30
$HOME/anaconda3/envs/isaaclab51/bin/python -u play_t1_tele30_lerobot.py --port $PORT --num_envs ${NENVS:-25} --num_rollouts $N \
  --horizon $HOR --seed 2026 --headless --yellow_xy=$YXY --green_xy=$GXY ${EXTRA:-} > $HOME/lr_${NAME}.log 2>&1
kill $SP
echo "$NAME $(grep -oE 'Success rate: [0-9.]+' $HOME/lr_${NAME}.log)"
