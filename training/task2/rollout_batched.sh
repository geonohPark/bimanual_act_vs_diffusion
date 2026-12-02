#!/usr/bin/env bash
# 사용: rollout_batched.sh <이름> <체크포인트 pretrained_model 경로> <포트> <롤아웃 수> [서버 추가 옵션...]
# 정책 서버를 띄우고 env 25개 묶음으로 롤아웃한다. 결과 로그: ~/lr_<이름>.log
set -u
NAME=$1; CKPT=$2; PORT=$3; N=$4; shift 4
cd $HOME/lerobot_task2
$HOME/anaconda3/envs/act/bin/python policy_server.py --policy "$CKPT" --port $PORT "$@" > $HOME/lr_${NAME}_server.log 2>&1 &
SP=$!
for i in $(seq 90); do grep -q "대기 중" $HOME/lr_${NAME}_server.log && break; sleep 2; done
export OMNI_KIT_ACCEPT_EULA=YES
cd $HOME/IsaacLab51/scripts/imitation_learning/robomimic_tele30
$HOME/anaconda3/envs/isaaclab51/bin/python -u play_tele30_lerobot.py --port $PORT --num_envs ${NENVS:-25} --num_rollouts $N ${EXTRA:-} \
  --seed 2026 --headless > $HOME/lr_${NAME}.log 2>&1
kill $SP
