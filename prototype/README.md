# Basket-put Diffusion Policy

양팔 OMX로 노란/초록 큐브를 각각 집어 바구니에 넣는 basket-put task를, 다른 학부생의
ACT 기반 프로젝트(`basket_put_ratio_training`)와 같은 데이터로 **Diffusion Policy**로
학습하는 독립 프로젝트다. teleop(30)+mimic(1009) 데이터를 비율 구분 없이 다 합쳐서
하나의 학습 풀로 쓴다.

## 포함 파일

- `common.py`: HDF5 observation/action 로더와 정규화 함수 (basket_put_ratio_training에서 그대로 가져옴)
- `diffusion_model.py`: 1D temporal conv U-Net + 경량 DDPM 스케줄러 (외부 `diffusers` 의존성 없음)
- `train_basket_put_diffusion.py`: 학습 스크립트
- `data/teleop/`, `data/mimic/`: 원본 HDF5 데이터 복사본

## 필요한 환경

```
Python packages: torch, numpy, h5py
```
IsaacSim/IsaacLab은 학습 자체에는 필요 없다 (`conda activate isaacsim` 환경에 이미
torch/h5py가 있어서 그대로 써도 됨).

## 실행

```bash
conda activate isaacsim
cd /home/user/basket_put_diffusion_policy
python train_basket_put_diffusion.py \
  --obs_mode state_no_vel_targets \
  --chunk_len 50 --batch_size 128 \
  --train_steps 60000 --eval_every 2000 \
  --num_train_timesteps 100 --num_inference_steps 10 \
  --seed 0 \
  --output_dir results/seed0
```

`results/seed0/`에 `diffusion_final.pt`(고정 step 체크포인트), `diffusion_best.pt`(검증
chunk L1 기준 최적), `obs_norm_params.json`, `action_norm_params.json`,
`split_manifest.json`, `run_config.json`, `train_summary.json`이 저장된다.

## 짧게 돌려서 파이프라인만 확인하고 싶을 때

```bash
python train_basket_put_diffusion.py --train_steps 200 --eval_every 50 --batch_size 32 \
  --output_dir results/smoke_test
```
