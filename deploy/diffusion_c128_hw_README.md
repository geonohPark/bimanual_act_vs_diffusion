# 가벼운 Diffusion Policy 실물 이식 꾸러미 (과제 1, 과제 2)

U-Net 채널 **128 / 256 / 512** 로 다시 학습한 Diffusion Policy 두 개입니다 (기존 모델은 256 / 512 / 1024).
채널 외의 조건(배치 64 x 100,000스텝, 관측 2프레임, 16걸음 예측 중 8걸음 실행, DDIM 10단계)은 기존과 같습니다.

| 폴더 | 과제 | 환경상태 상수 (environment_state) |
|---|---|---|
| `task1_diffusion/` | 과제 1 독립 병렬 (두 큐브 → 한 바구니) | [-0.156908, 0.393451, -0.387259, 0.477005, -0.28978, 0.32167] |
| `task2_diffusion/` | 과제 2 순차 협력 (중계대 핸드오버) | [-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55] |

두 폴더는 실행 방법이 기존 `task2_final/standalone_deploy` 의 diffusion 과 **완전히 같습니다** (LeRobot 불필요,
torch + numpy + safetensors 만). 다른 것은 가중치와 환경상태 상수뿐이므로, **과제에 맞는 폴더의 서버를 띄우는 것**만 주의하면 됩니다.
상수가 다른 관측이 들어오면 서버가 거부합니다 (과제 2 서버에 과제 1 상수를 보내는 실수 방지).

## 대상 PC 에서

```bash
conda activate env_isaaclab            # Python 3.11, torch, numpy, safetensors
cd <USB>/diffusion_c128_hw/task1_diffusion      # 과제 2 는 task2_diffusion

python diffusion/dry_run.py             # 로봇 없이 몇 걸음
python diffusion/check_demo.py          # 데모 관절각을 넣어 출력이 데모와 비슷한지 (도 단위 평균 오차)
python tests/run_parity.py              # 학습 PC 의 LeRobot 출력과 수치 비교 (pass: true 이면 OK)
python tests/run_parity.py --numerics strict-fp32

python diffusion/server.py --port 7002 --host 127.0.0.1    # ROS 브리지가 붙는 서버 (GPU 필요)
```

- 관측: 관절각 14개 (기본자세 대비 상댓값) + 환경상태 상수 6개. 출력: 역정규화된 14D 행동,
  서보 목표각 = 기본자세 + 0.25 x 행동 (관절제한으로 클립). 기본자세·관절제한·순서는 각 폴더의 `diffusion/hw_spec.json`.
- TCP 프로토콜은 기존과 같습니다 (`{"cmd":"step","observation_state":[14],"observation_environment_state":[6]}`).
- `original_lerobot_pretrained_model/` 은 LeRobot 원본 체크포인트(기록·재변환용)이고, 실행에는 쓰지 않습니다.

## 학습 PC 에서 확인한 것

- task1: down_dims [128, 256, 512], 텐서 148개
- task2: down_dims [128, 256, 512], 텐서 148개

### 수치 비교 결과 (학습 PC, 2026-11-04, isaaclab51 env = 대상 PC 와 같은 torch 2.7, LeRobot 없음)

| | `--numerics strict-fp32` | 기본 (`pytorch-default`) | 데모 대조 (평균 / 중앙값) |
|---|---|---|---|
| task1 | **pass, 오차 0** (비트 단위 일치) | 최대 3.2e-3 (허용 1e-5 초과 → pass: false) | 0.42° / 0.10° |
| task2 | **pass, 오차 0** (비트 단위 일치) | 최대 4.1e-3 (허용 1e-5 초과 → pass: false) | 0.40° / 0.11° |

기본 수치의 차이는 모델 오류가 아니라 합성곱의 TF32 연산 때문입니다 (기준 출력은 torch 2.11 / cuDNN 9.19, 대상 env 는 torch 2.7 / cuDNN 9.24 로
TF32 합성곱 결과가 미세하게 다름). TF32 를 끈 strict-fp32 에서는 오차가 정확히 0 이므로 변환은 정확합니다. 기존 task2 standalone 패키지도 같은 현상(3.8e-3)이었습니다.
원본과 똑같은 출력이 필요하면 서버를 `--numerics strict-fp32` 로 띄우세요 (조금 느려짐).
