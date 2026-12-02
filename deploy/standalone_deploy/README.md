# task2 standalone policy servers (ACT / Diffusion) — LeRobot 불필요

과제 2(핸드오버) 정책 두 개를 **LeRobot 없이** 실행하는 배포 패키지다. 대상 PC에 필요한 Python 패키지는
`torch`, `numpy`, `safetensors` 세 개뿐이다. 정책 서버는 TCP로 관측을 받아 **역정규화된 14D raw action**만 돌려준다.
ROS topic을 발행하거나 모터를 직접 움직이지 않는다.

```
standalone GPU policy server (이 패키지) ──TCP JSON──▶ ROS 2 Jazzy Docker bridge ─▶ safety/mapping ─▶ OMX JointTrajectory
```

## 1. 무엇을 변환했나

| | 원본 (task2_final, LeRobot 0.6.1) | 변환 결과 | 방식 |
|---|---|---|---|
| ACT | `act/pretrained_model` (CVAE, chunk 100) | `act/weights/act_inference.safetensors` (VAE 인코더 제외 78 텐서) | 추론 경로만 옮긴 최소 PyTorch 구현 (`act/model.py`) |
| Diffusion | `diffusion_5000ep/pretrained_model` (U-Net, DDPM 100 학습) | `diffusion/weights/unet.safetensors` (148 텐서) | 최소 PyTorch U-Net (`diffusion/model.py`) + diffusers DDIM 최소 코드 (`diffusion/ddim.py`) |
| 정규화 | `policy_*processor*.safetensors` | `*/weights/normalization.safetensors` | 원본 통계 텐서를 그대로 복사 (재계산 없음) |

- 파라미터 이름이 원본과 같아서 `load_state_dict(strict=True)`로 읽힌다.
- TorchScript, ONNX를 쓰지 않은 이유: 학습 PC(torch 2.11)에서 저장한 직렬화 모델을 대상 PC(torch 2.7)에서 읽지 못할 위험이 있다.
  최소 구현과 safetensors 조합은 torch 버전과 무관하다.
- 원본에서 가져온 코드는 Apache-2.0이다. 출처, 원본 파일 해시, 바꾼 점은 각 파일 머리말과 `third_party_licenses/`에 적었다.
- 변환은 학습 PC에서 `../export_tools/export_from_lerobot.py`로 했다. 이 스크립트만 LeRobot을 import한다.

## 2. 왜 LeRobot이 필요 없나

LeRobot이 실행 중에 하는 일을 원본 코드에서 확인하고 그대로 재현했다.

1. **전처리:** `observation.state` 정규화. ACT는 MEAN_STD, Diffusion은 MIN_MAX다. `observation.environment_state`는 타입이 ENV이고
   두 체크포인트의 `norm_map`에 없어서 **정규화하지 않는다** (IDENTITY).
2. **`select_action`:** 큐 관리와 추론.
3. **후처리:** action 역정규화. ACT 역변환은 `x*std+mean`으로 eps를 쓰지 않는다.

이 세 단계가 `common/normalization.py`, `act/policy.py`, `diffusion/policy.py`에 있다.
런타임 소스에서 `import lerobot`는 0건이다 (`tests/check_independence.py`로 확인).

## 3. 실행 (대상 PC)

```bash
conda activate env_isaaclab          # Python 3.11, torch 2.7.0+cu128, numpy, safetensors
cd <USB>/task2_final/standalone_deploy

# 로봇 없이 확인
python act/dry_run.py
python diffusion/dry_run.py
python act/check_demo.py             # 데모 개루프 대조
python diffusion/check_demo.py
python tests/run_parity.py --label robot_pc        # 원본 LeRobot 출력과 수치 비교 (아래 4절)
python tests/benchmark.py                          # 이 GPU에서 지연시간·VRAM 측정

# 서버 (하나만 띄운다: ACT 또는 Diffusion)
python act/server.py       --port 7001 --host 127.0.0.1
python diffusion/server.py --port 7002 --host 127.0.0.1
#   ROS Docker가 host 네트워크가 아니면 --host 0.0.0.0 (방화벽에서 포트만 열 것)
#   옵션: --device auto|cuda|cpu   --numerics pytorch-default|strict-fp32   --seed 2026   --warmup 3
```

- 서버는 시작할 때 warm-up 추론(CUDA 초기화 포함)을 한 뒤 `reset(seed)`을 하고 나서 연결을 받는다.
- ACT는 CUDA가 없으면 CPU로 동작한다 (`--device auto`).
- Diffusion은 CPU에서 추론 1회에 약 0.4초 걸려 50Hz를 맞출 수 없다. 그래서 CPU에서는 실행을 거부한다.
  `--allow-slow-cpu`를 주면 오프라인 시험용으로만 돌아간다.

## 4. TCP 프로토콜 (`omx-policy-tcp/1`, 한 줄에 JSON 하나)

```json
→ {"cmd":"health"}
← {"ok":true,"protocol":"omx-policy-tcp/1","policy":"act","runtime":"standalone","uses_lerobot":false,
   "obs_dim":20,"action_dim":14,"n_obs_steps":1,"n_action_steps":100,"device":"cuda","numerics":"pytorch-default", ...}

→ {"cmd":"reset","seed":2026}
← {"ok":true,"policy_step":0}

→ {"cmd":"step","observation_state":[14 floats],"observation_environment_state":[-0.139869,0.430129,-0.312699,0.325,-0.394999,0.55]}
← {"ok":true,"action":[14 floats],"new_inference":true,"policy_step":0,"inference_ms":2.3,"queue_remaining":99}

→ {"cmd":"predict_chunk","observation_state":[...],"observation_environment_state":[...],"seed":0}   # 디버그
← {"ok":true,"chunk":[[14]...],"executed_indices":[0,100]}      # Diffusion: 16x14, [1,9]. 큐·난수 상태는 그대로 둔다

← {"ok":false,"error":"ValueError: ..."}                        # 잘못된 요청. 정책 상태는 바뀌지 않는다
```

연결은 한 번에 하나만 받는다. 두 번째 클라이언트는 첫 번째가 끊을 때까지 기다린다.

## 5. ROS bridge가 지켜야 할 것

**관측 (매 제어 주기 50Hz마다 `step` 1회, 추론하지 않는 걸음에도 보낸다)**

- `observation_state` 14개, 단위 rad, **상대각** `q_relative = q_absolute − default`. 순서는 시뮬 기준이다.
  `left_joint1..5, left_gripper_joint_1, left_gripper_joint_2, right_joint1..5, right_gripper_joint_1, right_gripper_joint_2`
- sim-left(노랑) = 실물 **pair2**, sim-right(초록) = 실물 **pair1**.
- 실물에는 `gripper_joint_2` 모터가 없다. 관측의 `gripper_joint_2` 자리에는 `-gripper_joint_1` 값을 넣는다. 학습 데이터에서 두 관절의
  관측값은 |g1+g2| 평균 0.017 rad, p95 0.059 rad로 거의 대칭이었다 (물체 접촉 순간 최대 0.96 rad). 행동은 정확히 대칭이다.
- `observation_environment_state` 6개: 학습 상수 `[-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55]`를 **그대로** 보낸다.
  다른 값(0 포함)은 서버가 거부한다.
- 기본 자세 `default` (두 팔 동일, rad): `[1.5738643408, -1.7410682440, 1.6613011360, 1.2210487127, -0.0444854423, 0, 0]`.
  정확한 값은 `INTEGRATION_CONTRACT.json`에 있다.

**행동 (서버 응답 `action`은 각도가 아니다)**

```
q_target_sim = default + 0.25 * action                 # 14D, rad
q_target_sim = clip(q_target_sim, sim_limits)          # INTEGRATION_CONTRACT.json simulator_joint_limits_rad
→ sim→real 팔 매핑 (left→pair2, right→pair1), gripper_joint_2 는 버림 (mimic)
→ 실물 관절 제한 → reference slew 제한 → ROS publish
```

- 데모 대조 기준으로 ACT 목표각은 745걸음 중 1,103개 성분이 시뮬 제한에 걸린다 (원본 LeRobot과 같은 개수).
  주로 left_joint3, right_joint2, right_joint3, 그리퍼다. 클립은 반드시 적용해야 한다.

**reset**

- 에피소드를 시작할 때마다, 로봇이 기본 자세에 있을 때, 첫 `step` 전에 `{"cmd":"reset","seed":2026}`를 보낸다.
- reset이 비우는 것: ACT 행동 큐, Diffusion 관측 이력과 행동 큐, `policy_step`. 그리고 `torch.manual_seed(seed)`.

**큐와 타이밍 (서버가 관리한다)**

| | 추론 시점 (`new_inference=true`) | 그 사이 걸음 |
|---|---|---|
| ACT | step 0, 100, 200, …: 관측 1개 → 100걸음 묶음 | 큐에서 하나씩 꺼낸다 (관측은 쓰이지 않는다) |
| Diffusion | step 0, 8, 16, …: 최근 관측 2개 → 16걸음 예측, 그중 인덱스 1~8 사용 | 큐에서 하나씩 꺼낸다 (관측은 이력에 계속 쌓인다) |

- Diffusion은 reset 직후 첫 관측을 2번 복제해 이력을 채운다 (LeRobot `populate_queues`와 같다).
- 추론은 동기식이다. 추론하는 걸음의 응답이 그만큼 늦게 온다 (5070 Ti 기준 ACT 1~2ms, Diffusion 28~31ms).
  bridge의 50Hz 루프가 이 지연을 견디도록 해야 한다 (8걸음 중 1번 약 30ms).

## 6. 수치 모드

| `--numerics` | 내용 | 원본 대비 (같은 GPU, torch 2.7) | Diffusion 추론 (5070 Ti) |
|---|---|---|---|
| `pytorch-default` (기본) | PyTorch 기본값, TF32 합성곱 허용. LeRobot 평가와 같은 모드 | ACT 9.5e-6, **Diffusion 3.8e-3** | 27.6ms |
| `strict-fp32` | TF32 끔 | ACT 9.5e-6, **Diffusion 0** | 69.8ms |

Diffusion의 3.8e-3 차이는 변환 오류가 아니다. TF32 합성곱이 cuDNN 버전(학습 PC 9.19, 대상 9.24)마다 다른 커널을 고르기 때문이다.
목표각으로는 약 1e-3 rad(0.05°)다. 처음 잡음은 버전 간에 완전히 같고, TF32를 끄면 결과가 비트 단위까지 같다.
자세한 내용은 `tests/parity_report.md`에 있다.

## 7. 검증 결과 요약 (`tests/`)

- `parity_report.md` / `.json`: 원본 LeRobot과의 비교 (2개 환경 × 2개 수치 모드)
- `independence_report.json`: LeRobot·네트워크·절대경로 비의존, CPU 동작
- `tcp_report.json`: 서버 프로토콜, 오류 처리, TCP 응답과 직접 호출 결과의 일치
- `benchmark_<GPU>.json`: 지연시간, VRAM
- `reference_*.npz`: 원본 LeRobot 출력 (pytorch-default와 strict-fp32 각각)

## 8. 알려진 제한

- 시뮬 성공률 (원본 모델과 같다, 큐브 고정, 250회):
  - Diffusion 5000 에폭: 54.0% (env 25개 병렬) / 52.0% (env 1개)
  - ACT: env 1개 100%이지만 250회가 모두 같은 궤적이다. env 25개 병렬에서는 30.0%다.
- 정책의 관측에 큐브 위치가 없다. 실물에서는 학습과 같은 위치(61.6cm 배치)에 물체를 고정하는 지그가 필요하다.
- RTX 3070 지연시간은 측정하지 않았다. 대상 PC에서 `python tests/benchmark.py`로 확인할 것 (`TARGET_REQUIREMENTS.md` 참조).
- `pytorch-default` 모드의 Diffusion 출력은 GPU와 cuDNN 빌드에 따라 1e-3 수준으로 달라진다 (6절).
- 서버는 단일 클라이언트, 단일 에피소드 상태만 가진다.
