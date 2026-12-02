# 대상 PC 요구사항

| 항목 | 값 |
|---|---|
| OS | Ubuntu (x86_64) |
| Python | **3.11** (3.11.16에서 검증. 3.12에서도 동작 확인) |
| torch | **2.7.0+cu128**에서 검증 (기존 `env_isaaclab` 그대로). CUDA 12.8 빌드 |
| NVIDIA driver | 580.178.04 (CUDA 12.8 런타임 지원. torch wheel에 CUDA 런타임이 들어 있어 시스템 CUDA toolkit은 필요 없다) |
| 추가 Python 패키지 | `numpy` (1.26.0에서 검증), `safetensors` (0.7.0 이상. 0.8.0에서 검증, 사용 API는 `load_file`뿐) |
| 필요 없는 것 | lerobot, diffusers, einops, torchvision, huggingface_hub, 인터넷 |
| 오프라인 설치 | 기존 `env_isaaclab`에 위 세 패키지가 모두 있으므로 **설치할 wheel이 없다**. 새 환경이라면 `torch-2.7.0+cu128-cp311`, `numpy-1.26.x-cp311`, `safetensors-0.7.0-cp311` wheel과 torch의 의존 wheel(`filelock`, `typing_extensions`, `sympy`, `networkx`, `jinja2`, `fsspec`, `nvidia-*-cu12`)을 `pip download`로 받아 `pip install --no-index --find-links <dir>` |
| 환경변수 | 필요 없음 (선택: `CUDA_VISIBLE_DEVICES=0`) |
| 실행 디렉터리 | 어디서든. `python <USB>/task2_final/standalone_deploy/act/server.py ...` (패키지 내부 상대경로만 사용) |
| 포트 | ACT 7001/tcp, Diffusion 7002/tcp (`--port`로 변경 가능). 기본 bind 127.0.0.1, LAN이면 `--host 0.0.0.0` |
| 디스크 | 패키지 전체 약 340MB (ACT 88MB, Diffusion 252MB, tests 1MB) |

## 메모리 (RTX 5070 Ti에서 측정, 프로세스 전체 = CUDA context 포함, nvidia-smi 기준)

| 정책 | VRAM | 비고 |
|---|---|---|
| ACT (GPU) | 약 380MB | 가중치 88MB |
| Diffusion (pytorch-default) | 약 600MB | 가중치 252MB |
| Diffusion (strict-fp32) | 약 810MB | cuDNN workspace 증가 |
| 호스트 RAM (RSS) | ACT 약 1.0GB, Diffusion 약 1.6GB | torch import + CUDA + 가중치 (측정값) |

RTX 3070 8GB에는 두 서버를 동시에 띄워도 들어간다. 대상 PC에서는 `python tests/benchmark.py`로 같은 항목을 직접 측정할 것
(결과 파일: `tests/benchmark_NVIDIA_GeForce_RTX_3070.json`).

## 지연시간 (RTX 5070 Ti 측정값, warm-up 이후)

| | 추론 1회 mean / p99 / max | 예산 | 3070 예상 (미측정) |
|---|---|---|---|
| ACT GPU | 1.24 / 1.49 / 1.67ms (100걸음마다) | 2,000ms | 수 ms |
| ACT CPU | 9.7ms | 2,000ms | 비슷 |
| Diffusion GPU, pytorch-default | 27.6 / 29.2 / 30.6ms (8걸음마다) | 160ms | 대략 40~70ms. 예산 안으로 예상 |
| Diffusion GPU, strict-fp32 | 69.8 / 73.5 / 74.0ms | 160ms | 대략 100~180ms. 경계라 측정 필수 |
| 첫 CUDA 호출 | ACT 150ms, Diffusion 360~415ms | — | 서버 시작 시 warm-up으로 흡수 |

3070 예상치는 FP32 연산량 비율로 어림한 값이다. 실측으로 확인해야 한다.
