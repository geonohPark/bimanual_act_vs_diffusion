# ACT vs. Diffusion Policy for Bimanual Manipulation

> 협력 방식이 다른 두 양팔 과제에서 ACT와 Diffusion Policy를 같은 조건으로 비교하고, 학습한 정책을 실물 OpenMANIPULATOR-X 양팔에 이식한 학사 졸업 연구

**경희대학교 생체의공학과 학사학위논문 (2026.11)** · 지도교수: 김태성 교수님
[논문 PDF](docs/thesis.pdf) · [포스터 PDF](docs/poster.pdf)

<p align="center">
  <img src="assets/real_robot_demo.gif" width="720" alt="Real robot demo"><br>
  <sub>실물 로봇 실행 장면 (2배속). 위: 과제 1 (독립 병렬), 아래: 과제 2 (순차 협력). 왼쪽: Diffusion Policy, 오른쪽: ACT.</sub>
</p>

---

## Highlights

- **같은 조건에서 비교:** 같은 시연 데이터, 같은 공개 구현(LeRobot 0.6.1), 같은 학습량(배치 64 × 100k 스텝)으로 두 방법을 학습하고, 조건마다 250회씩 평가했습니다.
- **과제 구조에 따라 결과가 달라짐:** 독립 병렬 과제에서는 차이가 없었지만(50.4% vs 44.8%), 순차 협력 과제에서는 ACT가 유의하게 높았습니다(58.4% vs 39.2%, 95% 신뢰구간이 겹치지 않음).
- **단계별 실패 분석:** 순차 과제에서 단계별 통과율의 곱이 최종 성공률과 일치했습니다. 첫 단계의 작은 차이가 누적되어 최종 격차가 됐다는 뜻입니다.
- **평가 방법의 함정 발견:** 결정적 정책(ACT)은 초기 조건이 완전히 같으면 250회가 모두 같은 궤적이 되어 성공률이 0% 또는 100%로만 나옵니다. 그래서 공정한 비교를 위해 ±1mm 변동 조건을 설계했습니다.
- **Sim-to-Real 이식:** LeRobot 없이 PyTorch만으로 동작하는 추론 서버로 정책을 변환하고(원본과 비트 단위 일치), ROS 2 브리지로 실물 양팔 로봇에서 50Hz로 실행했습니다. 실물 결과도 시뮬레이션과 같은 경향이었습니다.

## My Role

- Isaac Lab에서 양팔 OMX 과제 2종 구성
- 실물 리더 팔 원격 조작으로 과제당 시연 30개 직접 수집
- 시연 데이터를 LeRobot 형식으로 변환하고 두 정책 학습
- 평가 프로토콜 설계 (±1mm 변동, Wilson 신뢰구간, 단계별 통과 판정) 및 분석
- PyTorch 단독 추론 서버 구현과 원본 출력 일치 검증 (TCP 인터페이스 설계 포함)
- 실물 로봇 평가 (모델별 25회)

※ 추론 서버와 로봇을 잇는 ROS 2 브리지(Docker)는 연구실 선배가 만든 기존 브리지를 사용했습니다.

## Tasks

![Tasks](assets/tasks.png)

| | 과제 1: 독립 병렬 (a–c) | 과제 2: 순차 협력 (d–f) |
|---|---|---|
| 내용 | 두 팔이 각자의 큐브를 공용 바구니에 넣음 | 왼팔이 중계대에 놓은 큐브를 오른팔이 이어받아 바구니에 넣음 |
| 팔 사이 의존성 | 없음 | 오른팔의 성공이 왼팔 결과에 달림 |
| 시연 | 원격 조작 30개 (리더–팔로워) | 원격 조작 30개 (리더–팔로워) |

- **로봇:** ROBOTIS OpenMANIPULATOR-X 2대 (팔당 5자유도 + 그리퍼), 50Hz 관절 위치 제어
- **관측:** 양팔 관절각 14차원 (카메라 영상 없음) / **행동:** 관절 목표각 14차원

## Method

![Architecture](assets/architecture.png)

| | ACT | Diffusion Policy |
|---|---|---|
| 신경망 | CVAE + Transformer (인코더 4층, 디코더 1층) | FiLM 조건화 1D U-Net |
| 파라미터 | 40.2M | 65.8M |
| 예측 / 실행 | 100걸음 / 100걸음 (2초마다 재예측) | 16걸음 / 8걸음 (0.16초마다 재생성) |
| 추론 | 순전파 1회, z = 0 → **결정적** | DDIM 10단계 → **확률적** |

## Results

### Simulation (조건당 250회, 큐브 위치 ±1mm)

<img src="assets/sim_success_rate.png" width="640">

| | ACT | Diffusion Policy |
|---|---|---|
| 과제 1 (독립 병렬) | **50.4%** [44.2–56.5] | 44.8% [38.8–51.0] |
| 과제 2 (순차 협력) | **58.4%** [52.2–64.3] | 39.2% [33.4–45.4] |

### 과제 2 단계별 분석

<img src="assets/task2_stage_analysis.png" width="640">

단계별 통과율의 곱(ACT 0.980 × 0.661 × 0.901 ≈ 0.584, Diffusion 0.828 × 0.541 × 0.875 ≈ 0.392)이 최종 성공률과 일치합니다. 순차 협력 과제에서는 앞 단계의 흔들림이 뒤 단계 실패로 누적됩니다.

### Real Robot (모델별 25회)

<img src="assets/real_success_rate.png" width="640">

| | ACT | Diffusion Policy |
|---|---|---|
| 과제 1 | 13/25 (52%) | 11/25 (44%) |
| 과제 2 | **14/25 (56%)** | 8/25 (32%) |

## Sim-to-Real Deployment

![Deployment pipeline](assets/deployment_pipeline.png)

| | ACT | Diffusion Policy |
|---|---|---|
| 원본 대비 최대 출력 오차 (strict fp32) | 0 | 0 |
| 추론 1회 시간 | 1.2 ms (100걸음마다) | 27.6 ms (8걸음마다) |
| 필요 패키지 | torch, numpy, safetensors | torch, numpy, safetensors |

## Lessons Learned

- **결정적 정책은 평가 설계를 따로 고민해야 합니다.** 시뮬레이터는 초기 상태가 같으면 결과도 같아서, ACT의 "250회 성공률"이 사실은 한 번의 결과일 수 있습니다. 병렬 시뮬레이터 25개만 써도 부동소수점 차이로 결과가 크게 바뀌었습니다 (논문 Appendix A).
- **순차 과제는 작은 차이를 곱으로 키웁니다.** 최종 성공률만 보면 원인을 알 수 없고, 단계별 판정을 넣어야 어디서 갈라지는지 보입니다.
- **배포용 추론 코드는 학습 프레임워크와 분리하는 게 좋습니다.** 로봇 PC에 학습 환경을 그대로 옮기는 대신 추론에 필요한 부분만 다시 구현하고, 출력 일치를 수치로 검증했습니다.

## Limitations

- 관절각만 관측하므로 큐브가 시연과 크게 다른 위치에 있으면 대응할 수 없습니다.
- 모델마다 학습 시드가 1개입니다.
- 실물 평가가 모델별 25회라 경향 확인 수준입니다.

## Development History

최종 결과에 이르기까지 연구 범위와 구현 방식을 세 번 바꿨습니다.

| 단계 | 기간 | 구현 | 시연 데이터 | 핵심 내용 |
|---|---|---|---|---|
| 1. 직접 구현 · 관측 분석 | 2026.07–08 | Diffusion Policy 직접 구현 | 스크립트 IK 시연 | 정책이 어떤 관측 정보를 필요로 하는지 분석 |
| 2. 동일 조건 비교 (예비) | 2026.08–09 | 직접 구현 Diffusion + ACT | 스크립트 시연 90개 | 과제 2 × 정책 2 비교 |
| 3. 최종 | 2026.09–11 | LeRobot 공개 구현 | 원격 조작 시연 30개 | 시뮬레이션 비교 + 실물 이식 (본문 결과) |

<details>
<summary><b>1단계: Diffusion Policy 직접 구현과 관측 분석</b></summary>

- **외부 라이브러리(diffusers) 없이 Diffusion Policy를 구현했습니다.** 1D temporal U-Net, FiLM 조건화, DDPM 스케줄러를 직접 작성했습니다 ([prototype/diffusion_model.py](prototype/diffusion_model.py)).
- **스크립트 시연 생성기:** 14자유도 양팔을 키보드로 원격 조작하기 어려워서 IK 웨이포인트 기반 스크립트 시연을 만들었습니다. 파지가 안정적으로 되기까지 측정으로 원인을 찾아 5가지 문제를 고쳤습니다.
  - 그리퍼를 한 번에 닫으면 물리 엔진이 큐브를 튕겨냄 → 사람처럼 단계적으로 닫도록 변경
  - IK가 매 스텝 오차를 한 번에 없애려다 진동함 → 지령 자세를 속도·가속도 제한으로 보간
  - 그 밖에 파지 오프셋 측정 시점, 대기 자세, 손목 각도 스윕 등
- **관측 분석 (과제 2):** 오른팔이 큐브 위치를 모르면 성공률이 9.6%, 큐브 참값을 알면 78.4%였습니다. 카메라 없이 **왼팔 관절각에서 정기구학으로 큐브가 놓인 위치를 추정**해 넣었더니 62.4%가 되어, 카메라로 얻는 성능 차이의 약 77%를 추가 센서 없이 회복했습니다.

</details>

<details>
<summary><b>2단계: 동일 조건 예비 비교</b></summary>

스크립트 시연 90개, 같은 관측(40차원), 조건당 250회로 두 방법을 비교했습니다.

| | Diffusion (직접 구현) | ACT |
|---|---|---|
| 과제 1 (독립 병렬) | 99.6% | 98.8% |
| 과제 2 (순차 협력) | 79.2% | 81.2% |

같은 시작 조건을 두 방법에 똑같이 주었기 때문에 시행을 짝지어 McNemar 검정을 했습니다. 과제 2에서 p = 0.645로, 이 조건에서는 두 방법이 **통계적으로 동등**했습니다.

</details>

<details>
<summary><b>3단계: 최종 설계로 전환</b></summary>

- **실물 이식을 목표로 사람 시연으로 바꿨습니다.** 스크립트 시연 대신 실물 리더 팔로 원격 조작한 시연을 과제당 30개 직접 수집했습니다.
- 정책은 직접 구현 대신 **공개 구현(LeRobot)을 수정 없이** 사용했습니다.
- 이 조건에서는 예비 비교와 달리 순차 협력 과제에서 ACT가 유의하게 높았고, 학습한 정책을 실물 로봇에 이식해 같은 경향을 확인했습니다.

</details>

## Repository Structure

```
sim/                      Isaac Lab 과제 환경과 LeRobot 정책 평가
├─ task_double_put_black_green_table_basket.py   과제 1 장면 (독립 병렬)
├─ task_handover_platform_basket.py              과제 2 장면 (순차 협력)
├─ play_t1_tele30_lerobot.py / play_tele30_lerobot.py   과제 1·2 롤아웃 평가
└─ common.py                                     관측 벡터 구성
training/                 시연 데이터 → LeRobot 형식 변환, 학습·평가 파이프라인
├─ task1/                 convert_t1.py, run_task1_teleop.sh, eval_c1mm.sh, eval_stage.sh, analyze_stage.py
└─ task2/                 convert_tele30.py, train_both.sh, policy_server.py (시뮬레이션 평가용 정책 서버)
deploy/                   실물 이식
├─ export_tools/          LeRobot 체크포인트 → 독립 추론 패키지 변환
├─ standalone_deploy/     LeRobot 없이 도는 추론 서버 (ACT, Diffusion), TCP 인터페이스
│  └─ tests/              원본 대비 출력 일치 검증, TCP 테스트, 추론 시간 벤치마크
└─ demo_replay/           시연 궤적을 실물에서 재생하는 점검 도구
prototype/                초기 단계: Diffusion Policy 직접 구현과 예비 비교 (Development History 참고)
results/
├─ sim_250/               최종 평가 로그 4개 (과제 × 방법, 250회)
└─ stage_analysis/        과제 2 단계별 통과 분석
assets/  docs/            README 그림, 논문·포스터 PDF
```

| 기능 | 파일 |
|---|---|
| LeRobot 학습 설정 (두 방법 공통 조건) | [training/task2/train_both.sh](training/task2/train_both.sh) |
| ±1mm 평가 | [training/task1/eval_c1mm.sh](training/task1/eval_c1mm.sh) |
| 단계별 통과 분석 | [training/task1/analyze_stage.py](training/task1/analyze_stage.py) |
| 추론 서버 | [deploy/standalone_deploy/](deploy/standalone_deploy/) |
| 출력 일치 검증 결과 | [deploy/standalone_deploy/tests/parity_report.md](deploy/standalone_deploy/tests/parity_report.md) |

시연 데이터, 학습된 체크포인트(약 30GB), 추론 서버 가중치는 용량 때문에 포함하지 않았습니다.

## Tech Stack

Python · PyTorch · LeRobot · Isaac Sim 5.1 / Isaac Lab · ROS 2 · Dynamixel (OpenMANIPULATOR-X)

## References

1. T. Z. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware," RSS 2023.
2. C. Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion," RSS 2023.
3. R. Cadene et al., "LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch," 2024.
