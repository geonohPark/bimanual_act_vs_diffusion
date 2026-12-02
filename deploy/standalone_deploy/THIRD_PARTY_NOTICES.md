# Third-party code

| 파일 | 출처 | 라이선스 | 원본 파일 sha256 |
|---|---|---|---|
| `act/model.py` | LeRobot 0.6.1 `lerobot/policies/act/modeling_act.py` (ACT, ACTEncoder(Layer), ACTDecoder(Layer), get_activation_fn) — Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team | Apache-2.0 (`third_party_licenses/LeRobot-0.6.1-LICENSE`) | a6c1a49c5daafa513b9abee9b986205d327e25c70ed13623ab2e6c0ab6b1f577 |
| `diffusion/model.py` | LeRobot 0.6.1 `lerobot/policies/diffusion/modeling_diffusion.py` (U-Net blocks) — Copyright 2024 Columbia AI & Robotics Lab and The HuggingFace Inc. team | Apache-2.0 | b5512f37729ab636badcdd589395ecfd14312289eaa621d6f9d38db9d5df531d |
| `diffusion/policy.py` (큐 동작) | LeRobot 0.6.1 `DiffusionPolicy.select_action`, `policies/utils.py:populate_queues` | Apache-2.0 | b5512f37…, 237900903871bf8f738997b2a1c676d3e730b0d188c901cce13b9fa8e4b1690c |
| `common/normalization.py` | LeRobot 0.6.1 `lerobot/processor/normalize_processor.py` (`_apply_transform`) | Apache-2.0 | f0cd88bec4c954a93ba1cc90300473b96eb177762789c1780cf07801fc1af9d6 |
| `diffusion/ddim.py` | diffusers 0.39.0 `diffusers/schedulers/scheduling_ddim.py` (betas_for_alpha_bar, DDIMScheduler) — Copyright 2025 Stanford University Team and The HuggingFace Team | Apache-2.0 (`third_party_licenses/diffusers-0.39.0-LICENSE`) | a61e4d99402d1186d2aec1bec8b0f336108b06d72c07e7eb2eb837a44a9b196c |

수정 사항은 각 파일 머리말에 적었다. 모델 가중치는 LeRobot으로 학습한 자체 체크포인트에서 변환했다.
