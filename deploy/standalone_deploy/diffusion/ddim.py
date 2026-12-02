"""Minimal DDIM scheduler, copied from diffusers 0.39.0 (diffusers/schedulers/scheduling_ddim.py).

Copyright 2025 Stanford University Team and The HuggingFace Team. Apache License 2.0
(see third_party_licenses/diffusers-0.39.0-LICENSE). Upstream file sha256:
a61e4d99402d1186d2aec1bec8b0f336108b06d72c07e7eb2eb837a44a9b196c.

Kept: betas_for_alpha_bar ("cosine"), __init__ for beta_schedule="squaredcos_cap_v2", set_timesteps with
timestep_spacing="leading", _get_variance, and step() for prediction_type="epsilon" with clip_sample.
Defaults that LeRobot 0.6.1 leaves untouched are fixed here: set_alpha_to_one=True, steps_offset=0,
thresholding=False, timestep_spacing="leading", rescale_betas_zero_snr=False, eta=0.0,
use_clipped_model_output=False. With eta=0 the step draws no random numbers, so the only randomness in a
Diffusion inference is the initial noise sample.
The arithmetic is kept as in upstream (0-dim float32 tensors for the schedule terms) so results match bitwise.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def betas_for_alpha_bar(num_diffusion_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    def alpha_bar_fn(t):
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float32)


class DDIMScheduler:
    def __init__(self, num_train_timesteps: int, beta_schedule: str, clip_sample: bool, clip_sample_range: float,
                 prediction_type: str):
        if beta_schedule != "squaredcos_cap_v2":
            raise NotImplementedError(beta_schedule)
        if prediction_type != "epsilon":
            raise NotImplementedError(prediction_type)
        self.num_train_timesteps = int(num_train_timesteps)
        self.clip_sample = bool(clip_sample)
        self.clip_sample_range = float(clip_sample_range)
        self.betas = betas_for_alpha_bar(self.num_train_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.final_alpha_cumprod = torch.tensor(1.0)  # set_alpha_to_one=True
        self.num_inference_steps = None
        self.timesteps = torch.from_numpy(np.arange(0, self.num_train_timesteps)[::-1].copy().astype(np.int64))

    def set_timesteps(self, num_inference_steps: int, device=None) -> None:
        if num_inference_steps > self.num_train_timesteps:
            raise ValueError("num_inference_steps cannot exceed num_train_timesteps")
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_train_timesteps // self.num_inference_steps  # timestep_spacing="leading"
        timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        timesteps += 0  # steps_offset
        self.timesteps = torch.from_numpy(timesteps).to(device)

    def _get_variance(self, timestep, prev_timestep):
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        variance = (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        return variance

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, eta: float = 0.0) -> torch.Tensor:
        """Returns prev_sample (upstream DDIMSchedulerOutput.prev_sample)."""
        if self.num_inference_steps is None:
            raise ValueError("run set_timesteps first")
        if eta != 0.0:
            raise NotImplementedError("only eta=0 (deterministic DDIM) is supported")
        prev_timestep = timestep - self.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
        pred_epsilon = model_output

        if self.clip_sample:
            pred_original_sample = pred_original_sample.clamp(-self.clip_sample_range, self.clip_sample_range)

        variance = self._get_variance(timestep, prev_timestep)
        std_dev_t = eta * variance ** (0.5)

        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_epsilon
        prev_sample = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction
        return prev_sample
