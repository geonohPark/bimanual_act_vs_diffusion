"""Observation / action (un)normalization, reproduced from LeRobot 0.6.1.

Source: lerobot/processor/normalize_processor.py, NormalizerProcessorStep._apply_transform
(LeRobot 0.6.1, Apache-2.0, sha256 f0cd88be...). Only the two modes these checkpoints use are kept.

Exact LeRobot behaviour that matters here:
  MEAN_STD  forward : (x - mean) / (std + eps)
            inverse : x * std + mean               <- no eps on the inverse path
  MIN_MAX   forward : 2 * (x - min) / denom - 1    denom = max - min, replaced by eps where it is 0
            inverse : (x + 1) / 2 * denom + min
  A feature whose type is missing from the checkpoint's norm_map is passed through unchanged (IDENTITY).
  observation.environment_state has type ENV, which neither checkpoint maps, so it is NOT normalized.
Stats are moved to the input's device and dtype before use (float32 here).
"""
from __future__ import annotations

import torch
from torch import Tensor

EPS = 1e-8  # policy_preprocessor.json / policy_postprocessor.json "eps"


def mean_std(x: Tensor, mean: Tensor, std: Tensor, *, inverse: bool, eps: float = EPS) -> Tensor:
    if inverse:
        return x * std + mean
    return (x - mean) / (std + eps)


def min_max(x: Tensor, vmin: Tensor, vmax: Tensor, *, inverse: bool, eps: float = EPS) -> Tensor:
    denom = vmax - vmin
    denom = torch.where(denom == 0, torch.tensor(eps, device=x.device, dtype=x.dtype), denom)
    if inverse:
        return (x + 1) / 2 * denom + vmin
    return 2 * (x - vmin) / denom - 1
