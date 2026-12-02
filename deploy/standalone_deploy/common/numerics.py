"""Floating-point mode for CUDA convolutions / matmuls.

pytorch-default (default): PyTorch's own defaults, which LeRobot 0.6.1 does not change:
    torch.backends.cudnn.allow_tf32 = True   (convolutions may use TF32)
    torch.backends.cuda.matmul.allow_tf32 = False
  This is the mode the checkpoints were evaluated with. Because TF32 convolution results depend on the cuDNN
  version and GPU, the Diffusion U-Net output differs from the training PC by ~1e-3 (normalized units) on a
  different torch/cuDNN build. ACT has no convolutions and is unaffected (<1e-5).
strict-fp32: TF32 disabled for both. Bitwise identical between torch 2.11/cuDNN 9.19 and torch 2.7/cuDNN 9.24 on
  the same GPU (verified), at ~2.5x the Diffusion inference time.
These flags are process-global.
"""
from __future__ import annotations

import torch

MODES = ("pytorch-default", "strict-fp32")


def apply(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"numerics must be one of {MODES}")
    tf32 = mode == "pytorch-default"
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    return current()


def current() -> dict:
    return {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}
