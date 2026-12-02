"""Input validation shared by both runtimes."""
from __future__ import annotations

import math

import numpy as np

from .spec import TRAINING_ENV_STATE


def as_vector(values, n: int, name: str) -> np.ndarray:
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != n:
        raise ValueError(f"{name} must be a list of {n} numbers")
    vec = np.asarray(values, dtype=np.float64)
    if not all(math.isfinite(v) for v in vec):
        raise ValueError(f"{name} contains NaN/inf")
    return vec.astype(np.float32)


def check_env_state(env: np.ndarray, allow_override: bool) -> None:
    """The 6D environment_state was a constant in every training frame. Anything else is out of distribution."""
    if allow_override:
        return
    err = float(np.max(np.abs(env - TRAINING_ENV_STATE)))
    if err > 1e-6:
        raise ValueError(f"observation_environment_state differs from the training constant "
                         f"{TRAINING_ENV_STATE.tolist()} by {err:.3g} (start the server with "
                         f"--allow-env-state-override to accept it)")
