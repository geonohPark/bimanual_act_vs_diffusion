"""Standalone ACT runtime: weights + normalization + action queue. Mirrors LeRobot 0.6.1 exactly:

  LeRobot pipeline per step:  preprocessor (MEAN_STD on observation.state, ENV passed through)
                              -> ACTPolicy.select_action
                              -> postprocessor (inverse MEAN_STD on the action)
  ACTPolicy.select_action (temporal_ensemble_coeff=None, n_action_steps=100):
      if the action queue is empty: chunk = model(obs)[:, :n_action_steps]; queue.extend(chunk.transpose(0, 1))
      return queue.popleft()
  So the observation is only used on the step that refills the queue (steps 0, 100, 200, ...).
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from common import normalization as N
from common import numerics as NUM
from common.inputs import as_vector, check_env_state
from common.spec import HwSpec

from .model import ACTInference

HERE = Path(__file__).resolve().parent


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False (use --device cpu)")
    return torch.device(requested)


class ACTRuntime:
    name = "act"
    default_seed = 2026

    def __init__(self, device: str = "auto", allow_env_state_override: bool = False,
                 numerics: str = "pytorch-default"):
        self.numerics = numerics
        self.numerics_flags = NUM.apply(numerics)
        self.cfg = json.loads((HERE / "model_config.json").read_text(encoding="utf-8"))
        self.spec = HwSpec(HERE / "hw_spec.json")
        self.device = pick_device(device)
        self.allow_env_override = allow_env_state_override

        self.model = ACTInference(self.cfg)
        self.model.load_state_dict(load_file(str(HERE / "weights" / "act_inference.safetensors")), strict=True)
        self.model.to(self.device).eval()

        stats = load_file(str(HERE / "weights" / "normalization.safetensors"))
        self.stats = {k: v.to(self.device, torch.float32) for k, v in stats.items()}
        self.n_action_steps = int(self.cfg["n_action_steps"])
        self.reset(self.default_seed)

    # ------------------------------------------------------------------ state
    def reset(self, seed: int = 2026) -> None:
        """Clear the action queue and the step counter. ACT inference is deterministic; the seed is applied
        anyway so both runtimes treat reset the same way."""
        torch.manual_seed(int(seed))
        self._queue: deque = deque([], maxlen=self.n_action_steps)
        self.policy_step = 0
        self.seed = int(seed)

    # ------------------------------------------------------------------ math
    def _normalize(self, state: np.ndarray, env: np.ndarray):
        s = torch.from_numpy(state)[None].to(self.device)
        e = torch.from_numpy(env)[None].to(self.device)
        s = N.mean_std(s, self.stats["observation.state.mean"], self.stats["observation.state.std"], inverse=False)
        return s, e  # environment_state: IDENTITY (type ENV is not in the checkpoint's norm_map)

    def _unnormalize(self, a: torch.Tensor) -> torch.Tensor:
        return N.mean_std(a, self.stats["action.mean"], self.stats["action.std"], inverse=True)

    @torch.no_grad()
    def _chunk(self, state: np.ndarray, env: np.ndarray) -> torch.Tensor:
        s, e = self._normalize(state, env)
        return self.model(s, e)  # (1, 100, 14) normalized

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ API
    def step(self, observation_state, observation_environment_state) -> dict:
        state = as_vector(observation_state, 14, "observation_state")
        env = as_vector(observation_environment_state, 6, "observation_environment_state")
        check_env_state(env, self.allow_env_override)
        t0 = time.perf_counter()
        new_inference = len(self._queue) == 0
        with torch.no_grad():
            if new_inference:
                actions = self._chunk(state, env)[:, : self.n_action_steps]
                self._queue.extend(actions.transpose(0, 1))
            action = self._unnormalize(self._queue.popleft())
        out = action[0].float().cpu().numpy()  # .cpu() synchronizes
        ms = (time.perf_counter() - t0) * 1000.0
        reply = {"action": out.tolist(), "new_inference": new_inference, "policy_step": self.policy_step,
                 "inference_ms": ms, "queue_remaining": len(self._queue)}
        self.policy_step += 1
        return reply

    def predict_chunk(self, observation_state, observation_environment_state, seed: int = 0) -> dict:
        """Debug: the full 100-step de-normalized chunk for this observation. Does not touch the queue."""
        state = as_vector(observation_state, 14, "observation_state")
        env = as_vector(observation_environment_state, 6, "observation_environment_state")
        check_env_state(env, self.allow_env_override)
        with torch.no_grad():
            chunk = self._unnormalize(self._chunk(state, env))[0].float().cpu().numpy()
        return {"chunk": chunk.tolist(), "executed_indices": [0, self.n_action_steps]}

    def warmup(self, n: int) -> dict:
        from common.spec import TRAINING_ENV_STATE
        zero = np.zeros(14, np.float32)
        times = []
        for _ in range(max(1, n)):
            t0 = time.perf_counter()
            self._chunk(zero, TRAINING_ENV_STATE)
            self._sync()
            times.append((time.perf_counter() - t0) * 1000.0)
        return {"first_ms": times[0], "warm_ms": times[-1]}

    def health(self) -> dict:
        return {"policy": "act", "runtime": "standalone", "uses_lerobot": False, "obs_dim": 20,
                "state_dim": 14, "env_state_dim": 6, "action_dim": 14, "n_obs_steps": 1,
                "chunk_size": int(self.cfg["chunk_size"]), "n_action_steps": self.n_action_steps,
                "device": str(self.device), "numerics": self.numerics, **NUM.current(), "policy_step": self.policy_step, "queue_remaining": len(self._queue),
                "torch": torch.__version__}
