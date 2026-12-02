"""Standalone Diffusion Policy runtime. Mirrors LeRobot 0.6.1 exactly:

  per step:  preprocessor (MIN_MAX on observation.state, ENV passed through)
             -> DiffusionPolicy.select_action -> postprocessor (inverse MIN_MAX on the action)

  DiffusionPolicy.select_action  (policies/diffusion/modeling_diffusion.py, policies/utils.py:populate_queues)
    queues: observation.state and observation.environment_state deques of maxlen n_obs_steps=2,
            action deque of maxlen n_action_steps=8
    populate_queues: if a queue is not full (only right after reset) the current observation is appended until
                     it is full, i.e. the first observation is duplicated; afterwards the newest is appended.
    if the action queue is empty:
        obs = stack(queue) -> (B, 2, D);  global_cond = cat([state, env_state], -1).flatten(1) -> (B, 40)
        sample = torch.randn((B, 16, 14), dtype=float32, device=model device)   # global torch RNG, no generator
        scheduler.set_timesteps(10); for t in timesteps: sample = step(unet(sample, t, global_cond), t, sample)
        actions = sample[:, n_obs_steps-1 : n_obs_steps-1+8]  = horizon indices 1..8
        queue.extend(actions.transpose(0, 1))
    return queue.popleft()

Randomness: reset(seed) calls torch.manual_seed(seed) (seeds the CPU and every CUDA generator, like the reference
run). Each inference then draws one randn of shape (1, 16, 14) from the default generator of the model device.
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

from .ddim import DDIMScheduler
from .model import DiffusionConditionalUnet1d

HERE = Path(__file__).resolve().parent


def pick_device(requested: str, allow_slow_cpu: bool) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if requested == "cpu" and not allow_slow_cpu:
        raise RuntimeError("Diffusion on CPU takes ~0.4-0.5 s per inference (DDIM 10) and cannot keep the 50 Hz loop. "
                           "Use a CUDA GPU, or pass --allow-slow-cpu for offline testing only.")
    return torch.device(requested)


class DiffusionRuntime:
    name = "diffusion"
    default_seed = 2026

    def __init__(self, device: str = "auto", allow_slow_cpu: bool = False, inference_steps: int | None = None,
                 allow_env_state_override: bool = False, numerics: str = "pytorch-default"):
        self.numerics = numerics
        self.numerics_flags = NUM.apply(numerics)
        self.cfg = json.loads((HERE / "model_config.json").read_text(encoding="utf-8"))
        self.spec = HwSpec(HERE / "hw_spec.json")
        self.device = pick_device(device, allow_slow_cpu)
        self.allow_env_override = allow_env_state_override

        self.n_obs_steps = int(self.cfg["n_obs_steps"])
        self.horizon = int(self.cfg["horizon"])
        self.n_action_steps = int(self.cfg["n_action_steps"])
        self.action_dim = int(self.cfg["action_dim"])
        global_cond_dim = (int(self.cfg["state_dim"]) + int(self.cfg["env_state_dim"])) * self.n_obs_steps
        self.unet = DiffusionConditionalUnet1d(self.cfg, global_cond_dim=global_cond_dim)
        self.unet.load_state_dict(load_file(str(HERE / "weights" / "unet.safetensors")), strict=True)
        self.unet.to(self.device).eval()

        sc = self.cfg["scheduler"]
        self.scheduler = DDIMScheduler(sc["num_train_timesteps"], sc["beta_schedule"], sc["clip_sample"],
                                       sc["clip_sample_range"], sc["prediction_type"])
        self.inference_steps = int(inference_steps or self.cfg["deploy_inference_steps"])

        stats = load_file(str(HERE / "weights" / "normalization.safetensors"))
        self.stats = {k: v.to(self.device, torch.float32) for k, v in stats.items()}
        self.reset(self.default_seed)

    # ------------------------------------------------------------------ state
    def reset(self, seed: int = 2026) -> None:
        torch.manual_seed(int(seed))
        self._q_state: deque = deque(maxlen=self.n_obs_steps)
        self._q_env: deque = deque(maxlen=self.n_obs_steps)
        self._q_action: deque = deque(maxlen=self.n_action_steps)
        self.policy_step = 0
        self.seed = int(seed)

    @staticmethod
    def _populate(queue: deque, item: torch.Tensor) -> None:
        if len(queue) != queue.maxlen:
            while len(queue) != queue.maxlen:
                queue.append(item)
        else:
            queue.append(item)

    # ------------------------------------------------------------------ math
    def _normalize(self, state: np.ndarray, env: np.ndarray):
        s = torch.from_numpy(state)[None].to(self.device)
        e = torch.from_numpy(env)[None].to(self.device)
        s = N.min_max(s, self.stats["observation.state.min"], self.stats["observation.state.max"], inverse=False)
        return s, e  # environment_state: IDENTITY

    def _unnormalize(self, a: torch.Tensor) -> torch.Tensor:
        return N.min_max(a, self.stats["action.min"], self.stats["action.max"], inverse=True)

    @torch.no_grad()
    def _sample(self, state_hist: torch.Tensor, env_hist: torch.Tensor, generator=None) -> torch.Tensor:
        """state_hist (B, n_obs, 14), env_hist (B, n_obs, 6) -> normalized full horizon (B, 16, 14)."""
        global_cond = torch.cat([state_hist, env_hist], dim=-1).flatten(start_dim=1)
        batch_size = state_hist.shape[0]
        sample = torch.randn(size=(batch_size, self.horizon, self.action_dim), dtype=torch.float32,
                             device=self.device, generator=generator)
        self.scheduler.set_timesteps(self.inference_steps)
        for t in self.scheduler.timesteps:
            model_output = self.unet(sample, torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                                     global_cond=global_cond)
            sample = self.scheduler.step(model_output, t, sample)
        return sample

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ API
    def step(self, observation_state, observation_environment_state) -> dict:
        state = as_vector(observation_state, 14, "observation_state")
        env = as_vector(observation_environment_state, 6, "observation_environment_state")
        check_env_state(env, self.allow_env_override)
        t0 = time.perf_counter()
        with torch.no_grad():
            s, e = self._normalize(state, env)
            self._populate(self._q_state, s)
            self._populate(self._q_env, e)
            new_inference = len(self._q_action) == 0
            if new_inference:
                full = self._sample(torch.stack(list(self._q_state), dim=1), torch.stack(list(self._q_env), dim=1))
                start = self.n_obs_steps - 1
                actions = full[:, start:start + self.n_action_steps]
                self._q_action.extend(actions.transpose(0, 1))
            action = self._unnormalize(self._q_action.popleft())
        out = action[0].float().cpu().numpy()
        ms = (time.perf_counter() - t0) * 1000.0
        reply = {"action": out.tolist(), "new_inference": new_inference, "policy_step": self.policy_step,
                 "inference_ms": ms, "queue_remaining": len(self._q_action)}
        self.policy_step += 1
        return reply

    def predict_chunk(self, observation_state, observation_environment_state, seed: int = 0) -> dict:
        """Debug: full 16-step de-normalized horizon for (current history + this observation), sampled with a
        separate generator seeded by `seed`. Does not modify the queues or the rollout RNG stream."""
        state = as_vector(observation_state, 14, "observation_state")
        env = as_vector(observation_environment_state, 6, "observation_environment_state")
        check_env_state(env, self.allow_env_override)
        with torch.no_grad():
            s, e = self._normalize(state, env)
            qs, qe = deque(self._q_state, maxlen=self.n_obs_steps), deque(self._q_env, maxlen=self.n_obs_steps)
            self._populate(qs, s)
            self._populate(qe, e)
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            full = self._sample(torch.stack(list(qs), dim=1), torch.stack(list(qe), dim=1), generator=gen)
            chunk = self._unnormalize(full)[0].float().cpu().numpy()
        start = self.n_obs_steps - 1
        return {"chunk": chunk.tolist(), "executed_indices": [start, start + self.n_action_steps]}

    def warmup(self, n: int) -> dict:
        from common.spec import TRAINING_ENV_STATE
        s, e = self._normalize(np.zeros(14, np.float32), TRAINING_ENV_STATE)
        hs, he = torch.stack([s, s], dim=1), torch.stack([e, e], dim=1)
        times = []
        for _ in range(max(1, n)):
            t0 = time.perf_counter()
            self._sample(hs, he)
            self._sync()
            times.append((time.perf_counter() - t0) * 1000.0)
        return {"first_ms": times[0], "warm_ms": times[-1]}

    def health(self) -> dict:
        return {"policy": "diffusion", "runtime": "standalone", "uses_lerobot": False, "obs_dim": 20,
                "state_dim": 14, "env_state_dim": 6, "action_dim": 14, "n_obs_steps": self.n_obs_steps,
                "horizon": self.horizon, "n_action_steps": self.n_action_steps,
                "scheduler": "DDIM", "inference_steps": self.inference_steps, "device": str(self.device), "numerics": self.numerics, **NUM.current(),
                "policy_step": self.policy_step, "queue_remaining": len(self._q_action), "seed": self.seed,
                "torch": torch.__version__}
