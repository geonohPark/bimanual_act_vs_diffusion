"""Low-dimensional Diffusion Policy: 1D temporal conv U-Net + DDPM scheduler.

Mirrors model.py's LowDimACTPolicy usage pattern (obs_dim/action_dim/chunk_len,
make_policy_from_config factory) so training/eval code can stay structurally
similar to the ACT baseline, while the underlying generative mechanism is a
denoising diffusion process instead of direct regression.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPosEmb(nn.Module):
    """Standard transformer-style sinusoidal embedding, used for the diffusion timestep."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device).float() / max(half - 1, 1))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMConv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish, with FiLM (scale/shift) conditioning from cond_dim."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        n_groups = min(8, out_channels)
        self.norm = nn.GroupNorm(n_groups, out_channels)
        self.act = nn.Mish()
        self.cond_proj = nn.Linear(cond_dim, out_channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        x = x * (1.0 + scale[:, :, None]) + shift[:, :, None]
        return self.act(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.block1 = FiLMConv1dBlock(in_channels, out_channels, cond_dim)
        self.block2 = FiLMConv1dBlock(out_channels, out_channels, cond_dim)
        self.residual_proj = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.block1(x, cond)
        out = self.block2(out, cond)
        return out + self.residual_proj(x)


class ConditionalUnet1D(nn.Module):
    """Predicts the noise added to an action chunk, conditioned on obs + diffusion timestep."""

    def __init__(
        self,
        action_dim: int,
        obs_dim: int,
        chunk_len: int,
        channels: tuple[int, ...] = (64, 128, 256),
        cond_dim: int = 128,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        # 다운샘플 2번(스트라이드 2) 하므로 4의 배수로 안전하게 패딩해서 처리
        self.pad_multiple = 4

        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.obs_embed = nn.Sequential(
            nn.Linear(obs_dim, cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
        )

        c0, c1, c2 = channels
        self.in_proj = nn.Conv1d(action_dim, c0, 1)

        self.down1 = ResidualBlock(c0, c0, cond_dim)
        self.downsample1 = nn.Conv1d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.down2 = ResidualBlock(c1, c1, cond_dim)
        self.downsample2 = nn.Conv1d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.mid = ResidualBlock(c2, c2, cond_dim)

        self.upsample2 = nn.ConvTranspose1d(c2, c1, kernel_size=4, stride=2, padding=1)
        self.up2 = ResidualBlock(c1 * 2, c1, cond_dim)
        self.upsample1 = nn.ConvTranspose1d(c1, c0, kernel_size=4, stride=2, padding=1)
        self.up1 = ResidualBlock(c0 * 2, c0, cond_dim)

        self.out_proj = nn.Conv1d(c0, action_dim, 1)

    def _pad_len(self, length: int) -> int:
        remainder = length % self.pad_multiple
        return length if remainder == 0 else length + (self.pad_multiple - remainder)

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """noisy_actions: (B, T, action_dim), timesteps: (B,), obs: (B, obs_dim) -> predicted noise (B, T, action_dim)."""
        b, t, _ = noisy_actions.shape
        padded_len = self._pad_len(t)
        x = noisy_actions.transpose(1, 2)  # (B, action_dim, T)
        if padded_len != t:
            x = nn.functional.pad(x, (0, padded_len - t))

        cond = self.time_embed(timesteps) + self.obs_embed(obs)

        x = self.in_proj(x)
        skip1 = self.down1(x, cond)
        x = self.downsample1(skip1)
        skip2 = self.down2(x, cond)
        x = self.downsample2(skip2)

        x = self.mid(x, cond)

        x = self.upsample2(x)
        x = self.up2(torch.cat([x, skip2], dim=1), cond)
        x = self.upsample1(x)
        x = self.up1(torch.cat([x, skip1], dim=1), cond)

        x = self.out_proj(x)
        x = x[:, :, :t]
        return x.transpose(1, 2)  # (B, T, action_dim)


class TransformerDecoderBlock(nn.Module):
    """Pre-LN transformer decoder block: causal self-attention over the action(+time) token
    sequence, cross-attention to the observation embedding, then an MLP."""

    def __init__(self, emb_dim: int, n_head: int, p_drop: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_dim)
        self.self_attn = nn.MultiheadAttention(emb_dim, n_head, dropout=p_drop, batch_first=True)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.cross_attn = nn.MultiheadAttention(emb_dim, n_head, dropout=p_drop, batch_first=True)
        self.ln3 = nn.LayerNorm(emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim), nn.Mish(), nn.Linear(4 * emb_dim, emb_dim), nn.Dropout(p_drop)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        h = self.ln2(x)
        cross_out, _ = self.cross_attn(h, cond, cond, need_weights=False)
        x = x + cross_out
        x = x + self.mlp(self.ln3(x))
        return x


class TransformerNoisePredictor(nn.Module):
    """Time-series diffusion transformer (Diffusion Policy paper Sec 3.1 / Fig 2c): a minGPT-style
    decoder-only transformer over the noisy action sequence, with the diffusion timestep k
    prepended as the first token (causal self-attention) and the observation embedding used as
    cross-attention context at every block — an alternative backbone to the CNN U-Net for
    predicting the same eps(obs, A^k, k), meant to better express harder/more multimodal
    conditioning (e.g. an episode's very first action) than the CNN backbone's FiLM conditioning.
    """

    def __init__(
        self,
        action_dim: int,
        obs_dim: int,
        chunk_len: int,
        emb_dim: int = 256,
        n_layer: int = 8,
        n_head: int = 8,
        p_drop: float = 0.3,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.emb_dim = int(emb_dim)

        self.action_emb = nn.Linear(action_dim, emb_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, chunk_len + 1, emb_dim))
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(emb_dim), nn.Linear(emb_dim, emb_dim), nn.Mish(), nn.Linear(emb_dim, emb_dim)
        )
        self.obs_embed = nn.Sequential(nn.Linear(obs_dim, emb_dim), nn.Mish(), nn.Linear(emb_dim, emb_dim))
        self.drop = nn.Dropout(p_drop)
        self.blocks = nn.ModuleList([TransformerDecoderBlock(emb_dim, n_head, p_drop) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(emb_dim)
        self.head = nn.Linear(emb_dim, action_dim)

        causal = torch.tril(torch.ones(chunk_len + 1, chunk_len + 1)).bool()
        self.register_buffer("causal_allowed", causal, persistent=False)

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """noisy_actions: (B, T, action_dim), timesteps: (B,), obs: (B, obs_dim) -> predicted noise (B, T, action_dim)."""
        b, t, _ = noisy_actions.shape
        action_tok = self.action_emb(noisy_actions)  # (B, T, E)
        time_tok = self.time_embed(timesteps)[:, None, :]  # (B, 1, E)
        x = torch.cat([time_tok, action_tok], dim=1)  # (B, T+1, E)
        x = x + self.pos_emb[:, : t + 1, :]
        x = self.drop(x)

        cond = self.obs_embed(obs)[:, None, :]  # (B, 1, E) cross-attention context

        allowed = self.causal_allowed[: t + 1, : t + 1]
        attn_mask = ~allowed  # nn.MultiheadAttention: True = disallowed

        for block in self.blocks:
            x = block(x, cond, attn_mask)

        x = self.ln_f(x)
        eps_pred = self.head(x[:, 1:, :])  # drop the time token's output, keep the T action outputs
        return eps_pred


class DDPMScheduler:
    """Minimal DDPM scheduler (linear beta schedule) — no external `diffusers` dependency."""

    def __init__(self, num_train_timesteps: int = 100, beta_start: float = 1.0e-4, beta_end: float = 0.02) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        betas = torch.linspace(beta_start, beta_end, self.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod

    def to(self, device: torch.device) -> "DDPMScheduler":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward diffusion: x_t = sqrt(alphabar_t) * x0 + sqrt(1 - alphabar_t) * noise."""
        alphabar = self.alphas_cumprod[t].view(-1, 1, 1)
        return torch.sqrt(alphabar) * x0 + torch.sqrt(1.0 - alphabar) * noise

    @torch.no_grad()
    def sample(
        self,
        model: ConditionalUnet1D,
        obs: torch.Tensor,
        chunk_len: int,
        action_dim: int,
        num_inference_steps: int | None = None,
        generator: torch.Generator | None = None,
        eta: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Generalized DDIM sampling loop. Returns a denoised action chunk (B, chunk_len, action_dim).

        Uses the x0-prediction formula (valid at any t regardless of stride) to step directly from
        t to whatever t_prev was actually selected, instead of applying the single-adjacent-step DDPM
        ancestral formula across a skipped range — that mismatch was leaving samples severely
        under-denoised whenever num_inference_steps << num_train_timesteps (e.g. 10 of 100).

        `eta` interpolates between deterministic DDIM (eta=0, the original fix) and the stochastic
        DDPM posterior (eta=1) via the standard generalized-DDIM variance term. eta=0 turned out to
        collapse multimodal/ambiguous conditioning (e.g. the very first action of an episode, which
        varies a lot demo-to-demo for near-identical starting states) toward a single averaged
        answer; reintroducing stochasticity is meant to restore mode diversity while keeping the
        arbitrary-stride correctness of the eta=0 fix.
        """
        device = obs.device
        b = obs.shape[0]
        x = torch.randn((b, chunk_len, action_dim), device=device, generator=generator)

        # 학습 timestep보다 적은 step으로 샘플링하고 싶으면 균등 간격으로 subsample
        steps = self.num_train_timesteps if num_inference_steps is None else int(num_inference_steps)
        timesteps = torch.linspace(self.num_train_timesteps - 1, 0, steps, device=device).round().long()
        timesteps = torch.unique_consecutive(timesteps)

        for i, t in enumerate(timesteps):
            t_batch = t.expand(b)
            if guidance_scale != 1.0:
                eps_cond = model(x, t_batch, obs)
                eps_uncond = model(x, t_batch, torch.zeros_like(obs))
                eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps_pred = model(x, t_batch, obs)

            alphabar_t = self.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1.0 - alphabar_t) * eps_pred) / torch.sqrt(alphabar_t)
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alphabar_prev = self.alphas_cumprod[t_prev]
                sigma_t = eta * torch.sqrt((1.0 - alphabar_prev) / (1.0 - alphabar_t)) * torch.sqrt(1.0 - alphabar_t / alphabar_prev)
                dir_coeff = torch.sqrt(torch.clamp(1.0 - alphabar_prev - sigma_t ** 2, min=0.0))
                noise = torch.randn(x.shape, device=device, generator=generator) if eta > 0.0 else 0.0
                x = torch.sqrt(alphabar_prev) * x0_pred + dir_coeff * eps_pred + sigma_t * noise
            else:
                x = x0_pred
        return x


class DiffusionPolicy(nn.Module):
    """Wraps ConditionalUnet1D + DDPMScheduler behind the same call pattern as LowDimACTPolicy."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        chunk_len: int,
        channels: tuple[int, ...] = (64, 128, 256),
        cond_dim: int = 128,
        num_train_timesteps: int = 100,
        beta_start: float = 1.0e-4,
        beta_end: float = 0.02,
        backbone: str = "cnn",
        emb_dim: int = 256,
        n_layer: int = 8,
        n_head: int = 8,
        attn_drop: float = 0.3,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.backbone = str(backbone)
        if self.backbone == "cnn":
            self.unet = ConditionalUnet1D(
                action_dim=action_dim, obs_dim=obs_dim, chunk_len=chunk_len, channels=channels, cond_dim=cond_dim
            )
        elif self.backbone == "transformer":
            self.unet = TransformerNoisePredictor(
                action_dim=action_dim, obs_dim=obs_dim, chunk_len=chunk_len,
                emb_dim=emb_dim, n_layer=n_layer, n_head=n_head, p_drop=attn_drop,
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone!r} (expected 'cnn' or 'transformer')")
        self.scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps, beta_start=beta_start, beta_end=beta_end)

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        device = next(module.parameters()).device
        module.scheduler.to(device)
        return module

    def training_loss(
        self,
        obs: torch.Tensor,
        action_chunk: torch.Tensor,
        mask: torch.Tensor,
        cfg_drop_prob: float = 0.0,
        action_l1_weight: float = 0.0,
    ) -> torch.Tensor:
        """obs: (B, obs_dim), action_chunk: (B, T, action_dim) ground truth, mask: (B, T) valid-step mask.

        `cfg_drop_prob` > 0 randomly zeros out obs for that fraction of the batch each step, so the
        network also learns the *unconditional* eps(x, t) alongside the conditional eps(x, t, obs)
        -- classifier-free guidance training. Meant to counter conditioning being too weak relative
        to the diffusion process's own sampling noise (diagnosed via step0_diversity_check.py: at
        episode-step 0, resampling with different noise seeds changed predictions more than
        conditioning on different demos' actual obs did). guidance_scale > 1 at inference then
        amplifies the conditioning direction explicitly.

        `action_l1_weight` > 0 adds a direct x0-reconstruction L1 term on top of the standard
        noise-prediction MSE. Motivated by a 2026-07-28 finding: a single-demo memorization model
        with near-zero noise-prediction loss (0.037) still had large x0 reconstruction error
        (mean L1 0.257) against oracle observations, and more DDIM inference steps didn't close the
        gap -- i.e. low noise-MSE does not bound reconstruction fidelity. This term optimizes the
        thing we actually care about (the recovered action) directly, not just the noise-prediction
        proxy.
        """
        b = obs.shape[0]
        device = obs.device
        if cfg_drop_prob > 0.0:
            keep = (torch.rand(b, device=device) >= cfg_drop_prob).float()[:, None]
            obs = obs * keep  # zeroed rows are the "null"/unconditional condition
        t = torch.randint(0, self.scheduler.num_train_timesteps, (b,), device=device)
        noise = torch.randn_like(action_chunk)
        noisy = self.scheduler.add_noise(action_chunk, noise, t)
        eps_pred = self.unet(noisy, t, obs)
        valid = mask[..., None]
        denom = valid.sum().clamp_min(1.0) * eps_pred.shape[-1]
        noise_loss = (((eps_pred - noise) ** 2) * valid).sum() / denom
        if action_l1_weight <= 0.0:
            return noise_loss
        alphabar_t = self.scheduler.alphas_cumprod[t].view(-1, 1, 1)
        x0_pred = (noisy - torch.sqrt(1.0 - alphabar_t) * eps_pred) / torch.sqrt(alphabar_t)
        action_l1 = (torch.abs(x0_pred - action_chunk) * valid).sum() / denom
        return noise_loss + action_l1_weight * action_l1

    @torch.no_grad()
    def predict_action_chunk(
        self,
        obs: torch.Tensor,
        num_inference_steps: int | None = None,
        eta: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        self.eval()
        return self.scheduler.sample(
            self.unet, obs, self.chunk_len, self.action_dim,
            num_inference_steps=num_inference_steps, eta=eta, guidance_scale=guidance_scale,
        )


def make_policy_from_config(config: dict) -> DiffusionPolicy:
    return DiffusionPolicy(
        obs_dim=int(config["obs_dim"]),
        action_dim=int(config["action_dim"]),
        chunk_len=int(config["chunk_len"]),
        channels=tuple(config.get("channels", (64, 128, 256))),
        cond_dim=int(config.get("cond_dim", 128)),
        num_train_timesteps=int(config.get("num_train_timesteps", 100)),
        beta_start=float(config.get("beta_start", 1.0e-4)),
        beta_end=float(config.get("beta_end", 0.02)),
        backbone=str(config.get("backbone", "cnn")),
        emb_dim=int(config.get("emb_dim", 256)),
        n_layer=int(config.get("n_layer", 8)),
        n_head=int(config.get("n_head", 8)),
        attn_drop=float(config.get("attn_drop", 0.3)),
    )
