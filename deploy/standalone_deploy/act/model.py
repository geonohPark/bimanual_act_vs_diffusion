"""ACT inference network for the low-dimensional (no camera) task-2 checkpoint.

Adapted from LeRobot 0.6.1 lerobot/policies/act/modeling_act.py (classes ACT, ACTEncoder, ACTEncoderLayer,
ACTDecoder, ACTDecoderLayer, get_activation_fn), Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team,
Apache License 2.0 (see third_party_licenses/LeRobot-0.6.1-LICENSE). Upstream file sha256:
a6c1a49c5daafa513b9abee9b986205d327e25c70ed13623ab2e6c0ab6b1f577.

Changes from upstream (inference path only, numerics unchanged):
  - the VAE encoder is dropped. LeRobot uses it only in training; at inference the latent is all zeros.
  - the image backbone is dropped (this checkpoint has no camera input).
  - einops is not used; the configuration comes from a plain dict.
Parameter names are identical to the upstream `ACT` module (without the policy's leading "model."),
so the exported state_dict loads with strict=True.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


def get_activation_fn(activation: str):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


class ACTEncoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(cfg["dim_model"], cfg["n_heads"], dropout=cfg["dropout"])
        self.linear1 = nn.Linear(cfg["dim_model"], cfg["dim_feedforward"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.linear2 = nn.Linear(cfg["dim_feedforward"], cfg["dim_model"])
        self.norm1 = nn.LayerNorm(cfg["dim_model"])
        self.norm2 = nn.LayerNorm(cfg["dim_model"])
        self.dropout1 = nn.Dropout(cfg["dropout"])
        self.dropout2 = nn.Dropout(cfg["dropout"])
        self.activation = get_activation_fn(cfg["feedforward_activation"])
        self.pre_norm = cfg["pre_norm"]

    def forward(self, x, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x if pos_embed is None else x + pos_embed
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)
        x = x[0]
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x


class ACTEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.layers = nn.ModuleList([ACTEncoderLayer(cfg) for _ in range(cfg["n_encoder_layers"])])
        self.norm = nn.LayerNorm(cfg["dim_model"]) if cfg["pre_norm"] else nn.Identity()

    def forward(self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x


class ACTDecoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(cfg["dim_model"], cfg["n_heads"], dropout=cfg["dropout"])
        self.multihead_attn = nn.MultiheadAttention(cfg["dim_model"], cfg["n_heads"], dropout=cfg["dropout"])
        self.linear1 = nn.Linear(cfg["dim_model"], cfg["dim_feedforward"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.linear2 = nn.Linear(cfg["dim_feedforward"], cfg["dim_model"])
        self.norm1 = nn.LayerNorm(cfg["dim_model"])
        self.norm2 = nn.LayerNorm(cfg["dim_model"])
        self.norm3 = nn.LayerNorm(cfg["dim_model"])
        self.dropout1 = nn.Dropout(cfg["dropout"])
        self.dropout2 = nn.Dropout(cfg["dropout"])
        self.dropout3 = nn.Dropout(cfg["dropout"])
        self.activation = get_activation_fn(cfg["feedforward_activation"])
        self.pre_norm = cfg["pre_norm"]

    def maybe_add_pos_embed(self, tensor: Tensor, pos_embed: Tensor | None) -> Tensor:
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, x: Tensor, encoder_out: Tensor, decoder_pos_embed: Tensor | None = None,
                encoder_pos_embed: Tensor | None = None) -> Tensor:
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self.maybe_add_pos_embed(x, decoder_pos_embed)
        x = self.self_attn(q, k, value=x)[0]
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.multihead_attn(
            query=self.maybe_add_pos_embed(x, decoder_pos_embed),
            key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            value=encoder_out,
        )[0]
        x = skip + self.dropout2(x)
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x


class ACTDecoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.layers = nn.ModuleList([ACTDecoderLayer(cfg) for _ in range(cfg["n_decoder_layers"])])
        self.norm = nn.LayerNorm(cfg["dim_model"])

    def forward(self, x: Tensor, encoder_out: Tensor, decoder_pos_embed: Tensor | None = None,
                encoder_pos_embed: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, encoder_out, decoder_pos_embed=decoder_pos_embed, encoder_pos_embed=encoder_pos_embed)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ACTInference(nn.Module):
    """Upstream `ACT` restricted to its eval-time forward with [latent, robot_state, env_state] tokens."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.encoder = ACTEncoder(cfg)
        self.decoder = ACTDecoder(cfg)
        self.encoder_robot_state_input_proj = nn.Linear(cfg["state_dim"], cfg["dim_model"])
        self.encoder_env_state_input_proj = nn.Linear(cfg["env_state_dim"], cfg["dim_model"])
        self.encoder_latent_input_proj = nn.Linear(cfg["latent_dim"], cfg["dim_model"])
        self.encoder_1d_feature_pos_embed = nn.Embedding(3, cfg["dim_model"])  # latent, robot_state, env_state
        self.decoder_pos_embed = nn.Embedding(cfg["chunk_size"], cfg["dim_model"])
        self.action_head = nn.Linear(cfg["dim_model"], cfg["action_dim"])

    def forward(self, state: Tensor, env_state: Tensor) -> Tensor:
        """state (B, 14) and env_state (B, 6), both already normalized -> normalized actions (B, chunk, 14)."""
        batch_size = env_state.shape[0]
        latent_sample = torch.zeros([batch_size, self.cfg["latent_dim"]], dtype=torch.float32).to(state.device)

        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        encoder_in_tokens.append(self.encoder_robot_state_input_proj(state))
        encoder_in_tokens.append(self.encoder_env_state_input_proj(env_state))

        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)

        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (self.cfg["chunk_size"], batch_size, self.cfg["dim_model"]),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        decoder_out = decoder_out.transpose(0, 1)
        return self.action_head(decoder_out)
