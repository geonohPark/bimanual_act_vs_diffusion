#!/usr/bin/env python3
"""Train the basket-put Diffusion Policy on the combined teleop+mimic dataset.

Data loading/normalization reuses common.py (ported from the sibling ACT
project, basket_put_ratio_training). Unlike that project's ratio-experiment
trainer, this script does not keep teleop/mimic as separate sampling sources —
they are pooled into one training set, split by whole episode.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import (
    RIGHT_ARM_VIEWS,
    apply_action_norm,
    apply_norm,
    build_flat_actions,
    build_per_agent_observations,
    compute_action_norm_params,
    compute_norm_params,
    demo_sort_key,
    pad_or_truncate,
    save_action_norm_params,
    save_norm_params,
)
from diffusion_model import DiffusionPolicy

ROOT = Path(__file__).resolve().parent
DEFAULT_TELEOP_DATASET = str(ROOT / "data" / "teleop" / "basket_put_teleop30_lowdim.hdf5")
DEFAULT_MIMIC_DIR = str(ROOT / "data" / "mimic")


@dataclass(frozen=True)
class EpisodeRecord:
    source: str
    file: str
    demo: str
    obs: np.ndarray
    actions: np.ndarray


def hdf5_files(path_text: str) -> list[Path]:
    path = Path(path_text).expanduser().resolve()
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(path.glob("*.hdf5"))
        if files:
            return files
    raise FileNotFoundError(f"Expected an HDF5 file or a directory containing HDF5 files: {path}")


def load_source(
    source: str, path_text: str, *, obs_mode: str, action_key: str, max_demos: int, arm: str | None = None,
    drop_phase: bool = False, drop_cube: bool = False, drop_target: bool = False,
    right_arm_view: str | None = None,
    cube_obs_hold: bool = False, cube_obs_visible_steps: int = 0,
    partner_fk: dict | None = None,
) -> tuple[list[EpisodeRecord], list[dict[str, str]]]:
    records: list[EpisodeRecord] = []
    skipped: list[dict[str, str]] = []
    if max_demos < 0:
        return records, skipped
    for file_path in hdf5_files(path_text):
        try:
            with h5py.File(file_path, "r") as h5_file:
                if "data" not in h5_file:
                    skipped.append({"file": str(file_path), "reason": "missing data group"})
                    continue
                demo_names = sorted(h5_file["data"].keys(), key=demo_sort_key)
                for demo_name in demo_names:
                    if max_demos > 0 and len(records) >= max_demos:
                        return records, skipped
                    group = h5_file["data"][demo_name]
                    if action_key not in group:
                        skipped.append({"file": str(file_path), "demo": demo_name, "reason": f"missing {action_key}"})
                        continue
                    raw_length = int(group[action_key].shape[0])
                    if raw_length <= 0:
                        skipped.append({"file": str(file_path), "demo": demo_name, "reason": "empty action sequence"})
                        continue
                    obs = build_per_agent_observations(
                        group, obs_mode, raw_length, drop_phase=drop_phase, drop_cube=drop_cube,
                        drop_target=drop_target,
                        right_arm_view=right_arm_view, arm=arm,
                        cube_obs_hold=cube_obs_hold, cube_obs_visible_steps=cube_obs_visible_steps,
                        partner_fk=partner_fk,
                    ).reshape(raw_length, -1)
                    actions = build_flat_actions(group, action_key, raw_length)
                    if arm is not None:
                        # Action layout is [left 5 joints, left gripper x2, right 5 joints,
                        # right gripper x2]. A per-arm policy must predict only its own half, or
                        # it learns to reproduce the other arm from an observation that no longer
                        # describes it.
                        actions = actions[:, 0:7] if arm == "left" else actions[:, 7:14]
                    records.append(EpisodeRecord(source, str(file_path), demo_name, obs, actions))
        except OSError as exc:
            skipped.append({"file": str(file_path), "reason": f"unreadable HDF5: {exc.__class__.__name__}"})
    return records, skipped


def split_episode_indices(count: int, *, val_ratio: float, min_val_episodes: int, seed: int) -> tuple[list[int], list[int]]:
    if count <= 0:
        return [], []
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1).")
    if val_ratio == 0.0 or count == 1:
        return list(range(count)), []
    val_count = max(int(min_val_episodes), int(round(count * val_ratio)))
    val_count = min(val_count, count - 1)
    permutation = np.random.default_rng(seed).permutation(count)
    val_set = {int(index) for index in permutation[:val_count]}
    return [idx for idx in range(count) if idx not in val_set], sorted(val_set)


class ActionChunkDataset(Dataset):
    """(obs, action_chunk, mask) samples pulled from an explicit set of episode indices."""

    def __init__(
        self, obs: np.ndarray, actions: np.ndarray, valid_lengths: np.ndarray, episode_indices: list[int], chunk_len: int,
        early_phase_steps: int = 0, early_phase_oversample: int = 1,
    ) -> None:
        self.obs = obs.astype(np.float32)
        self.actions = actions.astype(np.float32)
        self.valid_lengths = np.asarray(valid_lengths, dtype=np.int64)
        self.chunk_len = int(chunk_len)
        self.samples: list[tuple[int, int]] = []
        max_len = int(obs.shape[0])
        # Reach/grasp is the hardest, most position-sensitive part of the episode, but it's a
        # small fraction of an episode's steps -- uniform step sampling lets the long, easier
        # carry-and-place tail dominate the loss. Oversampling early steps gives the network
        # proportionally more gradient signal on the phase that actually determines success.
        for demo_idx in episode_indices:
            length = max(0, min(int(self.valid_lengths[demo_idx]), max_len))
            for step in range(length):
                repeats = int(early_phase_oversample) if step < int(early_phase_steps) else 1
                for _ in range(max(1, repeats)):
                    self.samples.append((demo_idx, step))
        if not self.samples:
            raise ValueError("No valid samples selected.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        demo_idx, step = self.samples[index]
        valid_len = int(min(self.valid_lengths[demo_idx], self.actions.shape[0]))
        obs = self.obs[step, demo_idx]
        end = min(step + self.chunk_len, valid_len)
        chunk = self.actions[step:end, demo_idx]
        mask = np.zeros((self.chunk_len,), dtype=np.float32)
        mask[: end - step] = 1.0
        if chunk.shape[0] < self.chunk_len:
            pad = np.repeat(chunk[-1:], self.chunk_len - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        return torch.from_numpy(obs), torch.from_numpy(chunk.astype(np.float32)), torch.from_numpy(mask)


@torch.no_grad()
def evaluate(policy: DiffusionPolicy, loader: DataLoader, device: torch.device, num_inference_steps: int) -> dict[str, float]:
    policy.eval()
    total_l1 = 0.0
    total_first = 0.0
    total_count = 0
    for obs, actions, mask in loader:
        obs = obs.to(device=device, dtype=torch.float32)
        actions = actions.to(device=device, dtype=torch.float32)
        mask = mask.to(device=device, dtype=torch.float32)
        pred = policy.predict_action_chunk(obs, num_inference_steps=num_inference_steps)
        valid = mask[..., None]
        denom = valid.sum().clamp_min(1.0) * pred.shape[-1]
        l1 = (torch.abs(pred - actions) * valid).sum() / denom
        first = torch.abs(pred[:, 0] - actions[:, 0]).mean()
        count = int(obs.shape[0])
        total_l1 += float(l1.item()) * count
        total_first += float(first.item()) * count
        total_count += count
    total_count = max(total_count, 1)
    return {"chunk_l1": total_l1 / total_count, "first_action_l1": total_first / total_count, "samples": float(total_count)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train basket-put Diffusion Policy on pooled teleop+mimic data.")
    parser.add_argument("--teleop_dataset", type=str, default=DEFAULT_TELEOP_DATASET)
    parser.add_argument("--mimic_dataset", type=str, default=DEFAULT_MIMIC_DIR)
    parser.add_argument("--obs_mode", type=str, default="state_no_vel_targets")
    parser.add_argument("--arm", type=str, default=None, choices=("left", "right"),
                        help="Train a policy for ONE arm: its observation is that arm's block "
                             "alone and it predicts only that arm's 7 actions. Omit for the "
                             "original joint policy.\n"
                             "The handover ablation REQUIRES this. With one policy over the "
                             "concatenated 40-dim vector, blinding the right arm removes nothing: "
                             "the left block still carries the same cube in the left arm's frame "
                             "and the goal that inject_placement_goal.py set to where the demo "
                             "actually placed -- both correlate 1.000 with the answer. Round 8 "
                             "priced the cube position at 2.0pp for exactly this reason.\n"
                             "The left policy is identical across every ablation condition, so it "
                             "is trained once and reused; only the right policy varies.")
    parser.add_argument("--drop_phase", action="store_true", help="Ablation switch: drop the elapsed-progress (time/phase) features from the observation.")
    parser.add_argument("--drop_cube", action="store_true", help="Ablation switch: drop each arm's cube position from the observation (the no-vision hardware condition -- evaluate such a policy with the cube FIXED).")
    parser.add_argument("--drop_target", action="store_true", help="Ablation switch: drop the target-position block (basket / placement goal). With every position fixed this block is a constant the hardware can hardcode, so removing it leaves a joint-angle-only observation.")
    parser.add_argument("--partner_fk", type=str, default="partner_fk_linear.json", help="JSON from fit_partner_fk.py holding the partner-arm joint-angle -> placement-position map. Required by --right_arm_view partner_xyz; the coefficients are copied into run_config so evaluation uses the same ones.")
    parser.add_argument("--cube_obs_hold", action="store_true", help="Freeze the cube position channel at its t=0 value instead of refreshing it every step. Models a single measurement taken when the cube is placed -- free on hardware, where continuous tracking is what needs a camera. Not an ablation of the signal; see --drop_cube for that.")
    parser.add_argument("--cube_obs_visible_steps", type=int, default=0, help="Zero the cube position channel after this many steps (0 = always visible). Combined with --cube_obs_hold this asks how long a single measurement must be remembered.")
    parser.add_argument(
        "--right_arm_view",
        choices=RIGHT_ARM_VIEWS,
        default=None,
        help=(
            "Handover task only. What the right arm knows about the cube the left arm delivered: "
            "'cube' = ground-truth position (H-A, perfect-vision upper bound), "
            "'partner' = the left arm's joint angles (H-B, infer the placement from the pose that "
            "made it -- free on real hardware), "
            "'none' = nothing (H-C, lower bound). Leave unset for the basket-put task."
        ),
    )
    parser.add_argument("--action_key", type=str, default="actions")
    parser.add_argument("--episode_length", type=int, default=0)
    parser.add_argument("--max_teleop_demos", type=int, default=0)
    parser.add_argument("--max_mimic_demos", type=int, default=0)
    parser.add_argument("--chunk_len", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_steps", type=int, default=60000)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--eval_batches", type=int, default=4, help="How many val batches to run full DDPM sampling on per eval (sampling is slow).")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--init_from", type=str, default="",
                        help="Resume from this checkpoint's weights instead of random init. Only "
                             "the model is stored, so AdamW's moments and the RNG stream are lost "
                             "-- loss bumps for a few hundred steps and settles. Pair with "
                             "--start_step so the cosine schedule picks up where it left off "
                             "rather than restarting at full lr and undoing the decay.")
    parser.add_argument("--start_step", type=int, default=0,
                        help="Step the resumed run is considered to begin at, for the lr schedule "
                             "and the step counter. Use the 'step' recorded in --init_from.")
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--min_val_episodes", type=int, default=3)
    parser.add_argument("--early_phase_steps", type=int, default=0, help="Oversample training steps below this index within each episode (the reach/grasp phase).")
    parser.add_argument("--early_phase_oversample", type=int, default=1, help="Oversample factor applied to steps < --early_phase_steps.")
    parser.add_argument("--obs_norm_eps", type=float, default=1.0e-6)
    parser.add_argument("--action_norm_eps", type=float, default=1.0e-6)
    parser.add_argument("--channels", type=int, nargs=3, default=[64, 128, 256])
    parser.add_argument("--cond_dim", type=int, default=128)
    parser.add_argument("--backbone", type=str, default="cnn", choices=["cnn", "transformer"], help="Noise-prediction network architecture (Diffusion Policy paper Sec 3.1).")
    parser.add_argument("--emb_dim", type=int, default=256, help="Transformer backbone token embedding dimension.")
    parser.add_argument("--n_layer", type=int, default=8, help="Transformer backbone decoder block count.")
    parser.add_argument("--n_head", type=int, default=8, help="Transformer backbone attention head count.")
    parser.add_argument("--attn_drop", type=float, default=0.3, help="Transformer backbone dropout (paper found this sensitive, unlike the CNN backbone).")
    parser.add_argument("--num_train_timesteps", type=int, default=100)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--beta_start", type=float, default=1.0e-4)
    parser.add_argument("--beta_end", type=float, default=0.02)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--cfg_drop_prob", type=float, default=0.0, help="Classifier-free-guidance training: probability of zeroing obs per sample so the network also learns the unconditional eps(x,t).")
    parser.add_argument("--action_l1_weight", type=float, default=0.0, help="Weight on an auxiliary direct x0-reconstruction L1 loss, added to the standard noise-prediction MSE (0 = disabled, matches all prior runs).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no_amp", action="store_true", help="Disable bf16 mixed-precision training (on by default on CUDA).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval_every <= 0:
        raise ValueError("eval_every must be positive.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Loaded here rather than inside the builder so the coefficients land in run_config, which is
    # what the player reads -- the map cannot then differ between training and evaluation.
    partner_fk = None
    if args.right_arm_view == "partner_xyz":
        fk_path = Path(args.partner_fk)
        if not fk_path.exists():
            raise FileNotFoundError(f"{fk_path} not found; run fit_partner_fk.py first.")
        partner_fk = json.loads(fk_path.read_text())

    teleop_records, teleop_skipped = load_source(
        "teleop", args.teleop_dataset, obs_mode=args.obs_mode, action_key=args.action_key, max_demos=args.max_teleop_demos,
        drop_phase=args.drop_phase, drop_cube=args.drop_cube, drop_target=args.drop_target,
        right_arm_view=args.right_arm_view,
        cube_obs_hold=args.cube_obs_hold, cube_obs_visible_steps=args.cube_obs_visible_steps,
        partner_fk=partner_fk,
        arm=args.arm
    )
    mimic_records, mimic_skipped = load_source(
        "mimic", args.mimic_dataset, obs_mode=args.obs_mode, action_key=args.action_key, max_demos=args.max_mimic_demos,
        drop_phase=args.drop_phase, drop_cube=args.drop_cube, drop_target=args.drop_target,
        right_arm_view=args.right_arm_view,
        cube_obs_hold=args.cube_obs_hold, cube_obs_visible_steps=args.cube_obs_visible_steps,
        partner_fk=partner_fk,
        arm=args.arm
    )
    records = teleop_records + mimic_records
    if not records:
        raise ValueError("No readable episodes were loaded from either source.")

    max_raw_length = max(record.actions.shape[0] for record in records)
    length = int(args.episode_length) if args.episode_length > 0 else max_raw_length
    obs = np.stack([pad_or_truncate(record.obs, length) for record in records], axis=1).astype(np.float32)
    actions = np.stack([pad_or_truncate(record.actions, length) for record in records], axis=1).astype(np.float32)
    valid_lengths = np.asarray([min(record.actions.shape[0], length) for record in records], dtype=np.int64)

    train_indices, val_indices = split_episode_indices(
        len(records), val_ratio=args.val_ratio, min_val_episodes=args.min_val_episodes, seed=args.seed
    )
    split_manifest = {
        "train": [{"file": records[i].file, "demo": records[i].demo, "source": records[i].source} for i in train_indices],
        "validation": [{"file": records[i].file, "demo": records[i].demo, "source": records[i].source} for i in val_indices],
    }

    # Diffusion Policy는 정규화된(특히 [-1,1] 범위) action 공간을 전제로 하므로 항상 켠다.
    obs_params = compute_norm_params(obs[:, train_indices], valid_lengths[train_indices], eps=float(args.obs_norm_eps))
    obs = apply_norm(obs, obs_params)
    action_params = compute_action_norm_params(actions[:, train_indices], valid_lengths[train_indices], eps=float(args.action_norm_eps))
    actions = apply_action_norm(actions, action_params)

    train_dataset = ActionChunkDataset(
        obs, actions, valid_lengths, train_indices, args.chunk_len,
        early_phase_steps=args.early_phase_steps, early_phase_oversample=args.early_phase_oversample,
    )
    val_dataset = ActionChunkDataset(obs, actions, valid_lengths, val_indices, args.chunk_len) if val_indices else None

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0) if val_dataset is not None else None
    )

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_norm_path = ""
    action_norm_path = ""
    if obs_params is not None:
        obs_norm_path = str(out_dir / "obs_norm_params.json")
        save_norm_params(obs_norm_path, obs_params)
    if action_params is not None:
        action_norm_path = str(out_dir / "action_norm_params.json")
        save_action_norm_params(action_norm_path, action_params)
    (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    model_cfg = {
        "obs_dim": int(obs.shape[-1]),
        "action_dim": int(actions.shape[-1]),
        "chunk_len": int(args.chunk_len),
        "channels": tuple(args.channels),
        "cond_dim": int(args.cond_dim),
        "num_train_timesteps": int(args.num_train_timesteps),
        "beta_start": float(args.beta_start),
        "beta_end": float(args.beta_end),
        "backbone": str(args.backbone),
        "emb_dim": int(args.emb_dim),
        "n_layer": int(args.n_layer),
        "n_head": int(args.n_head),
        "attn_drop": float(args.attn_drop),
    }
    policy = DiffusionPolicy(**model_cfg).to(device)
    if args.init_from:
        # Shapes must match exactly: a resumed run that silently loaded a differently-shaped
        # observation encoder would train a different experiment under the same name.
        _ck = torch.load(args.init_from, map_location=device)
        _sd = _ck["model"] if isinstance(_ck, dict) and "model" in _ck else _ck
        policy.load_state_dict(_sd)
        print(f"[DIFFUSION] resumed weights from {args.init_from} "
              f"(saved at step {_ck.get('step', '?')}, continuing from {args.start_step})",
              flush=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Cosine schedule with linear warmup (same recipe as the Diffusion Policy paper, Appendix A.4).
    # Training previously ran at a flat lr=1e-4 the whole time and val chunk_l1 plateaued over the
    # last third of training -- decaying lr late in training is meant to let it settle further.
    warmup_steps = max(1, int(args.lr_warmup_steps))

    def lr_lambda(step: int) -> float:
        # `step` counts from zero within this process; offset it so a resumed run lands on the
        # same point of the cosine it would have reached had it never stopped.
        step = step + int(args.start_step)
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, args.train_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    run_config = {
        "algorithm": "lowdim_diffusion_policy_bc",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "teleop_dataset": str(Path(args.teleop_dataset).expanduser()),
            "mimic_dataset": str(Path(args.mimic_dataset).expanduser()),
            "obs_mode": args.obs_mode,
            "drop_phase": bool(args.drop_phase),
            "drop_cube": bool(args.drop_cube),
            "drop_target": bool(args.drop_target),
            "partner_fk": partner_fk,
            "cube_obs_hold": bool(args.cube_obs_hold),
            "cube_obs_visible_steps": int(args.cube_obs_visible_steps),
            "right_arm_view": args.right_arm_view,
            # Recorded so the rollout player rebuilds the same observation. A per-arm checkpoint
            # fed the concatenated two-arm vector reads garbage in every column, and nothing else
            # in the config distinguishes the two cases.
            "arm": args.arm,
            "action_key": args.action_key,
            "episode_length": length,
            # Denominator the phase feature is normalized by. Training divides each demo by its own
            # length so phase 0.5 always means halfway; a rollout cannot know its length in advance,
            # so it uses this training mean instead. Storing it keeps the two sides on one scale --
            # using `length` (the padded width) there would put the clock at a different rate than
            # anything the model was trained on.
            "phase_reference_length": int(round(float(np.mean(valid_lengths)))),
            "episodes": {"teleop": len(teleop_records), "mimic": len(mimic_records)},
            "skipped": {"teleop": teleop_skipped, "mimic": mimic_skipped},
            "obs_norm": {"enabled": obs_params is not None, "params": obs_norm_path},
            "action_norm": {"enabled": action_params is not None, "params": action_norm_path},
        },
        "split": {"unit": "episode", "seed": args.seed, "manifest": "split_manifest.json"},
        "model": model_cfg,
        "cli": vars(args),
        "device": str(device),
        "train_episodes": len(train_indices),
        "validation_episodes": len(val_indices),
        "train_samples_available": len(train_dataset),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps(run_config, indent=2), flush=True)

    best_l1 = math.inf
    best_step = -1
    history: list[dict] = []
    train_loss_sum = 0.0
    policy.train()

    step = 0
    while step < args.train_steps:
        for obs_batch, chunk_batch, mask_batch in train_loader:
            step += 1
            if step > args.train_steps:
                break
            obs_batch = obs_batch.to(device=device, dtype=torch.float32)
            chunk_batch = chunk_batch.to(device=device, dtype=torch.float32)
            mask_batch = mask_batch.to(device=device, dtype=torch.float32)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and not args.no_amp)):
                loss = policy.training_loss(
                    obs_batch, chunk_batch, mask_batch,
                    cfg_drop_prob=args.cfg_drop_prob, action_l1_weight=args.action_l1_weight,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item())

            should_evaluate = step == 1 or step % args.eval_every == 0 or step == args.train_steps
            if not should_evaluate:
                continue

            metrics = None
            if val_loader is not None:
                # 샘플링이 느리므로 val batch 몇 개만 돌린다.
                limited = []
                for i, batch in enumerate(val_loader):
                    if i >= args.eval_batches:
                        break
                    limited.append(batch)
                small_loader = limited
                total_l1, total_first, total_count = 0.0, 0.0, 0
                for vo, va, vm in small_loader:
                    vo = vo.to(device=device, dtype=torch.float32)
                    va = va.to(device=device, dtype=torch.float32)
                    vm = vm.to(device=device, dtype=torch.float32)
                    pred = policy.predict_action_chunk(vo, num_inference_steps=args.num_inference_steps)
                    valid = vm[..., None]
                    denom = valid.sum().clamp_min(1.0) * pred.shape[-1]
                    total_l1 += float(((torch.abs(pred - va) * valid).sum() / denom).item()) * vo.shape[0]
                    total_first += float(torch.abs(pred[:, 0] - va[:, 0]).mean().item()) * vo.shape[0]
                    total_count += int(vo.shape[0])
                total_count = max(total_count, 1)
                metrics = {"chunk_l1": total_l1 / total_count, "first_action_l1": total_first / total_count, "samples": float(total_count)}

            # ABSOLUTE step, not the count within this process. A resumed run starts its loop at 1
            # again, so recording the local counter makes every checkpoint claim step 1 -- which
            # overwrites the very checkpoint it resumed FROM, and the next resume then starts over.
            # That would have silently reset every cell at the 2026-08-15 power cut.
            abs_step = step + int(args.start_step)
            total_steps = args.train_steps + int(args.start_step)

            row = {
                "step": abs_step,
                "train_loss_mean": train_loss_sum / step,
                "validation": metrics,
            }
            history.append(row)
            print(f"[DIFFUSION] step {abs_step:06d}/{total_steps} train_loss={row['train_loss_mean']:.6f} val={json.dumps(metrics)}", flush=True)

            if metrics is not None and metrics["chunk_l1"] < best_l1:
                best_l1 = float(metrics["chunk_l1"])
                best_step = abs_step
                checkpoint = {"model": policy.state_dict(), "run_config": run_config, "step": abs_step}
                torch.save(checkpoint, out_dir / "diffusion_best.pt")

            # A second checkpoint written EVERY eval, not only on improvement. diffusion_best.pt
            # is the one to evaluate, but late in training the validation curve flattens and it can
            # go tens of thousands of steps without moving -- so it is a poor place to resume from
            # when a run dies. This bounds the loss to one eval interval.
            #
            # Written to a temp file and renamed: a rename is atomic on the same filesystem, so a
            # machine that loses power mid-write leaves the previous checkpoint intact rather than
            # a truncated file that loads as garbage.
            _tmp = out_dir / "diffusion_last.pt.tmp"
            torch.save({"model": policy.state_dict(), "run_config": run_config, "step": abs_step}, _tmp)
            _tmp.replace(out_dir / "diffusion_last.pt")
            policy.train()

    torch.save({"model": policy.state_dict(), "run_config": run_config, "step": args.train_steps}, out_dir / "diffusion_final.pt")
    summary = {**run_config, "best_step": best_step, "best_chunk_l1": best_l1, "history": history}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] final checkpoint: {out_dir / 'diffusion_final.pt'}", flush=True)
    print(f"[DONE] best checkpoint: {out_dir / 'diffusion_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
