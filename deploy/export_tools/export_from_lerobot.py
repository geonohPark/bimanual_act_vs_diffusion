#!/usr/bin/env python3
"""TRAINING PC ONLY (needs lerobot 0.6.1 + diffusers). Converts task2_final LeRobot checkpoints into the
standalone_deploy package and records LeRobot reference outputs for the parity test.

  python export_from_lerobot.py                       # auto-detect task2_final (USB first, then ~/task2_final)
  python export_from_lerobot.py --src /media/.../task2_final --dst ~/task2_final/standalone_deploy

What it writes (originals are only read, never modified):
  <dst>/act/weights/act_inference.safetensors      ACT state_dict minus the VAE encoder (unused at inference)
  <dst>/act/weights/normalization.safetensors      observation.state mean/std, action mean/std (copied tensors)
  <dst>/act/model_config.json, hw_spec.json, demo_check.npz
  <dst>/diffusion/weights/unet.safetensors         DiffusionModel.unet state_dict
  <dst>/diffusion/weights/normalization.safetensors observation.state min/max, action min/max
  <dst>/diffusion/model_config.json, hw_spec.json, demo_check.npz
  <dst>/tests/reference_act.npz, reference_diffusion_seed2026.npz            (PyTorch-default numerics = as evaluated)
  <dst>/tests/reference_act_strict-fp32.npz, reference_diffusion_seed2026_strict-fp32.npz   (TF32 off)
  <dst>/tests/export_provenance.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

SEED = 2026
DDIM_STEPS = 10
TRAINING_ENV_STATE = np.array([-0.139869, 0.430129, -0.312699, 0.325, -0.394999, 0.55], np.float32)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_src(explicit: str | None) -> Path:
    cands = [Path(explicit)] if explicit else []
    cands += sorted(Path("/media").glob("*/*/task2_final")) + sorted(Path("/media").glob("*/task2_final"))
    cands += [Path.home() / "task2_final"]
    for c in cands:
        if (c / "act/pretrained_model/model.safetensors").exists() and \
           (c / "diffusion_5000ep/pretrained_model/model.safetensors").exists():
            return c.resolve()
    raise FileNotFoundError(f"task2_final not found in {cands}")


def stats_of(pm: Path) -> dict:
    pre = load_file(str(pm / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    post = load_file(str(pm / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    for k in post:  # the two files must carry identical action stats
        if k.startswith("action.") and not torch.equal(pre[k], post[k]):
            raise RuntimeError(f"pre/post action stats differ for {k}")
    return pre


# --------------------------------------------------------------------------------------------- export
def export_act(pm: Path, out: Path, src_dir: Path) -> dict:
    cfg = json.loads((pm / "config.json").read_text())
    pre = json.loads((pm / "policy_preprocessor.json").read_text())["steps"][3]["config"]
    post = json.loads((pm / "policy_postprocessor.json").read_text())["steps"][0]["config"]
    assert pre["norm_map"] == {"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}, pre["norm_map"]
    assert post["norm_map"]["ACTION"] == "MEAN_STD" and pre["eps"] == post["eps"] == 1e-8
    assert cfg["temporal_ensemble_coeff"] is None and cfg["n_obs_steps"] == 1

    sd = load_file(str(pm / "model.safetensors"))
    keep = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.") and not k.startswith("model.vae_encoder")}
    dropped = sorted(k for k in sd if k not in {"model." + kk for kk in keep})
    (out / "weights").mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in keep.items()}, str(out / "weights/act_inference.safetensors"))
    st = stats_of(pm)
    save_file({k: st[k].contiguous() for k in ("observation.state.mean", "observation.state.std",
                                                "action.mean", "action.std")},
              str(out / "weights/normalization.safetensors"))
    mc = {k: cfg[k] for k in ("chunk_size", "n_action_steps", "dim_model", "n_heads", "dim_feedforward",
                              "feedforward_activation", "n_encoder_layers", "n_decoder_layers", "latent_dim",
                              "dropout", "pre_norm", "n_obs_steps")}
    mc.update({"state_dim": 14, "env_state_dim": 6, "action_dim": 14,
               "normalization": {"observation.state": "MEAN_STD", "observation.environment_state": "IDENTITY",
                                 "action": "MEAN_STD (inverse: x*std+mean)", "eps": 1e-8},
               "source": "LeRobot 0.6.1 ACTPolicy, task2_final/act/pretrained_model"})
    (out / "model_config.json").write_text(json.dumps(mc, indent=2))
    for f in ("hw_spec.json", "demo_check.npz"):
        shutil.copy2(src_dir / f, out / f)
    return {"kept_tensors": len(keep), "dropped_tensors": len(dropped), "dropped_prefixes": sorted({k.split(".")[1] for k in dropped})}


def export_diffusion(pm: Path, out: Path, src_dir: Path) -> dict:
    cfg = json.loads((pm / "config.json").read_text())
    pre = json.loads((pm / "policy_preprocessor.json").read_text())["steps"][3]["config"]
    post = json.loads((pm / "policy_postprocessor.json").read_text())["steps"][0]["config"]
    assert pre["norm_map"] == {"VISUAL": "MEAN_STD", "STATE": "MIN_MAX", "ACTION": "MIN_MAX"}, pre["norm_map"]
    assert post["norm_map"]["ACTION"] == "MIN_MAX" and pre["eps"] == post["eps"] == 1e-8

    sd = load_file(str(pm / "model.safetensors"))
    unet = {k[len("diffusion.unet."):]: v for k, v in sd.items() if k.startswith("diffusion.unet.")}
    assert len(unet) == len(sd), "unexpected non-unet tensors"
    (out / "weights").mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in unet.items()}, str(out / "weights/unet.safetensors"))
    st = stats_of(pm)
    save_file({k: st[k].contiguous() for k in ("observation.state.min", "observation.state.max",
                                                "action.min", "action.max")},
              str(out / "weights/normalization.safetensors"))
    mc = {k: cfg[k] for k in ("n_obs_steps", "horizon", "n_action_steps", "down_dims", "kernel_size", "n_groups",
                              "diffusion_step_embed_dim", "use_film_scale_modulation")}
    mc.update({"state_dim": 14, "env_state_dim": 6, "action_dim": 14,
               "scheduler": {"train_type": cfg["noise_scheduler_type"], "num_train_timesteps": cfg["num_train_timesteps"],
                             "beta_schedule": cfg["beta_schedule"], "clip_sample": cfg["clip_sample"],
                             "clip_sample_range": cfg["clip_sample_range"], "prediction_type": cfg["prediction_type"]},
               "deploy_inference_steps": DDIM_STEPS, "deploy_scheduler": "DDIM (eta=0, leading spacing, set_alpha_to_one)",
               "normalization": {"observation.state": "MIN_MAX", "observation.environment_state": "IDENTITY",
                                 "action": "MIN_MAX", "eps": 1e-8},
               "source": "LeRobot 0.6.1 DiffusionPolicy, task2_final/diffusion_5000ep/pretrained_model"})
    (out / "model_config.json").write_text(json.dumps(mc, indent=2))
    for f in ("hw_spec.json", "demo_check.npz"):
        shutil.copy2(src_dir / f, out / f)
    return {"kept_tensors": len(unet)}


# --------------------------------------------------------------------------------------------- reference
def load_lerobot(pm: Path, ddim: bool):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(pm))
    cfg.pretrained_path = str(pm)
    cfg.device = "cuda"
    if ddim:
        cfg.noise_scheduler_type = "DDIM"
        cfg.num_inference_steps = DDIM_STEPS
    policy = get_policy_class(cfg.type).from_pretrained(str(pm), config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(pm),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return policy, pre, post


def queue_len(policy) -> int:
    return len(policy._action_queue) if hasattr(policy, "_action_queue") else len(policy._queues["action"])


def run_reference(policy, pre, post, states: np.ndarray, seed: int):
    torch.manual_seed(seed)
    policy.reset()
    acts, newinf, ms = [], [], []
    env = torch.from_numpy(TRAINING_ENV_STATE)[None]
    for s in states:
        obs = {"observation.state": torch.from_numpy(np.ascontiguousarray(s))[None],
               "observation.environment_state": env.clone()}
        newinf.append(queue_len(policy) == 0)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            a = post(policy.select_action(pre(obs)))
        a = a[0].float().cpu().numpy()
        ms.append((time.perf_counter() - t0) * 1000.0)
        acts.append(a)
    return np.stack(acts).astype(np.float32), np.array(newinf), np.array(ms)


def set_numerics(mode: str) -> None:
    """pytorch-default = what LeRobot ran with (PyTorch defaults: TF32 convs on, TF32 matmul off).
    strict-fp32 = TF32 off everywhere (reproducible across torch/cuDNN builds)."""
    torch.backends.cudnn.allow_tf32 = mode == "pytorch-default"
    torch.backends.cuda.matmul.allow_tf32 = False


def make_reference(kind: str, pm: Path, model_dir: Path, out_npz: Path, numerics: str) -> dict:
    import lerobot  # noqa: F401
    from importlib.metadata import version
    set_numerics(numerics)
    spec = json.loads((model_dir / "hw_spec.json").read_text(encoding="utf-8"))
    names = [j.split("_", 1)[1] for j in spec["관절순서"]]
    default = np.array([spec["기본자세_rad"][n] for n in names], np.float32)
    lo = np.array([spec["관절제한_rad"][n][0] for n in names], np.float32)
    hi = np.array([spec["관절제한_rad"][n][1] for n in names], np.float32)
    demo = np.load(model_dir / "demo_check.npz")
    q_abs = demo["q_abs"].astype(np.float32)
    states = (q_abs - default).astype(np.float32)

    policy, pre, post = load_lerobot(pm, ddim=(kind == "diffusion"))
    # warm-up, then the measured runs start from an explicit seed + reset (the standalone server does the same)
    run_reference(policy, pre, post, states[:20], seed=0)
    raw, newinf, ms = run_reference(policy, pre, post, states, seed=SEED)
    raw2, _, _ = run_reference(policy, pre, post, states, seed=SEED)  # reset reproducibility
    unclipped = default + np.float32(0.25) * raw
    target = np.clip(unclipped, lo, hi).astype(np.float32)
    extra = {}
    if kind == "diffusion":
        sch = policy.diffusion.noise_scheduler
        sch.set_timesteps(DDIM_STEPS)
        extra = {"diffusers_alphas_cumprod": sch.alphas_cumprod.numpy(), "diffusers_timesteps": sch.timesteps.numpy()}
    np.savez_compressed(out_npz, q_abs=q_abs, state_rel=states, env_state=TRAINING_ENV_STATE, raw_action=raw,
                        raw_action_repeat=raw2, target_abs=target, clipped=(target != unclipped),
                        new_inference=newinf, step_ms=ms, seed=SEED, numerics=numerics,
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, **extra)
    return {"steps": int(len(states)), "inferences": int(newinf.sum()),
            "reset_repeat_max_abs_diff": float(np.abs(raw - raw2).max()),
            "lerobot": version("lerobot"), "torch": torch.__version__,
            "diffusers": version("diffusers"), "cuda_device": torch.cuda.get_device_name(0),
            "cudnn": torch.backends.cudnn.version(), "numerics": numerics}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="task2_final directory (default: auto-detect)")
    ap.add_argument("--dst", default=None, help="standalone_deploy directory (default: <src>/standalone_deploy)")
    args = ap.parse_args()
    src = find_src(args.src)
    dst = Path(args.dst).expanduser().resolve() if args.dst else src / "standalone_deploy"
    print(f"[export] source {src}\n[export] target {dst}")
    act_pm, dif_pm = src / "act/pretrained_model", src / "diffusion_5000ep/pretrained_model"
    before = {str(p.relative_to(src)): sha256(p) for p in sorted(src.glob("act/**/*")) + sorted(src.glob("diffusion_5000ep/**/*")) if p.is_file()}

    prov = {"source_dir": str(src), "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version()}
    prov["act_export"] = export_act(act_pm, dst / "act", src / "act")
    prov["diffusion_export"] = export_diffusion(dif_pm, dst / "diffusion", src / "diffusion_5000ep")
    (dst / "tests").mkdir(parents=True, exist_ok=True)
    for mode, suffix in (("pytorch-default", ""), ("strict-fp32", "_strict-fp32")):
        prov[f"act_reference{suffix}"] = make_reference("act", act_pm, dst / "act",
                                                        dst / f"tests/reference_act{suffix}.npz", mode)
        prov[f"diffusion_reference{suffix}"] = make_reference("diffusion", dif_pm, dst / "diffusion",
                                                              dst / f"tests/reference_diffusion_seed2026{suffix}.npz", mode)
    after = {str(p.relative_to(src)): sha256(p) for p in sorted(src.glob("act/**/*")) + sorted(src.glob("diffusion_5000ep/**/*")) if p.is_file()}
    prov["originals_unchanged"] = before == after
    prov["original_sha256"] = before
    (dst / "tests/export_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in prov.items() if k != "original_sha256"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
