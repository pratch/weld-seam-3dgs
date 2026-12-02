#!/usr/bin/env python3
"""
extract_stablenormal_4step.py

Extracts full multi-step StableNormal (Stable-X/stable-normal-v0-1 + DINOv2 ViT-L/14
prior + 4-step heuristic DDIM from YOSO x_start) surface normal maps for the 952
training views of cir1 (ZERO D405 RGB-D used anywhere!).

Memory optimizations for shared GPUs (< 5.8 GB peak VRAM):
  - Precomputes empty CLIP text embeddings once and drops both 1.3 GB CLIP text encoders
  - Shares a single fp16 AutoencoderKL VAE with slicing enabled across x_start and StableNormal
  - Runs DINOv2 ViT-L/14 prior in fp16 with xFormers attention
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

os.environ.setdefault("HF_HOME", "/ist-nas/users/pratchp/.cache/huggingface")
os.environ.setdefault("TORCH_HOME", "/ist-nas/users/pratchp/.cache/torch")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS_EXP = ROOT / "experiments/20261125_cir1_fusedpose_methods"
IMG_DIR = METHODS_EXP / "data/cir1_fused/images"
SPLIT_JSON = METHODS_EXP / "data/cir1_fused/split.json"
OUT_DIR = HERE / "data/cir1_lidar_x10/normals_stablenormal"

sys.path.insert(0, "/ist-nas/users/pratchp/projects/splat_merge/baselines/StableNormal")
from hubconf import resize_image  # noqa: E402
from stablenormal.pipeline_yoso_normal import YOSONormalsPipeline  # noqa: E402
from stablenormal.pipeline_stablenormal import StableNormalPipeline  # noqa: E402
from stablenormal.scheduler.heuristics_ddimsampler import HEURI_DDIMScheduler  # noqa: E402


@torch.no_grad()
def precompute_text_embeds_and_drop_encoder(pipe, device="cuda:0", dtype=torch.float16):
    pipe.text_encoder.to(device, dtype=dtype)
    text_inputs = pipe.tokenizer(
        "",
        padding="do_not_pad",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    pipe.empty_text_embedding = pipe.text_encoder(text_inputs.input_ids.to(device))[0]
    p_emb, neg_emb = pipe.encode_prompt(
        pipe.prompt, torch.device(device), 1, False, None,
        prompt_embeds=None, negative_prompt_embeds=None, lora_scale=None, clip_skip=None,
    )
    pipe.prompt_embeds = p_emb
    pipe.negative_prompt_embeds = neg_emb
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    torch.cuda.empty_cache()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offload_xstart", action="store_true", default=False)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_JSON.read_text())
    train_stems = split["train"]
    if args.limit > 0:
        train_stems = train_stems[: args.limit]

    todo = [s for s in train_stems if not (OUT_DIR / f"{s}.png").exists()]
    if not todo:
        print(f"[StableNormal] All {len(train_stems)} normal maps already cached in {OUT_DIR}")
        return

    device = "cuda:0"
    x_start_pipe = YOSONormalsPipeline.from_pretrained(
        "Stable-X/yoso-normal-v0-3", variant="fp16", torch_dtype=torch.float16, safety_checker=None
    )
    precompute_text_embeds_and_drop_encoder(x_start_pipe, device=device)

    sn_pipe = StableNormalPipeline.from_pretrained(
        "Stable-X/stable-normal-v0-1",
        variant="fp16",
        torch_dtype=torch.float16,
        safety_checker=None,
        scheduler=HEURI_DDIMScheduler(
            prediction_type="sample", beta_start=0.00085, beta_end=0.0120, beta_schedule="scaled_linear"
        ),
    )
    precompute_text_embeds_and_drop_encoder(sn_pipe, device=device)

    # Share single VAE & enable xFormers + VAE slicing
    x_start_pipe.vae = None
    torch.cuda.empty_cache()
    sn_pipe.to(device, torch.float16)
    sn_pipe.vae.enable_slicing()
    sn_pipe.prior.to(device, torch.float16)
    sn_pipe.prior.dtype = torch.float16
    x_start_pipe.vae = sn_pipe.vae

    try:
        sn_pipe.enable_xformers_memory_efficient_attention()
        x_start_pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    if not args.offload_xstart:
        x_start_pipe.unet.to(device, torch.float16)
        x_start_pipe.controlnet.to(device, torch.float16)
        sn_pipe.x_start_pipeline = x_start_pipe
    else:
        class OffloadedXStart:
            def __init__(self, xp, sp):
                self.xp, self.sp, self.t_start = xp, sp, xp.t_start
            def __call__(self, *a, **kw):
                self.sp.unet.to("cpu"); self.sp.dino_controlnet.to("cpu"); self.sp.prior.to("cpu")
                torch.cuda.empty_cache()
                self.xp.unet.to(device, torch.float16); self.xp.controlnet.to(device, torch.float16)
                out = self.xp(*a, **kw)
                self.xp.unet.to("cpu"); self.xp.controlnet.to("cpu")
                torch.cuda.empty_cache()
                self.sp.unet.to(device, torch.float16); self.sp.dino_controlnet.to(device, torch.float16); self.sp.prior.to(device, torch.float16)
                return out
        sn_pipe.x_start_pipeline = OffloadedXStart(x_start_pipe, sn_pipe)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for stem in tqdm(todo, desc=f"stablenormal_{args.steps}step"):
        im = Image.open(IMG_DIR / f"{stem}.png").convert("RGB")
        im_r = resize_image(im, args.res)
        gen = torch.Generator(device=device).manual_seed(42)
        out = sn_pipe(im_r, num_inference_steps=args.steps, processing_resolution=args.res, match_input_resolution=True, generator=gen)
        pred_raw = out.prediction[0].clip(-1, 1)
        nmap = Image.fromarray(((pred_raw + 1.0) * 0.5 * 255.0).astype(np.uint8)).resize(im.size, Image.Resampling.LANCZOS)
        n_sn = np.asarray(nmap).astype(np.float32) / 255.0 * 2.0 - 1.0
        n_sn /= np.maximum(np.linalg.norm(n_sn, axis=-1, keepdims=True), 1e-6)
        n_pgsr = -n_sn
        u8 = np.clip(np.round((n_pgsr * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8).save(OUT_DIR / f"{stem}.png")

    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[StableNormal] Extracted {len(todo)} maps in {dt:.1f}s ({dt/max(len(todo),1):.3f} s/img) | peak VRAM={vram_gb:.2f} GB")


if __name__ == "__main__":
    main()
