"""Predict the YOSO (StableNormal turbo) normal map for ONE frame, for the method figure (the frame can be held-out; training uses the train frames only).
Run: CUDA_VISIBLE_DEVICES=2 /ist-nas/users/pratchp/conda_envs/stablenormal/bin/python yoso_normal_one_frame.py frame_00083_1375591950816"""
import os, sys
os.environ.setdefault("HF_HOME", "/ist-nas/users/pratchp/.cache/huggingface"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import numpy as np
from PIL import Image
import torch
sys.path.insert(0, "/ist-nas/users/pratchp/projects/splat_merge/baselines/StableNormal")
from hubconf import StableNormal_turbo
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
stem = sys.argv[1]
im = Image.open(ROOT / "experiments/20261125_cir1_fusedpose_methods/data/cir1_fused/images" / f"{stem}.png").convert("RGB")
with torch.no_grad():
    pred = StableNormal_turbo(device="cuda:0", yoso_version="yoso-normal-v0-3")
    n = pred(im, data_type="indoor", resolution=640, match_input_resolution=True)
n.save(HERE / f"results/qualitative/yoso_{stem}.png"); print("saved", n.size)
