"""YOSO normal maps (display only, same predictor/orientation as yoso_normal_one_frame.py) for the 64 held-out frames, which have no cached training normals.
Run: CUDA_VISIBLE_DEVICES=2 /ist-nas/users/pratchp/conda_envs/stablenormal/bin/python yoso_heldout_frames.py"""
import os, sys, json
os.environ.setdefault("HF_HOME", "/ist-nas/users/pratchp/.cache/huggingface"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
from PIL import Image
import torch
sys.path.insert(0, "/ist-nas/users/pratchp/projects/splat_merge/baselines/StableNormal")
from hubconf import StableNormal_turbo
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
METH = ROOT / "experiments/20261125_cir1_fusedpose_methods/data/cir1_fused"
split = json.loads((METH / "split.json").read_text()); stems = split.get("test") or split.get("val")
out = HERE / "results/video_assets/yoso_heldout"; out.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    pred = StableNormal_turbo(device="cuda:0", yoso_version="yoso-normal-v0-3")
    for s in stems:
        if (out / f"{s}.png").exists(): continue
        pred(Image.open(METH / "images" / f"{s}.png").convert("RGB"), data_type="indoor", resolution=640, match_input_resolution=True).save(out / f"{s}.png")
print("done", len(stems))
