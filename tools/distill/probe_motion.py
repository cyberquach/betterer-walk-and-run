#!/usr/bin/env python3
"""Run ARDY on text embeddings, for compare_motion.py.  Needs NVIDIA's ARDY checkout and a GPU.

    python tools/distill/probe_motion.py sentences.txt embeddings.npy out_dir [--cfg 2.0]

Row k of embeddings.npy ([N, 4096]) is the embedding of line k of sentences.txt.  Every sentence gets the
same eight draws of noise, no path, 160 frames; out_dir/<sha256 of the sentence>.npz holds the joints.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, torch
from ardy.model.load_model import load_model

ap = argparse.ArgumentParser()
ap.add_argument("sentences", type=Path); ap.add_argument("embeddings", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--cfg", type=float, default=2.0)
a = ap.parse_args()
NS, T, dev = 8, 160, "cuda:0"
sents = [l for l in a.sentences.read_text().splitlines() if l.strip()]
E = np.load(a.embeddings).astype(np.float32)
assert len(sents) == len(E), (len(sents), E.shape)
a.out.mkdir(parents=True, exist_ok=True)
model = load_model("core", device=dev, text_encoder=False)
json.dump(list(map(str, model.skeleton.bone_order_names)), open(a.out / "joints.json", "w"))
steps, patch, fps = int(model.diffusion.num_base_steps), model.num_frames_per_token, model.motion_rep.fps
hist = (((int(10 * fps) // patch) * patch - model.gen_horizon_len) // patch) * patch
pad = torch.ones(NS, T, dtype=torch.bool, device=dev)
for s, e in zip(sents, E):
    out = a.out / f"{hashlib.sha256(s.encode()).hexdigest()}.npz"
    if out.exists(): continue
    tf = torch.from_numpy(e).to(dev)[None, None].repeat(NS, 1, 1)
    torch.manual_seed(0); np.random.seed(0); torch.cuda.manual_seed_all(0)
    with torch.no_grad():
        m = model([""] * NS, T, num_denoising_steps=steps, pad_mask=pad, first_heading_angle=torch.zeros(NS, device=dev),
                  motion_mask=None, observed_motion=None, cfg_weight=a.cfg, text_feat=tf,
                  text_pad_mask=torch.ones(NS, 1, dtype=torch.bool, device=dev), crop_history_length=hist, progress_bar=lambda x, **k: x)
        o = model.motion_rep.inverse(m, is_normalized=True)
    np.savez(out, joints=o["posed_joints"].float().cpu().numpy().astype(np.float32))
print("done", len(sents))
