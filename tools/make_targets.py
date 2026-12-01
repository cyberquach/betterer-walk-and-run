"""Bakes the target poses NVIDIA's Scene Preview steers the model with.

    python tools/make_targets.py [MOTIONBRICKS_CHECKOUT] [OUT]

The demo does not leave the body pose to the model: for every gait it gives
four whole poses, a tenth of a second of one of its sample clips, blended by
speed and placed ahead. This reads the same clips at the same moments and
writes them as models/targets.bin, turned to face +Z and starting over the
origin.

The clips are NVIDIA sample data under its own evaluation licence, so the
file this writes is, like the model, built locally and never committed or
packaged for others.
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mbref  # noqa: E402

HERE = Path(__file__).resolve().parent
L, D, C = "locomotion/bs_1d_linear", "locomotion/bs_2d_directional", "locomotion/bs_2d_directional_crouch"
# name, folder, clip, time, direction of travel when facing +Z (x left, z forward)
TARGETS = [
    ("stand",        L, "neutral_walk_ff_180_R_002__A536_M.bvh", 0.62, None),
    ("walk",         L, "neutral_walk_ff_180_R_002__A536_M.bvh", 2.55, (0, 1)),
    ("jog",          L, "neutral_jog_ff_180_R_001__A534.bvh", 1.908, (0, 1)),
    ("run",          L, "run_loop_180_R_003__A326.bvh", 0.408, (0, 1)),
    ("idle",         D, "idle_loop_001__A268.bvh", 0.0, None),
    ("forward",      D, "run_loop_180_R_003__A331.bvh", 0.475, (0, 1)),
    ("backward",     D, "jog_ff_loop_360_R_very_fast_001__A454.bvh", 0.892, (0, -1)),
    ("left",         D, "jog_ff_loop_270_R_very_fast_002__A455_M.bvh", 0.508, (1, 0)),
    ("right",        D, "jog_ff_loop_270_R_very_fast_002__A455.bvh", 0.508, (-1, 0)),
    ("crouch",       C, "crouch_idle_001__A529.bvh", 0.0, None),
    ("crouchfwd",    C, "crouch_ff_loop_180_R_001__A196.bvh", 1.55, (0, 1)),
    ("crouchback",   C, "crouch_ff_loop_360_R_001__A196.bvh", 2.575, (0, -1)),
    ("crouchleft",   C, "crouch_ff_loop_270_R_002__A196_M.bvh", 2.1, (1, 0)),
    ("crouchright",  C, "crouch_ff_loop_270_R_002__A196.bvh", 2.1, (-1, 0)),
]


def find(root, folder, name):
    direct = root / folder / name
    if direct.exists():
        return direct
    hits = sorted(root.rglob(name))
    if not hits:
        raise SystemExit(f"missing clip {name} under {root}")
    return hits[0]


def main():
    checkout = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent.parent / "motionbricks-release")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else HERE.parent / "models" / "targets.bin")
    motions = checkout / "assets" / "motions" / "soma"
    skel = mbref.Skeleton.load(HERE / "soma_skeleton.json")
    blob = [b"IWT1", struct.pack("<i", len(TARGETS))]
    for name, folder, clip_name, time, travel in TARGETS:
        clip = mbref.Clip(find(motions, folder, clip_name))
        poses = [mbref.Pose(*clip.sample(time + k / mbref.FPS)) for k in range(4)]
        facing = mbref.pose_heading(skel, poses[0])
        speed = 0.0
        if travel is None:
            yaw = -facing
        else:
            # The way the clip is going, over the step around the sample.
            a, b = clip.sample(max(time - 0.4, 0))[0], clip.sample(time + 0.5)[0]
            went = b - a
            speed = float(np.hypot(went[0], went[2]) / (min(time, 0.4) + 0.5))
            yaw = np.arctan2(travel[0], travel[1]) - np.arctan2(went[0], went[2])
        origin = poses[0].root.copy()
        placed = [p.placed(yaw, (0, 0, 0), about=origin) for p in poses]
        step = placed[3].root - placed[0].root
        over = float(np.hypot(step[0], step[2]) * mbref.FPS / 3)
        print(f"{name:12s} faces {np.degrees(mbref.wrap(facing + yaw)):+6.1f} deg  clip speed {speed:.2f}  over the four poses {over:.2f} m/s"
              f"  toward ({step[0]:+.3f}, {step[2]:+.3f})  hips {placed[0].root[1]:.3f}")
        blob.append(struct.pack("<24sf", name.encode(), speed))
        for p in placed:
            q = p.grot[:, [3, 0, 1, 2]]
            blob.append(np.concatenate([p.root, q.reshape(-1)]).astype("<f4").tobytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(blob))
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
