#!/usr/bin/env python3
"""Writes a recorded move (see include/iw/moves.h) from part of a SOMA clip,
for trying the walker's move playback in the simulator without the game.

    tools/make_move.py CLIP.bvh START END OUT.iwm
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mbref

HERE = Path(__file__).resolve().parent


def main():
    path, start, end, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    clip = mbref.Clip(path)
    skel = mbref.Skeleton.load(HERE / "soma_skeleton.json")
    count = int((end - start) * mbref.FPS) + 1
    poses = [mbref.Pose(*clip.sample(start + k / mbref.FPS)) for k in range(count)]
    yaw = -mbref.pose_heading(skel, poses[0])
    origin = poses[0].root.copy()
    placed = [p.placed(yaw, (0, 0, 0), about=origin) for p in poses]
    blob = [b"IWM2", struct.pack("<i", count)]
    for p in placed:
        q = p.grot[:, [3, 0, 1, 2]]
        blob.append(np.concatenate([[p.root[0], p.root[2], 0.0], p.root, q.reshape(-1)]).astype("<f4").tobytes())
    out.write_bytes(b"".join(blob))
    hips = [p.root[1] for p in placed]
    print(f"wrote {out}: {count} frames, travels {placed[-1].root[2]:+.2f} m ahead, hips {min(hips):.2f}..{max(hips):.2f} m")


if __name__ == "__main__":
    main()
