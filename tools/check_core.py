#!/usr/bin/env python3
"""Checks the C++ tensor coding against the Python reference (tools/mbref.py).

Both are given the same eight poses; the tensors the C++ core fills must equal
the reference's, and the clip it decodes from the model's answer must be the
clip the reference decodes.

    tools/check_core.py SIM MODEL.onnx LIBONNXRUNTIME
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mbref  # noqa: E402


def main():
    sim, model_path, library = sys.argv[1:4]
    here = Path(__file__).parent
    skel = mbref.Skeleton.load(here / "soma_skeleton.json")
    stand = np.load(here / "soma_stand.npy")
    pose = mbref.Pose(stand[:3], stand[3:].reshape(30, 4))
    # Walking off at an angle, away from the origin, turning as it goes.
    context = [pose.placed(0.7 + 0.01 * i, [2.0 + 0.02 * i, 0, -1.0 + 0.03 * i]) for i in range(4)]
    target = [pose.placed(1.2, [2.9 + 0.02 * i, 0, -0.2 + 0.03 * i]) for i in range(4)]
    with tempfile.TemporaryDirectory() as tmp:
        given, got = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        rows = [np.concatenate([p.root, p.grot[:, [3, 0, 1, 2]].reshape(-1)]) for p in context + target]
        np.array(rows, np.float32).tofile(given)
        subprocess.run([sim, model_path, library, "--check", str(given), str(got)], check=True)
        raw = got.read_bytes()
    inputs, alignment = mbref.encode(skel, context, target, pose_mask=[0, 0, 0, 0])
    at = 0

    def take(count, kind):
        nonlocal at
        out = np.frombuffer(raw, kind, count, at)
        at += out.nbytes
        return out

    worst = 0.0
    for name, count, kind in [("global_root_values", 40, np.float32), ("local_root_values", 32, np.float32),
                              ("local_poses", 8 * 267, np.float32), ("has_global_root_values", 8, np.int32),
                              ("has_local_root_values", 8, np.int32), ("has_local_poses", 8, np.int32),
                              ("allowed_pred_num_tokens", 11, np.int32)]:
        mine, theirs = take(count, kind), np.asarray(inputs[name]).reshape(-1)
        diff = float(np.abs(mine.astype(float) - theirs.astype(float)).max())
        worst = max(worst, diff)
        print(f"{name:26s} largest difference {diff:.2e}")
    tokens, frames = take(2, np.int32)
    clip = take(int(frames) * 123, np.float32).reshape(int(frames), 123)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    motions, count = session.run(["pred_global_motions", "pred_num_tokens"], inputs)
    poses, _ = mbref.decode(skel, motions[0], count[0], alignment)
    ok = worst < 2e-4 and int(count[0]) == int(tokens) and len(poses) == int(frames)
    print(f"tokens {int(tokens)} (reference {int(count[0])}), frames {int(frames)} (reference {len(poses)})")
    if len(poses) == int(frames):
        # The C++ clip is corrected to start on the last context pose, fading
        # to nothing by the last frame: the ends are what can be compared.
        last = np.concatenate([poses[-1].root, poses[-1].grot[:, [3, 0, 1, 2]].reshape(-1)])
        first = rows[3]
        sign = lambda a, b: np.minimum(np.abs(a - b).reshape(30, 4).max(1), np.abs(a + b).reshape(30, 4).max(1)).max()
        end = max(float(np.abs(clip[-1][:3] - last[:3]).max()), float(sign(clip[-1][3:], last[3:])))
        start = max(float(np.abs(clip[0][:3] - first[:3]).max()), float(sign(clip[0][3:], first[3:])))
        print(f"clip start against the last context pose {start:.2e}, clip end against the reference {end:.2e}")
        ok = ok and end < 2e-3 and start < 2e-3
    print("the C++ core agrees with the reference" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
