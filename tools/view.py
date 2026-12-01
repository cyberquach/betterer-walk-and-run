#!/usr/bin/env python3
"""Draws frames of a simulator dump as stick figures: the model's pose in grey,
the pose after styling and ground adaptation in colour.

  tools/view.py DUMP OUT.png [--start S] [--step S] [--count N] [--view front|side|top]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28]
LEFT = set(range(10, 16)) | set(range(22, 26))
RIGHT = set(range(16, 22)) | set(range(26, 30))


def load(path):
    data = np.fromfile(path, np.float32).reshape(-1, 8 + 180)
    return data[:, :8], data[:, 8:98].reshape(-1, 30, 3), data[:, 98:].reshape(-1, 30, 3)


def heading(p):
    across = p[26] - p[22]
    return np.arctan2(-across[2], across[0]) + np.pi  # forward = up x across


def local(p):
    """Positions about the hips' ground point, turned to face +Z."""
    h = np.arctan2(*np.cross([0, 1, 0], [p[26, 0] - p[22, 0], 0, p[26, 2] - p[22, 2]])[[0, 2]])
    c, s = np.cos(-h), np.sin(-h)
    q = p - [p[0, 0], 0, p[0, 2]]
    return np.stack([c * q[:, 0] + s * q[:, 2], q[:, 1], -s * q[:, 0] + c * q[:, 2]], 1)


def draw(ax, p, axes, colour, offset, alpha=1.0, width=1.6):
    for j, parent in enumerate(PARENTS):
        if parent < 0:
            continue
        c = colour if isinstance(colour, str) else colour[0] if j in LEFT else colour[1] if j in RIGHT else colour[2]
        ax.plot([p[parent, axes[0]] + offset, p[j, axes[0]] + offset], [p[parent, axes[1]], p[j, axes[1]]],
                color=c, alpha=alpha, lw=width, solid_capstyle="round")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dump")
    a.add_argument("out")
    a.add_argument("--start", type=float, default=1.0)
    a.add_argument("--step", type=float, default=0.1)
    a.add_argument("--count", type=int, default=14)
    a.add_argument("--view", default="front")
    args = a.parse_args()
    head, raw, shown = load(args.dump)
    times = head[:, 0]
    axes = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}[args.view]
    fig, ax = plt.subplots(figsize=(args.count * 1.3, 3.4), dpi=110)
    for i in range(args.count):
        f = int(np.searchsorted(times, args.start + i * args.step))
        if f >= len(times):
            break
        offset = i * 0.8
        draw(ax, local(raw[f]), axes, "#b8b8b8", offset, width=1.0)
        s = local(shown[f])
        s[:, 1] += shown[f][:, 1] * 0 + (0 if args.view == "top" else -head[f, 4])
        draw(ax, s, axes, ("#c2185b", "#1565c0", "#333333"), offset)
        ax.text(offset, -0.12, "%.2fs" % times[f], ha="center", fontsize=7)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{Path(args.dump).name}: {args.view} view, left limbs red, right blue, model's own pose grey", fontsize=8)
    fig.savefig(args.out, bbox_inches="tight")


if __name__ == "__main__":
    main()
