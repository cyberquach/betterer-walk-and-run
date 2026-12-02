#!/usr/bin/env python3
"""Teacher against student, in motion: the test that counts.

    python tools/distill/compare_motion.py <probe dir> <teacher motion dir> <student motion dir> [--out report.md]

Both motion directories hold what the probe harness's gen.py writes: for every sentence, eight clips from
the same eight draws of noise.  A sentence's *effect* is how far its clips are from the base sentence's
("A person walks forward."), feature by feature, in units of the spread between draws.  The student is
right when its effect has the teacher's size and direction, and when, draw for draw, its clips are as close
to the teacher's as two encodings of the same sentence should be.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = "A person walks forward."
FAMILIES = {
    "crouch / low": ["in a low crouch", "while crouching", "with their knees bent", "creeps", "crawls"],
    "stealth": ["sneakily", "quietly", "stealthily", "sneaky", "with quiet steps", "A thief", "sneaks", "prowls", "A ninja"],
    "old": ["old", "elderly", "like an old man", "An old man"],
    "elegant / feminine": ["elegantly", "like a fashion model", "A ballet dancer", "A fashion model", "feminine", "seductively", "while swaying their hips"],
    "speed": ["fast", "quickly", "briskly", "hurriedly", "in a hurry", "jogs", "runs", "sprints", "dashes", "A person runs forward."],
    "arm poses": ["with their arms crossed", "with their arms raised", "with their hands on their hips", "while carrying a heavy box",
                  "holding a sword", "waving their right hand", "with their arms out to the side", "with their hands behind their back"],
    "characters": ["like a zombie", "A zombie", "like a gorilla", "like a soldier", "A soldier", "marches", "like a robot", "robotically"],
    "gait oddities": ["skips", "lunges", "tiptoes", "on tiptoes", "while stomping", "stomps", "stumbles", "staggers", "clumsily", "hops", "with a limp", "limps"],
    "lean": ["while leaning forward", "while leaning back", "while hunched over", "with their head down"],
    "emotion (weak)": ["angrily", "happily", "fearfully", "drunkenly", "sadly", "while drunk"],
    "neutral in the teacher": ["intentionally", "naturally", "smoothly", "casually", "steadily", "calmly", "gracefully", "lightly",
                               "confidently", "slowly", "with short steps", "with small steps", "with light steps", "with a straight back",
                               "strolls", "saunters", "ambles"],
    "other actions": ["A person walks backward.", "A person stands still.", "A person jumps up.", "A person sits down on a chair.",
                      "A person turns around.", "A person walks in a circle.", "A person side steps to the right.", "A person dances."],
}
SHOW = [("net_speed", "speed m/s"), ("hip_h", "hip height"), ("head_fwd", "head forward"), ("hand_h", "hand height"),
        ("hand_spread", "hand spread"), ("stride", "stride")]


def key(p):
    return hashlib.sha256(p.encode()).hexdigest()


def load(S: Path, M: Path, probes):
    names = json.load(open(S / "joints.json"))
    J = {n: i for i, n in enumerate(names)}
    I = dict(lhip=J["LeftUpLeg"], rhip=J["RightUpLeg"], head=J["Head"], lhand=J["LeftHand"], rhand=J["RightHand"], lfoot=J["LeftFoot"], rfoot=J["RightFoot"])

    def stats(j):
        j = j[:100]
        root = j[:, 0]
        side = j[:, I["lhip"]] - j[:, I["rhip"]]
        side[:, 1] = 0
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        fwd = np.cross(side, np.array([0, 1, 0.0]))
        rel = j - root[:, None]
        loc = np.stack([(rel * side[:, None]).sum(-1), rel[..., 1], (rel * fwd[:, None]).sum(-1)], -1)
        v = np.diff(root[:, [0, 2]], axis=0) * 20
        turn = np.abs(np.diff(np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])))).sum()
        named = dict(net_speed=np.linalg.norm(root[40, [0, 2]] - root[0, [0, 2]]) / 2, hip_h=root[:, 1].mean(),
                     head_fwd=loc[:, I["head"], 2].mean(), hand_h=(loc[:, I["lhand"], 1] + loc[:, I["rhand"], 1]).mean() / 2,
                     hand_spread=(loc[:, I["lhand"], 0] - loc[:, I["rhand"], 0]).mean(),
                     stride=(loc[:, I["lfoot"], 2].std() + loc[:, I["rfoot"], 2].std()) / 2)
        full = np.concatenate([loc[:, 1:].mean(0).ravel(), loc[:, 1:].std(0).ravel(),
                               [np.linalg.norm(v, axis=1).mean(), named["net_speed"], named["hip_h"], root[:, 1].std(), turn * 0.1]])
        return named, full

    R = {}
    for p in probes:
        f = M / f"{key(p)}.npz"
        if not f.exists():
            continue
        st = [stats(c.astype(np.float64)) for c in np.load(f)["joints"]]
        R[p] = dict(named={k: np.mean([s[0][k] for s in st]) for k in st[0][0]}, full=np.stack([s[1] for s in st]))
    return R


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", type=Path)
    ap.add_argument("teacher", type=Path)
    ap.add_argument("student", type=Path)
    ap.add_argument("--probes", type=Path, help="probes.json; default <probe>/probes.json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--title", default="Probe set")
    a = ap.parse_args()
    meta = json.load(open(a.probes or a.probe / "probes.json"))
    prompts = [m["prompt"] for m in meta]
    word = {m["prompt"]: m["word"] for m in meta}
    T, Sd = load(a.probe, a.teacher, prompts), load(a.probe, a.student, prompts)
    prompts = [p for p in prompts if p in T and p in Sd]
    allfull = np.stack([T[p]["full"] for p in prompts])
    sd = np.sqrt(((allfull - allfull.mean(1, keepdims=True)) ** 2).mean((0, 1))) + 1e-4
    tb = T[BASE]["full"]

    rows = {}
    for p in prompts:
        dt = (T[p]["full"] - tb).mean(0) / sd              # teacher's effect, against the teacher's base
        ds = (Sd[p]["full"] - tb).mean(0) / sd             # student's motion, against the same base
        gap = (Sd[p]["full"] - T[p]["full"]).mean(0) / sd  # student against teacher, same sentence, draw for draw
        rms = lambda x: float(np.sqrt((x ** 2).mean()))
        rows[p] = dict(teacher=rms(dt), student=rms(ds), gap=rms(gap),
                       cos=float(dt @ ds / (np.linalg.norm(dt) * np.linalg.norm(ds) + 1e-9)),
                       tn=T[p]["named"], sn=Sd[p]["named"])
    # The noise floor: what the teacher's "does nothing" words measure.
    eff_t = np.array([rows[p]["teacher"] for p in prompts if p != BASE])
    eff_s = np.array([rows[p]["student"] for p in prompts if p != BASE])
    gaps = np.array([rows[p]["gap"] for p in prompts if p != BASE])
    coss = np.array([rows[p]["cos"] for p in prompts if p != BASE])
    strong = eff_t >= 1.0
    out = [f"## {a.title}: teacher against student in motion", "",
           f"{len(prompts)} sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a "
           "sentence's motion from the teacher's \"A person walks forward.\", in units of the spread between draws; "
           "*gap* is the same distance between the student's and the teacher's motion for one sentence.", "",
           f"- correlation of effect size, teacher against student, over all sentences: **{np.corrcoef(eff_t, eff_s)[0, 1]:.3f}**",
           f"- sentences where the teacher's effect is 1.0 or more: {int(strong.sum())}; student's effect points the same way "
           f"(cosine of the two effects) on average **{coss[strong].mean():.2f}**, worst {coss[strong].min():.2f}; "
           f"its size is {np.median(eff_s[strong] / eff_t[strong]):.2f} of the teacher's (median), from {np.min(eff_s[strong] / eff_t[strong]):.2f} to {np.max(eff_s[strong] / eff_t[strong]):.2f}",
           f"- gap between the two encoders' motion: median **{np.median(gaps):.2f}**, 90th percentile {np.quantile(gaps, 0.9):.2f}, "
           f"against a median teacher effect of {np.median(eff_t):.2f}",
           f"- the base sentence itself: gap {rows[BASE]['gap']:.2f}", ""]
    known = {word[p]: p for p in prompts}
    known.update({p: p for p in prompts})
    head = "| sentence | effect T | effect S | same way | gap | " + " | ".join(f"{n} T / S" for _, n in SHOW) + " |"
    for fam, words in FAMILIES.items():
        ps = [known[w] for w in words if w in known]
        if not ps:
            continue
        out += [f"### {fam}", "", head, "|" + "---|" * (5 + len(SHOW))]
        for p in ps:
            r = rows[p]
            label = word[p] if word[p] != p else p
            out.append(f"| {label} | {r['teacher']:.2f} | {r['student']:.2f} | {r['cos']:.2f} | {r['gap']:.2f} | "
                       + " | ".join(f"{r['tn'][k]:.2f} / {r['sn'][k]:.2f}" for k, _ in SHOW) + " |")
        out.append("")
    worst = sorted((p for p in prompts if p != BASE), key=lambda p: -rows[p]["gap"])[:15]
    out += ["### where the student is furthest from the teacher", "", head, "|" + "---|" * (5 + len(SHOW))]
    for p in worst:
        r = rows[p]
        out.append(f"| {p} | {r['teacher']:.2f} | {r['student']:.2f} | {r['cos']:.2f} | {r['gap']:.2f} | "
                   + " | ".join(f"{r['tn'][k]:.2f} / {r['sn'][k]:.2f}" for k, _ in SHOW) + " |")
    text = "\n".join(out) + "\n"
    if a.out:
        a.out.write_text(text)
        json.dump({p: {k: v for k, v in r.items() if k not in ("tn", "sn")} | dict(teacher_named=r["tn"], student_named=r["sn"]) for p, r in rows.items()},
                  open(a.out.with_suffix(".json"), "w"), indent=0)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
