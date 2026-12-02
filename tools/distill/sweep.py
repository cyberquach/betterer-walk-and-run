#!/usr/bin/env python3
"""Look for what the small encoder gets wrong: many sentences it was not trained on, teacher against student.

    sweep.py make   build/distill     # sweep.txt, sweep.kind.txt: the sentences and where each came from
    sweep.py teach  build/distill     # sweep.zt.npy: what ARDY's two layers see of the teacher (GPU, LLM2Vec)
    sweep.py learn  build/distill     # sweep.zs.npy: the same of models/text_small (CPU)
    sweep.py score  build/distill     # sweep.scores.tsv, worst first; prints the summary

Three sources: every dictionary word in four plain frames; every word of corpus.py's lists in frames the
generator does not make; and sentences someone setting up a game character might write.  Sentences the
student was trained on are left out.  The score is in the space ARDY reads: *effect* is the teacher's
distance from "A person walks forward.", *miss* is the student's distance from the teacher, both in units
of the typical distance of a sentence from the mean.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import corpus as C  # noqa: E402

WHO, HOW, DOES = C.GAME_ROLES, C.GAME_PHRASES, C.DOES
ROOT = Path(__file__).resolve().parents[2]
BASE = "A person walks forward."

GAME = ["A person strafes left.", "A person strafes right.", "A person strafes to the left with their weapon drawn.",
        "A person back-pedals.", "A person backpedals quickly.", "A person circles to the left, facing forward.",
        "A person walks forward in first person.", "A character idles.", "A character idles, shifting their weight.",
        "A person stands idle, breathing.", "A person stands guard.", "A person keeps watch.", "A person crouch-walks forward.",
        "A person crouch walks forward.", "A person sneak-walks forward.", "A person moves in sneak mode.",
        "A person power attacks.", "A person dodges to the left.", "A person rolls forward.", "A person blocks with a shield.",
        "A person draws a sword.", "A person sheathes a sword.", "A person draws a bow.", "A person casts a fireball.",
        "A person swings a sword while walking forward.", "A person walks forward and draws their weapon.",
        "A female character walks forward.", "A male character walks forward.", "A female warrior walks forward.",
        "A male warrior walks forward.", "A girl walks forward.", "A boy walks forward.", "A lady walks forward.",
        "A gentleman walks forward.", "A woman walks forward in a feminine way.", "A man walks forward in a masculine way.",
        "A woman walks forward with her hips swaying.", "A man walks forward with his chest out.",
        "A heavy person walks forward.", "A fat person walks forward.", "A thin person walks forward.",
        "A very tall person walks forward.", "A very short person walks forward.", "A huge person walks forward.",
        "A tiny person walks forward.", "A muscular person walks forward.", "A frail person walks forward."]


def art(w):
    return "An" if w[0].lower() in "aeiou" else "A"


def make(root: Path) -> int:
    trained = set()
    for n in ("train", "train2", "heldout_words", "catwalk"):
        trained.update(l.strip() for l in (root / f"{n}.txt").read_text().splitlines())
    out, seen = [], set()

    def add(kind, word, s):
        s = re.sub(r"\s+", " ", s).strip()
        if s not in trained and s not in seen:
            seen.add(s)
            out.append((kind, word, s))

    add("base", "", BASE)
    for who in WHO:
        for d in DOES:
            add("game:who", who, f"{art(who)} {who} {d}.")
    for how in HOW:
        for d in ("walks forward", "runs forward", "sneaks forward", "stands still", "walks backward"):
            add("game:how", how, f"A person {d} {how}.")
        add("game:how", how, f"A warrior walks forward {how}.")
    for s in GAME:
        add("game:other", s, s)
    for v in sorted(set(C.LOCO)):
        s3, g = C._forms(v)
        for f in (f"A person does a {v}.", f"{v} forward", g, f"A person is {g} in place.", f"A person starts {g}.",
                  f"A person keeps {g} forward.", f"{v} walk", f"A person does a slow {v} forward.",
                  f"A woman {s3} forward.", f"A person {s3} forward and then stands still.", f"A person stops {g}."):
            add("list:verb", v, f)
    for r in sorted(set(C.ROLES)):
        for f in (f"A person walks forward like {art(r).lower()} {r}.", f"{r} walk", f"A person pretends to be {art(r).lower()} {r}.",
                  f"A person stands still like {art(r).lower()} {r}.", f"{art(r)} {r} stands still.", f"{art(r)} {r} runs forward.",
                  f"{art(r)} {r} sneaks forward.", f"A person moves like {art(r).lower()} {r}."):
            add("list:role", r, f)
    for a in sorted(set(C.ADJECTIVES)):
        for f in (f"{a} walk", f"A person walks forward looking {a}.", f"A person walks forward, {a}.", f"A person is {a}.",
                  f"A person stands still looking {a}.", f"A person runs forward looking {a}.", f"A {a} woman walks forward.",
                  f"A person walks forward in {art(a).lower()} {a} way.", f"A person who is {a} walks forward."):
            add("list:adjective", a, f)
    for a in sorted(set(C.ADVERBS)):
        for f in (f"A person stands still {a}.", f"A person sneaks forward {a}.", f"A person turns around {a}.",
                  f"A person {a} stands still.", f"walk {a}", f"A woman walks forward {a}.", f"A person walks forward very {a}."):
            add("list:adverb", a, f)
    for p in sorted(set(C.PHRASES)):
        for f in (f"A person stands still {p}.", f"A person runs forward {p}.", f"A person sneaks forward {p}.", p,
                  f"A person turns around {p}.", f"A woman walks forward {p}.", f"A person walks backward {p}.", f"walk {p}"):
            add("list:phrase", p, f)
    words = [w for w in Path("/usr/share/dict/american-english").read_text().split() if re.fullmatch(r"[a-z]{3,13}", w)]
    for w in words:
        add("dict:adverb", w, f"A person walks forward {w}.")
        add("dict:role", w, f"{art(w)} {w} walks forward.")
        add("dict:like", w, f"A person walks forward like {art(w).lower()} {w}.")
        add("dict:verb", w, f"A person {w}{'' if w.endswith('s') else 's'} forward.")
    (root / "sweep.txt").write_text("\n".join(s for _, _, s in out) + "\n")
    (root / "sweep.kind.txt").write_text("\n".join(f"{k}\t{w}" for k, w, _ in out) + "\n")
    kinds = {}
    for k, _, _ in out:
        kinds[k] = kinds.get(k, 0) + 1
    print(len(out), "sentences", kinds)
    return 0


def weights(root):
    W = np.load(root / "probe" / "W.npz")
    return np.concatenate([W["root_model"], W["body_model"]], 1).astype(np.float32)


def teach(root: Path) -> int:
    import teacher as T
    sents = (root / "sweep.txt").read_text().splitlines()
    Wc, m = weights(root), T.load()
    z = np.zeros((len(sents), Wc.shape[1]), np.float16)
    for i in range(0, len(sents), 30000):
        z[i:i + 30000] = (T.encode(m, sents[i:i + 30000]) @ Wc).astype(np.float16)
        print(min(i + 30000, len(sents)), "/", len(sents), flush=True)
    np.save(root / "sweep.zt.npy", z)
    print("done")
    return 0


def learn(root: Path) -> int:
    import bake_prompts
    sents = (root / "sweep.txt").read_text().splitlines()
    Wc, e = weights(root), bake_prompts.Encoder(ROOT / "models/text_small", 8)
    z = np.zeros((len(sents), Wc.shape[1]), np.float16)
    for i in range(0, len(sents), 4096):
        z[i:i + 4096] = (np.stack([e(s) for s in sents[i:i + 4096]]) @ Wc).astype(np.float16)
    np.save(root / "sweep.zs.npy", z)
    print("done")
    return 0


def score(root: Path) -> int:
    sents = (root / "sweep.txt").read_text().splitlines()
    kinds = [l.split("\t") for l in (root / "sweep.kind.txt").read_text().splitlines()]
    zt, zs = np.load(root / "sweep.zt.npy").astype(np.float32), np.load(root / "sweep.zs.npy").astype(np.float32)
    Wc = weights(root)
    ref = np.load(root / "heldout_sentences.f16.npy").astype(np.float32) @ Wc
    unit = float(np.sqrt(((ref - ref.mean(0)) ** 2).sum(1).mean()))
    effect = np.linalg.norm(zt - zt[0], axis=1) / unit
    seffect = np.linalg.norm(zs - zt[0], axis=1) / unit
    miss = np.linalg.norm(zs - zt, axis=1) / unit
    order = np.argsort(-miss)
    with open(root / "sweep.scores.tsv", "w") as f:
        f.write("miss\teffect_teacher\teffect_student\tkind\tword\tsentence\n")
        for i in order:
            f.write(f"{miss[i]:.3f}\t{effect[i]:.3f}\t{seffect[i]:.3f}\t{kinds[i][0]}\t{kinds[i][1]}\t{sents[i]}\n")
    ref_s = np.load(root / "heldout_sentences.f16.npy")
    print(f"unit {unit:.2f}; {len(sents)} sentences")
    print("kind                 n   miss median  p90   p99   share with miss>0.5  >0.8   effect median")
    k = np.array([x[0] for x in kinds])
    for name in sorted(set(k)):
        m, ef = miss[k == name], effect[k == name]
        print(f"{name:18s} {len(m):6d}   {np.median(m):.2f}   {np.quantile(m, .9):.2f}  {np.quantile(m, .99):.2f}   "
              f"{(m > 0.5).mean():.3f}   {(m > 0.8).mean():.3f}   {np.median(ef):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(dict(make=make, teach=teach, learn=learn, score=score)[sys.argv[1]](Path(sys.argv[2])))
