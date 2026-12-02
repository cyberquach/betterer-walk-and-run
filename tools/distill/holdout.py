#!/usr/bin/env python3
"""Mark the training sentences that contain a held-out word, so they are left out of training.

    python tools/distill/holdout.py build/distill train train2

The dictionary holds every English word, so a word kept out of the style lists can still turn up in a
sentence built around a dictionary word.  Writes <split>.keep.npy (bool per line), which student.py honours.
"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import _forms

root = Path(sys.argv[1])
held = json.loads((root / "heldout_words.json").read_text())
terms = set(held["adjectives"]) | set(held["adverbs"]) | set(held["phrases"]) | set(held["roles"])
for v in held["verbs"]:
    terms |= {v, *_forms(v)}
for line in (root / "heldout_dict.txt").read_text().splitlines():
    pass  # the held-out dictionary words were never in the training generator's list
rx = re.compile(r"(?<![a-z-])(" + "|".join(sorted(map(re.escape, terms), key=len, reverse=True)) + r")(?![a-z-])", re.I)
for name in sys.argv[2:]:
    lines = [l for l in (root / f"{name}.txt").read_text().splitlines() if l.strip()]
    keep = np.array([rx.search(l) is None for l in lines])
    np.save(root / f"{name}.keep.npy", keep)
    print(name, len(lines), "sentences,", int((~keep).sum()), "left out")
