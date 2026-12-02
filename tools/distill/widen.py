#!/usr/bin/env python3
"""Sentences to close what sweep.py found: labels, game and body words, and the dictionary itself.

    widen.py build/distill
    widen.py build/distill --rest    # labels_rest.txt: the labels of the words the first round left out

Needs sweep.txt and sweep.kind.txt (sweep.py make) and misses.txt, if there is one.  Writes

    labels.txt       every word of corpus.py's lists as a label ("thief walk", "sprinting", "walk quietly")
    game.txt         generated sentences around the game roles and phrases, the animals and the body words
    sweep_train.txt  the sweep's own sentences, which the teacher has now been asked about
    wide_test.txt    what is kept out of all three to test with (wide_test.json says what each line is):
                     labels of list words held out as labels, dictionary words held out whole, and
                     sentences written by hand around the new words
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus as C  # noqa: E402

HAND = """A housecarl walks forward with their shield up.
A draugr shambles forward slowly.
A jarl strides forward with authority.
A khajiit sneaks forward low to the ground.
An argonian walks forward with a swagger.
A tavern wench walks forward carrying a tray.
A stormcloak soldier marches forward.
An old housecarl limps forward.
A draugr stands still and then lunges forward.
A wounded jarl staggers backward.
A khajiit thief creeps to the left.
A tired legionnaire trudges forward in heavy armor.
A person sneaks to the right with daggers drawn.
A person stands guard with daggers drawn.
A warrior jogs forward carrying a body over their shoulder.
A person limps forward with their hands tied behind their back.
A prisoner shuffles forward in chains.
A person walks in a circle with an arrow nocked.
A hunter creeps forward with an arrow nocked.
A person staggers forward, drunk on mead.
A person crawls forward prone.
A person lies prone and crawls forward.
A soldier moves forward while prone.
A person lies face down and then stands up.
A person walks forward like a newt, low to the ground.
A person creeps forward like a spider.
A person scuttles sideways like a crab.
A person struts forward like a pheasant.
A person hops forward like a frog.
A person waddles forward like a penguin.
A person stalks forward like a panther.
A woman walks forward voguing.
A person steps back while parrying.
housecarl walking forward slowly
draugr shamble
khajiit sneaking
jarl walk, proud
crab walk to the left
spider crawl forward
prone crawl
quiet thief walk forward
elderly person walking slowly
sprinting forward fast
slinking to the left""".split("\n")


def rest(root: Path, label_out, kinds, sweep) -> int:
    """The list words that were left out of the labels to see whether labels generalise (they do not):
    their labels, for a last round of training, and a few labels of other shapes to test with."""
    roles = [w for w in sorted(set(C.ROLES)) if w in label_out]
    adjectives = [w for w in sorted(set(C.ADJECTIVES)) if w in label_out]
    verbs = [w for w in sorted(set(C.LOCO)) if w in label_out]
    test = [dict(prompt="A person walks forward.", word="", cat="base")]
    for w in roles + adjectives:
        test += [dict(prompt=f"slow {w} walk", word=w, cat="label of another shape"),
                 dict(prompt=f"{w} walk backward", word=w, cat="label of another shape")]
    for v in verbs:
        test += [dict(prompt=f"{C._forms(v)[1]} backward", word=v, cat="label of another shape"),
                 dict(prompt=f"{v} to the left", word=v, cat="label of another shape")]
    out = [s for (k, w), s in zip(kinds, sweep) if k.startswith("list:") and w in label_out]
    for s in C.labels(adjectives, [], [], roles, verbs):
        if not any(a in s.split() for a in C.ANIMALS) or any(w in s for w in roles + adjectives + verbs):
            out += [s, s[0].upper() + s[1:] + ".", s[0].upper() + s[1:]]
    words = set(roles + adjectives + verbs)
    out = [s for s in dict.fromkeys(out) if any(w in s.lower() for w in words) and s not in {t["prompt"] for t in test}]
    (root / "labels_rest.txt").write_text("\n".join(out) + "\n")
    (root / "labels_rest_test.txt").write_text("\n".join(t["prompt"] for t in test) + "\n")
    (root / "labels_rest_test.json").write_text(json.dumps(test))
    print("labels_rest", len(out), "labels_rest_test", len(test), "words", sorted(words))
    return 0


def main() -> int:
    root = Path(sys.argv[1])
    rng = random.Random(23)
    held = json.loads((root / "heldout_words.json").read_text())
    sweep = (root / "sweep.txt").read_text().splitlines()
    kinds = [l.split("\t") for l in (root / "sweep.kind.txt").read_text().splitlines()]
    found = set((root / "misses.txt").read_text().splitlines()) if (root / "misses.txt").exists() else set()
    found_words = {w for (k, w), s in zip(kinds, sweep) if s in found}

    # What is kept out.
    listed = sorted({w for k, w in kinds if k in ("list:role", "list:adjective", "list:verb")} - found_words)
    label_out = set(rng.sample(listed, len(listed) * 6 // 100))
    dictw = sorted({w for k, w in kinds if k.startswith("dict:")} - found_words)
    dict_out = set(rng.sample(dictw, len(dictw) * 2 // 100))
    test, train = [], []
    for (k, w), s in zip(kinds, sweep):
        if k.startswith("list:") and w in label_out:
            if not s.startswith(("A ", "An ")):
                test.append(dict(prompt=s, word=w, cat="label, word held out as a label"))
        elif k.startswith("dict:") and w in dict_out:
            test.append(dict(prompt=s, word=w, cat="dictionary word held out"))
        elif k != "base" and s not in HAND:
            train.append(s)
    if "--rest" in sys.argv:
        return rest(root, label_out, kinds, sweep)
    dict_test = [t for t in test if t["cat"].startswith("dict")]
    rng.shuffle(dict_test)
    test = [t for t in test if not t["cat"].startswith("dict")] + dict_test[:70]
    test = [dict(prompt="A person walks forward.", word="", cat="base")] + [dict(prompt=s, word=s, cat="written by hand") for s in HAND] + test
    testset = {t["prompt"] for t in test}

    seen = set()
    for f in root.glob("*.txt"):
        if f.name not in ("labels.txt", "game.txt", "sweep_train.txt", "wide_test.txt", "sweep.txt"):
            seen.update(l.strip() for l in f.read_text().splitlines())
    seen |= testset

    # Labels: one of three faces each, so that a full stop or a capital is not what makes a label.
    keep = lambda lst, out: [w for w in sorted(set(lst)) if w not in set(out)]
    lab = C.labels(keep(C.ADJECTIVES, list(label_out)), keep(C.ADVERBS, []), keep(C.PHRASES, []),
                   keep(C.ROLES, list(label_out)), [v for v in C.LOCO if v not in label_out])
    labels = []
    for s in lab:
        for face in rng.sample([s, s[0].upper() + s[1:] + ".", s[0].upper() + s[1:]], 2):
            if face not in seen and face not in train:
                labels.append(face)
    labels = list(dict.fromkeys(labels))

    # Game, animal and body words in whole sentences.
    new_roles = sorted(set(C.GAME_ROLES))
    new_phrases = sorted(set(C.GAME_PHRASES + C.BODY_PHRASES + [f"like {C.art(a).lower()} {a}" for a in C.ANIMALS]))
    terms = [t.lower() for t in new_roles + new_phrases]
    words = [w for w in Path("/usr/share/dict/american-english").read_text().split() if re.fullmatch(r"[a-z]{3,13}", w)]
    g = C.Gen(rng, keep(C.ADJECTIVES, held["adjectives"]), keep(C.ADVERBS, held["adverbs"]), new_phrases, new_roles,
              [v for v in C.LOCO if v not in held["verbs"]], words, dict_share=0.0)
    game = {}
    while len(game) < 40000:
        s = g.sentence()
        low = s.lower()
        if s not in seen and any(t in low for t in terms):
            game.setdefault(s)

    (root / "labels.txt").write_text("\n".join(labels) + "\n")
    (root / "game.txt").write_text("\n".join(game) + "\n")
    (root / "sweep_train.txt").write_text("\n".join(train) + "\n")
    (root / "wide_test.txt").write_text("\n".join(t["prompt"] for t in test) + "\n")
    (root / "wide_test.json").write_text(json.dumps(test))
    cats = {}
    for t in test:
        cats[t["cat"]] = cats.get(t["cat"], 0) + 1
    print("labels", len(labels), "game", len(game), "sweep_train", len(train), "wide_test", len(test), cats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
