#!/usr/bin/env python3
"""Token ids for the corpus, and the part of Llama's vocabulary the student keeps.

    python tools/distill/vocab.py build/distill [--embeddings <dir with the Llama safetensors>]

Writes <name>.ids.npz for each <name>.txt (the full framed input_ids and the pool mask, as the plugin's
tokenizer makes them) and vocab.npz: `keep` (the Llama ids that get a row of their own; all others share
a few "unknown" rows by id modulo) and, with --embeddings, llama_table.f16.npy: Llama's own input
embeddings of those ids (standardised), which the student learns a small projection of.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bake_prompts

UNKNOWN = 64  # shared rows for ids outside `keep`

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parents[2] / "models/text_encoder/tokenizer.bin")
    ap.add_argument("--dict", type=Path, default=Path("/usr/share/dict/american-english"))
    ap.add_argument("--embeddings", type=Path)
    ap.add_argument("--only", nargs="+", help="tokenise just these splits and leave vocab.npz as it is")
    a = ap.parse_args()
    tok = bake_prompts.Tokenizer(a.tokenizer)
    keep = set()
    for name in a.only or ("train", "heldout_sentences", "heldout_words", "heldout_dict", "probes"):
        f = a.dir / f"{name}.txt"
        if not f.exists(): continue
        sents = [l for l in f.read_text().splitlines() if l.strip()]
        enc = [tok.encode(s) for s in sents]
        L = max(len(i) for i, _ in enc)
        ids = np.zeros((len(enc), L), np.int32); mask = np.zeros((len(enc), L), np.float32); n = np.zeros(len(enc), np.int32)
        for k, (i, m) in enumerate(enc):
            ids[k, :len(i)] = i; mask[k, :len(i)] = m; n[k] = len(i)
        np.savez(a.dir / f"{name}.ids.npz", ids=ids, mask=mask, n=n)
        if name == "train":
            for i, _ in enc: keep.update(i)
        print(name, len(enc), "max tokens", L, flush=True)
    if a.only:  # more sentences for a vocabulary already chosen
        return
    corpus = len(keep)
    # every plain English word, as it would appear in a sentence
    words = [w for w in a.dict.read_text().split() if re.fullmatch(r"[A-Za-z][a-z']{0,15}", w)]
    for w in words:
        for form in (" " + w, w, " " + w.capitalize(), w.capitalize()):
            keep.update(tok.bpe(form))
    keep.update(tok.byte_id.values())
    keep = np.array(sorted(keep), np.int32)
    print("ids in the corpus", corpus, "with the dictionary", len(keep), "of", len(tok.vocab))
    out = dict(keep=keep, vocab=np.int32(len(tok.vocab)), unknown=np.int32(UNKNOWN))
    if a.embeddings:
        from safetensors import safe_open
        E = None
        for shard in sorted(a.embeddings.glob("model-*.safetensors")):
            h = safe_open(str(shard), framework="pt")
            for k in h.keys():
                if k.endswith("embed_tokens.weight"): E = h.get_tensor(k).float().numpy()
        assert E is not None
        # Llama's own input embeddings of the kept ids.  The student learns a small projection of
        # these, so a word it never trained on still lands near the words it resembles.
        X = E[keep]
        X = (X - X.mean(0)) / X.std()
        np.save(a.dir / "llama_table.f16.npy", X.astype(np.float16))
    np.savez(a.dir / "vocab.npz", **out)

if __name__ == "__main__":
    main()
