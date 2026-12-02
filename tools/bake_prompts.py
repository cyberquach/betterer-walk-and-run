#!/usr/bin/env python3
"""Bake ARDY text embeddings offline with a shipped ONNX text encoder.

    python tools/bake_prompts.py models/text_encoder out_dir "A person walks forward." ...
    python tools/bake_prompts.py models/text_small out_dir --file prompts.txt

The directory holds tokenizer.bin and one encoder: llm2vec.onnx, the encoder ARDY was trained with
(9 GB, seconds a sentence), or text_small.onnx, the small one distilled from it for ARDY alone
(tools/distill; milliseconds a sentence).  Both take the same inputs and give the same kind of vector.

Each prompt becomes `<out_dir>/<sha256 of the UTF-8 prompt>.bin`: 4096 raw little-endian float32, the
vector ARDY's denoiser is conditioned on.  This is the offline twin of what the plugin does in game, and
it deliberately uses nothing the plugin does not have: `tokenizer.bin` and the encoder's graph, numpy and
onnxruntime.  `Tokenizer` below is therefore also the reference implementation for the C++ tokenizer;
`tools/export_text_encoder.py` checks it against the real LLM2Vec/Hugging Face pipeline on every test
prompt it writes.

tokenizer.bin (little endian)
    char[8]  "IWTK0001"
    u32      vocab count, then per id: u16 byte length, raw bytes of the token
    u32      merge count, then per merge in rank order: u32 left id, u32 right id, u32 merged id
    u32      prefix count + ids      (everything before the prompt's own tokens)
    u32      suffix count + ids      (everything after)
    u32      pool_prefix, u32 pool_suffix   (0/1: are those tokens averaged into the embedding)
    u32      max prompt tokens       (LLM2Vec's doc_max_length; see `Tokenizer.shorten`)
  extension (what the fields above cannot express):
    u32      flags: bit 0 = strip trailing whitespace from the prompt, bit 1 = strip leading whitespace
    u32      count cap: token counts used by the shortening loop saturate at this value
    u32      first added id: ids >= this are special tokens, matched literally in the text
    u32      fixed prefix count: the first this-many prefix ids never change; the rest are
             BPE(glue) and are, strictly, tokenised together with the prompt
    u16 + bytes   glue text (UTF-8) that sits between the fixed prefix and the prompt
    4 x range table (u32 count, then count x (u32 first, u32 last) inclusive code points):
             letters (\\p{L}), numbers (\\p{N}), regex whitespace (\\s), strip/split whitespace
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np

MAGIC = b"IWTK0001"


class _Ranges:
    """A set of code points stored as sorted inclusive ranges."""

    def __init__(self, pairs):
        self.first = [a for a, _ in pairs]
        self.last = [b for _, b in pairs]

    def __contains__(self, ch: str) -> bool:
        cp = ord(ch)
        i = bisect_right(self.first, cp) - 1
        return i >= 0 and cp <= self.last[i]


class Tokenizer:
    """Byte-level BPE plus LLM2Vec's prompt framing, driven only by tokenizer.bin."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        if data[:8] != MAGIC:
            raise ValueError(f"{path}: not an {MAGIC.decode()} file")
        self._d, self._o = data, 8

        self.vocab = [self._bytes() for _ in range(self._u32())]
        self.merges = {}
        for rank in range(self._u32()):
            left, right, merged = struct.unpack_from("<3I", self._d, self._o)
            self._o += 12
            self.merges[(left, right)] = (rank, merged)
        self.prefix = self._ids()
        self.suffix = self._ids()
        self.pool_prefix, self.pool_suffix, self.max_prompt_tokens = (self._u32() for _ in range(3))

        flags = self._u32()
        self.strip_trailing, self.strip_leading = bool(flags & 1), bool(flags & 2)
        self.count_cap = self._u32()
        self.first_added = self._u32()
        self.fixed_prefix = self._u32()
        self.glue = self._bytes().decode("utf-8")
        self.letters, self.numbers, self.space, self.strip_space = (self._ranges() for _ in range(4))
        del self._d

        self.byte_id = {}
        for i, tok in enumerate(self.vocab[: self.first_added]):
            if len(tok) == 1:
                self.byte_id[tok[0]] = i
        self.added = {tok.decode("utf-8"): i for i, tok in enumerate(self.vocab) if i >= self.first_added}

    # -- file reading ----------------------------------------------------------------------------
    def _u32(self):
        (v,) = struct.unpack_from("<I", self._d, self._o)
        self._o += 4
        return v

    def _bytes(self):
        (n,) = struct.unpack_from("<H", self._d, self._o)
        self._o += 2 + n
        return self._d[self._o - n : self._o]

    def _ids(self):
        n = self._u32()
        self._o += 4 * n
        return list(struct.unpack_from(f"<{n}I", self._d, self._o - 4 * n))

    def _ranges(self):
        n = self._u32()
        flat = struct.unpack_from(f"<{2 * n}I", self._d, self._o)
        self._o += 8 * n
        return _Ranges(list(zip(flat[0::2], flat[1::2])))

    # -- pre-tokenisation ------------------------------------------------------------------------
    # The regex from tokenizer.json, matched by hand so that the C++ port needs no regex engine:
    #   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
    #   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    # Alternatives are tried in that order at each position; the first that matches wins.
    _CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")

    def _piece_end(self, s: str, i: int) -> int:
        n = len(s)
        L, N, S = self.letters, self.numbers, self.space
        c = s[i]

        if c == "'":  # 1. contraction, ASCII case-insensitive (U+017F also folds to "s")
            tail = s[i + 1 : i + 3].lower().replace("ſ", "s")
            for suffix in self._CONTRACTIONS:
                if tail.startswith(suffix):
                    return i + 1 + len(suffix)

        j = i  # 2. optional one non-letter/non-number/non-newline, then letters
        if c not in L and c not in "\r\n" and c not in N:
            j = i + 1
        if j < n and s[j] in L:
            while j < n and s[j] in L:
                j += 1
            return j

        if c in N:  # 3. up to three numbers
            j = i
            while j < n and j < i + 3 and s[j] in N:
                j += 1
            return j

        def other(k):
            return k < n and s[k] not in S and s[k] not in L and s[k] not in N

        j = i + 1 if c == " " else i  # 4. optional space, punctuation/symbols, trailing newlines
        if other(j):
            while other(j):
                j += 1
            while j < n and s[j] in "\r\n":
                j += 1
            return j

        j = i  # c is whitespace from here on
        while j < n and s[j] in S:
            j += 1
        for k in range(j - 1, i - 1, -1):  # 5. whitespace ending in a newline
            if s[k] in "\r\n":
                return k + 1
        if j == n:  # 6. whitespace not followed by non-whitespace ...
            return j
        if j - i >= 2:  # ... which leaves the last space to the next word
            return j - 1
        return j  # 7. any whitespace

    def _bpe(self, piece: str):
        ids = [self.byte_id[b] for b in piece.encode("utf-8")]
        while len(ids) > 1:
            best = min(
                (self.merges.get(pair, (1 << 62, 0)) + (pair,) for pair in zip(ids, ids[1:])),
            )
            if best[0] == 1 << 62:
                break
            merged, pair = best[1], best[2]
            out, k = [], 0
            while k < len(ids):
                if k + 1 < len(ids) and (ids[k], ids[k + 1]) == pair:
                    out.append(merged)
                    k += 2
                else:
                    out.append(ids[k])
                    k += 1
            ids = out
        return ids

    def bpe(self, text: str):
        """Token ids of `text` on its own: special tokens split out first, then regex pieces, then BPE."""
        ids, start, i = [], 0, 0

        def flush(end):
            segment, k = text[start:end], 0
            while k < len(segment):
                e = self._piece_end(segment, k)
                ids.extend(self._bpe(segment[k:e]))
                k = e

        while i < len(text):
            hit = None
            if text.startswith("<|", i):
                close = text.find("|>", i)
                if close >= 0:
                    hit = self.added.get(text[i : close + 2])
            if hit is None:
                i += 1
                continue
            flush(i)
            ids.append(hit)
            i = start = text.index("|>", i) + 2
        flush(len(text))
        return ids

    # -- LLM2Vec's framing -----------------------------------------------------------------------
    def _strip(self, text: str, leading: bool, trailing: bool) -> str:
        a, b = 0, len(text)
        while leading and a < b and text[a] in self.strip_space:
            a += 1
        while trailing and b > a and text[b - 1] in self.strip_space:
            b -= 1
        return text[a:b]

    def _words(self, text: str):
        words, cur = [], ""
        for ch in text:
            if ch in self.strip_space:
                if cur:
                    words.append(cur)
                cur = ""
            else:
                cur += ch
        return words + [cur] if cur else words

    def shorten(self, text: str) -> str:
        """LLM2Vec._convert_to_str: while the prompt is longer than `max_prompt_tokens`, keep a
        proportional number of whitespace-separated words and rejoin them with single spaces."""
        count = min(len(self.bpe(text)), self.count_cap)
        while count > self.max_prompt_tokens:
            words = self._words(text)
            text = " ".join(words[: int(len(words) * (self.max_prompt_tokens / count))])
            count = min(len(self.bpe(text)), self.count_cap)
        return text

    def encode(self, prompt: str):
        """(input_ids, pool_mask) for one prompt, exactly as ARDY's LLM2Vec encoder builds them."""
        text = self._strip(self.shorten(prompt), self.strip_leading, self.strip_trailing)
        # The glue ("\n\n") is tokenised together with the prompt.  That only differs from
        # `prefix + bpe(text)` when the prompt starts with whitespace that contains a newline.
        ids = self.prefix[: self.fixed_prefix] + self.bpe(self.glue + text) + self.suffix
        # LLM2Vec pools the last N positions, N being the token count of prompt + suffix on their own.
        own = len(self.bpe(text))
        before = len(ids) - own - len(self.suffix)
        mask = (
            [float(self.pool_prefix)] * before + [1.0] * own + [float(self.pool_suffix)] * len(self.suffix)
        )
        return ids, mask


MODELS = ("llm2vec.onnx", "text_small.onnx")  # in the order they are preferred


class Encoder:
    """tokenizer.bin + an encoder graph: prompt in, [4096] float32 out."""

    def __init__(self, model_dir, threads: int = 0, model: str | None = None):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        if model is None:
            model = next((name for name in MODELS if (model_dir / name).exists()), MODELS[0])
        self.model = model
        self.tokenizer = Tokenizer(model_dir / "tokenizer.bin")
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_dir / model), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, prompt: str) -> np.ndarray:
        ids, mask = self.tokenizer.encode(prompt)
        (out,) = self.session.run(
            ["embedding"],
            {"input_ids": np.asarray([ids], np.int64), "pool_mask": np.asarray([mask], np.float32)},
        )
        return out[0].astype("<f4")


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir", type=Path, help="directory holding tokenizer.bin and llm2vec.onnx or text_small.onnx")
    ap.add_argument("--model", help="the encoder's file name in model_dir, when it holds more than one")
    ap.add_argument("out_dir", type=Path, help="where the <sha256>.bin files go")
    ap.add_argument("prompts", nargs="*", help="prompts to bake")
    ap.add_argument("--file", type=Path, help="text file with one prompt per line (blank lines skipped)")
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = onnxruntime's default)")
    ap.add_argument("--force", action="store_true", help="re-encode prompts that are already baked")
    args = ap.parse_args(argv)

    prompts = list(args.prompts)
    if args.file:
        prompts += [ln for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not prompts:
        ap.error("no prompts given")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    encoder = None
    for prompt in dict.fromkeys(prompts):
        path = args.out_dir / f"{prompt_key(prompt)}.bin"
        if path.exists() and not args.force:
            print(f"have   {path.name}  {prompt!r}")
            continue
        if encoder is None:
            encoder = Encoder(args.model_dir, args.threads, args.model)
        vec = encoder(prompt)
        if vec.ndim != 1 or not np.isfinite(vec).all():
            print(f"bad embedding for {prompt!r}: shape {vec.shape}", file=sys.stderr)
            return 1
        path.write_bytes(vec.tobytes())
        print(f"baked  {path.name}  {prompt!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
