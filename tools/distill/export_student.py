#!/usr/bin/env python3
"""Write the distilled text encoder as an ONNX graph the plugin runs in place of LLM2Vec.

    python tools/distill/export_student.py build/distill build/distill/run1 models/text_small

Writes text_small.onnx (input_ids int64 [1, L], pool_mask float32 [1, L] -> embedding [1, 4096]: the big
encoder's interface exactly), a copy of tokenizer.bin, and export_report.json (size, CPU latency, how far
the graph is from the PyTorch student, and the student's scores on the held-out sentences).

The graph is assembled by hand, like the big one, so that what is stored is chosen here: the token table
as int8 with a scale per row, every other matrix as float16; everything is computed in float32.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bake_prompts  # noqa: E402
import student as S  # noqa: E402

OPSET = 17


class Graph:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def name(self, stem):
        self.n += 1
        return f"{stem}_{self.n}"

    def const(self, array, stem="c"):
        name = self.name(stem)
        self.inits.append(nh.from_array(np.asarray(array), name))
        return name

    def weight(self, array, stem="w"):
        """A float matrix kept as float16 and cast back when the graph is loaded."""
        array = np.asarray(array, np.float32)
        if array.size < 4096:
            return self.const(array, stem)
        return self.op("Cast", [self.const(array.astype(np.float16), stem)], to=TP.FLOAT)

    def op(self, kind, inputs, outputs=1, **attrs):
        outs = [self.name(kind.lower()) for _ in range(outputs)]
        self.nodes.append(h.make_node(kind, inputs, outs, **attrs))
        return outs[0] if outputs == 1 else outs

    def linear(self, x, lin):
        y = self.op("MatMul", [x, self.weight(lin.weight.detach().float().cpu().numpy().T)])
        return self.op("Add", [y, self.const(lin.bias.detach().float().cpu().numpy(), "b")])

    def norm(self, x, ln):
        return self.op("LayerNormalization", [x, self.const(ln.weight.detach().float().cpu().numpy()),
                                              self.const(ln.bias.detach().float().cpu().numpy())], axis=-1, epsilon=ln.eps)

    def gelu(self, x):
        e = self.op("Erf", [self.op("Mul", [x, self.const(np.float32(1 / np.sqrt(2)))])])
        return self.op("Mul", [self.op("Mul", [x, self.const(np.float32(0.5))]), self.op("Add", [e, self.const(np.float32(1))])])


def build(model: S.Student, remap: np.ndarray, mu: np.ndarray) -> onnx.ModelProto:
    g, cfg = Graph(), model.cfg
    d, heads = cfg["d"], cfg["heads"]
    table = model.table.detach().float().cpu().numpy()
    scale = np.abs(table).max(1, keepdims=True) / 127.0 + 1e-12
    q = np.clip(np.rint(table / scale), -127, 127).astype(np.int8)

    rows = g.op("Gather", [g.const(remap.astype(np.int32), "remap"), "input_ids"], axis=0)       # [1, L]
    x = g.op("Mul", [g.op("Cast", [g.op("Gather", [g.const(q, "table"), rows], axis=0)], to=TP.FLOAT),
                     g.op("Gather", [g.const(scale.astype(np.float32), "table_scale"), rows], axis=0)])
    x = g.linear(g.norm(x, model.en), model.up)
    length = g.op("Gather", [g.op("Shape", ["input_ids"]), g.const(np.int64(1))], axis=0)
    where = g.op("Min", [g.op("Range", [g.const(np.int64(0)), length, g.const(np.int64(1))]), g.const(np.int64(S.MAX_POSITIONS - 1))])
    x = g.op("Add", [x, g.op("Gather", [g.weight(model.pos.weight.detach().float().cpu().numpy()), where], axis=0)])
    for b in model.blocks:
        qkv = g.op("Reshape", [g.linear(g.norm(x, b.n1), b.qkv), g.const(np.array([0, 0, 3, heads, d // heads], np.int64))])
        qkv = g.op("Transpose", [qkv], perm=[2, 0, 3, 1, 4])
        qq, kk, vv = (g.op("Squeeze", [t, g.const(np.array([0], np.int64))]) for t in g.op("Split", [qkv], outputs=3, axis=0))
        s = g.op("Mul", [g.op("MatMul", [qq, g.op("Transpose", [kk], perm=[0, 1, 3, 2])]), g.const(np.float32(1 / np.sqrt(d // heads)))])
        a = g.op("Transpose", [g.op("MatMul", [g.op("Softmax", [s], axis=-1), vv])], perm=[0, 2, 1, 3])
        x = g.op("Add", [x, g.linear(g.op("Reshape", [a, g.const(np.array([0, 0, d], np.int64))]), b.o)])
        x = g.op("Add", [x, g.linear(g.gelu(g.linear(g.norm(x, b.n2), b.f1)), b.f2)])
    x = g.norm(x, model.norm)
    one = g.const(np.array([1], np.int64))
    summed = g.op("ReduceSum", [g.op("Mul", [x, g.op("Unsqueeze", ["pool_mask", g.const(np.array([2], np.int64))])]), one], keepdims=0)
    count = g.op("Max", [g.op("ReduceSum", ["pool_mask", one], keepdims=1), g.const(np.float32(1))])
    pooled = g.op("Div", [summed, count])
    y = g.linear(g.linear(g.gelu(g.linear(pooled, model.h1)), model.h2), model.outl)
    g.nodes.append(h.make_node("Add", [y, g.const(mu.astype(np.float32), "mean")], ["embedding"]))
    graph = h.make_graph(g.nodes, "text_small",
                         [h.make_tensor_value_info("input_ids", TP.INT64, [1, "length"]),
                          h.make_tensor_value_info("pool_mask", TP.FLOAT, [1, "length"])],
                         [h.make_tensor_value_info("embedding", TP.FLOAT, [1, cfg["out"]])], g.inits)
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET)], producer_name="betterer-walk-and-run")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parents[2] / "models/text_encoder/tokenizer.bin")
    a = ap.parse_args()
    import onnxruntime as ort

    ck = torch.load(a.run / "student.pt", map_location="cpu")
    model = S.Student(**ck["cfg"]).eval()
    model.load_state_dict(ck["state"])
    remap, kept, unk = S.make_remap(a.root)
    if model.project is not None:
        t = torch.from_numpy(np.load(a.root / "llama_table.f16.npy"))
        model.bake(torch.cat([t, torch.zeros(unk, t.shape[1], dtype=t.dtype)]))
    else:
        model.bake(None)
    mu = ck["mu"].float().numpy()

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "text_small.onnx"
    onnx.save(build(model, remap.numpy(), mu), path)
    if a.tokenizer.resolve() != (a.out / "tokenizer.bin").resolve():
        shutil.copy2(a.tokenizer, a.out / "tokenizer.bin")

    tok = bake_prompts.Tokenizer(a.out / "tokenizer.bin")
    report = dict(size_mb=round(path.stat().st_size / 1e6, 2), parameters=sum(p.numel() for p in model.parameters()),
                  config=model.cfg)
    W = np.load(a.root / "probe" / "W.npz")
    Wc = np.concatenate([W["root_model"], W["body_model"]], 1)

    def session(threads):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        t0 = time.perf_counter()
        s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        return s, time.perf_counter() - t0

    def run(s, sentence):
        ids, mask = tok.encode(sentence)
        return s.run(["embedding"], {"input_ids": np.asarray([ids], np.int64), "pool_mask": np.asarray([mask], np.float32)})[0][0]

    for threads in (1, 4):
        s, load = session(threads)
        sents = [l for l in (a.root / "heldout_sentences.txt").read_text().splitlines() if l][:200]
        run(s, sents[0])
        t0 = time.perf_counter()
        for x in sents:
            run(s, x)
        report[f"ms_per_sentence_{threads}t"] = round((time.perf_counter() - t0) / len(sents) * 1e3, 3)
        report[f"load_ms_{threads}t"] = round(load * 1e3, 1)

    # The graph against the PyTorch student, and against the teacher, sentence by sentence as the plugin runs it.
    s, _ = session(4)
    for name in ("heldout_sentences", "heldout_words", "heldout_dict", "probes"):
        f = a.root / f"{name}.txt"
        if not f.exists():
            continue
        sents = [l for l in f.read_text().splitlines() if l.strip()]
        teacher = np.load(a.root / f"{name}.f16.npy").astype(np.float32)
        out = np.stack([run(s, x) for x in sents])
        dz, tz = (out - teacher) @ Wc, (teacher - mu) @ Wc
        per = 1 - (dz ** 2).sum(1) / (tz ** 2).sum(1)
        row = dict(n=len(sents), r2=float(1 - (dz ** 2).sum() / (tz ** 2).sum()), r2_median=float(np.median(per)),
                   r2_p10=float(np.quantile(per, 0.1)),
                   cos_mean=float(np.mean((dz + tz) * tz).sum() / 1) if False else float(np.mean(((out - mu) @ Wc * tz).sum(1) / (np.linalg.norm((out - mu) @ Wc, axis=1) * np.linalg.norm(tz, axis=1)))))
        if name == "heldout_sentences":
            with torch.no_grad():
                z = np.load(a.root / f"{name}.ids.npz")
                ref = []
                for k in range(64):
                    n = int(z["n"][k])
                    ids = remap[torch.from_numpy(z["ids"][k:k + 1, :n].astype(np.int64))]
                    ref.append((model(ids, torch.from_numpy(z["mask"][k:k + 1, :n])) + ck["mu"].float()).numpy()[0])
            ref = np.stack(ref)
            report["graph_vs_pytorch_rel_l2_projected"] = float(np.linalg.norm((out[:64] - ref) @ Wc) / np.linalg.norm((ref - mu) @ Wc))
        report[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
    (a.out / "export_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
