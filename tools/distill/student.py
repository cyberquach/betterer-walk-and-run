"""The small text encoder distilled from ARDY's LLM2Vec: the model, and how it is trained.

    python tools/distill/student.py train build/distill --out build/distill/run1 [--epochs 40 ...]
    python tools/distill/student.py eval  build/distill --out build/distill/run1
    python tools/distill/student.py embed build/distill --out build/distill/run1   # <split>.student.npy

It takes exactly what the big encoder takes -- Llama token ids with LLM2Vec's framing, and the pool
mask -- and gives the same 4096 values, so nothing downstream changes.  Only the part of those 4096
values that ARDY reads is trained for: its denoiser sees the vector through two linear layers
(`embed_text` of the root and body models, 4096 -> 1024 each), so the loss is taken after them.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_POSITIONS = 160


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, bias):  # x [B,L,d]; bias [B,1,1,L] added to the attention scores, or None
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(d // self.heads))
        if bias is not None:
            s = s + bias
        a = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.o(a)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Student(nn.Module):
    """ids (rows of the kept vocabulary) + pool mask -> [B, 4096]."""

    def __init__(self, rows, table_dim, emb=256, d=256, layers=6, heads=4, ff=1024, rank=512, out=4096, hidden=0):
        super().__init__()
        self.cfg = dict(rows=rows, table_dim=table_dim, emb=emb, d=d, layers=layers, heads=heads, ff=ff, rank=rank, out=out, hidden=hidden)
        # While training, a token's vector is a learned function of Llama's own embedding of it (plus
        # a free correction for the tokens seen often), so that a word never trained on still lands
        # near the words it resembles.  `bake` folds all of that into one table.
        if not table_dim:
            self.project = None
        elif hidden:
            self.project = nn.Sequential(nn.Linear(table_dim, hidden), nn.GELU(), nn.Linear(hidden, emb))
        else:
            self.project = nn.Linear(table_dim, emb, bias=False)
        self.delta = nn.Embedding(rows, emb)
        nn.init.zeros_(self.delta.weight) if table_dim else nn.init.normal_(self.delta.weight, std=0.5)
        self.table = None  # [rows, emb] once baked
        self.en = nn.LayerNorm(emb)
        self.up = nn.Linear(emb, d)
        self.pos = nn.Embedding(MAX_POSITIONS, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.h1, self.h2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, rank)
        self.outl = nn.Linear(rank, out)

    def token_vectors(self, ids, llama=None, drop=0.0, delta_drop=0.0):
        if self.table is not None:
            return F.embedding(ids, self.table)
        e = self.delta(ids)
        if self.project is not None:
            if self.training and delta_drop > 0:  # some tokens go without their correction, as an unseen word would
                e = e * (torch.rand(ids.shape, device=ids.device) >= delta_drop)[..., None]
            e = e + self.project(F.dropout(F.embedding(ids, llama).float(), drop, self.training))
        return e

    def forward(self, ids, pool, llama=None, pad=None, drop=0.0, delta_drop=0.0):
        x = self.up(self.en(self.token_vectors(ids, llama, drop, delta_drop)))
        L = ids.shape[1]
        x = x + self.pos(torch.arange(L, device=ids.device).clamp(max=MAX_POSITIONS - 1))[None]
        bias = None if pad is None else (pad[:, None, None, :].to(x.dtype) - 1.0) * 1e4
        for b in self.blocks:
            x = b(x, bias)
        x = self.norm(x)
        pooled = (x * pool[..., None]).sum(1) / pool.sum(1, keepdim=True).clamp(min=1.0)
        return self.outl(self.h2(F.gelu(self.h1(pooled))))

    @torch.no_grad()
    def bake(self, llama):
        t = self.delta.weight.float()
        if self.project is not None:
            t = t + self.project(llama.float())
        self.table = t


def load_split(root: Path, name: str, remap: torch.Tensor, dev, everything: bool = False):
    z = np.load(root / f"{name}.ids.npz")
    ids = remap[torch.from_numpy(z["ids"].astype(np.int64))]
    pad = torch.arange(z["ids"].shape[1])[None] < torch.from_numpy(z["n"].astype(np.int64))[:, None]
    emb = torch.from_numpy(np.load(root / f"{name}.f16.npy"))
    mask = torch.from_numpy(z["mask"])
    if not everything and (root / f"{name}.keep.npy").exists():  # tools/distill/holdout.py: sentences with a held-out word in them
        keep = torch.from_numpy(np.load(root / f"{name}.keep.npy"))
        ids, mask, pad, emb = ids[keep], mask[keep], pad[keep], emb[keep]
    return ids.to(dev), mask.to(dev), pad.to(dev), emb.to(dev)


def make_remap(root: Path):
    v = np.load(root / "vocab.npz")
    keep, n, unk = v["keep"], int(v["vocab"]), int(v["unknown"])
    remap = len(keep) + (np.arange(n) % unk)
    remap[keep] = np.arange(len(keep))
    return torch.from_numpy(remap.astype(np.int64)), len(keep), unk


def load_w(root: Path, dev):
    W = np.load(root / "probe" / "W.npz")
    return torch.from_numpy(np.concatenate([W["root_model"], W["body_model"]], 1)).float().to(dev)  # [4096, 2048]


@torch.no_grad()
def evaluate(model, split, llama, Wc, mu, bs=1024):
    ids, mask, pad, emb = split
    model.eval()
    out = torch.cat([model(ids[i:i + bs], mask[i:i + bs], llama, pad[i:i + bs]).float() for i in range(0, len(ids), bs)]) + mu
    t = emb.float()
    dz, tz = (out - t) @ Wc, (t - mu) @ Wc
    per = 1 - (dz ** 2).sum(1) / (tz ** 2).sum(1)
    cos = F.cosine_similarity((out - mu) @ Wc, tz, dim=1)
    return dict(r2=float(1 - (dz ** 2).sum() / (tz ** 2).sum()), r2_median=float(per.median()), r2_p10=float(per.quantile(0.1)),
                cos_mean=float(cos.mean()), cos_p10=float(cos.quantile(0.1)),
                raw_r2=float(1 - ((out - t) ** 2).sum() / ((t - mu) ** 2).sum())), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "embed"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--no-llama", action="store_true", help="free token embeddings, not a projection of Llama's")
    ap.add_argument("--no-delta", action="store_true", help="token vectors are the projection only")
    ap.add_argument("--token-drop", type=float, default=0.1)
    ap.add_argument("--delta-drop", type=float, default=0.0, help="share of tokens trained without their own correction")
    ap.add_argument("--project-hidden", type=int, default=0, help="hidden width of the projection of Llama's embeddings (0 = linear)")
    ap.add_argument("--raw-weight", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train", default="train", help="training splits, comma separated; name*3 counts a split three times")
    ap.add_argument("--init", type=Path, help="a run folder to carry on from (use a small --lr and few --epochs)")
    ap.add_argument("--all-words", action="store_true", help="train on the sentences with held-out words too: the model to ship")
    a = ap.parse_args()
    dev = "cuda:0"
    torch.manual_seed(0)
    remap, kept, unk = make_remap(a.root)
    Wc = load_w(a.root, dev)
    llama = None
    if not a.no_llama:
        t = torch.from_numpy(np.load(a.root / "llama_table.f16.npy"))
        llama = torch.cat([t, torch.zeros(unk, t.shape[1], dtype=t.dtype)]).to(dev)
    held = {n: load_split(a.root, n, remap, dev) for n in ("heldout_sentences", "heldout_words", "heldout_dict", "probes", "catwalk_test", "wide_test")
            if (a.root / f"{n}.f16.npy").exists()}
    a.out.mkdir(parents=True, exist_ok=True)

    if a.mode in ("eval", "embed"):
        ck = torch.load(a.out / "student.pt", map_location=dev)
        model = Student(**ck["cfg"]).to(dev)
        model.load_state_dict(ck["state"])
        mu = ck["mu"].to(dev)
        if a.mode == "embed":  # the student's embeddings of every held-out split, for probe_motion.py
            for n, s in held.items():
                np.save(a.out / f"{n}.student.npy", evaluate(model, s, llama, Wc, mu)[1].cpu().numpy())
            return
        for n, s in held.items():
            print(n, json.dumps({k: round(v, 4) for k, v in evaluate(model, s, llama, Wc, mu)[0].items()}))
        return

    parts = [load_split(a.root, n.split("*")[0], remap, "cpu", a.all_words) for n in a.train.split(",")
             for _ in range(int(n.split("*")[1]) if "*" in n else 1)]
    width = max(p[0].shape[1] for p in parts)
    widen = lambda t: F.pad(t, (0, width - t.shape[1]))
    ids, mask, pad, emb = (torch.cat([widen(p[k]) if k < 3 else p[k] for p in parts]).to(dev) for k in range(4))
    del parts
    if a.limit:
        ids, mask, pad, emb = ids[:a.limit], mask[:a.limit], pad[:a.limit], emb[:a.limit]
    N = len(ids)
    mu = emb[:50000].float().mean(0)
    zvar = float((((emb[:20000].float() - mu) @ Wc) ** 2).mean())
    rvar = float(((emb[:20000].float() - mu) ** 2).mean())
    model = Student(kept + unk, 0 if a.no_llama else llama.shape[1], a.emb, a.d, a.layers, a.heads, a.ff, a.rank, hidden=a.project_hidden).to(dev)
    if a.init:  # carry on from a trained student: its weights and its mean
        ck = torch.load(a.init / "student.pt", map_location=dev)
        model.load_state_dict(ck["state"])
        mu = ck["mu"].to(dev)
    if a.no_delta:
        model.delta.weight.requires_grad_(False)
    print("parameters", sum(p.numel() for p in model.parameters()), "sentences", N, flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and p.requires_grad and not n.startswith("delta")]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1 and p.requires_grad]
    groups = [dict(params=decay, weight_decay=0.01), dict(params=rest, weight_decay=0.0)]
    if not a.no_delta:
        groups.append(dict(params=[model.delta.weight], weight_decay=0.0))
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.98))
    steps = a.epochs * (N // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    lengths = pad.sum(1)
    step, t0, log = 0, time.time(), []
    for ep in range(a.epochs):
        model.train()
        # batches of similar length, in random order
        order = torch.argsort(lengths + torch.rand(N, device=dev) * 3)
        batches = order[: (N // a.bs) * a.bs].view(-1, a.bs)[torch.randperm(N // a.bs, device=dev)]
        tot = 0.0
        for b in batches:
            L = int(lengths[b].max())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids[b, :L], mask[b, :L], llama, pad[b, :L], a.token_drop, a.delta_drop)
            diff = out.float() + mu - emb[b].float()
            loss = ((diff @ Wc) ** 2).mean() / zvar + a.raw_weight * (diff ** 2).mean() / rvar
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tot += float(loss.detach())
        row = dict(epoch=ep + 1, loss=tot / len(batches), seconds=round(time.time() - t0))
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs or ep < 2:
            for n, s in held.items():
                row[n] = round(evaluate(model, s, llama, Wc, mu)[0]["r2"], 4)
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save(dict(cfg=model.cfg, state=model.state_dict(), mu=mu.cpu(), args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}), a.out / "student.pt")
    final = {n: evaluate(model, s, llama, Wc, mu)[0] for n, s in held.items()}
    (a.out / "report.json").write_text(json.dumps(dict(log=log, final=final, parameters=sum(p.numel() for p in model.parameters())), indent=1))
    for n, r in final.items():
        print(n, json.dumps({k: round(v, 4) for k, v in r.items()}))


if __name__ == "__main__":
    main()
