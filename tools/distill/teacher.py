"""GPU teacher: ARDY's LLM2Vec with the Llama layers run in two halves so it fits in 12 GB.
   python teacher.py sentences.txt out.npy   (float32 [N,4096], row order = file order)"""
import sys, time, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bake_prompts
from ardy.model.llm2vec.llm2vec import LLM2Vec
TOK = bake_prompts.Tokenizer(str(ROOT / "models/text_encoder/tokenizer.bin"))
DT = torch.bfloat16
TE = str(ROOT / "build/text_encoders")

def load():
    m = LLM2Vec.from_pretrained(TE + "/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        TE + "/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised", merge_peft=True, torch_dtype=DT)
    m = m.model.eval()
    for p in m.parameters(): p.requires_grad = False
    return m

@torch.no_grad()
def encode(m, sents, chunk=6000, bs=96, dev="cuda:0", log=None):
    enc = [TOK.encode(s) for s in sents]
    order = sorted(range(len(sents)), key=lambda i: len(enc[i][0]))
    out = np.zeros((len(sents), 4096), np.float32)
    half = len(m.layers) // 2
    m.embed_tokens.to(dev); m.norm.to(dev); m.rotary_emb.to(dev)
    t0 = time.time()
    for c0 in range(0, len(order), chunk):
        idx = order[c0:c0 + chunk]
        # batches of equal length: no padding, so no attention mask is needed
        batches, cur = [], []
        for i in idx:
            if cur and (len(enc[i][0]) != len(enc[cur[0]][0]) or len(cur) >= bs): batches.append(cur); cur = []
            cur.append(i)
        if cur: batches.append(cur)
        hs = []
        for part in (0, 1):
            layers = m.layers[:half] if part == 0 else m.layers[half:]
            layers.to(dev)
            for bi, b in enumerate(batches):
                L = len(enc[b[0]][0])
                if part == 0:
                    ids = torch.tensor([enc[i][0] for i in b], device=dev)
                    h = m.embed_tokens(ids)
                else: h = hs[bi]
                pos = torch.arange(L, device=dev)[None]
                pe = m.rotary_emb(h, pos)
                mask = torch.zeros(1, 1, L, L, device=dev, dtype=h.dtype)
                for lyr in layers:
                    r = lyr(h, attention_mask=mask, position_ids=pos, position_embeddings=pe)
                    h = r[0] if isinstance(r, tuple) else r
                if part == 0: hs.append(h)
                else:
                    h = m.norm(h)
                    pm = torch.tensor([enc[i][1] for i in b], device=dev, dtype=torch.float32)
                    # ARDY: mean of the pooled positions, in the model's dtype, then float32
                    n = int(pm[0].sum().item())
                    e = h[:, -n:].mean(1).float()
                    out[b] = e.cpu().numpy()
            layers.to("cpu"); torch.cuda.empty_cache()
        if log: print(f"{min(c0 + chunk, len(order))}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    return out

if __name__ == "__main__":
    # teacher.py out_dir name [name ...]: reads out_dir/<name>.txt, writes out_dir/<name>.f16.npy
    out = Path(sys.argv[1])
    m = load()
    for name in sys.argv[2:]:
        sents = [l for l in (out / f"{name}.txt").read_text().splitlines() if l.strip()]
        e = encode(m, sents, log=True)
        assert np.isfinite(e).all()
        np.save(out / f"{name}.f16.npy", e.astype(np.float16))
        print("wrote", name, e.shape, flush=True)
