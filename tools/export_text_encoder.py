#!/usr/bin/env python3
"""Export ARDY's text encoder (LLM2Vec on Llama-3-8B-Instruct) for the plugin.

    python tools/export_text_encoder.py <TEXT_ENCODERS_DIR> models/text_encoder \\
        --ardy-dir ../ardy --reference .../ardy_text.bin

Writes into the output directory:
    llm2vec.onnx (+ llm2vec.onnx.data)  input_ids int64 [1, L], pool_mask float32 [1, L] -> embedding [1, 4096]
    tokenizer.bin                       vocabulary, merges and framing for the C++ tokenizer
    tokenizer_tests.json                prompts with the ids/mask of the real pipeline (+ some embeddings)
    export_report.json                  the numbers behind the choice of variant

Run it with ARDY's Python (torch, transformers, safetensors) plus `onnx` and `onnxruntime`.

What ARDY does to a prompt (ardy/model/llm2vec), and so what this reproduces:
  * text   = "<|start_header_id|>user<|end_header_id|>\\n\\n" + prompt.rstrip() + "<|eot_id|>", with BOS in
             front.  Prompts longer than 400 tokens are first cut down word by word.
  * model  = Llama-3-8B-Instruct with the MNTP LoRA and the supervised LoRA added to its weights, run
             with every token attending to every other token (no causal mask), final RMSNorm included.
  * output = the plain mean of the last hidden states over the prompt's tokens and <|eot_id|>.
             No normalisation.

The graph is assembled directly from the weight files rather than traced: one tensor is in memory at a
time, so the export needs a few GB of RAM whatever the size of the model.  Linear layers are stored
block-quantised and executed by com.microsoft.MatMulNBits; the embedding table is stored as float16.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake_prompts  # noqa: E402  (the reference tokenizer; checked against the real one below)

BASE_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
MODEL_NAME = "llm2vec.onnx"
LINEARS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)  # fmt: skip
# name -> bits per weight of the linear layers (0 = float32, kept for checking the graph itself)
VARIANTS = {"q4": 4, "q8": 8, "fp32": 0}


# ------------------------------------------------------------------------------------------------
# Weights
# ------------------------------------------------------------------------------------------------
class Weights:
    """Lazy access to the base model's tensors with both LoRA adapters added in."""

    def __init__(self, text_encoders_dir: Path):
        from safetensors import safe_open

        self.base_dir = text_encoders_dir / BASE_REPO
        self.config = json.loads((self.base_dir / "config.json").read_text())
        shards = sorted(p for p in self.base_dir.glob("*.safetensors") if p.name != "adapter_model.safetensors")
        if not shards:
            raise SystemExit(f"no base weight shards (*.safetensors) in {self.base_dir}")
        self._where = {}
        for shard in shards:
            handle = safe_open(str(shard), framework="pt")
            for key in handle.keys():
                # Llama checkpoints are saved from LlamaForCausalLM, whose encoder lives under "model."
                self._where[key.removeprefix("model.")] = (handle, key)

        # ARDY loads the MNTP repo as the base model (its LoRA is merged in) and applies the supervised
        # LoRA on top.  A LoRA is additive, so both simply add to the base weight.
        self._adapters = [self._adapter(self.base_dir), self._adapter(text_encoders_dir / SUPERVISED_REPO)]

    @staticmethod
    def _adapter(directory: Path):
        from safetensors import safe_open

        cfg = json.loads((directory / "adapter_config.json").read_text())
        if cfg.get("peft_type") != "LORA" or cfg.get("fan_in_fan_out") or cfg.get("use_dora"):
            raise SystemExit(f"{directory}: only plain LoRA adapters are handled")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("bias", "none") != "none":
            raise SystemExit(f"{directory}: per-module ranks/alphas and LoRA biases are not handled")
        rank = cfg["r"]
        scale = cfg["lora_alpha"] / (rank**0.5 if cfg.get("use_rslora") else rank)
        handle = safe_open(str(directory / "adapter_model.safetensors"), framework="pt")
        factors = {}
        for key in handle.keys():
            # e.g. base_model.model.layers.3.self_attn.q_proj.lora_A.weight
            stem = key[key.index("layers.") :] if "layers." in key else key
            for tag in ("lora_A", "lora_B"):
                if f".{tag}." in stem:
                    factors.setdefault(stem.split(f".{tag}.")[0], {})[tag] = key
        if not factors:
            raise SystemExit(f"{directory}: adapter has no LoRA factors")
        return SimpleNamespace(handle=handle, factors=factors, scale=scale, used=set())

    def get(self, name: str):
        """A base tensor as float32."""
        import torch

        handle, key = self._where[name]
        return handle.get_tensor(key).to(torch.float32)

    def linear(self, layer: int, module: str):
        """Merged weight [out, in] of one Linear."""
        import torch

        stem = f"layers.{layer}.{module}"
        weight = self.get(f"{stem}.weight")
        for adapter in self._adapters:
            pair = adapter.factors.get(stem)
            if pair is None:
                continue
            a = adapter.handle.get_tensor(pair["lora_A"]).to(torch.float32)
            b = adapter.handle.get_tensor(pair["lora_B"]).to(torch.float32)
            weight += adapter.scale * (b @ a)
            adapter.used.add(stem)
        return weight

    def check_adapters_used(self):
        for adapter in self._adapters:
            unused = set(adapter.factors) - adapter.used
            if unused:
                raise SystemExit(f"adapter modules that matched no layer: {sorted(unused)[:5]}")


# ------------------------------------------------------------------------------------------------
# Quantisation for com.microsoft.MatMulNBits
# ------------------------------------------------------------------------------------------------
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def quantize_blocks(weight, bits: int, block: int, search_clip: bool = True):
    """Asymmetric round-to-nearest over blocks of `block` input weights per output row.

    Returns (packed uint8 [N, blocks, block*bits/8], scales float32 [N*blocks], zero points uint8),
    such that weight[n, k] ~= (q - zero_point) * scale.  With `search_clip`, each block's range is
    shrunk by whichever ratio in CLIP_RATIOS gives the smallest squared error: trading the largest
    weights for finer steps is worth a good deal at 4 bits.
    """
    import torch

    n, k = weight.shape
    blocks = -(-k // block)
    w = torch.zeros(n, blocks * block, dtype=torch.float32)
    w[:, :k] = weight
    w = w.view(n, blocks, block)
    levels = (1 << bits) - 1
    lo0 = w.amin(dim=2, keepdim=True).clamp(max=0.0)
    hi0 = w.amax(dim=2, keepdim=True).clamp(min=0.0)

    best = None
    for ratio in CLIP_RATIOS if search_clip else (1.0,):
        lo, hi = lo0 * ratio, hi0 * ratio
        scale = (hi - lo) / levels
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        zero = torch.round(-lo / scale).clamp(0, levels)
        q = torch.round(w / scale + zero).clamp(0, levels)
        err = ((q - zero) * scale - w).square().sum(dim=2, keepdim=True)
        if best is None:
            best = [err, q, scale, zero]
        else:
            better = err < best[0]
            best = [torch.where(better, new, old) for new, old in zip((err, q, scale, zero), best)]
    _, q, scale, zero = best

    q = q.to(torch.uint8)
    zero = zero.to(torch.uint8).view(n, blocks)
    if bits == 4:
        # two values per byte, the earlier one in the low nibble; zero points are packed per row
        q = q[:, :, 0::2] | (q[:, :, 1::2] << 4)
        if blocks % 2:
            zero = torch.cat([zero, torch.zeros(n, 1, dtype=torch.uint8)], dim=1)
        zero = zero[:, 0::2] | (zero[:, 1::2] << 4)
    elif bits != 8:
        raise ValueError("bits must be 4 or 8")
    return q.contiguous().numpy(), scale.reshape(-1).contiguous().numpy(), zero.reshape(-1).contiguous().numpy()


# ------------------------------------------------------------------------------------------------
# Graph
# ------------------------------------------------------------------------------------------------
class GraphWriter:
    """Collects nodes and streams large initializers straight into the external data file."""

    def __init__(self, data_path: Path):
        self.nodes, self.initializers = [], []
        self.data_path = data_path
        self._data = open(data_path, "wb")
        self._n = 0

    def tmp(self, hint: str) -> str:
        self._n += 1
        return f"{hint}_{self._n}"

    def const(self, name: str, array: np.ndarray) -> str:
        from onnx import TensorProto, numpy_helper

        array = np.ascontiguousarray(array)
        if array.nbytes < 4096:
            self.initializers.append(numpy_helper.from_array(array, name))
            return name
        pad = -self._data.tell() % 64
        self._data.write(b"\0" * pad)
        tensor = TensorProto(name=name, dims=array.shape, data_location=TensorProto.EXTERNAL)
        tensor.data_type = numpy_helper.from_array(np.zeros(1, array.dtype)).data_type
        for key, value in (
            ("location", self.data_path.name),
            ("offset", self._data.tell()),
            ("length", array.nbytes),
        ):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, str(value)
        self._data.write(array.tobytes())
        self.initializers.append(tensor)
        return name

    def node(self, op: str, inputs, hint: str | None = None, outputs=None, domain: str = "", **attrs):
        from onnx import helper

        outputs = outputs or [self.tmp(hint or op.lower())]
        self.nodes.append(helper.make_node(op, list(inputs), outputs, domain=domain, **attrs))
        return outputs[0] if len(outputs) == 1 else outputs

    def close(self):
        self._data.close()


def build_graph(weights: Weights, out_path: Path, bits: int, block: int, accuracy_level: int, log=print):
    """Write the encoder as ONNX to `out_path`, with its tensors in `<out_path>.data`."""
    import onnx
    from onnx import TensorProto, helper

    cfg = weights.config
    dim, heads, kv_heads = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim, group = dim // heads, heads // kv_heads
    eps = float(cfg["rms_norm_eps"])
    g = GraphWriter(out_path.with_name(out_path.name + ".data"))

    i64 = lambda name, values: g.const(name, np.asarray(values, np.int64))  # noqa: E731
    f32 = lambda name, values: g.const(name, np.asarray(values, np.float32))  # noqa: E731
    axis_last, axis_seq = i64("axis_last", [-1]), i64("axis_seq", [1])
    eps_c = f32("eps", eps)

    def rms_norm(x, weight_name, tag):
        # x * rsqrt(mean(x^2) + eps) * weight
        ms = g.node("ReduceMean", [g.node("Mul", [x, x]), axis_last], keepdims=1)
        normed = g.node("Div", [x, g.node("Sqrt", [g.node("Add", [ms, eps_c])])])
        return g.node("Mul", [normed, f32(f"{tag}.weight", weights.get(weight_name).numpy())], hint=tag)

    def linear(x, layer, module):
        w = weights.linear(layer, module)  # [out, in]
        tag = f"l{layer}.{module.split('.')[-1]}"
        if bits == 0:
            return g.node("MatMul", [x, f32(f"{tag}.w", w.t().contiguous().numpy())], hint=tag)
        packed, scales, zeros = quantize_blocks(w, bits, block)
        return g.node(
            "MatMulNBits",
            [x, g.const(f"{tag}.q", packed), g.const(f"{tag}.scale", scales), g.const(f"{tag}.zero", zeros)],
            hint=tag, domain="com.microsoft",
            K=w.shape[1], N=w.shape[0], bits=bits, block_size=block, accuracy_level=accuracy_level,
        )  # fmt: skip

    # Token embeddings: float16 on disk, widened after the lookup so only L rows are ever converted.
    table = g.const("embed_tokens", weights.get("embed_tokens.weight").numpy().astype(np.float16))
    h = g.node("Cast", [g.node("Gather", [table, "input_ids"], axis=0)], to=TensorProto.FLOAT, hint="h")

    # Rotary position embedding, as transformers builds it: angle[p, j] = p * theta^(-2j/head_dim),
    # repeated twice along the last axis.
    length = g.node("Squeeze", [g.node("Slice", [g.node("Shape", ["input_ids"]), i64("one", [1]), i64("two", [2])])])
    positions = g.node("Range", [f32("f_zero", 0.0), g.node("Cast", [length], to=TensorProto.FLOAT), f32("f_one", 1.0)])
    inv_freq = 1.0 / (float(cfg["rope_theta"]) ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    angles = g.node("Mul", [g.node("Unsqueeze", [positions, axis_seq]), f32("inv_freq", inv_freq[None, :])])
    angles = g.node("Concat", [angles, angles], axis=-1)  # [L, head_dim]
    cos, sin = g.node("Cos", [angles]), g.node("Sin", [angles])
    half = i64("half", [head_dim // 2, head_dim // 2])

    def rotate(x):
        a, b = g.node("Split", [x, half], outputs=[g.tmp("x1"), g.tmp("x2")], axis=-1)
        turned = g.node("Concat", [g.node("Neg", [b]), a], axis=-1)
        return g.node("Add", [g.node("Mul", [x, cos]), g.node("Mul", [turned, sin])])

    # Grouped-query attention without tiling keys and values: queries are laid out as
    # [1, kv_heads, group, L, head_dim] and keys/values as [1, kv_heads, 1, L, head_dim], and MatMul
    # broadcasts the group axis.  Query head h uses key head h // group, as in transformers.
    q_shape, kv_shape = i64("q_shape", [1, -1, kv_heads, group, head_dim]), i64("kv_shape", [1, -1, kv_heads, 1, head_dim])
    merged_shape = i64("merged_shape", [1, -1, dim])
    q_scale = f32("q_scale", head_dim**-0.5)

    def split_heads(x, shape):
        return g.node("Transpose", [g.node("Reshape", [x, shape])], perm=[0, 2, 3, 1, 4])

    layers = cfg["num_hidden_layers"]
    for layer in range(layers):
        started = time.time()
        x = rms_norm(h, f"layers.{layer}.input_layernorm.weight", f"l{layer}.norm1")
        q = rotate(split_heads(linear(x, layer, "self_attn.q_proj"), q_shape))
        k = rotate(split_heads(linear(x, layer, "self_attn.k_proj"), kv_shape))
        v = split_heads(linear(x, layer, "self_attn.v_proj"), kv_shape)
        scores = g.node("MatMul", [g.node("Mul", [q, q_scale]), g.node("Transpose", [k], perm=[0, 1, 2, 4, 3])])
        # No mask at all: LLM2Vec's encoder is bidirectional and one unpadded prompt has nothing to hide.
        context = g.node("MatMul", [g.node("Softmax", [scores], axis=-1), v])
        context = g.node("Reshape", [g.node("Transpose", [context], perm=[0, 3, 1, 2, 4]), merged_shape])
        h = g.node("Add", [h, linear(context, layer, "self_attn.o_proj")])

        x = rms_norm(h, f"layers.{layer}.post_attention_layernorm.weight", f"l{layer}.norm2")
        gate = linear(x, layer, "mlp.gate_proj")
        gate = g.node("Mul", [gate, g.node("Sigmoid", [gate])])  # SiLU
        mlp = linear(g.node("Mul", [gate, linear(x, layer, "mlp.up_proj")]), layer, "mlp.down_proj")
        h = g.node("Add", [h, mlp], hint=f"l{layer}.out")
        log(f"  layer {layer + 1}/{layers}  {time.time() - started:.1f}s")

    h = rms_norm(h, "norm.weight", "final_norm")
    weights.check_adapters_used()

    # Mean over the positions pool_mask selects.
    picked = g.node("Mul", [h, g.node("Unsqueeze", ["pool_mask", axis_last])])
    total = g.node("ReduceSum", [picked, axis_seq], keepdims=0)
    count = g.node("ReduceSum", ["pool_mask", axis_seq], keepdims=1)
    g.node("Div", [total, count], outputs=["embedding"])
    g.close()

    graph = helper.make_graph(
        g.nodes,
        "llm2vec",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "L"]),
            helper.make_tensor_value_info("pool_mask", TensorProto.FLOAT, [1, "L"]),
        ],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, dim])],
        initializer=g.initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)],
        producer_name="skyrim-motion-bricks/export_text_encoder",
    )
    model.ir_version = 8
    for key, value in (("bits", bits), ("block_size", block), ("source", BASE_REPO + " + " + SUPERVISED_REPO)):
        entry = model.metadata_props.add()
        entry.key, entry.value = key, str(value)
    onnx.save(model, str(out_path))


# ------------------------------------------------------------------------------------------------
# Tokenizer data
# ------------------------------------------------------------------------------------------------
def load_pipeline(text_encoders_dir: Path, ardy_dir: Path):
    """ARDY's own LLM2Vec object with everything but the weights: its tokenizer, template and limits.

    Mirrors `LLM2Vec.from_pretrained`, so the ids this script records are produced by the very code
    ARDY runs, not by a description of it.
    """
    sys.path.insert(0, str(ardy_dir))
    from transformers import AutoTokenizer

    from ardy.model.llm2vec.llm2vec import LLM2Vec

    base = text_encoders_dir / BASE_REPO
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    settings = {}
    settings_file = text_encoders_dir / SUPERVISED_REPO / "llm2vec_config.json"
    if settings_file.exists():
        settings = json.loads(settings_file.read_text())
    name = json.loads((base / "config.json").read_text())["_name_or_path"]
    stand_in = SimpleNamespace(config=SimpleNamespace(_name_or_path=name))
    pipeline = LLM2Vec(model=stand_in, tokenizer=tokenizer, **settings)
    if pipeline.pooling_mode != "mean" or not pipeline.skip_instruction:
        raise SystemExit("this export assumes mean pooling with skip_instruction, as ARDY's preset uses")
    return pipeline


def pipeline_encode(pipeline, prompt: str):
    """(input_ids, pool_mask) for one prompt, by the same calls `LLM2Vec.encode` makes."""
    text = pipeline._convert_to_str("", prompt)
    features = pipeline.tokenize([pipeline.prepare_for_tokenization(text)])
    return features["input_ids"][0].tolist(), [float(x) for x in features["embed_mask"][0].tolist()]


def _ranges(codepoints):
    out = []
    for cp in codepoints:
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def character_classes(pre_tokenizer):
    """\\p{L}, \\p{N} and \\s as the tokenizer's own regex engine sees them.

    Each code point is classified by how the real pre-tokenizer splits a probe string around it, so the
    tables cannot disagree with the engine over a Unicode version.
    """
    pieces = lambda s: len(pre_tokenizer.pre_tokenize_str(s))  # noqa: E731
    letters, numbers, space = [], [], []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        if pieces("a" + c + "a") == 1:  # stays inside a run of letters
            letters.append(cp)
        elif pieces("1" + c + "1") == 1:  # stays inside a run of digits
            numbers.append(cp)
        elif pieces("." + c + ".") != 1:  # breaks a run of punctuation
            space.append(cp)
    strip = [cp for cp in range(0x110000) if chr(cp).isspace()]
    return [_ranges(x) for x in (letters, numbers, space, strip)]


def write_tokenizer_bin(pipeline, text_encoders_dir: Path, out_path: Path):
    spec = json.loads((text_encoders_dir / BASE_REPO / "tokenizer.json").read_text(encoding="utf-8"))
    model = spec["model"]
    if model["type"] != "BPE" or spec.get("normalizer") or model.get("ignore_merges"):
        raise SystemExit("tokenizer.json is not the plain byte-level BPE this format describes")
    split, byte_level = spec["pre_tokenizer"]["pretokenizers"]
    if split["type"] != "Split" or byte_level["type"] != "ByteLevel" or byte_level["add_prefix_space"]:
        raise SystemExit("unexpected pre-tokenizer in tokenizer.json")

    # Undo the ByteLevel mapping: every character of a vocabulary string stands for one byte.
    # (GPT-2's table: printable bytes stand for themselves, the rest are moved to U+0100 upwards.)
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    to_byte = {chr(b): b for b in printable}
    for b in range(256):
        if b not in printable:
            to_byte[chr(256 + len(to_byte) - len(printable))] = b
    probe = bytes(range(256)).decode("latin-1")
    seen = pipeline.tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(probe)
    mapped = "".join(piece for piece, _ in seen)
    recovered = bytes(to_byte[c] for c in mapped)
    if recovered != probe.encode("utf-8"):
        raise SystemExit("could not reconstruct the ByteLevel byte mapping")

    vocab = [None] * (len(model["vocab"]) + len(spec["added_tokens"]))
    for token, idx in model["vocab"].items():
        vocab[idx] = bytes(to_byte[c] for c in token)
    first_added = min(t["id"] for t in spec["added_tokens"])
    for t in spec["added_tokens"]:
        if not (t["content"].startswith("<|") and t["content"].endswith("|>")) or t["normalized"]:
            raise SystemExit(f"added token {t['content']!r} does not fit the <|...|> scheme")
        vocab[t["id"]] = t["content"].encode("utf-8")
    if any(v is None for v in vocab) or first_added != len(model["vocab"]):
        raise SystemExit("vocabulary ids are not contiguous")

    merges = []
    for merge in model["merges"]:
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        merges.append((model["vocab"][left], model["vocab"][right], model["vocab"][left + right]))

    # The framing, read off the pipeline itself rather than assumed.
    glue = "\n\n"
    probe_ids, probe_mask = pipeline_encode(pipeline, "x")
    own = pipeline.tokenizer("x", add_special_tokens=False)["input_ids"]
    at = len(probe_ids) - 1 - len(own)
    prefix, suffix = probe_ids[:at], probe_ids[at + len(own) :]
    if probe_ids[at : at + len(own)] != own or len(suffix) != 1:
        raise SystemExit("could not locate the prompt inside the framed token sequence")
    glue_ids = pipeline.tokenizer(glue, add_special_tokens=False)["input_ids"]
    fixed = len(prefix) - len(glue_ids)
    if fixed < 0 or prefix[fixed:] != glue_ids:
        raise SystemExit("prefix does not end in BPE(glue)")
    pool_prefix, pool_suffix = int(probe_mask[0]), int(probe_mask[-1])
    if any(m != pool_prefix for m in probe_mask[:at]) or pipeline_encode(pipeline, " x \t")[0] != prefix + pipeline.tokenizer(" x", add_special_tokens=False)["input_ids"] + suffix:
        raise SystemExit("framing differs from what tokenizer.bin can express")

    classes = character_classes(pipeline.tokenizer.backend_tokenizer.pre_tokenizer)

    with open(out_path, "wb") as f:
        u32 = lambda *v: f.write(struct.pack(f"<{len(v)}I", *v))  # noqa: E731

        def blob(b):
            f.write(struct.pack("<H", len(b)) + b)

        f.write(bake_prompts.MAGIC)
        u32(len(vocab))
        for token in vocab:
            blob(token)
        u32(len(merges))
        for merge in merges:
            u32(*merge)
        u32(len(prefix), *prefix)
        u32(len(suffix), *suffix)
        u32(pool_prefix, pool_suffix, pipeline.doc_max_length)
        # extension
        u32(1)  # flags: strip trailing whitespace only
        u32(pipeline.max_length)
        u32(first_added)
        u32(fixed)
        blob(glue.encode("utf-8"))
        for table in classes:
            u32(len(table))
            for first, last in table:
                u32(first, last)
    return {
        "prefix": prefix, "suffix": suffix, "pool_prefix": pool_prefix, "pool_suffix": pool_suffix,
        "max_prompt_tokens": pipeline.doc_max_length, "max_length": pipeline.max_length,
        "pre_tokenizer_regex": split["pattern"]["Regex"],
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------
# Test prompts
# ------------------------------------------------------------------------------------------------
def test_prompts(extra):
    """A few hundred motion prompts: a generated bulk plus hand-picked awkward ones."""
    rng = random.Random(20240601)
    who = ["A person", "A man", "A woman", "The guard", "An old man", "A tired traveller", "Someone", "The warrior",
           "A drunk patron", "She", "He", "A child", "The mage", "A hunter", "The blacksmith", "a thief"]
    does = ["walks forward", "jogs in a circle", "runs and stops abruptly", "sits down on a chair", "stands up slowly",
            "jumps over an obstacle", "crouches and sneaks ahead", "waves with the right hand", "turns 90 degrees left",
            "takes 3 steps back", "limps on the left leg", "climbs a ladder", "kneels to pray", "swings a sword twice",
            "draws a bow and shoots", "carries a heavy crate", "stumbles backwards", "dances happily", "bows deeply",
            "picks something up from the ground", "leans against a wall", "side-steps to the right",
            "strafes left while looking around", "warms their hands by a fire", "sweeps the floor", "drinks from a mug",
            "kicks with the left foot", "throws a punch", "shields their eyes from the sun", "walks up a staircase"]
    how = ["", "", " slowly", " quickly", " with a limp", ", looking over their shoulder", " in a zig-zag pattern",
           " while holding a torch", " with heavy, armoured steps", " as if exhausted", " proudly, chest out",
           " and then stops", ", then turns around and walks back", " for 5 seconds", " at a brisk pace",
           " like a zombie", " in a relaxed manner", " — carefully", " (twice)", "; arms crossed"]
    end = [".", ".", ".", "", "!", "...", "?"]
    bulk = set()
    while len(bulk) < 260:
        bulk.add(rng.choice(who) + " " + rng.choice(does) + rng.choice(how) + rng.choice(end))
    special = [
        "run", "Walk.", "WALK FORWARD", "A PERSON WALKS FORWARD, THEN STOPS.", "walk  forward", "walk   forward   slowly",
        "  a person walks forward", " walk", "a person walks forward   ", "walk. ", "\twalk forward\t", "walk\tforward",
        "He can't stop; he won't sit.", "She's tired, they're late and I'm done.", "It's the guard's sword.",
        "We'll run, you'd walk, they've stopped.", "DON'T STOP! I'LL RUN.", "the dogs' owner can’t wait", "'tis a slow walk",
        "rock 'n' roll dancing", "\"Halt!\" he shouts, raising a hand.", "walk (slowly), then: stop.", "walk/run/jump",
        "1 step", "12 steps", "123 steps", "1234 steps", "12345678 steps forward", "turn 180 degrees", "turn 90° left",
        "walk 3.5 metres", "run at 2x speed", "1,000 tiny steps", "take 2-3 steps", "step #4", "50% slower", "a 10m dash",
        "a well-known side-to-side shuffle", "a slow-motion, half-hearted high-five", "tip-toe", "zig-zag — fast",
        "walks forward—then stops", "walks – slowly – forward", "a naïve café waiter strolls by", "déjà vu: he trips again",
        "El señor camina despacio.", "a jalapeño-fuelled sprint", "Zoë's über-fast piroüette", "a 北 facing bow",
        "résumé the patrol", "smile 🙂 and wave", "walk… and stop", "“walk forward,” she said", "a½ step",
        "walk forward.\nThen stop.", "walk\r\nrun", "walk forward .", "walk , stop", "wait...what?!", "hmm... ok.",
        "A person walks forward and then sits", "a", "A", "I", ".", "?!", "'s", "'S", "'", "''", "x'll", "5", "",
        "e.g. walking, i.e. moving", "Mr. Smith walks to St. Mary's", "walk @ dawn & dusk", "a+b=c", "left_foot first",
        "C:\\walk\\cycle", "walk <fast>", "use <|eot_id|> wisely", "[sneaking] {quietly}", "walk;run;jump", "~5 steps",
        "the quick brown fox jumps over the lazy dog", "supercalifragilisticexpialidocious pacing",
        "antidisestablishmentarianism", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "hahahahahaha he laughs", "Mmm-hmm, nodding",
        "A person walks forward with a firm, purposeful armored gait, measured steps and steady shoulders.",
        "A person is idle, shifting their weight from one foot to the other.",
        "walk " * 150 + "stop.",  # under the 400-token limit
        "A person walks forward and waves. " * 70,  # over it: shortened word by word
        "step 1, step 2; " * 200,  # far over the count cap as well
        "tiptoe\t  quietly \n" * 180,
    ]  # fmt: skip
    edge = ["\nwalk forward", " \n walk", "\r\nrun", "\n", "\n\n\nwalk", " \t\n", "   "]
    main = list(dict.fromkeys(special + sorted(bulk) + list(extra)))
    return main, edge


def write_tests(pipeline, tokenizer_bin: Path, out_path: Path, extra, facts):
    reference = bake_prompts.Tokenizer(tokenizer_bin)
    main, edge = test_prompts(extra)
    simple_prefix, suffix = facts["prefix"], facts["suffix"]

    def record(prompt, simple):
        ids, mask = pipeline_encode(pipeline, prompt)
        if (ids, mask) != reference.encode(prompt):
            raise SystemExit(f"bake_prompts.Tokenizer disagrees with the real pipeline on {prompt!r}")
        if simple:
            # the rule the C++ side implements: prefix + BPE(shortened, right-stripped prompt) + suffix
            body = reference.bpe(reference._strip(reference.shorten(prompt), False, True))
            if ids != simple_prefix + body + suffix or mask != [0.0] * len(simple_prefix) + [1.0] * (len(body) + 1):
                raise SystemExit(f"the simple framing rule does not hold for {prompt!r}")
        return {"prompt": prompt, "input_ids": ids, "pool_mask": [int(m) for m in mask]}

    doc = {
        "comment": "input_ids/pool_mask as ARDY's LLM2Vec pipeline produces them. 'tests' all follow "
        "prefix + BPE(prompt with trailing whitespace removed) + suffix; 'edge_cases' start with whitespace "
        "containing a newline, where the newline merges with the template's own \\n\\n. 'embedding', where "
        "present, is the output of the shipped llm2vec.onnx for that entry.",
        **facts,
        "tests": [record(p, True) for p in main],
        "edge_cases": [record(p, False) for p in edge],
    }
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=None, separators=(",", ":")), encoding="utf-8")
    return doc


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def read_reference(bin_path: Path):
    """ardy_text.bin ("ARDYTXT1", u32 count, u32 width, float32 data) and the prompts beside it."""
    raw = bin_path.read_bytes()
    if raw[:8] != b"ARDYTXT1":
        raise SystemExit(f"{bin_path}: not an ARDYTXT1 file")
    count, width = struct.unpack_from("<II", raw, 8)
    vectors = np.frombuffer(raw, "<f4", count * width, 16).reshape(count, width)
    entries = json.loads(bin_path.with_suffix(".json").read_text(encoding="utf-8"))["entries"]
    prompts = [e["prompt"] for e in entries]
    if len(prompts) != count:
        raise SystemExit("ardy_text.json and ardy_text.bin disagree on the number of prompts")
    return prompts, vectors


def measure_main(argv):
    """Child process: load one graph, run the prompts, report time and peak memory as JSON."""
    import resource

    import onnxruntime as ort

    model, tokenizer_bin, prompts_file, threads, out_npy = argv
    tokenizer = bake_prompts.Tokenizer(tokenizer_bin)
    prompts = json.loads(Path(prompts_file).read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    started = time.time()
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    load_s = time.time() - started

    def run(prompt):
        ids, mask = tokenizer.encode(prompt)
        feeds = {"input_ids": np.asarray([ids], np.int64), "pool_mask": np.asarray([mask], np.float32)}
        return session.run(["embedding"], feeds)[0][0]

    run(prompts[0])  # warm-up, not timed
    started = time.time()
    vectors = np.stack([run(p) for p in prompts])
    per_prompt = (time.time() - started) / len(prompts)
    np.save(out_npy, vectors)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # KiB -> GiB
    print(json.dumps({"load_s": load_s, "ms_per_prompt": per_prompt * 1e3, "peak_rss_gb": peak}))


def measure(model: Path, tokenizer_bin: Path, prompts, threads: int, work: Path):
    prompts_file, out_npy = work / "prompts.json", work / "out.npy"
    prompts_file.write_text(json.dumps(prompts), encoding="utf-8")
    cmd = [sys.executable, __file__, "--measure", str(model), str(tokenizer_bin), str(prompts_file), str(threads), str(out_npy)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    stats = json.loads(result.stdout.strip().splitlines()[-1])
    return stats, np.load(out_npy)


def compare(vectors, reference):
    dot = (vectors * reference).sum(1)
    cosine = dot / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(reference, axis=1))
    rel = np.linalg.norm(vectors - reference, axis=1) / np.linalg.norm(reference, axis=1)
    return {
        "cos_min": float(cosine.min()), "cos_mean": float(cosine.mean()),
        "rel_l2_max": float(rel.max()), "rel_l2_mean": float(rel.mean()),
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("text_encoders_dir", type=Path, help=f"directory holding {BASE_REPO} and {SUPERVISED_REPO}")
    ap.add_argument("out_dir", type=Path, help="where the runtime files go (models/text_encoder)")
    ap.add_argument("--ardy-dir", type=Path, default=os.environ.get("ARDY_DIR"), help="ARDY checkout (or $ARDY_DIR)")
    ap.add_argument("--reference", type=Path, help="ardy_text.bin (with ardy_text.json beside it) to score against")
    ap.add_argument("--variants", default="q4,q8", help=f"comma-separated, from {sorted(VARIANTS)}; smallest first")
    ap.add_argument("--min-cosine", type=float, default=0.99, help="ship the first variant whose worst cosine reaches this")
    ap.add_argument("--block-size", type=int, default=32, help="weights per quantisation block (power of two >= 16)")
    ap.add_argument("--accuracy-level", type=int, default=0, help="MatMulNBits accuracy_level (4 = int8 arithmetic)")
    ap.add_argument("--embed-tests", type=int, default=20, help="how many test prompts get an embedding")
    ap.add_argument("--tokenizer-only", action="store_true", help="write tokenizer.bin and the tests, skip the model")
    args = ap.parse_args(argv)
    if args.ardy_dir is None or not (args.ardy_dir / "ardy" / "model" / "llm2vec").is_dir():
        ap.error("--ardy-dir (or $ARDY_DIR) must point at an ARDY checkout")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    reference = read_reference(args.reference) if args.reference else None
    pipeline = load_pipeline(args.text_encoders_dir, args.ardy_dir)
    tokenizer_bin, tests_json = out / "tokenizer.bin", out / "tokenizer_tests.json"
    print("writing tokenizer.bin (classifying every code point takes a minute)")
    facts = write_tokenizer_bin(pipeline, args.text_encoders_dir, tokenizer_bin)
    tests = write_tests(pipeline, tokenizer_bin, tests_json, reference[0] if reference else [], facts)
    print(f"tokenizer.bin and {len(tests['tests'])} + {len(tests['edge_cases'])} test prompts written and cross-checked")
    print("pre-tokeniser regex:", facts["pre_tokenizer_regex"])
    if args.tokenizer_only:
        return 0

    weights = Weights(args.text_encoders_dir)
    work = out / "_export_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    report, shipped = [], None
    try:
        for name in args.variants.split(","):
            bits = VARIANTS[name]
            model = work / name / MODEL_NAME
            model.parent.mkdir()
            print(f"building {name}")
            build_graph(weights, model, bits, args.block_size, args.accuracy_level)
            row = {"variant": name, "bits": bits, "size_gb": sum(p.stat().st_size for p in model.parent.iterdir()) / 2**30}
            if reference:
                for threads in (4, 8):
                    stats, vectors = measure(model, tokenizer_bin, reference[0], threads, work)
                    row[f"ms_per_prompt_{threads}t"] = stats["ms_per_prompt"]
                    row["peak_rss_gb"] = max(row.get("peak_rss_gb", 0.0), stats["peak_rss_gb"])
                    row["load_s"] = stats["load_s"]
                row.update(compare(vectors, reference[1]))
            report.append(row)
            print(json.dumps(row))
        # Ship the first (smallest) variant that is close enough; failing that, the closest one.
        if reference:
            good = [r for r in report if r["cos_min"] >= args.min_cosine]
            shipped = good[0] if good else max(report, key=lambda r: r["cos_min"])
            if not good:
                print(f"WARNING: no variant reaches cosine {args.min_cosine}; shipping the closest, {shipped['variant']}")
        else:
            shipped = report[0]
            print("no --reference given: shipping the first variant unscored")
        for stale in (out / MODEL_NAME, out / (MODEL_NAME + ".data")):
            stale.unlink(missing_ok=True)
        for part in (work / shipped["variant"]).iterdir():
            shutil.move(str(part), str(out / part.name))

        # End-to-end vectors for the C++ side, spread across the test list.
        picks = tests["tests"][:: max(1, len(tests["tests"]) // args.embed_tests)][: args.embed_tests]
        picks = [t for t in picks if len(t["input_ids"]) <= 128] or picks
        _, vectors = measure(out / MODEL_NAME, tokenizer_bin, [t["prompt"] for t in picks], 8, work)
        for test, vector in zip(picks, vectors):
            test["embedding"] = [float(np.float32(x)) for x in vector]
        tests_json.write_text(json.dumps(tests, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    (out / "export_report.json").write_text(json.dumps({"shipped": shipped["variant"], "variants": report}, indent=2))
    print(f"shipped {shipped['variant']} as {out / MODEL_NAME}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        measure_main(sys.argv[2:])
        sys.exit(0)
    sys.exit(main())
