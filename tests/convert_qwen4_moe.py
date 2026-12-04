#!/usr/bin/env python3
"""Qwen/Qwen4-35B-A3B (model_type qwen4_moe) bf16 -> MLX affine pack in the
layout mlx-serve loads. Derived from convert_qwen38_flash_next.py: qwen4_moe is
the same architecture as qwen4_exp (same tensor families, norm conventions and
layer pattern; smaller dims), so the pack config declares model_type qwen4_exp
(original names kept under source_model_type / source_architectures) and the
existing engine loads it unchanged. Other differences handled here: tokenizer
files come from tokenizer-compat/, the n-gram row width (128) is taken from the
tensors (also on resume), `--device cpu` keeps mx.quantize off the GPU.

Original notes for the 3.8 converter follow. Streams shard by shard from the Hub: download one,
quantize it, delete it. Peak scratch = a few HF shards, never the 360 GB.

Layout / renames:
    model.language_model.*          -> language_model.model.*
    lm_head.*                       -> language_model.lm_head.*
    mtp.*                           -> language_model.mtp.*
    mlp.experts.gate_up_proj [E,2I,H] -> mlp.switch_mlp.{gate,up}_proj [E,I,H]
    mlp.experts.down_proj    [E,H,I]  -> mlp.switch_mlp.down_proj
    model.visual.*                  -> skipped by the stream; `--add-vision`
        appends them bf16 pass-through as `model-vision.safetensors` (one HF
        shard holds the whole tower) and restores `vision_config`
    ple.ple_embedding.ngram_embedding.shard_N -> ONE merged table in
        `ngram_table.bin` (safetensors-format, NOT a *.safetensors name so the
        directory loader never mlx-loads it; the engine gathers rows from the
        mmap on the host).

Widths: routed experts `--bits` (default 4, gs 64), or a per-role mix
`--gate-up-bits`/`--down-bits` for trunk layers below `--tail-layers`, with the
last `--tail-layers` layers and the MTP head's experts staying at `--bits`
(a uniform low-bit tail is the turn-level agent-loop trap); n-gram table
`--ngram-bits` (default 4, gs 32 because the row width is 160; 3/5/6 need
mlx-serve >= 26.9.1, older readers unpack them as noise, #305); every other
2-D projection `--nonexpert-bits` (default 8, 4 = the -all pack) gs 64; embed_tokens 4-bit gs 64; 2-D weights with fewer
than 32 rows (router `mlp.gate`, `shared_expert_gate`, `block_inject_weight`,
GDN `in_proj_a/b`) and every 1-D tensor stay bf16.

Every `Qwen4ExpTextRMSNorm` in this arch computes `x * (1 + w)`; the `+1` is
folded here (hc_norm, q/k_norm, indexer q/k_layernorm, ple norm_*, mtp
pre_fc_norm_*). `linear_attn.norm` is the gated norm with a plain weight and
is left alone. Depthwise conv1d weights ship HF's [C, 1, K] and MLX conv1d
reads [C, K, 1].

  python3 tests/convert_qwen38_flash_next.py --dst ~/.mlx-serve/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-4bit \
      --stage ~/claude-tmp/qwen38-flash-next/stage
  python3 tests/convert_qwen38_flash_next.py --add-vision --dst <pack> --stage <dir>   # or --src <hf dir>

`--imatrix <safetensors>` (tests/qwen38_flash_next_imatrix_collect.py) switches every
weight that has an entry to the imatrix-weighted (s, b) search (`dsv4_imatrix.
weighted_affine_quant`, per expert for the routed banks, `--jobs` processes);
weights without an entry (embed_tokens, lm_head, the MTP head) stay on mx.quantize.
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dsv4_weights import (bf16_to_f32, f32_to_bf16_u16,  # noqa: E402
                                  mlx_affine_quant, write_safetensors_raw)
from dsv4_imatrix import weighted_affine_quant  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
README = """\
---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: mlx-serve
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- mlx
- mlx-serve
- qwen4_moe
- moe
- sparse-attention
- ngram-embedding
---

# {repo_name}

mlx-serve pack of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(`model_type: qwen4_moe`, 35B total / ~3B active), built locally with
`tests/convert_qwen4_moe.py`. Includes the MTP head and the vision tower.

qwen4_moe is the same architecture as Qwen3.8-Flash-Next (`qwen4_exp`): gated
4-stream residual, GDN + gated full attention (3:1) with the QSA sparse indexer,
n-gram PLE on layer 1, 256 routed experts (top 8) + a shared expert, 1-layer MTP
head, SigLIP-style vision tower. Only the sizes differ (40 layers, hidden 2048,
n-gram rows 128 wide, 10M-row bucket base). The config therefore declares
`model_type: qwen4_exp` so the qwen4_exp engine path loads it; the original
names are kept as `source_model_type` / `source_architectures`. Native context
1,048,576 tokens (`max_position_embeddings`), no YaRN needed.

| part | width |
|---|---|
| routed experts (256 x 40 layers + MTP head) | {expert_widths} |
| MTP head | {mtp_widths} |
| other 2-D projections | {nonexpert_bits}-bit, group 64 |
| embed_tokens | {embed_bits}-bit, group 64 |
| n-gram table (`ngram_table.bin`, {ngram_gb:.1f} GB, mmapped on the host) | see config `ngram_table` |
| norms, routers, gates, conv1d, vision tower | bf16 |

Trunk tensors {resident_gb:.1f} GB{tier_note}.
"""

SHARD_BYTES = 2 * 1024 ** 3
VISION_FILE = "model-vision.safetensors"
VISION_PREFIX = "model.visual."
# The processor configs carry the image-area bounds (shortest/longest_edge). Without them the
# server falls back to ~1 Mpx per image: a 1920x1080 terminal shot then misread 0 as 8 in 2 of 4
# job IDs; with them (65536 px .. engine cap 2.36 Mpx) 8/8, at ~2.4x the image tokens.
COPY_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "generation_config.json", "vocab.json", "merges.txt", "LICENSE",
              "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")
NORM_FOLD_SUFFIXES = (
    "hc_norm.weight", "q_norm.weight", "k_norm.weight",
    "q_layernorm.weight", "k_layernorm.weight",
    "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight",
    "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
)
NGRAM_MARK = ".ple.ple_embedding.ngram_embedding.shard_"


TEMPLATE_COMPAT_ANCHOR = "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
TEMPLATE_COMPAT = (
    "{#- mlx-serve compat (tests/convert_qwen4_moe.py): the server sniffs the 'xhigh' literal and sends\n"
    "    Qwen3.8's effort words (xhigh|medium|low), pairing thinking-off with 'low'. Map them onto this\n"
    "    template's vocabulary (xhigh|high|low|off) instead of raising, which made every thinking-off\n"
    "    request fall back to the server's generic chat format. -#}\n"
    "{%- if reasoning_effort == 'medium' -%}{%- set reasoning_effort = 'high' -%}{%- endif -%}\n"
    "{%- if enable_thinking is not none and not enable_thinking and reasoning_effort is not none -%}"
    "{%- set reasoning_effort = 'off' -%}{%- endif -%}\n")


def patch_chat_template(path):
    """Idempotent: insert TEMPLATE_COMPAT after the reasoning_effort default."""
    path = Path(path)
    if not path.exists():
        return False
    t = path.read_text()
    if "mlx-serve compat" in t:
        return False
    assert t.count(TEMPLATE_COMPAT_ANCHOR) == 1, "chat_template.jinja: compat anchor not found"
    path.write_text(t.replace(TEMPLATE_COMPAT_ANCHOR, TEMPLATE_COMPAT_ANCHOR + TEMPLATE_COMPAT))
    return True


def map_model_type(cfg):
    """qwen4_moe -> the qwen4_exp names the engine gates on; originals kept."""
    if cfg.get("model_type") == "qwen4_moe":
        cfg["source_model_type"] = "qwen4_moe"
        cfg["source_architectures"] = cfg.get("architectures")
        cfg["model_type"] = "qwen4_exp"
        cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    tc = cfg.get("text_config")
    if isinstance(tc, dict) and tc.get("model_type") == "qwen4_moe_text":
        tc["model_type"] = "qwen4_exp_text"
    vc = cfg.get("vision_config")
    if isinstance(vc, dict) and vc.get("model_type") == "qwen4_moe_vision":
        vc["model_type"] = "qwen4_exp"
    return cfg


def rename(k):
    if k.startswith("model.language_model."):
        k = "language_model.model." + k[len("model.language_model."):]
    elif k.startswith("mtp."):
        k = "language_model.mtp." + k[len("mtp."):]
    elif k == "lm_head.weight":
        k = "language_model.lm_head.weight"
    return k


def needs_norm_fold(name):
    return name.endswith(NORM_FOLD_SUFFIXES)


def expert_width(name, role, args, n_layers):
    """(bits, group_size) for a routed-expert weight: the `--alloc` table when given,
    else the per-role mix below the tail; `--bits` gs64 on the tail layers and on the
    MTP head (its own `mtp.layers.0`)."""
    m = re.search(r"\.layers\.(\d+)\.", name)
    if ".mtp." in name or m is None or int(m.group(1)) >= n_layers - args.tail_layers:
        return args.bits, 64
    if args.alloc is not None:
        a = args.alloc[f"layers.{m.group(1)}.{role}"]
        return a["bits"], a["group_size"]
    return (args.down_bits if role == "down" else args.gate_up_bits), args.expert_gs


def expert_widths_note(args, n_layers):
    t = n_layers - args.tail_layers
    if args.alloc is not None:
        from collections import Counter
        mix = Counter(f"{a['bits']}-bit g{a['group_size']}" for a in args.alloc.values())
        return (f"per-layer, imatrix-measured allocation on layers 0-{t-1} ({', '.join(f'{k} x{v}' for k, v in sorted(mix.items()))} "
                f"of {len(args.alloc)} gate-up/down groups); {args.bits}-bit group 64 on layers {t}-{n_layers-1} and the MTP head; imatrix-calibrated")
    if args.gate_up_bits == args.bits and args.down_bits == args.bits:
        return f"{args.bits}-bit, group 64"
    return (f"gate/up {args.gate_up_bits}-bit, down {args.down_bits}-bit (group {args.expert_gs}) on layers 0-{t-1}; "
            f"{args.bits}-bit group 64 on layers {t}-{n_layers-1} and the MTP head"
            + (", imatrix-calibrated" if args.imatrix else ""))


def width_for(name, shape, nonexpert_bits=8, embed_bits=4):
    """(bits, group_size) or None for bf16 pass-through."""
    if len(shape) != 2 or shape[0] < 32 or shape[1] % 64 != 0:
        return None
    if name.endswith("embed_tokens.weight"):
        return embed_bits, 64
    return nonexpert_bits, 64


def read_header(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
    header.pop("__metadata__", None)
    return header, 8 + hlen


def read_raw(path, data_off, meta):
    b, e = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_off + b)
        raw = f.read(e - b)
    assert len(raw) == e - b, f"{path}: short read"
    np_dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U32": np.uint32,
             "I32": np.int32, "I64": np.int64, "U8": np.uint8}[meta["dtype"]]
    return np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"])


def quant(arr_u16, bits, gs):
    """bf16 [.., out, in] -> triples, quantizing 3-D banks as one 2-D matrix."""
    shape = arr_u16.shape
    w = bf16_to_f32(arr_u16.reshape(-1, shape[-1]))
    wq, sc, bi = mlx_affine_quant(w, bits, group_size=gs)
    lead = tuple(shape[:-1])
    return ((wq[0], lead + (wq[1][-1],), wq[2]),
            (sc[0], lead + (sc[1][-1],), sc[2]),
            (bi[0], lead + (bi[1][-1],), bi[2]))


def _wq_slab(task):
    arr_u16, bits, gs, ch = task
    return weighted_affine_quant(bf16_to_f32(arr_u16), bits, gs, ch)


def quant_weighted(arr_u16, bits, gs, ch, pool=None):
    """Imatrix-weighted twin of quant(): `ch` is [in] for a 2-D weight, [E * in] for a
    3-D expert bank (expert e's channels at [e*in, (e+1)*in)); banks fan out per expert."""
    if arr_u16.ndim == 2:
        return weighted_affine_quant(bf16_to_f32(arr_u16), bits, gs, ch)
    E, out_dim, in_dim = arr_u16.shape
    assert ch.shape == (E * in_dim,), (ch.shape, arr_u16.shape)
    tasks = [(arr_u16[e], bits, gs, ch[e * in_dim:(e + 1) * in_dim]) for e in range(E)]
    per = list(pool.map(_wq_slab, tasks, chunksize=8)) if pool else [_wq_slab(t) for t in tasks]
    return tuple((per[0][i][0], (E,) + tuple(per[0][i][1]), b"".join(t[i][2] for t in per)) for i in range(3))


class NgramTable:
    """Merged quantized n-gram table, written row-block by row-block."""

    def __init__(self, path, rows, bits, gs, dim):
        self.path, self.rows, self.bits, self.gs, self.dim = path, rows, bits, gs, dim
        self.wcols = dim * bits // 32
        self.scols = dim // gs
        self.w_bytes = rows * self.wcols * 4
        self.s_bytes = rows * self.scols * 2
        header = {
            "__metadata__": {"format": "mlx-serve-ngram", "bits": str(bits), "group_size": str(gs)},
            "weight": {"dtype": "U32", "shape": [rows, self.wcols], "data_offsets": [0, self.w_bytes]},
            "scales": {"dtype": "BF16", "shape": [rows, self.scols],
                       "data_offsets": [self.w_bytes, self.w_bytes + self.s_bytes]},
            "biases": {"dtype": "BF16", "shape": [rows, self.scols],
                       "data_offsets": [self.w_bytes + self.s_bytes, self.w_bytes + 2 * self.s_bytes]},
        }
        hjson = json.dumps(header).encode()
        hjson += b" " * ((8 - len(hjson) % 8) % 8)
        self.data_off = 8 + len(hjson)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(struct.pack("<Q", len(hjson)))
                f.write(hjson)
                f.truncate(self.data_off + self.w_bytes + 2 * self.s_bytes)

    def write(self, row0, triples):
        (wdt, wshape, wraw), (_, sshape, sraw), (_, _, braw) = triples
        n = wshape[0]
        assert wshape[1] == self.wcols and sshape[1] == self.scols
        with open(self.path, "r+b") as f:
            f.seek(self.data_off + row0 * self.wcols * 4)
            f.write(wraw)
            f.seek(self.data_off + self.w_bytes + row0 * self.scols * 2)
            f.write(sraw)
            f.seek(self.data_off + self.w_bytes + self.s_bytes + row0 * self.scols * 2)
            f.write(braw)
        return n


class Prefetcher:
    def __init__(self, files, stage, ahead):
        from huggingface_hub import hf_hub_download
        self.dl = hf_hub_download
        self.files, self.stage, self.ahead = files, stage, ahead
        self.done = {}
        self.lock = threading.Condition()
        self.next_idx = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _fetch(self, fname):
        for attempt in range(8):
            try:
                return self.dl(REPO, fname, local_dir=self.stage)
            except Exception as e:  # noqa: BLE001
                print(f"  download retry {attempt} {fname}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"download failed: {fname}")

    def _run(self):
        for i, fname in enumerate(self.files):
            with self.lock:
                while i - self.next_idx >= self.ahead:
                    self.lock.wait()
            path = self._fetch(fname)
            with self.lock:
                self.done[i] = path
                self.lock.notify_all()

    def get(self, i):
        with self.lock:
            while i not in self.done:
                self.lock.wait()
            self.next_idx = i + 1
            self.lock.notify_all()
            return self.done.pop(i)


def add_vision(args):
    """Append the bf16 vision tower to an existing pack: only the HF shard(s)
    holding `model.visual.*` are fetched, every tensor passes through
    unquantized into VISION_FILE, the index and config.json are merged.
    Idempotent."""
    dst = Path(os.path.expanduser(args.dst))
    idx_path = dst / "model.safetensors.index.json"
    cfg_path = dst / "config.json"
    index = json.loads(idx_path.read_text())
    cfg = json.loads(cfg_path.read_text())
    if (dst / VISION_FILE).exists() and VISION_FILE in index["weight_map"].values() and "vision_config" in cfg:
        print(f"{dst.name}: vision tower already present")
        return 0
    local = args.src is not None
    if local:
        stage = Path(os.path.expanduser(args.src))
    else:
        from huggingface_hub import hf_hub_download
        stage = Path(os.path.expanduser(args.stage))
        stage.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "model.safetensors.index.json"):
            hf_hub_download(REPO, f, local_dir=stage)
    hf_cfg = json.loads((stage / "config.json").read_text())
    if (dst / VISION_FILE).exists():
        # A sibling pack's shard hard-linked in (same bytes): merge only.
        header, _ = read_header(str(dst / VISION_FILE))
        out = {k: (m["dtype"], m["shape"], b"\0" * (m["data_offsets"][1] - m["data_offsets"][0])) for k, m in header.items()}
    else:
        if (stage / "model.safetensors.index.json").exists():
            wm = json.loads((stage / "model.safetensors.index.json").read_text())["weight_map"]
            files = sorted({v for k, v in wm.items() if k.startswith(VISION_PREFIX)})
        else:
            files = ["model.safetensors"]
        out = {}
        for fname in files:
            path = str(stage / fname) if local else hf_hub_download(REPO, fname, local_dir=str(stage))
            header, data_off = read_header(path)
            for name in sorted(header):
                if not name.startswith(VISION_PREFIX):
                    continue
                meta = header[name]
                out[name] = (meta["dtype"], meta["shape"], read_raw(path, data_off, meta).tobytes())
            if not local:
                os.remove(path)
        if not out:
            raise SystemExit(f"no {VISION_PREFIX}* tensors in {files}")
        write_safetensors_raw(str(dst / VISION_FILE), out)
    added = 0
    for k, t in out.items():
        if index["weight_map"].get(k) != VISION_FILE:
            added += len(t[2])
        index["weight_map"][k] = VISION_FILE
    index["metadata"]["total_size"] = index["metadata"].get("total_size", 0) + added
    idx_path.write_text(json.dumps(index, indent=2))
    map_model_type(hf_cfg)
    cfg["vision_config"] = hf_cfg["vision_config"]
    cfg["language_model_only"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"wrote {VISION_FILE}: {len(out)} tensors, {os.path.getsize(dst / VISION_FILE)/1e9:.2f} GB")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--stage", default=None, help="download staging dir (Hub mode)")
    ap.add_argument("--src", default=None, help="local HF checkpoint dir instead of the Hub")
    ap.add_argument("--bits", type=int, default=4, help="routed experts (tail layers + MTP head when a mix is set)")
    ap.add_argument("--gate-up-bits", type=int, default=None, help="expert gate/up width below the tail (default --bits)")
    ap.add_argument("--down-bits", type=int, default=None, help="expert down width below the tail (default --bits)")
    ap.add_argument("--tail-layers", type=int, default=0, help="last N layers keep --bits experts")
    ap.add_argument("--expert-gs", type=int, default=64, help="group size for the mixed expert widths below the tail")
    ap.add_argument("--imatrix", default=None, help="activation statistics (safetensors) for weighted quantization")
    ap.add_argument("--alloc", default=None, help="per-layer expert widths from qwen38_flash_next_iq_allocate.py")
    ap.add_argument("--ngram-link", default=None, help="hard-link this ngram_table.bin instead of re-quantizing the table")
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--ngram-bits", type=int, default=4)
    ap.add_argument("--nonexpert-bits", type=int, default=8, help="width for every non-expert 2-D projection (4 = the -all pack)")
    ap.add_argument("--ahead", type=int, default=2)
    ap.add_argument("--add-vision", action="store_true", help="append the bf16 vision tower to the pack at --dst (no re-stream)")
    ap.add_argument("--embed-bits", type=int, default=4, help="embed_tokens width (8 measured KL 0.0286 -> 0.0253 vs bf16 for +0.25 GB)")
    ap.add_argument("--dense", action="store_true", help="bf16 pass-through for every weight (quality reference pack); the n-gram table is still quantized (--ngram-bits)")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu", help="where mx.quantize runs (cpu keeps a live server's GPU free)")
    args = ap.parse_args()
    if args.device == "cpu":
        import mlx.core as _mx
        _mx.set_default_device(_mx.cpu)
    args.gate_up_bits = args.gate_up_bits or args.bits
    args.down_bits = args.down_bits or args.bits
    if args.alloc:
        args.alloc = json.loads(Path(os.path.expanduser(args.alloc)).read_text())
    if args.add_vision:
        return add_vision(args)

    dst = Path(os.path.expanduser(args.dst))
    dst.mkdir(parents=True, exist_ok=True)
    local = args.src is not None
    if local:
        stage = Path(os.path.expanduser(args.src))
        for f in COPY_FILES:
            for cand in (stage / "tokenizer-compat" / f, stage / f):
                if cand.exists():
                    shutil.copy2(cand, dst / f)
                    break
        patch_chat_template(dst / "chat_template.jinja")
    else:
        from huggingface_hub import hf_hub_download
        stage = Path(os.path.expanduser(args.stage))
        stage.mkdir(parents=True, exist_ok=True)
        for f in COPY_FILES + ("config.json", "model.safetensors.index.json"):
            try:
                p = hf_hub_download(REPO, f, local_dir=stage)
            except Exception:  # noqa: BLE001
                continue
            if f not in ("config.json", "model.safetensors.index.json"):
                shutil.copy2(p, dst / f)
    if (stage / "model.safetensors.index.json").exists():
        index = json.loads((stage / "model.safetensors.index.json").read_text())
        files = sorted(set(index["weight_map"].values()))
        names = list(index["weight_map"])
    else:
        files = ["model.safetensors"]
        names = list(read_header(stage / "model.safetensors")[0])
    ngram_names = sorted((k for k in names if NGRAM_MARK in k),
                         key=lambda k: int(k.rsplit("_", 1)[1].split(".")[0]))
    n_ngram_shards = len(ngram_names)

    state_path = dst / ".convert_state.json"
    hf_cfg = json.loads((stage / "config.json").read_text())
    n_layers = hf_cfg.get("text_config", hf_cfg)["num_hidden_layers"]
    state = json.loads(state_path.read_text()) if state_path.exists() else \
        {"done": [], "out_idx": 0, "out_map": {}, "total": 0, "ngram_rows": None}
    todo = [f for f in files if f not in state["done"]]
    print(f"{len(files)} HF shards, {len(todo)} to do, {n_ngram_shards} n-gram shards", flush=True)
    pf = None if local else Prefetcher(todo, str(stage), args.ahead)
    ngram = None
    if state["ngram_rows"]:
        ngram = NgramTable(str(dst / "ngram_table.bin"), state["ngram_rows"], args.ngram_bits, 32, state["ngram_dim"])

    out, out_bytes = {}, 0
    t0 = time.time()

    def flush():
        nonlocal out, out_bytes
        if not out:
            return
        state["out_idx"] += 1
        fname = f"model-{state['out_idx']:05d}.safetensors"
        write_safetensors_raw(str(dst / fname), out)
        for k in out:
            state["out_map"][k] = fname
        state["total"] += out_bytes
        print(f"  wrote {fname} {out_bytes/1e9:.2f} GB ({len(out)} tensors)", flush=True)
        out, out_bytes = {}, 0

    def emit(nk, triple):
        nonlocal out_bytes
        out[nk] = triple
        out_bytes += len(triple[2])

    imatrix, pool, stats = None, None, {"weighted": 0, "plain": 0}
    if args.imatrix:
        from concurrent.futures import ProcessPoolExecutor
        from safetensors.numpy import load_file
        imatrix = load_file(os.path.expanduser(args.imatrix))
        pool = ProcessPoolExecutor(max_workers=args.jobs)

    def emit_q(nk, arr, bits, gs, src_name=None):
        if args.dense:
            emit(nk, ("BF16", arr.shape, np.ascontiguousarray(arr).tobytes()))
            return
        ch = imatrix.get(src_name) if imatrix is not None and src_name else None
        if ch is not None:
            wq, sc, bi = quant_weighted(arr, bits, gs, ch, pool)
            stats["weighted"] += 1
        else:
            wq, sc, bi = quant(arr, bits, gs)
            stats["plain"] += 1
        base = nk[:-len(".weight")] if nk.endswith(".weight") else nk
        emit(base + ".weight", wq)
        emit(base + ".scales", sc)
        emit(base + ".biases", bi)

    for i, fname in enumerate(todo):
        path = str(stage / fname) if local else pf.get(i)
        header, data_off = read_header(path)
        ts = time.time()
        for name in sorted(header):
            meta = header[name]
            if name.startswith("model.visual."):
                continue
            if NGRAM_MARK in name:
                if args.ngram_link:
                    continue
                shard_idx = int(name.rsplit("_", 1)[1].split(".")[0])
                arr = read_raw(path, data_off, meta)
                if ngram is None:
                    rows = arr.shape[0] * n_ngram_shards
                    state["ngram_rows"] = rows
                    state["ngram_dim"] = int(arr.shape[1])
                    ngram = NgramTable(str(dst / "ngram_table.bin"), rows, args.ngram_bits, 32, arr.shape[1])
                ngram.write(shard_idx * arr.shape[0], quant(arr, args.ngram_bits, 32))
                continue
            nk = rename(name)
            arr = read_raw(path, data_off, meta)
            if nk.endswith(".mlp.experts.gate_up_proj"):
                half = arr.shape[1] // 2
                base = nk[:-len("experts.gate_up_proj")] + "switch_mlp."
                eb, gs = expert_width(nk, "gate_up", args, n_layers)
                emit_q(base + "gate_proj.weight", np.ascontiguousarray(arr[:, :half]), eb, gs, name)
                emit_q(base + "up_proj.weight", np.ascontiguousarray(arr[:, half:]), eb, gs, name)
                continue
            if nk.endswith(".mlp.experts.down_proj"):
                emit_q(nk[:-len("experts.down_proj")] + "switch_mlp.down_proj.weight", arr,
                       *expert_width(nk, "down", args, n_layers), name)
                continue
            w = width_for(nk, arr.shape, args.nonexpert_bits, args.embed_bits) if meta["dtype"] == "BF16" and not args.dense else None
            if w:
                emit_q(nk, arr, *w, src_name=name)
                continue
            if nk.endswith("conv1d.weight") and arr.ndim == 3:
                arr = np.ascontiguousarray(np.swapaxes(arr, 1, 2))
            if needs_norm_fold(nk):
                assert meta["dtype"] == "BF16", nk
                arr = f32_to_bf16_u16(bf16_to_f32(arr) + 1.0)
            emit(nk, (meta["dtype"], arr.shape, np.ascontiguousarray(arr).tobytes()))
            if out_bytes >= SHARD_BYTES:
                flush()
        flush()
        if not local:
            os.remove(path)
        state["done"].append(fname)
        state_path.write_text(json.dumps(state))
        print(f"[{i+1}/{len(todo)}] {fname} done in {time.time()-ts:.0f}s, "
              f"elapsed {(time.time()-t0)/60:.1f} min, out {state['total']/1e9:.1f} GB"
              f"{', weighted %d / plain %d' % (stats['weighted'], stats['plain']) if imatrix is not None else ''}", flush=True)

    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": state["total"]}, "weight_map": state["out_map"]}, indent=2))
    if args.ngram_link and not (dst / "ngram_table.bin").exists():
        os.link(os.path.expanduser(args.ngram_link), dst / "ngram_table.bin")
    cfg = json.loads((stage / "config.json").read_text())
    map_model_type(cfg)
    cfg.pop("vision_config", None)
    cfg["language_model_only"] = True
    if args.dense:
        cfg.pop("quantization", None)
        cfg.pop("quantization_config", None)
    else:
        cfg["quantization"] = {"group_size": 64, "bits": args.bits, "mode": "affine"}
        cfg["quantization_config"] = cfg["quantization"]
    cfg["ngram_table"] = {"file": "ngram_table.bin", "bits": args.ngram_bits, "group_size": 32}
    if imatrix is not None and not args.dense:
        cfg["quantization"]["calibration"] = "imatrix-weighted affine (iQ-MLX)"
        pool.shutdown()
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    (dst / "README.md").write_text(README.format(
        repo_name=dst.name, ngram_gb=os.path.getsize(dst / "ngram_table.bin") / 1e9, nonexpert_bits=args.nonexpert_bits,
        embed_bits=args.embed_bits, resident_gb=state["total"] / 1e9, expert_widths="bf16 (dense reference)" if args.dense else expert_widths_note(args, n_layers),
        mtp_widths=f"experts {args.bits}-bit group 64, projections {args.nonexpert_bits}-bit group 64",
        tier_note=(" (a 64 GB Mac with the wired limit raised, 64k context)" if state["total"] < 56e9
                   else " (128 GB Macs)")))
    state_path.unlink()
    print(f"done: {state['total']/1e9:.1f} GB trunk + ngram_table.bin "
          f"{os.path.getsize(dst / 'ngram_table.bin')/1e9:.1f} GB in {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    sys.exit(main())
