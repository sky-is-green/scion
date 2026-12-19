"""N-layer qwen4exp GGUF export (closing-work item 3).

Writes a loadable ``qwen4exp`` GGUF for the N-layer prefix (default 2) from
the official FP8 mirror: dequantized body + ternary experts (Q2_0_g128/TQ1_0_g128,
formerly PQ2_0/PTQ1_0 via
:mod:`ptq1_0`) + tokenizer + arch KV.  PLE is optional: the default (``--ple
none``) omits the ``ple.*`` key group and n-gram table (the calibration-floor
prototype); ``--ple q4_0`` writes the 6 small PLE tensors, the PLE KV group
(multipliers/head ranges built exactly as the runtime class builds them) and
the flat ``per_layer_token_embd`` table, streamed Q4_0 (the table is ~28.8 GB
at 48 layers and never materialised in RAM).

``--branches PATH`` embeds the trained correction branches from a P2b
checkpoint as the fork's single-file adapter (``aa96b8c12``):
``.lora_a``/``.lora_b`` tensors + ``adapter.embedded=true``, deployed with the
training-time quantizer (g128 lloyd), exactly as ``export_branches_lora.py``
writes them.  The trained routers (``ffn_gate_inp``) are replaced numerically
in the body; ``balance_bias`` is dropped (training-time shaping only, per the
35B deployed re-gates).

Purpose: (1) measure the export write throughput (quantize + serialize) that
the cost sheet still lists as unmeasured, extrapolated to 48 layers; (2) prove
the merged fork loads our blocks and runs a forward.

Name mapping reuses the merged gguf-py's ``TensorNameMap`` (HF key minus the
``language_model.`` multimodal prefix, as the converter does); the linear-
attention V-head reorder replicates ``_LinearAttentionVReorderBase`` on the
dequantized float weights *before* quantization (no scale bookkeeping needed).

Usage:
    PYTHONPATH=.../shadow-tf-5.17 python moe/qwen4exp_export.py \\
        --model-dir .../models/qwen38-flashnext-fp8 --layers 2 \\
        --experts ptq1_0 --body f16 --out /tmp/qwen4exp-2l.gguf
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import os
import struct
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ptq1_0  # noqa: E402
from qwen4exp_proxy import (MODEL as DEFAULT_MODEL_DIR,  # noqa: E402
                            dequant_fp8_block, unpack_ternary_codes,
                            _encode_slice, _encode_slice_lsq4)
from scion_paths import QWEN4EXP_GGUF_PY  # noqa: E402

GGUF_PY = str(QWEN4EXP_GGUF_PY)
sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402
from gguf.tensor_mapping import TensorNameMap  # noqa: E402

# The scion fork's gguf-py does not expose these Scion type ids; the C++ side
# uses 142/143. Add them to the writer's enum/size table so raw_dtype works.
for _name, _id, _size in (("PTQ1_0", 143, 28), ("Q2_0_G128", 142, 34),
                          ("TQ9_0", 144, 54)):
    if not hasattr(gguf.GGMLQuantizationType, _name):
        setattr(gguf.GGMLQuantizationType, _name, _id)
    _member = getattr(gguf.GGMLQuantizationType, _name)
    gguf.GGML_QUANT_SIZES.setdefault(_member, (128, _size))

ARCH = "qwen4exp"
HF_PREFIX = "model.language_model."

# (HF suffix after the layer prefix, GGUF MODEL_TENSOR, storage kind)
# kind: f32 = exact float32, f16 = body type, q = body type, router = f16.
LAYER_JOBS = [
    ("linear_attn.in_proj_qkv.weight", "ATTN_QKV", "q"),
    ("linear_attn.in_proj_z.weight", "ATTN_GATE", "q"),
    ("linear_attn.in_proj_a.weight", "SSM_ALPHA", "q"),
    ("linear_attn.in_proj_b.weight", "SSM_BETA", "q"),
    ("linear_attn.out_proj.weight", "SSM_OUT", "q"),
    ("linear_attn.conv1d.weight", "SSM_CONV1D", "f32"),
    ("linear_attn.dt_bias", "SSM_DT", "f32"),
    ("linear_attn.A_log", "SSM_A", "f32"),
    ("linear_attn.norm.weight", "SSM_NORM", "f32"),
    ("mlp.gate.weight", "FFN_GATE_INP", "router"),
    ("mlp.shared_expert.gate_proj.weight", "FFN_GATE_SHEXP", "q"),
    ("mlp.shared_expert.up_proj.weight", "FFN_UP_SHEXP", "q"),
    ("mlp.shared_expert.down_proj.weight", "FFN_DOWN_SHEXP", "q"),
    ("mlp.shared_expert_gate.weight", "FFN_GATE_INP_SHEXP", "router"),
    ("attn_hyper_connection.hc_norm.weight", "HC_ATTN_NORM", "f32"),
    ("attn_hyper_connection.input_mix_weight_down.weight", "HC_ATTN_DOWN", "f16"),
    ("attn_hyper_connection.input_mix_weight_up.weight", "HC_ATTN_UP", "f16"),
    ("attn_hyper_connection.block_inject_weight.weight", "HC_ATTN_INJECT", "f16"),
    ("mlp_hyper_connection.hc_norm.weight", "HC_FFN_NORM", "f32"),
    ("mlp_hyper_connection.input_mix_weight_down.weight", "HC_FFN_DOWN", "f16"),
    ("mlp_hyper_connection.input_mix_weight_up.weight", "HC_FFN_UP", "f16"),
    ("mlp_hyper_connection.block_inject_weight.weight", "HC_FFN_INJECT", "f16"),
]

# Full-attention layers (e.g. every 4th): no SSM/GDN tensors; the indexer
# projection is split into q/k like the converter does.
FULL_JOBS = [
    ("self_attn.q_proj.weight", "ATTN_Q", "q"),
    ("self_attn.k_proj.weight", "ATTN_K", "q"),
    ("self_attn.v_proj.weight", "ATTN_V", "q"),
    ("self_attn.o_proj.weight", "ATTN_OUT", "q"),
    ("self_attn.q_norm.weight", "ATTN_Q_NORM", "f32"),
    ("self_attn.k_norm.weight", "ATTN_K_NORM", "f32"),
    ("self_attn.indexer.q_layernorm.weight", "INDEXER_Q_NORM", "f32"),
    ("self_attn.indexer.k_layernorm.weight", "INDEXER_K_NORM", "f32"),
]

# LAYER_JOBS entries that only exist on linear-attention (GDN) layers.
GDN_ONLY = {
    "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
    "linear_attn.out_proj.weight", "linear_attn.conv1d.weight",
    "linear_attn.dt_bias", "linear_attn.A_log", "linear_attn.norm.weight",
}

SHARED_JOBS = [
    ("model.language_model.embed_tokens.weight", "TOKEN_EMBD", "q"),
    ("lm_head.weight", "OUTPUT", "q"),
    ("model.language_model.hyper_connection_mixer.hc_norm.weight", "HC_HEAD_NORM", "f32"),
    ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
     "HC_HEAD_DOWN", "f16"),
    ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
     "HC_HEAD_UP", "f16"),
]

# PLE (per-layer embeddings): one PLE layer carries 6 small tensors + one flat
# [rows, head_dim] n-gram table.  The table is the one tensor too large to
# materialise; export_ple registers it and stream_ple_table appends its
# quantized bytes after the spooled tensors are written.
PLE_JOBS = [
    ("ple.conv1d.weight", "PLE_CONV1D", "f16"),
    ("ple.key_proj.weight", "PLE_KEY", "f16"),
    ("ple.value_proj.weight", "PLE_VALUE", "f16"),
    ("ple.norm_conv.weight", "PLE_NORM_CONV", "f32"),
    ("ple.norm_key.weight", "PLE_NORM_KEY", "f32"),
    ("ple.norm_query.weight", "PLE_NORM_QUERY", "f32"),
]
PLE_TABLE = "per_layer_token_embd.weight"
PLE_CHUNK_ROWS = 65536


def reorder_v_heads(tensor: torch.Tensor, dim: int, num_k_heads: int,
                    num_v_per_k: int, head_dim: int) -> torch.Tensor:
    """Grouped (by K head) -> tiled V-head order (converter's static, dim 0/1)."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1:]
    tensor = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tensor.permute(*perm).contiguous().reshape(*shape)


def load_branch_checkpoint(path: str, layers: int):
    """Load a trained branch+router checkpoint for layers ``0..layers-1``.

    Returns ``(pairs, routers, n_ignored_bias)``: ``pairs[(il, gguf_target)]``
    holds the fp32 ``down``/``up`` masters, ``routers[il]`` the trained
    ``ffn_gate_inp`` weight.  ``balance_bias`` is training-time shaping only
    and is dropped (35B deployed-gate finding).
    """
    from export_branches_lora import collect_branch_pairs, layer_index
    sd = torch.load(path, map_location="cpu")
    sd = {k.replace(".doctor.", ".branch."): v for k, v in sd.items()}
    wanted = {"attn_output.weight", "ssm_out.weight", "ffn_moe_out.weight"}
    pairs, _gates = collect_branch_pairs(sd, wanted)
    pairs = {k: v for k, v in pairs.items() if k[0] < layers}
    routers = {}
    n_bias = 0
    for k, v in sd.items():
        if k.endswith(".balance_bias"):
            n_bias += 1
        elif k.endswith((".mlp.gate.weight", ".mlp.mlp.gate.weight")):
            il = layer_index(k)
            if il < layers:
                routers[il] = v.float()
    if not pairs and not routers:
        raise SystemExit(f"--branches {path}: no branch/router tensors found")
    return pairs, routers, n_bias


def write_deployed_checkpoint(src: str, dst: str) -> dict:
    """Strip training-only ``balance_bias`` keys -> the served checkpoint form.

    The 35B deployed re-gates showed the per-expert bias is a training-time
    shaping effect: the runtime carries neither the bias nor its update, and
    the trained router weights keep the gain.  The gate/eval load then passes
    its strict missing/unexpected check.
    """
    sd = torch.load(src, map_location="cpu")
    out = {k: v for k, v in sd.items() if not k.endswith(".balance_bias")}
    dropped = len(sd) - len(out)
    torch.save(out, dst)
    return {"keys": len(out), "dropped": dropped}


class Exporter:
    def __init__(self, args):
        self.args = args
        self.model_dir = Path(args.model_dir)
        self.weight_map = json.loads(
            (self.model_dir / "model.safetensors.index.json").read_text()
        )["weight_map"]
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.hp = cfg.get("text_config", cfg)
        self.layer_types = list(self.hp["layer_types"])
        self.shard_dir = self.model_dir / "shards"
        self.handles: dict[str, object] = {}
        self.tmap = TensorNameMap(gguf.MODEL_ARCH.QWEN4EXP, args.layers)
        self.stats = {"read_s": 0.0, "dequant_s": 0.0, "quant_s": 0.0,
                      "write_s": 0.0, "in_bytes": 0, "out_bytes": 0}
        self.experts_device = self._pick_experts_device()
        self.scion_dir = (Path(args.scion_dir)
                          if getattr(args, "scion_dir", "") else None)
        self.scion_native = bool(getattr(args, "scion_native", False))
        self.scion_native_picks = {}
        self.distill = None
        self.norm_overrides = {}
        if getattr(args, "distill_checkpoint", ""):
            self.distill = torch.load(args.distill_checkpoint, map_location="cpu")
            for k, v in self.distill.get("norms", {}).items():
                self.norm_overrides["model.language_model." + k] = v
            print(f"distill checkpoint: {len(self.norm_overrides)} norm overrides, "
                  f"scales layers {len(self.distill.get('scales', {}))}, "
                  f"lora {len(self.distill.get('lora', {}))}, "
                  f"blend {getattr(args, 'distill_blend', 1.0)}", flush=True)
        self.fp16_layers = {int(x) for x in (getattr(args, "fp16_layers", "") or "").split(",") if x.strip()}
        if self.fp16_layers:
            print(f"fp16 expert layers: {sorted(self.fp16_layers)}", flush=True)
        if self.scion_native:
            if self.scion_dir is None:
                raise SystemExit("--scion-native needs --scion-dir")
            picks_path = getattr(args, "scion_picks", "")
            if picks_path:
                picks = json.loads(Path(picks_path).read_text())
                for layer, expert in picks.get("picks", []):
                    self.scion_native_picks.setdefault(int(layer), set()).add(int(expert))
            n_layers_native = int(args.layers)
            print(f"scion native: picks {len(picks.get('picks', [])) if picks_path else 0} "
                  f"across {len(self.scion_native_picks)} layers; layer {n_layers_native - 1} all-q9",
                  flush=True)
        self.expert_imatrix = (self._load_imatrix(args.expert_imatrix)
                               if getattr(args, "expert_imatrix", "") else {})
        # linear-attention geometry (HF config names).
        self.nk = int(self.hp["linear_num_key_heads"])
        self.nv = int(self.hp["linear_num_value_heads"])
        self.hk = int(self.hp["linear_key_head_dim"])
        self.hv = int(self.hp["linear_value_head_dim"])
        self.nv_per_k = self.nv // self.nk
        self.q_dim = self.hk * self.nk
        self.pairs, self.routers, self.n_ignored_bias = {}, {}, 0
        if args.branches != "none":
            self.pairs, self.routers, self.n_ignored_bias = \
                load_branch_checkpoint(args.branches, args.layers)
            self._check_branch_targets()
        self.keep_shards = {s.strip() for s in
                            (getattr(args, "keep_shards", "") or "").split(",")
                            if s.strip()}
        self.mtp = bool(getattr(args, "mtp", False))
        if self.mtp and int(self.hp.get("mtp_num_hidden_layers", 0)) != 1:
            raise SystemExit("--mtp: expected mtp_num_hidden_layers == 1")
        self.ple = getattr(args, "ple", "none")
        self.ple_layer = None
        self.ple_table_nbytes = 0
        ple_layers = sorted({int(k.split(".layers.")[1].split(".")[0])
                             for k in self.weight_map if ".ple." in k})
        if len(ple_layers) != 1:
            raise SystemExit(
                f"--ple: expected exactly one PLE layer, got {ple_layers}")
        self.ple_layer = ple_layers[0]
        if self.ple != "none":
            ple_dir = getattr(args, "ple_shard_dir", "") or ""
            self.ple_shard_dir = Path(ple_dir) if ple_dir else self.shard_dir
            self.ple_handles: dict[str, object] = {}
            self.ple_quant = self._ple_quant_type(self.ple)
            self.ple_scale = getattr(args, "ple_scale", "lloyd")
            want = getattr(args, "ple_device", "auto")
            if want == "auto":
                want = "cuda" if torch.cuda.is_available() else "cpu"
            if want == "cuda" and not torch.cuda.is_available():
                raise SystemExit("--ple-device cuda: torch.cuda is not available")
            self.ple_device = torch.device(want)
        self.shard_last: dict[str, int] = {}
        if getattr(args, "release_shards", "none") != "none":
            self.shard_last = self._plan_shard_release()

    def _handle(self, shard: str):
        from safetensors import safe_open
        h = self.handles.get(shard)
        if h is None:
            h = safe_open(self.shard_dir / shard, framework="pt", device="cpu")
            self.handles[shard] = h
        return h

    @staticmethod
    def _load_imatrix(path: str) -> dict[str, np.ndarray]:
        """Load the .in_sum2 vectors from a llama-imatrix GGUF."""
        import gguf as _gguf
        r = _gguf.GGUFReader(path)
        out: dict[str, np.ndarray] = {}
        for t in r.tensors:
            if t.name.endswith(".in_sum2"):
                base = t.name[:-len(".in_sum2")]
                out[base] = np.asarray(t.data, dtype=np.float32).reshape(-1)
        if not out:
            raise SystemExit(f"--expert-imatrix: no .in_sum2 tensors in {path}")
        return out

    def _pick_experts_device(self) -> torch.device:
        """Device for the expert dequant/ternary encode.

        The expert encode is ~93% of the full export and is embarrassingly
        parallel; the pod's idle GPU finishes it in minutes instead of hours.
        ``auto`` uses CUDA/ROCm when present and falls back to CPU.
        """
        want = getattr(self.args, "experts_device", "auto")
        if want == "auto":
            want = "cuda" if torch.cuda.is_available() else "cpu"
        if want == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--experts-device cuda: torch.cuda is not available")
        dev = torch.device(want)
        print(f"expert encode device: {dev}", flush=True)
        return dev

    def read_hf_chunked(self, key: str, rows: int = 32768) -> torch.Tensor:
        """Read one HF tensor dequantized, in row chunks (bounded RAM).

        embed_tokens/lm_head are 635M fp8 params each: a full fp32
        materialization is 2.5 GB transient, which OOMs a 30 GB host when
        other work is resident.  Chunks keep the transient ~0.5 GB.
        """
        from safetensors import safe_open  # noqa: F401 (handle cache warms it)
        h = self._handle(self.weight_map[key])
        w = h.get_tensor(key)
        si_key = key + "_scale_inv"
        if w.dim() != 2:
            # tiny non-matrix tensors (conv kernels): no chunking needed.
            t0 = time.time()
            out = w.float()
            self.stats["read_s"] += time.time() - t0
            self.stats["in_bytes"] += w.numel() * w.element_size()
            return out
        out = torch.empty(w.shape[0], w.shape[1], dtype=torch.float16)
        t0 = time.time()
        if si_key in self.weight_map:
            si = self._handle(self.weight_map[si_key]).get_tensor(si_key)
            for a in range(0, w.shape[0], rows):
                b = min(a + rows, w.shape[0])
                r0 = a // 128
                r1 = (b + 127) // 128
                out[a:b] = dequant_fp8_block(
                    w[a:b], si[r0:r1]).to(torch.float16)
            t2 = time.time()
            self.stats["read_s"] += t2 - t0
            self.stats["dequant_s"] += t2 - t0
        else:
            for a in range(0, w.shape[0], rows):
                b = min(a + rows, w.shape[0])
                out[a:b] = w[a:b].float().to(torch.float16)
            self.stats["read_s"] += time.time() - t0
        self.stats["in_bytes"] += w.numel() * w.element_size()
        import gc
        gc.collect()
        return out

    def layer_tensor(self, il: int, suffix: str, hf: str) -> torch.Tensor:
        """Layer tensor source: the trained router replaces the frozen one."""
        if (suffix == "mlp.gate.weight" and il in self.routers
                and self.args.routers == "replace"):
            return self.routers[il].to(torch.float32)
        if hf in self.norm_overrides:
            ov = self.norm_overrides[hf]
            blend = float(getattr(self.args, "distill_blend", 1.0))
            if blend >= 1.0:
                return ov.clone()
            base = self.read_hf_chunked(hf).float()
            return (base + blend * (ov.float() - base))
        if self.distill is not None and suffix.startswith("self_attn.") and suffix.endswith(".weight"):
            proj = suffix[len("self_attn."):-len(".weight")]
            key = f"layers.{il}.self_attn.{proj}"
            lora = self.distill.get("lora", {}).get(key)
            if lora is not None:
                base = self.read_hf_chunked(hf).float()
                merged = base + (lora["B"].float() @ lora["A"].float()) * float(lora.get("alpha_over_r", 1.0)) * float(getattr(self.args, "distill_blend", 1.0))
                return merged.to(base.dtype)
        return self.read_hf_chunked(hf)

    def quantize_q8_0(self, t: torch.Tensor) -> torch.Tensor:
        """Rowwise Q8_0 bytes [..., nblocks, 34] (fp16 scale + 32 int8)."""
        r = t.shape[-1]
        assert r % 32 == 0, f"Q8_0 needs rows % 32 == 0, got {tuple(t.shape)}"
        f = t.float().reshape(-1, r // 32, 32)
        amax = f.abs().amax(-1, keepdim=True).clamp_min(1e-12)
        d = (amax / 127.0).to(torch.float16)
        q = torch.clamp(torch.round(f / d.float()), -127, 127).to(torch.int8)
        d8 = d.view(torch.uint8).reshape(-1, r // 32, 2)
        return torch.cat([d8, q.view(torch.uint8)], dim=-1).reshape(
            *t.shape[:-1], r // 32 * 34)

    def to_body(self, t: torch.Tensor, kind: str):
        t0 = time.time()
        if kind == "f32":
            out = (t.float().numpy(), None)
        elif kind in ("f16", "router"):
            out = (t.to(torch.float16).numpy(), None)
        elif kind == "q":
            if self.args.body == "f16":
                out = (t.to(torch.float16).numpy(), None)
            elif self.args.body == "q6_k" and t.shape[-1] % 256 == 0:
                from gguf.quants import quantize as _gq
                out = (_gq(t.float().numpy(), gguf.GGMLQuantizationType.Q6_K),
                       gguf.GGMLQuantizationType.Q6_K)
            elif self.args.body == "q6_k":
                # Q6_K needs 256-wide rows; leave narrow tensors at f16
                out = (t.to(torch.float16).numpy(), None)
            else:
                out = (self.quantize_q8_0(t).numpy(),
                       gguf.GGMLQuantizationType.Q8_0)
        else:
            raise ValueError(kind)
        self.stats["quant_s"] += time.time() - t0
        return out

    def apply_v_reorder(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """Converter-side weight transforms: V-head reorder and norm offsets."""
        if name.endswith(".linear_attn.in_proj_qkv.weight"):
            q, k, v = t[:self.q_dim], t[self.q_dim:2 * self.q_dim], t[2 * self.q_dim:]
            v = reorder_v_heads(v, 0, self.nk, self.nv_per_k, self.hv)
            return torch.cat([q, k, v], dim=0)
        if name.endswith(".linear_attn.conv1d.weight"):
            # the conv channels are the mixed qkv dims, so the V block follows
            # the same head permutation as in_proj_qkv (reference parity)
            q = t[:2 * self.q_dim]
            v = reorder_v_heads(t[2 * self.q_dim:], 0, self.nk,
                                self.nv_per_k, self.hv)
            return torch.cat([q, v], dim=0)
        if name.endswith(".linear_attn.dt_bias"):
            return reorder_v_heads(t.reshape(-1, 1), 0, self.nk,
                                   self.nv_per_k, 1).reshape(-1)
        if name.endswith(".linear_attn.A_log"):
            # the runtime stores -exp(A_log) in V-head order (reference parity)
            r = reorder_v_heads(t.reshape(-1, 1), 0, self.nk,
                                self.nv_per_k, 1).reshape(-1)
            return -torch.exp(r.float())
        if name.endswith((".attn_hyper_connection.hc_norm.weight",
                          ".mlp_hyper_connection.hc_norm.weight",
                          ".hyper_connection_mixer.hc_norm.weight",
                          ".self_attn.q_norm.weight",
                          ".self_attn.k_norm.weight",
                          ".self_attn.indexer.q_layernorm.weight",
                          ".self_attn.indexer.k_layernorm.weight",
                          ".ple.norm_conv.weight",
                          ".ple.norm_key.weight",
                          ".ple.norm_query.weight")):
            # every RMS norm except ssm_norm is stored as 1 + w (reference)
            return t + 1.0
        if name.endswith(".linear_attn.in_proj_z.weight"):
            return reorder_v_heads(t, 0, self.nk, self.nv_per_k, self.hv)
        if name.endswith((".linear_attn.in_proj_a.weight",
                          ".linear_attn.in_proj_b.weight")):
            return reorder_v_heads(t, 0, self.nk, self.nv_per_k, 1)
        if name.endswith(".linear_attn.out_proj.weight"):
            perm = reorder_v_heads(
                torch.arange(self.nv * self.hv).unsqueeze(0), 1,
                self.nk, self.nv_per_k, self.hv).squeeze(0)
            return t.index_select(1, perm)
        return t

    def gguf_name(self, hf_key: str) -> str:
        stripped = hf_key.replace("language_model.", "")
        # same rename other converters apply: the map knows dt_proj, not dt_bias.
        if stripped.endswith(".linear_attn.dt_bias"):
            stripped = stripped.removesuffix(".dt_bias") + ".dt_proj.bias"
        name = self.tmap.get_name(stripped, try_suffixes=(".weight", ".bias"))
        if name is None:
            raise KeyError(f"no GGUF mapping for {hf_key}")
        return name.format(bid=self._bid) if "{bid}" in name else name

    def _ple_handle(self, shard: str):
        from safetensors import safe_open
        h = self.ple_handles.get(shard)
        if h is None:
            h = safe_open(self.ple_shard_dir / shard, framework="pt",
                          device="cpu")
            self.ple_handles[shard] = h
        return h

    def _ple_read_keys(self) -> list[str]:
        prefix = f"{HF_PREFIX}layers.{self.ple_layer}."
        return [prefix + suffix for suffix, _, _ in PLE_JOBS]

    def ple_kv_values(self) -> dict:
        """PLE KV values, built exactly as the runtime class builds them."""
        hp = self.hp
        ngram = int(hp["ngram_size"])
        per = int(hp["heads_per_ngram"])
        n_heads = (ngram - 1) * per
        head_dim = int(hp["ple_embed_dim"]) // n_heads
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            _build_layer_multipliers, _find_nth_prime_after)
        mult = [int(x) for x in _build_layer_multipliers(
            int(hp["vocab_size"]), ngram, 0, int(hp.get("seed", 1234)))]
        pref = f"{HF_PREFIX}layers.{self.ple_layer}.ple.ple_embedding."
        sizes_key, off_key = (pref + "ngram_heads_vocab_sizes",
                              pref + "ngram_heads_offsets")
        if sizes_key in self.weight_map:
            sizes = [int(x) for x in self._handle(
                self.weight_map[sizes_key]).get_tensor(sizes_key).tolist()]
            offsets = [int(x) for x in self._handle(
                self.weight_map[off_key]).get_tensor(off_key).tolist()]
        else:
            sizes, offsets, total = [], [], 0
            for h in range(n_heads):
                s = int(_find_nth_prime_after(
                    int(hp["ngram_vocab_size_base"]) - 1, h + 1))
                sizes.append(s)
                offsets.append(total)
                total += s
        eos = hp.get("eos_token_id", 248044)
        eos = int(eos[0]) if isinstance(eos, list) else int(eos)
        divisor = int(hp.get("make_ngram_vocab_size_divisible_by", 128))
        total = sum(sizes)
        rows = ((total + divisor - 1) // divisor) * divisor
        return {"layers": [self.ple_layer], "ngram_size": ngram,
                "heads_per_ngram": per,
                "conv_kernel": int(hp.get("ple_conv_kernel_size", 4)),
                "eos_token_id": eos,
                "image_token_id": int(hp.get("image_token_id", 248056)),
                "layer_multipliers": mult, "head_offsets": offsets,
                "head_vocab_sizes": sizes, "head_dim": head_dim,
                "rows": rows}

    @staticmethod
    def _ple_quant_type(name: str):
        m = {
            "q4_0": gguf.GGMLQuantizationType.Q4_0,
            "q8_0": gguf.GGMLQuantizationType.Q8_0,
            "q2_0_g128": gguf.GGMLQuantizationType.Q2_0_G128,
            "tq1_0_g128": gguf.GGMLQuantizationType.TQ1_0_G128,
            "q4_0_g128": gguf.GGMLQuantizationType.Q4_0_G128,
        }
        if name not in m:
            raise SystemExit(f"unsupported --ple type {name}")
        return m[name]

    def ple_table_parts(self) -> list[tuple[int, str, str]]:
        """(index, tensor key, shard file) for the n-gram table, index order."""
        pref = f"{HF_PREFIX}layers.{self.ple_layer}.ple.ple_embedding."
        parts = []
        for key, shard in self.weight_map.items():
            if key.startswith(pref + "ngram_embedding.shard_"):
                idx = int(key.split(".shard_")[1].split(".")[0])
                parts.append((idx, key, shard))
        parts.sort()
        return parts

    def _encode_ple_rows(self, rows):
        """Encode a [m, head_dim] float32 torch tensor at self.ple_quant."""
        from gguf.quants import quantize
        qtype = self.ple_quant
        dev = self.ple_device
        if qtype in (gguf.GGMLQuantizationType.Q4_0,
                     gguf.GGMLQuantizationType.Q8_0):
            return quantize(rows.numpy(), qtype).tobytes()
        if qtype == gguf.GGMLQuantizationType.Q4_0_G128:
            from q4_0_g128 import quantize_grouped_torch
            raw, _ = quantize_grouped_torch(rows.to(dev))
            return raw.reshape(-1, raw.shape[-1]).cpu().numpy().tobytes()
        from qwen4exp_proxy import _encode_slice
        codes, scales = _encode_slice(rows.to(dev), 128, self.ple_scale)
        if qtype == gguf.GGMLQuantizationType.TQ1_0_G128:
            q, hh, sc = ptq1_0.repack_bank_ptq1_0(codes, scales)
            raw = ptq1_0.pack_block_bytes(q, hh, sc)
        else:  # Q2_0_G128: [2-byte scale][32-byte 2-bit codes]
            d8 = scales.view(torch.uint8).reshape(*scales.shape, 2)
            raw = torch.cat([d8, codes.reshape(*codes.shape[:-1], 32)], dim=-1)
        return raw.reshape(-1, raw.shape[-1]).cpu().numpy().tobytes()

    def _iter_ple_table_bytes(self):
        pref = f"{HF_PREFIX}layers.{self.ple_layer}.ple.ple_embedding."
        scale_key = pref + "ngram_embedding.weight_scale"
        scale = self._ple_handle(
            self.weight_map[scale_key]).get_tensor(scale_key).float().reshape(())
        mask = getattr(self, "ple_mask", None)
        n_sel = getattr(self, "ple_n_selected", None)
        head_dim = getattr(self, "ple_head_dim", 128)
        n_heads = len(getattr(self, "ple_head_offsets", []))
        sums = np.zeros((n_heads, head_dim), dtype=np.float64) if mask is not None else None
        counts = np.zeros(n_heads, dtype=np.int64)
        row_base = 0
        emitted = 0
        for _, key, shard in self.ple_table_parts():
            t = self._ple_handle(shard).get_tensor(key)
            for a in range(0, t.shape[0], PLE_CHUNK_ROWS):
                b = min(a + PLE_CHUNK_ROWS, t.shape[0])
                rows = t[a:b].float() * scale
                if mask is not None:
                    m = torch.from_numpy(mask[row_base + a : row_base + b])
                    if not bool(m.any()):
                        continue
                    keep = rows[m]
                    if self.ple_fallback is None:
                        ids = np.flatnonzero(mask[row_base + a : row_base + b]) + row_base + a
                        heads = np.searchsorted(self.ple_head_offsets, ids, side="right") - 1
                        fn = keep.numpy().astype(np.float64)
                        for h in range(n_heads):
                            hm = heads == h
                            if hm.any():
                                sums[h] += fn[hm].sum(axis=0)
                                counts[h] += int(hm.sum())
                    rows = keep
                if rows.shape[0]:
                    yield self._encode_ple_rows(rows)
                    emitted += rows.shape[0]
            row_base += t.shape[0]
            del t
        total_rows = row_base
        if mask is not None:
            if self.ple_fallback is not None:
                fb = np.asarray(self.ple_fallback, dtype=np.float32)
                if fb.shape != (n_heads, head_dim):
                    raise SystemExit(
                        f"ple fallback shape {fb.shape} != {(n_heads, head_dim)}")
            else:
                fb = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
            yield self._encode_ple_rows(torch.from_numpy(fb))
            emitted += n_heads
        if emitted != getattr(self, "ple_rows", emitted) or total_rows != getattr(self, "ple_src_rows", total_rows):
            raise RuntimeError(
                f"PLE table emitted {emitted} of {self.ple_rows} rows "
                f"(source {total_rows}, expected {self.ple_src_rows})")

    @staticmethod
    def _ple_table_nbytes(rows: int, head_dim: int,
                          qtype=gguf.GGMLQuantizationType.Q4_0) -> int:
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        if head_dim % block != 0:
            raise SystemExit(
                f"PLE head_dim {head_dim} not divisible by {block} for {qtype}")
        return rows * (head_dim // block) * size

    def export_ple_conv(self, writer):
        """Write the PLE conv/key/value tensors (external --ple table)."""
        ple_layers = sorted({int(k.split(".layers.")[1].split(".")[0])
                             for k in self.weight_map if ".ple." in k})
        if len(ple_layers) != 1:
            raise SystemExit(f"expected one PLE layer, got {ple_layers}")
        il = ple_layers[0]
        prefix = f"{HF_PREFIX}layers.{il}."
        for suffix, enum, kind in PLE_JOBS:
            t = self.read_hf_chunked(prefix + suffix)
            if t.dim() == 3:
                t = t.squeeze(1)
            t = self.apply_v_reorder(prefix + suffix, t)
            data, raw = self.to_body(t, kind)
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, enum)]
            name = name.format(bid=il) + ".weight"
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["out_bytes"] += data.nbytes

    def export_ple(self, writer):
        """Small PLE tensors now; register the table for stream_ple_table."""
        il = self.ple_layer
        prefix = f"{HF_PREFIX}layers.{il}."
        lora = None
        lora_path = getattr(self.args, "ple_lora", "")
        if lora_path:
            lora = torch.load(lora_path, map_location="cpu", weights_only=False)
        for suffix, enum, kind in PLE_JOBS:
            t = self.read_hf_chunked(prefix + suffix)
            if suffix == "ple.conv1d.weight":
                t = t.squeeze(1)
            if lora is not None and suffix in ("ple.key_proj.weight",
                                               "ple.value_proj.weight"):
                tag = "key_proj" if "key_proj" in suffix else "value_proj"
                d = lora[tag]
                delta = (d["B"].float() @ d["A"].float()) * float(d["scale"])
                t = t.float() + delta
                print(f"PLE LoRA merged into {tag}: delta norm {delta.norm().item():.4f}",
                      flush=True)
            t = self.apply_v_reorder(prefix + suffix, t)
            data, raw = self.to_body(t, kind)
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, enum)]
            name = name.format(bid=il) + ".weight"
            t0 = time.time()
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["write_s"] += time.time() - t0
            self.stats["out_bytes"] += data.nbytes
            del t, data
        v = self.ple_kv_values()
        self.ple_src_rows = v["rows"]
        self.ple_head_dim = v["head_dim"]
        self.ple_head_offsets = v["head_offsets"]
        self.ple_fallback = None
        mask_path = getattr(self.args, "ple_compact_mask", "")
        if mask_path:
            mask = np.load(mask_path)
            if mask.shape != (v["rows"],):
                raise SystemExit(
                    f"ple compact mask {mask.shape} != ({v['rows']},)")
            if mask.dtype != bool:
                mask = mask.astype(bool)
            self.ple_mask = mask
            self.ple_n_selected = int(mask.sum())
            n_heads = len(v["head_offsets"])
            sel = np.flatnonzero(mask)
            n_words = (v["rows"] + 31) // 32
            bitmap = np.zeros(n_words, dtype=np.uint32)
            np.bitwise_or.at(bitmap, sel >> 5,
                             (np.uint32(1) << (sel & 31).astype(np.uint32)))
            lut = np.array([bin(i).count("1") for i in range(256)],
                           dtype=np.uint32)
            word_pop = lut[bitmap.view(np.uint8).reshape(-1, 4)].sum(axis=1)
            if int(word_pop.sum()) != self.ple_n_selected:
                raise SystemExit(f"PLE bitmap popcount {int(word_pop.sum())} "
                                 f"!= {self.ple_n_selected} selected")
            prefix = np.zeros(n_words, dtype=np.uint32)
            if n_words > 1:
                np.cumsum(word_pop[:-1], out=prefix[1:])
            fb_path = getattr(self.args, "ple_fallback", "")
            if fb_path:
                self.ple_fallback = np.load(fb_path).astype(np.float32)
            writer.add_array("qwen4exp.ple.row_bitmap", bitmap)
            writer.add_array("qwen4exp.ple.row_prefix", prefix)
            print(f"PLE bitmap {bitmap.nbytes/1e6:.1f} MB + prefix "
                  f"{prefix.nbytes/1e6:.1f} MB", flush=True)
            del bitmap, prefix
            self.ple_rows = self.ple_n_selected + n_heads
            print(f"PLE compact: {self.ple_n_selected}/{v['rows']} selected "
                  f"({100 * self.ple_n_selected / v['rows']:.2f}%), "
                  f"+{n_heads} fallback rows", flush=True)
        else:
            self.ple_mask = None
            self.ple_rows = v["rows"]
        self.ple_table_nbytes = self._ple_table_nbytes(
            self.ple_rows, v["head_dim"], self.ple_quant)
        print(f"PLE: layer {il}, table {self.ple_rows} x {v['head_dim']} "
              f"{self.ple} ({self.ple_scale}, {self.ple_device}) "
              f"-> {self.ple_table_nbytes / 1e9:.2f} GB", flush=True)

    def register_ple_table(self, writer):
        """Register the table last: its data is appended after the spool copy."""
        writer.add_tensor_info(PLE_TABLE, (self.ple_rows, self.ple_head_dim),
                               np.float16, self.ple_table_nbytes,
                               raw_dtype=self.ple_quant)

    def stream_ple_table(self, writer):
        """Append the table bytes; the header already holds its info/offset."""
        if not self.ple_table_nbytes:
            return
        # the table must be the last registered tensor or every offset after
        # it shifts by 28.8 GB (the adapter read table bytes as NaN, 2026-10-03)
        last_keys = list(writer.tensors[-1])
        if not last_keys or last_keys[-1] != PLE_TABLE:
            raise RuntimeError("PLE table is not the last registered tensor")
        fout = writer.fout[0] if isinstance(writer.fout, list) else writer.fout
        written = 0
        for buf in self._iter_ple_table_bytes():
            fout.write(buf)
            written += len(buf)
        if written != self.ple_table_nbytes:
            raise RuntimeError(f"PLE table wrote {written} bytes, expected "
                               f"{self.ple_table_nbytes}")
        self.stats["out_bytes"] += written

    def export_indexer_split(self, writer, il: int, prefix: str):
        """Split index_qk_proj into q/k (converter parity: first n_q rows)."""
        n_q = (int(self.hp["indexer_n_heads"])
               * int(self.hp["indexer_head_dim"]))
        t = self.read_hf_chunked(prefix + "self_attn.indexer.index_qk_proj.weight")
        q, k = t[:n_q], t[n_q:]
        for mat, enum in ((q, "INDEXER_Q_PROJ"), (k, "INDEXER_K_PROJ")):
            data, raw = self.to_body(mat, "q")
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, enum)]
            name = name.format(bid=il) + ".weight"
            t0 = time.time()
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["write_s"] += time.time() - t0
            self.stats["out_bytes"] += data.nbytes
        del t, q, k

    def export_mtp(self, writer):
        """Append the 1-layer MTP/QSA block as blk.L (in-file draft)."""
        L = self.args.layers
        prefix = "mtp.layers.0."
        self._bid = L
        jobs = ([j for j in LAYER_JOBS if j[0] not in GDN_ONLY]
                + FULL_JOBS)
        for suffix, tensor_enum, kind in jobs:
            hf = prefix + suffix
            t = self.read_hf_chunked(hf)
            if (suffix == "mlp.shared_expert_gate.weight"
                    and t.dim() == 2 and t.shape[0] == 1):
                t = t.squeeze(0)
            t = self.apply_v_reorder(hf, t)
            data, raw = self.to_body(t, kind)
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, tensor_enum)]
            name = name.format(bid=L) + ".weight"
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["out_bytes"] += data.nbytes
            del t, data
        self.export_indexer_split(writer, L, prefix)
        self.export_layer_experts(writer, 0, prefix=prefix + "mlp.experts.",
                                  block=L)

        # nextn projections and the hyper-connection head mixer
        extra = (
            ("mtp.pre_fc_norm_embedding.weight", "NEXTN_ENORM", "f32", 1.0),
            ("mtp.pre_fc_norm_hidden.weight", "NEXTN_HNORM", "f32", 1.0),
            ("mtp.hyper_connection_mixer.hc_norm.weight",
             "NEXTN_HC_HEAD_NORM", "f32", 1.0),
            ("mtp.hyper_connection_mixer.input_mix_weight_down.weight",
             "NEXTN_HC_HEAD_DOWN", "f16", 0.0),
            ("mtp.hyper_connection_mixer.input_mix_weight_up.weight",
             "NEXTN_HC_HEAD_UP", "f16", 0.0),
        )
        for hf, tensor_enum, kind, offset in extra:
            t = self.read_hf_chunked(hf)
            if offset:
                t = t + offset
            data, raw = self.to_body(t, kind)
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, tensor_enum)]
            name = name.format(bid=L) + ".weight"
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["out_bytes"] += data.nbytes
            del t, data

        # eh_proj([e ; h_s]) = fc_embedding(e) + fc_hidden(h_s)
        e = self.read_hf_chunked("mtp.fc_embedding.weight")
        h = self.read_hf_chunked("mtp.fc_hidden.weight")
        eh = torch.cat([e, h], dim=1)
        data, raw = self.to_body(eh, "f16")
        name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.NEXTN_EH_PROJ].format(bid=L)
        name += ".weight"
        if raw is None:
            writer.add_tensor(name, data)
        else:
            writer.add_tensor(name, data, raw_dtype=raw)
        self.stats["out_bytes"] += data.nbytes
        del e, h, eh, data
        print(f"MTP: appended blk.{L} (nextn_predict_layers=1)", flush=True)

    def export_layer_experts(self, writer, il: int, prefix: str | None = None,
                             block: int | None = None):
        """MoE banks for one layer, streamed one expert at a time.

        Peak is one expert's fp8 (~25 MB) + one repack (~14 MB) + the
        accumulated output bytes (~0.55 GB/layer total).  Stacking all 512
        experts as fp32 (the first version) peaked ~20 GB and OOMed a
        30 GB host twice — never again.
        """
        import gc

        import numpy as np
        from qwen4exp_proxy import dequant_fp8_block as _dq
        if prefix is None:
            prefix = f"{HF_PREFIX}layers.{il}.mlp.experts."
        if block is None:
            block = il
        n_exp = int(self.hp["num_experts"])
        kind = self.args.experts
        dev = self.experts_device
        use_dev = dev.type != "cpu"
        if self.scion_dir is not None:
            return self._export_scion_experts(writer, il, block)
        bufs = {"gate": [], "up": [], "down": []}
        t_exp = 0.0

        def _expert(key: str) -> torch.Tensor:
            w = self._handle(self.weight_map[key]).get_tensor(key)
            si = self._handle(self.weight_map[key + "_scale_inv"]).get_tensor(key + "_scale_inv")
            if use_dev:
                w, si = w.to(dev), si.to(dev)
            return _dq(w, si)

        for e in range(n_exp):
            g = _expert(f"{prefix}{e}.gate_proj.weight")
            u = _expert(f"{prefix}{e}.up_proj.weight")
            d = _expert(f"{prefix}{e}.down_proj.weight")
            self.stats["in_bytes"] += (g.numel() + u.numel() + d.numel())
            for proj, mat in (("gate", g), ("up", u), ("down", d)):
                t0 = time.time()
                if kind == "f16":
                    raw = mat.to(torch.float16).cpu().numpy()
                else:
                    if kind == "ptq1_0":
                        codes, scales = _encode_slice(mat, 128, "lloyd")
                        q, hh, s = ptq1_0.repack_bank_ptq1_0(codes, scales)
                        raw = ptq1_0.pack_block_bytes(q, hh, s)
                    else:
                        wsums = None
                        if self.expert_imatrix:
                            base = f"blk.{il}.ffn_{proj}_exps.weight"
                            sums = self.expert_imatrix.get(base)
                            n_in = mat.shape[-1]
                            if sums is not None and sums.size >= (e + 1) * n_in:
                                wsums = torch.from_numpy(
                                    sums[e * n_in:(e + 1) * n_in].copy())
                        if getattr(self.args, "expert_quant", "lloyd") == "lsq4":
                            codes, scales = _encode_slice_lsq4(
                                mat, 128, weights=wsums)
                        else:
                            codes, scales = _encode_slice(mat, 128, "lloyd")
                        d8 = scales.view(torch.uint8).reshape(
                            *scales.shape, 2)
                        raw = torch.cat(
                            [d8, codes.reshape(*codes.shape[:-1], 32)],
                            dim=-1)
                    del codes, scales
                t_exp += time.time() - t0
                if kind == "f16":
                    bufs[proj].append(raw)
                else:
                    bufs[proj].append(raw.cpu().numpy() if use_dev else raw.numpy())
                del raw
            del g, u, d
        self.stats["quant_s"] += t_exp
        gc.collect()
        for proj in ("gate", "up", "down"):
            raw = np.stack(bufs[proj], axis=0)
            # gguf-py reads the last dim as nblocks*type_size: flatten the
            # (ngroups, blockbytes) axes or the file gains a phantom dim.
            raw = raw.reshape(*raw.shape[:-2], raw.shape[-2] * raw.shape[-1])
            # The gguf-py enum keeps the legacy names; type 143 is TQ1_0_g128
            # (TQ1_0 packing at g128) and type 142 is Q2_0_g128 (Q2_0 codec
            # at g128).  The numeric ids are what the file carries.
            qt_cls = gguf.GGMLQuantizationType
            qt = (getattr(qt_cls, "PTQ1_0", qt_cls.TQ1_0_G128) if kind == "ptq1_0"
                  else (None if kind == "f16"
                        else getattr(qt_cls, "PQ2_0", qt_cls.Q2_0_G128)))
            gguf_key = {"gate": "FFN_GATE_EXP", "up": "FFN_UP_EXP",
                        "down": "FFN_DOWN_EXP"}[proj]
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, gguf_key)]
            name = name.format(bid=block) + ".weight"
            t0 = time.time()
            if kind == "f16":
                writer.add_tensor(name, np.stack(bufs[proj], axis=0))
            else:
                writer.add_tensor(name, raw, raw_dtype=qt)
            self.stats["write_s"] += time.time() - t0
            self.stats["out_bytes"] += raw.nbytes
            del raw
        gc.collect()

    def _export_scion_native_experts(self, writer, il: int, block: int | None = None):
        """Native mixed-precision ternary experts.

        T0 base bank: PTQ1_0 blocks (type 143) with block scale d = row scale;
        per-expert column scale and fold vectors as side tensors (the fold
        epilogue and column pre-scale live in the qwen4exp graph).
        T1 q9 bank: TQ9_0 blocks (type 144, 54 B / 128: two base-3 trit planes
        + fp16 group scale), merged base+fold(+adapters) weights.
        Per-expert picks come from --scion-picks; the last layer is all-q9.
        """
        import gc
        import sys

        import numpy as np
        import torch
        calib = (Path(__file__).resolve().parents[3]
                 / "scion-train-qwen4-2026-12/calib")
        sys.path.insert(0, str(calib))
        from ptq1_0 import pack_trits_ptq1_0, pack_block_bytes
        from pack_scion import unpack_trits

        if block is None:
            block = il
        path = self.scion_dir / f"layer{il:02d}.pack.pt"
        d = torch.load(path, map_location="cpu")
        n_exp = int(d["gu_pack"].shape[0])
        n_ff = int(self.hp["moe_intermediate_size"])
        n_embd = int(self.hp["hidden_size"])
        n_layers = int(self.args.layers)
        is_last = (il == n_layers - 1)
        has_ad = bool(d.get("has_adapters", False))
        qt_cls = gguf.GGMLQuantizationType
        PTQ1 = getattr(qt_cls, "PTQ1_0")
        TQ9 = getattr(qt_cls, "TQ9_0")

        if il in getattr(self, "fp16_layers", set()):
            # Exact BF16 experts as F16 tensors (standard graph path; no side tensors).
            bf16_dir = Path(os.environ.get("SCION_WORK", "work")) / "models-qwen4/qwen4-35b-bf16"
            bidx = json.loads((bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
            from safetensors import safe_open as _so

            def _bf16(key):
                with _so(str(bf16_dir / bidx[key]), framework="pt", device="cpu") as f:
                    return f.get_tensor(key)

            gu_key = f"model.language_model.layers.{il}.mlp.experts.gate_up_proj"
            dn_key = f"model.language_model.layers.{il}.mlp.experts.down_proj"
            gu_w = _bf16(gu_key).to(torch.float16).numpy()
            dn_w = _bf16(dn_key).to(torch.float16).numpy()
            writer.add_tensor(f"blk.{il}.ffn_gate_up_exps.weight", np.ascontiguousarray(gu_w))
            writer.add_tensor(f"blk.{il}.ffn_down_exps.weight", np.ascontiguousarray(dn_w))
            self.stats["out_bytes"] += gu_w.nbytes + dn_w.nbytes
            print(f"  layer {il}: FP16 exact experts ({gu_w.shape} + {dn_w.shape})", flush=True)
            del d, gu_w, dn_w
            return

        mu_x = d["mu_x"].float()
        mu_x_sq = (mu_x ** 2).sum().clamp_min(1e-12)
        mu_h = d["mu_h"].float()
        mu_h_sq = (mu_h ** 2).sum(-1, keepdim=True).clamp_min(1e-12)
        gu_row_all = d["gu_row"]
        gu_col_all = d["gu_col"]
        dn_row_all = d["dn_row"]
        dn_col_all = d["dn_col"]
        if self.distill is not None and il in self.distill.get("scales", {}):
            sc = self.distill["scales"][il]
            _blend = float(getattr(self.args, "distill_blend", 1.0))
            if _blend >= 1.0:
                gu_row_all, gu_col_all = sc["gu_row"], sc["gu_col"]
                dn_row_all, dn_col_all = sc["dn_row"], sc["dn_col"]
            else:
                gu_row_all = d["gu_row"].float() + _blend * (sc["gu_row"].float() - d["gu_row"].float())
                gu_col_all = d["gu_col"].float() + _blend * (sc["gu_col"].float() - d["gu_col"].float())
                dn_row_all = d["dn_row"].float() + _blend * (sc["dn_row"].float() - d["dn_row"].float())
                dn_col_all = d["dn_col"].float() + _blend * (sc["dn_col"].float() - d["dn_col"].float())
            print(f"  layer {il}: distill scales applied", flush=True)

        def pack_base(t, row_h):
            out, inn = t.shape
            nb = inn // 128
            tb = t.reshape(out, nb, 128)
            qs, qh = pack_trits_ptq1_0(tb)
            scales = row_h[:, None].expand(out, nb).contiguous().to(torch.float16)
            return pack_block_bytes(qs, qh, scales).reshape(out, nb * 28).numpy()

        def pack_flat26(t):
            u = (t.to(torch.int32) + 1)
            u5 = u[..., :125].reshape(*u.shape[:-1], 25, 5)
            b_full = ((((u5[..., 0] * 3 + u5[..., 1]) * 3 + u5[..., 2]) * 3
                       + u5[..., 3]) * 3 + u5[..., 4]).to(torch.uint8)
            last = u[..., 125:128]
            b_last = (last[..., 0] * 81 + last[..., 1] * 27
                      + last[..., 2] * 9).to(torch.uint8)[..., None]
            return torch.cat([b_full, b_last], dim=-1)

        def pack_q9(w):
            out, inn = w.shape
            nb = inn // 128
            gv = w.reshape(out, nb, 128)
            dsc = (gv.abs().amax(-1, keepdim=True) / 4.0).clamp_min(1e-12).half()
            safe = dsc.float() > 0
            denom = torch.where(safe, dsc.float(), torch.ones_like(dsc.float()))
            q = torch.where(safe, torch.clamp(torch.round(gv / denom), -4, 4),
                            torch.zeros_like(gv))
            tb = torch.clamp(torch.round(q / 3.0), -1, 1)
            ta = q - 3.0 * tb
            ba = pack_flat26(ta)
            bb = pack_flat26(tb)
            db = dsc.view(torch.uint8).reshape(out, nb, 2)
            return torch.cat([ba, bb, db], dim=-1).reshape(out, nb * 54).numpy()

        def ada_mat(suf, e):
            tt = unpack_trits(d[f"{suf}_pack"][e:e + 1], int(d[f"{suf}_n"]),
                              tuple(d[f"{suf}_shape"]))[0].float()
            return (d[f"{suf}_row"][e].float()[:, None]
                    * d[f"{suf}_col"][e].float()[None, :] * tt)

        def merged(tag, e):
            t = unpack_trits(d[f"{tag}_pack"][e:e + 1], int(d[f"{tag}_n"]),
                             tuple(d[f"{tag}_shape"]))[0].float()
            w = (d[f"{tag}_row"][e].float()[:, None]
                 * d[f"{tag}_col"][e].float()[None, :] * t)
            if tag == "gu":
                w = w + ((d["gu_fold_v"][e].float()[:, None] * mu_x[None, :]) / mu_x_sq)
                if has_ad:
                    w = w + ada_mat("gu_ada", e) @ ada_mat("gu_adb", e)
            else:
                muh = mu_h[e]
                w = w + ((d["dn_fold_v"][e].float()[:, None] * muh[None, :]) / mu_h_sq[e])
                if has_ad:
                    w = w + ada_mat("dn_ada", e) @ ada_mat("dn_adb", e)
            return w

        base_set = [e for e in range(n_exp)
                    if e not in self.scion_native_picks.get(il, set())]
        q9_list = [e for e in range(n_exp) if e not in set(base_set)]
        if not base_set:
            raise SystemExit(f"layer {il}: all experts picked for q9; keep at least one base expert")

        t0 = time.time()
        gu_b = dn_b = gu_q = dn_q = None
        if base_set:
            gu_b = np.empty((len(base_set), 2 * n_ff, (n_embd // 128) * 28), dtype=np.uint8)
            dn_b = np.empty((len(base_set), n_embd, (n_ff // 128) * 28), dtype=np.uint8)
            for k, e in enumerate(base_set):
                gu_t = unpack_trits(d["gu_pack"][e:e + 1], int(d["gu_n"]),
                                    tuple(d["gu_shape"]))[0]
                gu_b[k] = pack_base(gu_t, gu_row_all[e])
                del gu_t
                dn_t = unpack_trits(d["dn_pack"][e:e + 1], int(d["dn_n"]),
                                    tuple(d["dn_shape"]))[0]
                dn_b[k] = pack_base(dn_t, dn_row_all[e])
                del dn_t
        if q9_list:
            gu_q = np.empty((len(q9_list), 2 * n_ff, (n_embd // 128) * 54), dtype=np.uint8)
            dn_q = np.empty((len(q9_list), n_embd, (n_ff // 128) * 54), dtype=np.uint8)
            for k, e in enumerate(q9_list):
                gu_q[k] = pack_q9(merged("gu", e))
                dn_q[k] = pack_q9(merged("dn", e))
        self.stats["quant_s"] += time.time() - t0

        def add(name, arr, raw=None):
            arr = np.ascontiguousarray(arr)
            if raw is not None:
                writer.add_tensor(name, arr, raw_dtype=raw)
            else:
                writer.add_tensor(name, arr)
            self.stats["out_bytes"] += arr.nbytes

        if base_set:
            add(f"blk.{il}.ffn_gate_up_exps.weight", gu_b, PTQ1)
            add(f"blk.{il}.ffn_down_exps.weight", dn_b, PTQ1)
        if q9_list:
            add(f"blk.{il}.ffn_gate_up_exps_q9.weight", gu_q, TQ9)
            add(f"blk.{il}.ffn_down_exps_q9.weight", dn_q, TQ9)

        float_dir = getattr(self.args, "scion_float_adapters_dir", "")
        float_path = (Path(float_dir) / f"layer{il:02d}-adapter.pt") if float_dir else None
        if float_path is not None and float_path.exists():
            fsd = torch.load(float_path, map_location="cpu")

            def _f16(x, shape):
                return x.float().reshape(shape).numpy().astype(np.float16)

            add(f"blk.{il}.scion_gu_ada.weight", _f16(fsd["gu_A"], (n_exp, 2 * n_ff, fsd["gu_A"].shape[-1])))
            add(f"blk.{il}.scion_gu_adb.weight", _f16(fsd["gu_B"], (n_exp, fsd["gu_B"].shape[1], n_embd)))
            add(f"blk.{il}.scion_dn_ada.weight", _f16(fsd["dn_A"], (n_exp, n_embd, fsd["dn_A"].shape[-1])))
            add(f"blk.{il}.scion_dn_adb.weight", _f16(fsd["dn_B"], (n_exp, fsd["dn_B"].shape[1], n_ff)))
            print(f"  layer {il}: float adapters from {float_path}", flush=True)
        elif has_ad:
            R = int(d.get("rank", 16))

            def ada_dense(suf, e):
                tt = unpack_trits(d[f"{suf}_pack"][e:e + 1], int(d[f"{suf}_n"]),
                                  tuple(d[f"{suf}_shape"]))[0].float()
                return (d[f"{suf}_row"][e].float()[:, None]
                        * d[f"{suf}_col"][e].float()[None, :] * tt).numpy().astype(np.float16)

            gu_ada = np.empty((n_exp, 2 * n_ff, R), dtype=np.float16)
            gu_adb = np.empty((n_exp, R, n_embd), dtype=np.float16)
            dn_ada = np.empty((n_exp, n_embd, R), dtype=np.float16)
            dn_adb = np.empty((n_exp, R, n_ff), dtype=np.float16)
            for e in range(n_exp):
                gu_ada[e] = ada_dense("gu_ada", e)
                gu_adb[e] = ada_dense("gu_adb", e)
                dn_ada[e] = ada_dense("dn_ada", e)
                dn_adb[e] = ada_dense("dn_adb", e)
            add(f"blk.{il}.scion_gu_ada.weight", gu_ada)
            add(f"blk.{il}.scion_gu_adb.weight", gu_adb)
            add(f"blk.{il}.scion_dn_ada.weight", dn_ada)
            add(f"blk.{il}.scion_dn_adb.weight", dn_adb)

        if base_set:
            add(f"blk.{il}.scion_gu_col.weight", gu_col_all.float().to(torch.float16).numpy())
            add(f"blk.{il}.scion_gu_fold.weight", d["gu_fold_v"].float().numpy())
            add(f"blk.{il}.scion_dn_col.weight", dn_col_all.float().to(torch.float16).numpy())
            add(f"blk.{il}.scion_dn_fold.weight", d["dn_fold_v"].float().numpy())
            add(f"blk.{il}.scion_mu_h.weight", (mu_h / mu_h_sq).float().numpy())
            add(f"blk.{il}.scion_mu_x.weight", (mu_x / mu_x_sq).float().numpy())
            base_map = np.zeros(n_exp, dtype=np.int32)
            q9_map = np.zeros(n_exp, dtype=np.int32)
            vb = np.zeros(n_exp, dtype=np.float32)
            vq = np.zeros(n_exp, dtype=np.float32)
            for k, e in enumerate(base_set):
                base_map[e] = k
                vb[e] = 1.0
            for k, e in enumerate(q9_list):
                q9_map[e] = k
                vq[e] = 1.0
            add(f"blk.{il}.scion_base_map.weight", base_map)
            add(f"blk.{il}.scion_q9_map.weight", q9_map)
            add(f"blk.{il}.scion_base_valid.weight", vb)
            add(f"blk.{il}.scion_q9_valid.weight", vq)

        print(f"  scion native layer {il}: base {len(base_set)} (PTQ1_0) "
              f"q9 {len(q9_list)} (TQ9_0) adapters {'yes' if has_ad else 'no'} "
              f"{time.time()-t0:.1f}s", flush=True)
        del gu_b, dn_b, gu_q, dn_q, d
        gc.collect()

    def _export_scion_experts(self, writer, il: int, block: int | None = None):
        """Write experts from a packed centered-ternary Scion layer file.

        Reconstructs W_hat + rank-16 adapter + the rank-1 centering fold, then
        re-quantizes to the requested GGUF type. No per-expert bias is needed.
        """
        if getattr(self, "scion_native", False):
            return self._export_scion_native_experts(writer, il, block)
        import gc
        import sys

        import numpy as np
        import torch

        calib = (Path(__file__).resolve().parents[3]
                 / "scion-train-qwen4-2026-12/calib")
        sys.path.insert(0, str(calib))
        from pack_scion import unpack_trits

        if block is None:
            block = il
        path = self.scion_dir / f"layer{il:02d}.pack.pt"
        d = torch.load(path, map_location="cpu")
        if "gu_fold_v" not in d:
            raise SystemExit(f"{path}: missing gu_fold_v; re-pack with the "
                             f"fold-v packer")
        n_exp = int(d["gu_pack"].shape[0])
        n_ff = int(self.hp["moe_intermediate_size"])
        kind = self.args.experts
        has_ad = bool(d.get("has_adapters", False))
        float_ad = None
        if il == 39 and getattr(self.args, "scion_float_adapter39", ""):
            float_ad = torch.load(self.args.scion_float_adapter39, map_location="cpu")
            print(f"  layer39 float adapters from {self.args.scion_float_adapter39}", flush=True)
        dev = self.experts_device
        mu_x = d["mu_x"].float()
        mu_x_sq = (mu_x ** 2).sum().clamp_min(1e-12)

        def rec(tag: str, e: int) -> torch.Tensor:
            t = unpack_trits(d[f"{tag}_pack"][e:e + 1], int(d[f"{tag}_n"]),
                             tuple(d[f"{tag}_shape"]))[0].float()
            w = (d[f"{tag}_row"][e].float()[:, None]
                 * d[f"{tag}_col"][e].float()[None, :] * t)
            if has_ad:
                def _ada(suffix: str) -> torch.Tensor:
                    tt = unpack_trits(d[f"{suffix}_pack"][e:e + 1],
                                      int(d[f"{suffix}_n"]),
                                      tuple(d[f"{suffix}_shape"]))[0].float()
                    return (d[f"{suffix}_row"][e].float()[:, None]
                            * d[f"{suffix}_col"][e].float()[None, :] * tt)
                A = _ada("gu_ada" if tag == "gu" else "dn_ada")
                B = _ada("gu_adb" if tag == "gu" else "dn_adb")
                w = w + A @ B
            elif float_ad is not None:
                A = float_ad["gu_A"][e].float() if tag == "gu" else float_ad["dn_A"][e].float()
                B = float_ad["gu_B"][e].float() if tag == "gu" else float_ad["dn_B"][e].float()
                w = w + A @ B
            return w

        def fold(tag: str, e: int) -> torch.Tensor:
            v = d[f"{tag}_fold_v"][e].float()
            if tag == "gu":
                return v[:, None] * mu_x[None, :] / mu_x_sq
            muh = d["mu_h"][e].float()
            return v[:, None] * muh[None, :] / (muh ** 2).sum().clamp_min(1e-12)

        bufs = {"gate": [], "up": [], "down": []}
        t_exp = 0.0
        for e in range(n_exp):
            wg = rec("gu", e) + fold("gu", e)
            gate, up = wg[:n_ff], wg[n_ff:2 * n_ff]
            wd = rec("dn", e) + fold("dn", e)
            self.stats["in_bytes"] += int(wg.numel() + wd.numel())
            for proj, mat in (("gate", gate), ("up", up), ("down", wd)):
                t0 = time.time()
                if kind == "f16":
                    raw = mat.to(torch.float16).numpy()
                else:
                    mat = mat.to(dev)
                    codes, scales = _encode_slice(mat, 128, "lloyd")
                    if kind == "ptq1_0":
                        q, hh, s = ptq1_0.repack_bank_ptq1_0(codes, scales)
                        raw = ptq1_0.pack_block_bytes(q, hh, s)
                    else:
                        d8 = scales.view(torch.uint8).reshape(*scales.shape, 2)
                        raw = torch.cat([d8, codes.reshape(*codes.shape[:-1], 32)],
                                        dim=-1)
                    raw = raw.cpu().numpy() if dev.type != "cpu" else raw.numpy()
                    del codes, scales
                t_exp += time.time() - t0
                bufs[proj].append(raw)
                del raw
            del wg, wd, gate, up
        self.stats["quant_s"] += t_exp
        gc.collect()

        for proj in ("gate", "up", "down"):
            raw = np.stack(bufs[proj], axis=0)
            raw = raw.reshape(*raw.shape[:-2], raw.shape[-2] * raw.shape[-1])
            qt_cls = gguf.GGMLQuantizationType
            qt = (getattr(qt_cls, "PTQ1_0", getattr(qt_cls, "TQ1_0_G128", None))
                  if kind == "ptq1_0"
                  else (None if kind == "f16"
                        else getattr(qt_cls, "PQ2_0", getattr(qt_cls, "Q2_0_G128", None))))
            if kind != "f16" and qt is None:
                raise SystemExit("gguf-py lacks the Scion ternary type id")
            gguf_key = {"gate": "FFN_GATE_EXP", "up": "FFN_UP_EXP",
                        "down": "FFN_DOWN_EXP"}[proj]
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, gguf_key)]
            name = name.format(bid=block) + ".weight"
            if kind == "f16":
                writer.add_tensor(name, raw)
            else:
                writer.add_tensor(name, raw, raw_dtype=qt)
            self.stats["out_bytes"] += raw.nbytes
            del raw
        del d
        gc.collect()
        print(f"  scion experts layer {il}: {n_exp} experts, {kind}, "
              f"{t_exp:.1f}s encode", flush=True)

    def layer_jobs(self, il: int):
        """(prefix, is_full, jobs) for one layer; shared by run and the plan."""
        prefix = f"{HF_PREFIX}layers.{il}."
        is_full = self.layer_types[il] == "full_attention"
        jobs = ([j for j in LAYER_JOBS if j[0] not in GDN_ONLY]
                + FULL_JOBS) if is_full else LAYER_JOBS
        return prefix, is_full, jobs

    def _read_keys(self, il: int):
        """Every HF key (incl. ``_scale_inv``) the export reads for layer il."""
        prefix, is_full, jobs = self.layer_jobs(il)
        keys = [prefix + suffix for suffix, _, _ in jobs]
        if is_full:
            keys.append(prefix + "self_attn.indexer.index_qk_proj.weight")
        if self.scion_dir is None:
            for e in range(int(self.hp["num_experts"])):
                for p in ("gate_proj", "up_proj", "down_proj"):
                    keys.append(f"{prefix}mlp.experts.{e}.{p}.weight")
        return keys

    def _mtp_keys(self) -> list[str]:
        prefix = "mtp.layers.0."
        jobs = ([j for j in LAYER_JOBS if j[0] not in GDN_ONLY]
                + FULL_JOBS)
        keys = [prefix + suffix for suffix, _, _ in jobs]
        keys.append(prefix + "self_attn.indexer.index_qk_proj.weight")
        for e in range(int(self.hp["num_experts"])):
            for p in ("gate_proj", "up_proj", "down_proj"):
                keys.append(f"{prefix}mlp.experts.{e}.{p}.weight")
        for hf in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
                   "mtp.pre_fc_norm_embedding.weight",
                   "mtp.pre_fc_norm_hidden.weight",
                   "mtp.hyper_connection_mixer.hc_norm.weight",
                   "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                   "mtp.hyper_connection_mixer.input_mix_weight_up.weight"):
            keys.append(hf)
        return keys

    def _plan_shard_release(self) -> dict:
        """Last layer that reads each source shard (shared tensors -> layers)."""
        last: dict[str, int] = {}
        for il in range(self.args.layers):
            for k in self._read_keys(il):
                for kk in (k, k + "_scale_inv"):
                    s = self.weight_map.get(kk)
                    if s is not None:
                        last[s] = il
        if self.mtp:
            for k in self._mtp_keys():
                for kk in (k, k + "_scale_inv"):
                    s = self.weight_map.get(kk)
                    if s is not None:
                        last[s] = self.args.layers + 1
        for hf, _, _ in SHARED_JOBS:
            for kk in (hf, hf + "_scale_inv"):
                s = self.weight_map.get(kk)
                if s is not None:
                    last[s] = self.args.layers
        if self.ple != "none":
            for k in self._ple_read_keys():
                for kk in (k, k + "_scale_inv"):
                    s = self.weight_map.get(kk)
                    if s is not None:
                        last[s] = self.args.layers
            # n-gram shards are read while streaming, after every release pass
            for _, _, s in self.ple_table_parts():
                last.pop(s, None)
        return last

    def _release_shards(self, done_through: int):
        """Close + unlink source shards whose last use is <= done_through.

        The 48-layer mirror + output + spool do not fit this box's disk at
        once; releasing each shard after its last tensor keeps the mirror
        footprint bounded.  ``--keep-shards`` protects basenames (the prep
        passes the pre-existing prefix/PLE set so local work survives).
        """
        if not self.shard_last:
            return
        import gc
        for s in [s for s, last in self.shard_last.items()
                  if last <= done_through]:
            self.handles.pop(s, None)
            gc.collect()
            if s in self.keep_shards:
                continue
            try:
                os.unlink(self.shard_dir / s)
                self.stats["released"] = self.stats.get("released", 0) + 1
            except OSError:
                pass

    def _check_branch_targets(self):
        """Refuse a checkpoint whose attention branches do not match the layers."""
        for (il, target) in self.pairs:
            is_full = self.layer_types[il] == "full_attention"
            if target == "attn_output.weight" and not is_full:
                raise SystemExit(
                    f"branches: layer {il} is not full attention but carries "
                    f"{target}")
            if target == "ssm_out.weight" and is_full:
                raise SystemExit(
                    f"branches: layer {il} is full attention but carries "
                    f"{target}")

    def branch_factors(self, down, up):
        from export_branches_lora import deploy_weights
        return deploy_weights(down, up, self.args.branch_quant,
                              self.args.deploy_quant)

    def export_adapter(self, writer):
        """Write the deployed branch factors + adapter metadata (single file).

        Tensor names follow the LoRA container conventions: ``lora_a`` is the
        down factor (numpy [rank, in] -> ggml ne [in, rank]) and ``lora_b``
        the up factor.  ``blk.N.ffn_moe_out.weight`` is the fork's virtual
        MoE-output target (anchored at ``ffn_gate_inp``); ``attn_output`` /
        ``ssm_out`` are ordinary LoRA targets of the two attention kinds.
        """
        from export_branches_lora import add_factor, pack_q1_0_g128  # noqa: F401
        # general.type stays MODEL: the embedded loader requires that.
        writer.add_bool("adapter.embedded", True)
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", 0.0)
        writer.add_string("adapter.recipe",
                          self.args.adapter_recipe or "qwen4exp corrections")
        writer.add_string("adapter.source", str(self.args.branches))
        raw_qtype = None
        if self.args.branch_dtype == "q1_0_g128":
            raw_qtype = gguf.GGMLQuantizationType.Q1_0_g128
        n_pairs = 0
        for (il, target), t in sorted(self.pairs.items()):
            down, up = self.branch_factors(t["down"], t["up"])
            add_factor(writer, f"blk.{il}.{target}.lora_a", down,
                       self.args.branch_dtype, raw_qtype)
            add_factor(writer, f"blk.{il}.{target}.lora_b", up,
                       self.args.branch_dtype, raw_qtype)
            n_pairs += 1
        if self.n_ignored_bias:
            print(f"adapter: dropped {self.n_ignored_bias} balance_bias "
                  f"tensor(s) (training-time shaping)")
        print(f"adapter: {n_pairs} branch pairs embedded "
              f"({self.args.branch_dtype}, deploy "
              f"{self.args.branch_quant}/{self.args.deploy_quant}); "
              f"{len(self.routers)} trained routers in the body")

    def write_kv(self, writer):
        hp = self.hp
        L = self.args.layers
        total = L + (1 if self.mtp else 0)
        w = writer
        w.add_type(gguf.GGUFType.MODEL)
        w.add_name(f"qwen4exp {L}-layer export prototype ({self.args.experts})"
                   + (" + MTP" if self.mtp else ""))
        # gguf-py renamed the file-type enum entries; keep the legacy names
        # when present so the QFN path is unchanged, otherwise use TQ.
        ftype_cls = gguf.LlamaFileType
        ftype = {
            "ptq1_0": getattr(ftype_cls, "MOSTLY_PTQ1_0", ftype_cls.MOSTLY_TQ1_0),
            "pq2_0": getattr(ftype_cls, "MOSTLY_PQ2_0", ftype_cls.MOSTLY_TQ2_0),
            "f16": ftype_cls.MOSTLY_F16,
        }[self.args.experts]
        w.add_file_type(ftype.value if hasattr(ftype, "value") else int(ftype))
        w.add_vocab_size(int(hp["vocab_size"]))
        w.add_context_length(int(hp.get("max_position_embeddings", 262144)))
        w.add_embedding_length(int(hp["hidden_size"]))
        w.add_block_count(total)
        if self.mtp:
            w.add_nextn_predict_layers(1)
        w.add_head_count(int(hp["num_attention_heads"]))
        w.add_head_count_kv(int(hp["num_key_value_heads"]))
        w.add_key_length(int(hp.get("head_dim", 256)))
        w.add_value_length(int(hp.get("head_dim", 256)))
        w.add_layer_norm_rms_eps(float(hp.get("rms_norm_eps", 1e-6)))
        w.add_rope_dimension_count(int(hp["head_dim"] * 0.25))
        w.add_rope_freq_base(10000000.0)
        w.add_rope_dimension_sections([11, 11, 10, 0])
        w.add_expert_count(int(hp["num_experts"]))
        used = int(hp["num_experts_per_tok"])
        w.add_expert_used_count(used)
        if getattr(self, "scion_native", False):
            w.add_key_value("qwen4exp.scion_native", 1, gguf.GGUFValueType.UINT32)
        w.add_expert_feed_forward_length(int(hp["moe_intermediate_size"]))
        w.add_expert_shared_feed_forward_length(
            int(hp["shared_expert_intermediate_size"]))
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        w.add_ssm_conv_kernel(int(hp["linear_conv_kernel_dim"]))
        w.add_ssm_inner_size(int(hp["linear_num_value_heads"])
                             * int(hp.get("linear_value_head_dim", 128)))
        w.add_ssm_state_size(int(hp.get("linear_key_head_dim", 128)))
        w.add_ssm_time_step_rank(int(hp["linear_num_value_heads"]))
        w.add_ssm_group_count(int(hp["linear_num_key_heads"]))
        w.add_full_attention_interval(int(hp.get("full_attention_interval", 4)))
        ratios = [0 if self.layer_types[i] != "full_attention"
                  else int(hp.get("indexer_compress_ratio", 4))
                  for i in range(L)]
        if self.mtp:
            ratios.append(int(hp.get("indexer_compress_ratio", 4)))
        w.add_attention_compress_ratios(ratios)
        w.add_hyper_connection_count(int(hp["hc_count"]))
        w.add_hyper_connection_low_rank(int(hp["hc_lowrank"]))
        w.add_indexer_head_count(int(hp["indexer_n_heads"]))
        w.add_indexer_key_length(int(hp["indexer_head_dim"]))
        w.add_indexer_top_k(int(hp["indexer_budget"]))
        v = self.ple_kv_values()
        w.add_key_value("qwen4exp.embedding_length_per_layer_input",
                        v["head_dim"], gguf.GGUFValueType.UINT32)
        w.add_key_value("qwen4exp.ple.layers", v["layers"],
                        gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
        for key, val in (("ngram_size", v["ngram_size"]),
                         ("heads_per_ngram", v["heads_per_ngram"]),
                         ("conv_kernel", v["conv_kernel"]),
                         ("eos_token_id", v["eos_token_id"]),
                         ("image_token_id", v["image_token_id"])):
            w.add_key_value(f"qwen4exp.ple.{key}", val,
                            gguf.GGUFValueType.UINT32)
        for key in ("layer_multipliers", "head_offsets",
                    "head_vocab_sizes"):
            w.add_key_value(f"qwen4exp.ple.{key}", v[key],
                            gguf.GGUFValueType.ARRAY,
                            gguf.GGUFValueType.UINT64)

    def write_tokenizer(self, writer):
        vocab = json.loads((self.model_dir / "vocab.json").read_text())
        merges_txt = (self.model_dir / "merges.txt").read_text().splitlines()
        merges = [l for l in merges_txt
                  if l and not l.startswith("#version")]  # real merges only
        tokens = [None] * len(vocab)
        for tok, i in vocab.items():
            tokens[i] = tok.encode("utf-8")
        # HF vocab_size (248320) exceeds vocab.json (248044): the reference
        # file appends the 33 added_tokens then [PAD<id>] placeholders, all
        # CONTROL type.  Reproduce verbatim (added tokens from tokenizer.json).
        tjson = json.loads((self.model_dir / "tokenizer.json").read_text())
        added = sorted(tjson.get("added_tokens", []), key=lambda d: d["id"])
        n_vocab = int(self.hp["vocab_size"])
        assert len(tokens) + 0 == len(vocab)
        for d in added:
            assert d["id"] == len(tokens), (d["id"], len(tokens))
            tokens.append(d["content"].encode("utf-8"))
        while len(tokens) < n_vocab:
            tokens.append(f"[PAD{len(tokens)}]".encode("utf-8"))
        assert len(tokens) == n_vocab, (len(tokens), n_vocab)
        types = [1] * len(vocab) + [3] * (n_vocab - len(vocab))
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("qwen35")
        writer.add_token_list(tokens)
        writer.add_token_types(types)
        writer.add_token_merges([m.encode("utf-8") for m in merges])
        writer.add_bos_token_id(248044)
        writer.add_eos_token_id(248046)
        writer.add_pad_token_id(248044)
        writer.add_add_bos_token(False)
        sv = gguf.SpecialVocab(self.model_dir, load_merges=False)
        sv.add_to_gguf(writer)

    def run(self):
        t_start = time.time()
        # The PLE table is registered without a tensor and streamed after the
        # regular tensors; the writer must spool the regular tensors so
        # write_tensors_to_file() does not assert on the table's empty TensorInfo.
        use_temp_file = (getattr(self.args, "use_temp_file", False)
                         or self.ple != "none")
        writer = gguf.GGUFWriter(
            str(self.args.out), ARCH,
            use_temp_file=use_temp_file)
        if getattr(self.args, "mtp_only", False):
            self.export_mtp(writer)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            print(f"MTP-only: wrote {self.args.out}", flush=True)
            return
        self.write_kv(writer)
        self.write_tokenizer(writer)
        for il in range(self.args.layers):
            self._bid = il
            prefix, is_full, jobs = self.layer_jobs(il)
            for suffix, tensor_enum, kind in jobs:
                hf = prefix + suffix
                t = self.layer_tensor(il, suffix, hf)
                if suffix == "linear_attn.conv1d.weight" and t.dim() == 3:
                    t = t.squeeze(1)
                if (suffix == "mlp.shared_expert_gate.weight"
                        and t.dim() == 2 and t.shape[0] == 1):
                    t = t.squeeze(0)
                t = self.apply_v_reorder(hf, t)
                data, raw = self.to_body(t, kind)
                gguf_key = getattr(gguf.MODEL_TENSOR, tensor_enum)
                name = gguf.TENSOR_NAMES[gguf_key].format(bid=il)
                name += ".bias" if suffix == "linear_attn.dt_bias" else (
                    "" if suffix == "linear_attn.A_log" else ".weight")
                t0 = time.time()
                if raw is None:
                    writer.add_tensor(name, data)
                else:
                    writer.add_tensor(name, data, raw_dtype=raw)
                self.stats["write_s"] += time.time() - t0
                self.stats["out_bytes"] += data.nbytes
                del t, data
            if is_full:
                self.export_indexer_split(writer, il, prefix)
            self.export_layer_experts(writer, il)
            self._release_shards(il)
        if self.mtp:
            self.export_mtp(writer)
            self._release_shards(self.args.layers + 1)
        for hf, tensor_enum, kind in SHARED_JOBS:
            if hf in self.norm_overrides:
                ov = self.norm_overrides[hf]
                blend = float(getattr(self.args, "distill_blend", 1.0))
                if blend >= 1.0:
                    t = ov.clone()
                else:
                    _b = self.read_hf_chunked(hf).float()
                    t = _b + blend * (ov.float() - _b)
            else:
                t = self.read_hf_chunked(hf)
            t = self.apply_v_reorder(hf, t)
            data, raw = self.to_body(t, kind)
            name = gguf.TENSOR_NAMES[getattr(gguf.MODEL_TENSOR, tensor_enum)]
            name += ".weight"
            t0 = time.time()
            if raw is None:
                writer.add_tensor(name, data)
            else:
                writer.add_tensor(name, data, raw_dtype=raw)
            self.stats["write_s"] += time.time() - t0
            self.stats["out_bytes"] += data.nbytes
        if self.ple != "none":
            t0 = time.time()
            self.export_ple(writer)
            self.stats["write_s"] += time.time() - t0
        else:
            # The engine still creates the PLE conv tensor (the table is
            # supplied by --ple sidecar), so the model file must carry it.
            t0 = time.time()
            self.export_ple_conv(writer)
            self.stats["write_s"] += time.time() - t0
        self._release_shards(self.args.layers)
        if self.pairs:
            t0 = time.time()
            self.export_adapter(writer)
            self.stats["write_s"] += time.time() - t0
        if self.ple != "none":
            # last registration: the table data is appended after the spool copy
            self.register_ple_table(writer)
        t0 = time.time()
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        if self.ple != "none":
            t1 = time.time()
            self.stream_ple_table(writer)
            self.stats["write_s"] += time.time() - t1
        writer.close()
        self.stats["write_s"] += time.time() - t0
        total = time.time() - t_start
        s = self.stats
        import resource
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"export done in {total:.1f}s "
              f"(read {s['read_s']:.1f} / dequant {s['dequant_s']:.1f} / "
              f"quant {s['quant_s']:.1f} / write {s['write_s']:.1f})")
        rel = f"; released {s['released']} shard(s)" if s.get("released") else ""
        print(f"in {s['in_bytes'] / 1e9:.2f} GB fp8 -> "
              f"out {s['out_bytes'] / 1e9:.2f} GB on disk; "
              f"peak RSS {peak_gb:.1f} GB{rel}")
        per_layer = total / self.args.layers
        proj = per_layer * self.args.layers
        print(f"per-layer {per_layer:.1f}s -> {self.args.layers}-layer total ~{proj / 60:.0f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--experts", choices=["ptq1_0", "pq2_0", "f16"], default="ptq1_0")
    ap.add_argument("--expert-quant", choices=["lloyd", "lsq4"], default="lloyd",
                    help="expert scale rule for pq2_0: 3-level Lloyd (shipped) "
                         "or 4-level LSQ (uses the +2 code)")
    ap.add_argument("--expert-imatrix", default="",
                    help="imatrix GGUF with .in_sum2 entries; weights the lsq4 "
                         "expert scale solve")
    ap.add_argument("--scion-dir", default="",
                    help="directory of packed Scion layerNN.pack.pt files; "
                         "replaces the FP8 expert tensors with the centered "
                         "ternary + adapters, folded into exportable weights")
    ap.add_argument("--scion-float-adapter39", default="",
                    help="float adapter checkpoint (gu_A/gu_B/dn_A/dn_B) merged "
                         "into layer 39 experts at export (PTQ-aware trained)")
    ap.add_argument("--scion-native", action="store_true",
                    help="native mixed-precision ternary experts: PTQ1_0 base "
                         "bank + TQ9_0 picked-expert bank + fold side tensors; "
                         "last layer all TQ9_0; sets expert_used_count=16")
    ap.add_argument("--scion-picks", default="",
                    help="JSON file with {\"picks\": [[layer, expert], ...]} "
                         "for the q9 bank (--scion-native)")
    ap.add_argument("--scion-float-adapters-dir", default="",
                    help="directory with layerXX-adapter.pt float adapters "
                         "(gu_A/gu_B/dn_A/dn_B) exported as f16 side tensors "
                         "(--scion-native); takes priority over packed adapters")
    ap.add_argument("--distill-blend", type=float, default=1.0,
                    help="WiSE blend factor for distillation delta (1.0=full)")
    ap.add_argument("--fp16-layers", default="",
                    help="comma-separated layer indices whose experts are "
                         "exported as exact F16 BF16 weights (--scion-native)")
    ap.add_argument("--distill-checkpoint", default="",
                    help="distillation checkpoint (scales/norms/lora) from "
                         "train_distill_e2e.py; native expert scales + norm "
                         "overrides + merged attention LoRA")
    ap.add_argument("--body", choices=["f16", "q8_0", "q6_k"], default="f16")
    ap.add_argument("--branches", default="none",
                    help="path to a trained branch+router checkpoint (.pt) to "
                         "embed as a single-file adapter; 'none' = no "
                         "corrections")
    ap.add_argument("--branch-dtype", choices=["f16", "q1_0_g128"],
                    default="f16",
                    help="adapter factor storage (q1_0_g128 needs the fork "
                         "gguf-py, which is already on the path)")
    ap.add_argument("--branch-quant", choices=["g128", "rank", "none"],
                    default="g128", help="deployed branch format")
    ap.add_argument("--deploy-quant", choices=["lloyd", "absmean"],
                    default="lloyd", help="scale rule for ternarising")
    ap.add_argument("--routers", choices=["replace", "none"], default="replace",
                    help="replace ffn_gate_inp with the checkpoint's trained "
                         "router (exact numeric merge)")
    ap.add_argument("--adapter-recipe", default="",
                    help="provenance string written to adapter.recipe")
    ap.add_argument("--experts-device", choices=["auto", "cpu", "cuda"],
                    default="auto",
                    help="device for the expert dequant/Lloyd/PTQ1_0 encode; "
                         "auto uses CUDA/ROCm when available (the encode is "
                         "~93%% of the full export)")
    ap.add_argument("--use-temp-file", action="store_true",
                    help="spool tensor data to a spooled temp file (TMPDIR) "
                         "instead of holding it in RAM; required past ~40 "
                         "layers (point TMPDIR at a disk path, not tmpfs)")
    ap.add_argument("--release-shards", choices=["none", "all"], default="none",
                    help="unlink each source shard after its last tensor is "
                         "read; needed when mirror + output + spool exceed the "
                         "disk (re-download to restore; --keep-shards protects)")
    ap.add_argument("--mtp", action="store_true",
                    help="append the 1-layer MTP/QSA block as blk.L (in-file draft)")
    ap.add_argument("--mtp-only", action="store_true",
                    help="write only the MTP tensors (for splicing into an existing model)")
    ap.add_argument("--ple", choices=["none", "q4_0", "q4_0_g128", "q8_0", "q2_0_g128", "tq1_0_g128"],
                    default="none",
                    help="export the PLE layer's small tensors + n-gram table; "
                         "q4_0 is the current release baseline, tq1_0_g128 the "
                         "smallest ternary table, q2_0_g128 the 2-bit container")
    ap.add_argument("--ple-scale", choices=["lloyd", "absmean"], default="lloyd",
                    help="scale rule for the ternary PLE table")
    ap.add_argument("--ple-device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="device for the ternary PLE encode; auto uses CUDA/ROCm")
    ap.add_argument("--ple-compact-mask", default="",
                    help="npy bool mask of table rows to keep; exports a "
                         "compact table (selected + per-head fallback rows) and "
                         "a qwen4exp.ple.row_map remap array")
    ap.add_argument("--ple-lora", default="",
                    help="optional torch .pt with key_proj/value_proj LoRA A/B/scale "
                         "trained on the compact table; merged before export")
    ap.add_argument("--ple-fallback", default="",
                    help="optional npy float32 [n_heads, head_dim] fallback rows "
                         "(default: per-head mean of the selected rows)")
    ap.add_argument("--ple-shard-dir", default="",
                    help="directory holding the n-gram table shards (default: "
                         "model-dir/shards; point it at a mirror that keeps "
                         "the table when the body mirror releases shards)")
    ap.add_argument("--keep-shards", default="",
                    help="comma-separated shard basenames never unlinked "
                         "(the prep passes the pre-existing prefix/PLE set)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Exporter(args).run()


if __name__ == "__main__":
    main()
