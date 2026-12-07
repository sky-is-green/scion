"""Streaming compact loader for the QFN FP8 export.

Builds the 48-layer model on the meta device, loads only the 5.29B dense
parameters (bf16), then encodes the 120.8B frozen experts one layer at a time
into 2-bit `CompactBank`s.  The dense body lives on one GPU; compact banks are
split between the second GPU and host RAM so the first step fits a 2x20 GB +
30 GB box.

This is a measurement path, not a production trainer: the point is to get one
real forward/backward/step number for Q-G2 before deciding where Q2 runs.
"""

from __future__ import annotations

import gc
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from moe.qwen4exp_proxy import (
    CompactBank,
    _expert_state,
    _install_compact_dispatch,
    _load_index,
    _q4_text_config,
    collect_ple_ids,
    compact_experts_forward,
    fp8_prefix_plan,
    load_ple_rows_gguf,
    patch_experts,
    patch_indexer,
    sparse_ple_construction,
)


def _dev_compact_forward(self, hidden_states, top_k_index, top_k_weights):
    """Run the compact experts on the bank's device and return to the caller."""
    dev = self._compact_gu.codes.device
    if hidden_states.device != dev:
        h = hidden_states.to(dev)
        idx = top_k_index.to(dev)
        w = top_k_weights.to(dev)
        out = compact_experts_forward(self, h, idx, w)
        return out.to(hidden_states.device)
    return compact_experts_forward(self, hidden_states, top_k_index, top_k_weights)


def load_compact_qfn(model_dir: str | Path, shard_dir: str | Path | None,
                     ple_gguf: str | Path, ple_ids: torch.Tensor,
                     n_layers: int = 48, dense_device: str = "cuda:0",
                     expert_device: str = "cuda:1",
                     expert_gpu_layers: set[int] | None = None,
                     expert_gpu0_count: int | None = None,
                     compact_mask=None, fallback_rows=None,
                     group: int = 128, quant: str = "lloyd",
                     bank_cache: str | Path | None = None,
                     verbose: bool = True):
    """Return a model whose dense weights are on `dense_device` and experts are
    frozen compact banks on `expert_device` or CPU."""
    from safetensors import safe_open
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel

    model_dir = Path(model_dir)
    shard_dir = Path(shard_dir) if shard_dir else (
        model_dir / "shards" if (model_dir / "shards").is_dir() else model_dir)
    patch_indexer()
    patch_experts(group)
    tcfg = _q4_text_config(model_dir)
    n_layers = min(int(n_layers), int(tcfg.num_hidden_layers))
    tcfg.num_hidden_layers = n_layers
    tcfg.layer_types = list(tcfg.layer_types)[:n_layers]
    if hasattr(tcfg, "mtp_num_hidden_layers"):
        tcfg.mtp_num_hidden_layers = 0
    plan = fp8_prefix_plan(n_layers, model_dir, include_ple=True)

    # 1. meta model; experts are empty so to_empty() does not allocate 242 GB
    with torch.device("meta"):
        with sparse_ple_construction():
            model = Qwen4ExpTextModel(tcfg)
    for layer in model.layers:
        m = layer.mlp.experts
        m.gate_up_proj = nn.Parameter(torch.empty(0), requires_grad=False)
        m.down_proj = nn.Parameter(torch.empty(0), requires_grad=False)
        for attr in ("gate_up_proj_scale_inv", "down_proj_scale_inv"):
            if hasattr(m, attr):
                delattr(m, attr)
    model.to_empty(device="cpu")

    # 2. dense parameters from the FP8 shards (5.29B bf16, ~10.6 GB)
    handles: dict[str, object] = {}

    def open_shard(shard: str):
        h = handles.get(shard)
        if h is None:
            h = handles[shard] = safe_open(str(shard_dir / shard),
                                           framework="pt", device="cpu")
        return h

    from moe.qwen4exp_proxy import dequant_fp8_block
    state = {}
    for key, shard in plan["tensors"].items():
        stripped = (key[len("model.language_model."):]
                    if key.startswith("model.language_model.") else key)
        if ".mlp.experts." in stripped:
            continue
        if "ngram_embedding.shard_" in stripped or stripped.endswith("ngram_embedding.weight_scale"):
            continue
        t = open_shard(shard).get_tensor(key)
        if key.endswith(".weight") and (key + "_scale_inv") in plan["tensors"]:
            t = dequant_fp8_block(
                t, open_shard(plan["tensors"][key + "_scale_inv"]).get_tensor(key + "_scale_inv")
            ).to(torch.bfloat16)
        state[stripped] = t
        if verbose and len(state) % 200 == 0:
            print(f"dense: {len(state)} tensors", flush=True)
    if "lm_head.weight" in state:
        head = state["lm_head.weight"]
        model.lm_head = nn.Linear(tcfg.hidden_size, head.shape[0], bias=False)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    gc.collect()
    if verbose:
        print(f"dense loaded: {len(missing)} missing, {len(unexpected)} unexpected", flush=True)

    # 3. PLE rows from the Scion GGUF, while the model is still on CPU
    batches = [ple_ids[i:i + 1] for i in range(ple_ids.shape[0])]
    needed = collect_ple_ids(model, batches)
    for layer_idx in plan["ple_layers"]:
        layer = model.layers[layer_idx]
        tab = layer.ple.ple_embedding.ngram_embedding
        tab.out_dtype = torch.bfloat16
        if compact_mask is not None:
            sel = np.asarray(compact_mask)[needed.numpy()]
            sel_ids = needed[torch.from_numpy(sel)]
            _, sel_rows = load_ple_rows_gguf(sel_ids, ple_gguf, layer_idx=layer_idx,
                                             dtype=torch.bfloat16)
            emb = layer.ple.ple_embedding
            tab.set_compact_rows(needed, sel_rows, sel,
                                 emb.ngram_heads_offsets.cpu().numpy(),
                                 fallback_rows)
            print(f"PLE compact: {int(sel.sum())} selected / {needed.numel()} "
                  f"needed rows, {tab.fallback.shape[0]} fallback rows", flush=True)
        else:
            ids_sorted, rows = load_ple_rows_gguf(needed, ple_gguf, layer_idx=layer_idx,
                                                  dtype=torch.bfloat16)
            tab.set_rows(ids_sorted, rows)
        if verbose:
            print(f"PLE layer {layer_idx}: {tab.n_rows()} rows", flush=True)

    # 4. dense body to GPU0 (the compact banks are not here)
    model.to(dense_device)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. stream the experts: one layer's bf16 banks (5 GB) at a time, encode on
    # GPU0, keep only codes+scales; place on GPU1 or host RAM
    full_map = _load_index(model_dir)
    if expert_gpu_layers is None:
        expert_gpu_layers = set(range(16, 32))
    for expert_i, layer_idx in enumerate(plan["expert_layers"]):
        banks = _expert_state(layer_idx, int(tcfg.num_experts),
                              int(tcfg.moe_intermediate_size), int(tcfg.hidden_size),
                              full_map, open_shard, torch.bfloat16)
        layer = model.layers[layer_idx]
        m = layer.mlp.experts
        if expert_gpu0_count is not None:
            target = dense_device if expert_i < expert_gpu0_count else expert_device
        else:
            target = expert_device if layer_idx in expert_gpu_layers else "cpu"
        for name, attr in (("gate_up_proj", "_compact_gu"), ("down_proj", "_compact_dn")):
            w = banks[f"layers.{layer_idx}.mlp.experts.{name}"]
            cache_path = (Path(bank_cache) / f"L{layer_idx}_{name}_{group}_{quant}.pt"
                          if bank_cache else None)
            if cache_path is not None and cache_path.exists():
                d = torch.load(cache_path, map_location="cpu")
                bank = CompactBank(d["codes"], d["scales"], group, torch.bfloat16)
                w_gpu = None
            else:
                try:
                    w_gpu = w.to(dense_device, non_blocking=False)
                    bank = CompactBank.from_tensor(w_gpu, group, quant, chunk=4)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bank = CompactBank.from_tensor(w, group, quant, chunk=4)
                    w_gpu = None
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"codes": bank.codes.cpu(), "scales": bank.scales.cpu()}, cache_path)
            try:
                bank = bank.to(target)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                bank = bank.to("cpu")
                target = "cpu"
            setattr(m, attr, bank)
            setattr(m, name, nn.Parameter(torch.empty(0), requires_grad=False))
            del w, w_gpu, bank
        m._compact = True
        _install_compact_dispatch(m)
        m.forward = types.MethodType(_dev_compact_forward, m)
        del banks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if verbose and (layer_idx == 0 or (layer_idx + 1) % 4 == 0 or layer_idx + 1 == n_layers):
            print(f"compact experts: {layer_idx + 1}/{n_layers} "
                  f"(layer {layer_idx} -> {target})", flush=True)
    return model
