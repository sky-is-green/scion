#!/usr/bin/env python3
"""Diagnostic: task-eval attach order (adapter first, then branches)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_loop import LoopAdapter, LoopConfig
from moe.qwen4exp_proxy import attach_branches

WORK = Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work")
text = "A man is sitting on a roof. he is using wrap to wrap a pair of skis."
tok = Tokenizer.from_file(str(WORK / "models-qwen4/slice-4l-ple/tokenizer.json"))
ids = tok.encode(text).ids
ple_ids = torch.tensor([ids], dtype=torch.long)

model = load_compact_qfn(
    WORK / "models-qwen4/qwen4-35b-fp8", None,
    WORK / "models-qwen4/qwen4-35b-q4g128ple.gguf", ple_ids,
    n_layers=40, dense_device="cuda:1", expert_device="cuda:0",
    expert_gpu_layers=set(range(40)), expert_gpu0_count=20,
    compact_mask=np.load(WORK / "qwen4-training/ple_selected_mixed42.npy"),
    fallback_rows=torch.from_numpy(np.load(
        WORK / "qwen4-training/ple_fallback_mixed42.npy")).float(),
    bank_cache=WORK / "qwen4-training/cache")
model.eval()
x = torch.tensor([ids], device="cuda:1")

cfg = LoopConfig(**json.loads((WORK / "qwen4-training/branch-g128-loop-300/loop_config.json").read_text()))
ad = LoopAdapter(model, cfg)
ad.attach()
ad.to("cuda:1")
ad.load_state_dict(torch.load(WORK / "qwen4-training/branch-g128-loop-300/loop_adapter.pt",
                              map_location="cpu"))
ad._active = False
print("adapter attached, branch params before:", flush=True)

ns = SimpleNamespace(rank=512, branch_quant="g128", branch_target="both",
                     quant="lloyd", branch_gate="none", freeze_router=True)
attach_branches(model, ns)
sd = torch.load(WORK / "qwen4-training/branch-g128-300/branches.pt",
                map_location="cpu")
missing, unexpected = model.load_state_dict(sd, strict=False)
print("load missing", len(missing), "unexpected", len(unexpected), flush=True)
br = [(n, p) for n, p in model.named_parameters() if ".branch." in n]
print("branch params", len(br), "first", br[0][0], flush=True)
print("branch absmean %.3e" % float(sum(p.abs().mean() for _, p in br) / len(br)),
      flush=True)

orig = ad._orig_forward
with torch.no_grad():
    base = model.lm_head(orig(input_ids=x, use_cache=False).last_hidden_state).float()
    on = model.lm_head(orig(input_ids=x, use_cache=False).last_hidden_state).float()
print("max |on-base|", float((on - base).abs().max()), flush=True)

with torch.no_grad():
    for _, p in br:
        p.zero_()
    zero = model.lm_head(orig(input_ids=x, use_cache=False).last_hidden_state).float()
print("zero vs base bit-equal", bool(torch.equal(zero, base)), flush=True)

# restore and check again
for n, p in br:
    p.copy_(sd[n])
with torch.no_grad():
    back = model.lm_head(orig(input_ids=x, use_cache=False).last_hidden_state).float()
print("restored max |back-base|", float((back - base).abs().max()), flush=True)
