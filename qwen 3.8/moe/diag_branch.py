#!/usr/bin/env python3
"""Diagnostic: do the loaded correction branches change the logits?"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_proxy import attach_branches

WORK = Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work")
text = "A man is sitting on a roof. he is using wrap to wrap a pair of skis."
tok = Tokenizer.from_file(str(WORK / "models-qwen4/slice-4l-ple/tokenizer.json"))
ids = tok.encode(text).ids
print("ids", len(ids), flush=True)
ple_ids = torch.tensor([ids], dtype=torch.long)  # [1, S]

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

with torch.no_grad():
    h = model(input_ids=x, use_cache=False).last_hidden_state
    base = model.lm_head(h).float()
print("base logits", float(base.abs().mean()), flush=True)

ns = SimpleNamespace(rank=512, branch_quant="g128", branch_target="both",
                     quant="lloyd", branch_gate="none", freeze_router=True)
attach_branches(model, ns)
sd = torch.load(WORK / "qwen4-training/branch-g128-300/branches.pt",
                map_location="cpu")
missing, unexpected = model.load_state_dict(sd, strict=False)
print("load missing", len(missing), "unexpected", len(unexpected), flush=True)
br = [(n, p) for n, p in model.named_parameters() if ".branch." in n]
print("branch params", len(br),
      "absmean %.3e" % float(sum(p.abs().mean() for _, p in br) / len(br)),
      flush=True)

with torch.no_grad():
    h = model(input_ids=x, use_cache=False).last_hidden_state
    on = model.lm_head(h).float()
print("on  logits", float(on.abs().mean()), flush=True)
print("max |on-base|", float((on - base).abs().max()),
      "mean |on-base|", float((on - base).abs().mean()), flush=True)

with torch.no_grad():
    for _, p in br:
        p.zero_()
    h = model(input_ids=x, use_cache=False).last_hidden_state
    zero = model.lm_head(h).float()
print("zero max |zero-base|", float((zero - base).abs().max()), flush=True)
print("zero vs base bit-equal", bool(torch.equal(zero, base)), flush=True)
