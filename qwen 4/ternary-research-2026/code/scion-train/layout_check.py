"""Verify the BF16 stacked-expert layout against the FP8 per-expert source.

Checks gate/up split order and down orientation on layer 0, expert 0.
CPU/disk only.
"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
import torch
from safetensors import safe_open

WORK = "/home/penis/Desktop/work"
sys.path.insert(0, f"{WORK}/scion/qwen 3.8/moe")
from scion_vq2_probe import load_expert  # FP8 per-expert loader

BF16 = f"{WORK}/models-qwen4/qwen4-35b-bf16"
FP8 = f"{WORK}/models-qwen4/qwen4-35b-fp8"


def ret(a, b):
    a = a.float(); b = b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def cos(a, b):
    a = a.float().flatten(); b = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


idx_b = json.load(open(f"{BF16}/model.safetensors.index.json"))["weight_map"]
idx_f = json.load(open(f"{FP8}/model.safetensors.index.json"))["weight_map"]

key_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
key_dn = "model.language_model.layers.0.mlp.experts.down_proj"
with safe_open(f"{BF16}/{idx_b[key_gu]}", framework="pt", device="cpu") as f:
    gu = f.get_tensor(key_gu).float()
with safe_open(f"{BF16}/{idx_b[key_dn]}", framework="pt", device="cpu") as f:
    dn = f.get_tensor(key_dn).float()
print("bf16 gate_up", tuple(gu.shape), "down", tuple(dn.shape))

w = load_expert(idx_f, 0, 0)
fg, fu, fd = w["gate_proj"].float(), w["up_proj"].float(), w["down_proj"].float()
print("fp8 gate", tuple(fg.shape), "up", tuple(fu.shape), "down", tuple(fd.shape))

# gate/up may be concatenated [gate; up] or [up; gate].
a, b = gu[0][:512], gu[0][512:]
print("split [0:512] vs fp8 gate: rel", ret(a, fg), "cos", cos(a, fg))
print("split [0:512] vs fp8 up:   rel", ret(a, fu), "cos", cos(a, fu))
print("split [512:] vs fp8 gate: rel", ret(b, fg), "cos", cos(b, fg))
print("split [512:] vs fp8 up:   rel", ret(b, fu), "cos", cos(b, fu))
print("down expert0 rel", ret(dn[0], fd), "cos", cos(dn[0], fd))
print("down expert0 transposed rel", ret(dn[0].T, fd), "cos", cos(dn[0].T, fd))
