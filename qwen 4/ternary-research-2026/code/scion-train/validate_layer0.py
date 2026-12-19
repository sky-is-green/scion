"""Validate the centered ternary layer 0 on the tokens actually routed to each expert."""
import os, sys, json
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F
from safetensors import safe_open

WORK = "/home/penis/Desktop/work"
BF16 = f"{WORK}/models-qwen4/qwen4-35b-bf16"
TERN = f"{WORK}/scion-train-qwen4-2026-12/s1/ternary/layer00.pt"
sys.path.insert(0, f"{WORK}/scion/qwen 3.8/moe")
from qwen4exp_proxy import load_prefix, text_layers  # noqa

dev = torch.device("cuda")
model, missing, unexpected = load_prefix(1, device="cpu", model_dir=BF16)
idx = json.load(open(f"{BF16}/model.safetensors.index.json"))["weight_map"]
state = {}
handles = {}
for key in missing:
    full = f"model.language_model.{key}"
    sh = idx[full]
    if sh not in handles:
        handles[sh] = safe_open(f"{BF16}/{sh}", framework="pt", device="cpu")
    state[key] = handles[sh].get_tensor(full)
if state:
    model.load_state_dict(state, strict=False)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BF16, trust_remote_code=True)
ids = tok(open(f"{WORK}/corpora/wikitext2-train.txt").read()[:200000],
          return_tensors="pt", add_special_tokens=False).input_ids[:, :8192].to(dev)
model.to(dev).eval()
captured = {}
def hook(module, arguments, kwargs):
    x = arguments[0] if arguments else kwargs.get("hidden_states")
    if x is not None: captured["x"] = x.detach()
h = text_layers(model)[0].mlp.register_forward_pre_hook(hook, with_kwargs=True)
with torch.no_grad():
    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
h.remove()
x = captured["x"].reshape(-1, captured["x"].shape[-1]).float()
_, _, selected = text_layers(model)[0].mlp.gate(x.to(torch.bfloat16))
print("x", tuple(x.shape), "topk", selected.shape, flush=True)

d = {k: (v.to(dev) if torch.is_tensor(v) else v)
     for k, v in torch.load(TERN, map_location="cpu").items()}
def get(name):
    with safe_open(f"{BF16}/{idx[name]}", framework="pt", device="cpu") as f:
        return f.get_tensor(name).float().to(dev)
gu_w = get("model.language_model.layers.0.mlp.experts.gate_up_proj")
dn_w = get("model.language_model.layers.0.mlp.experts.down_proj")
mu_x = d["mu_x"]

def mlp_ref(x, e):
    z = x @ gu_w[e].T; gate, up = z.chunk(2, -1)
    h = F.silu(gate) * up
    return h @ dn_w[e].T

def mlp_centered(x, e):
    gu = d["gate_up_a"][e][:, None] * d["gate_up_c"][e][None, :] * d["gate_up_t"][e].float()
    dn = d["down_a"][e][:, None] * d["down_c"][e][None, :] * d["down_t"][e].float()
    z = (x - mu_x) @ gu.T + d["gate_up_bias"][e]
    gate, up = z.chunk(2, -1)
    h = F.silu(gate) * up
    return (h - d["mu_h"][e]) @ dn.T + d["down_bias"][e]

def mlp_uncentered(x, e):
    gu = d["gate_up_a"][e][:, None] * d["gate_up_c"][e][None, :] * d["gate_up_t"][e].float()
    dn = d["down_a"][e][:, None] * d["down_c"][e][None, :] * d["down_t"][e].float()
    z = x @ gu.T; gate, up = z.chunk(2, -1)
    h = F.silu(gate) * up
    return h @ dn.T

rows = []
for e in range(gu_w.shape[0]):
    t = torch.nonzero((selected == e).any(-1), as_tuple=False).flatten()
    if t.numel() < 16:
        continue
    xx = x[t]
    y0 = mlp_ref(xx, e)
    yc = mlp_centered(xx, e)
    yu = mlp_uncentered(xx, e)
    rows.append((e, t.numel(), float((yc-y0).norm()/y0.norm()), float((yu-y0).norm()/y0.norm())))
print("experts", len(rows))
print("centered mean out", sum(r[2] for r in rows)/len(rows), "uncentered mean out", sum(r[3] for r in rows)/len(rows))
print("best centered", sorted(rows, key=lambda r:r[2])[:3])
print("worst centered", sorted(rows, key=lambda r:r[2])[-3:])
