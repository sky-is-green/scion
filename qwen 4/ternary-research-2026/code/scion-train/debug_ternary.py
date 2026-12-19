"""Debug: compare HF routed experts vs TernaryExperts on the same tokens."""
import os, sys, json
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F
from safetensors import safe_open

WORK = "/home/penis/Desktop/work"
BF16 = f"{WORK}/models-qwen4/qwen4-35b-bf16"
sys.path.insert(0, f"{WORK}/scion/qwen 3.8/moe")
sys.path.insert(0, f"{WORK}/scion-train-qwen4-2026-12/calib")
from qwen4exp_proxy import load_prefix, text_layers  # noqa
from validate_layers import TernaryExperts  # noqa

dev = torch.device("cuda")
model, missing, _ = load_prefix(1, device="cpu", model_dir=BF16)
idx = json.load(open(f"{BF16}/model.safetensors.index.json"))["weight_map"]
state, handles = {}, {}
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
ids = tok(open(f"{WORK}/corpora/wikitext2-test.txt").read()[:200000],
          return_tensors="pt", add_special_tokens=False).input_ids[:, :512].to(dev)
model.to(dev).eval()
cap = {}
h = text_layers(model)[0].mlp.register_forward_pre_hook(
    lambda m, a, kw: cap.__setitem__("x", (a[0] if a else kw.get("hidden_states")).detach()),
    with_kwargs=True)
with torch.no_grad():
    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
h.remove()
x = cap["x"].reshape(-1, cap["x"].shape[-1])
mlp = text_layers(model)[0].mlp
_, weights, selected = mlp.gate(x)
print("x", tuple(x.shape), "selected", tuple(selected.shape), "weights", tuple(weights.shape))

with torch.no_grad():
    y_ref = mlp.experts(x, selected, weights)
packed = torch.load(f"{WORK}/scion-train-qwen4-2026-12/s1/packed-smoke/layer00.pack.pt",
                    map_location="cpu")

# config is not stored on experts; pass a tiny shim with hidden_act
class C: hidden_act = "silu"
ter = TernaryExperts(packed, C, dev)
with torch.no_grad():
    y_ter = ter(x, selected, weights)
print("ref", tuple(y_ref.shape), float(y_ref.float().norm()), "ter", tuple(y_ter.shape), float(y_ter.float().norm()))
print("rel", float((y_ter.float()-y_ref.float()).norm()/y_ref.float().norm()))
print("ref0", y_ref[0, :8].tolist())
print("ter0", y_ter[0, :8].tolist())

# Per-expert 0 check
e = 0
mask = F.one_hot(selected, num_classes=256).permute(2, 1, 0)
top_k_pos, token_idx = torch.where(mask[e])
print("expert0 tokens", token_idx.numel(), "pos", top_k_pos[:5].tolist())
cur = x[token_idx]
with torch.no_grad():
    gate, up = torch.chunk(F.linear(cur, mlp.experts.gate_up_proj[e]), 2, -1)
    hh = mlp.experts.act_fn(gate) * up
    yr = F.linear(hh, mlp.experts.down_proj[e])
    xc = cur.float() - packed["mu_x"].to(dev)
    t = ter._w("gu", e).to(torch.float32)
    z = ((xc * ter.gu_col[e]) @ t.T) * ter.gu_row[e] + ter.gu_bias[e]
    g2, u2 = z.chunk(2, -1)
    h2 = ter.act_fn(g2) * u2
    hc = h2 - ter.mu_h[e]
    t = ter._w("dn", e).to(torch.float32)
    y2 = ((hc * ter.dn_col[e]) @ t.T) * ter.dn_row[e] + ter.dn_bias[e]
    if ter.has_adapters:
        y2 = y2 + ter._delta("dn", e, hc)
print("expert0 out rel", float((y2-yr.float()).norm()/yr.float().norm()))
print("expert0 ref", yr[0, :6].tolist())
print("expert0 ter", y2[0, :6].tolist())
zr = F.linear(cur, mlp.experts.gate_up_proj[e])
print("gate rel", float((z[:, :512]-zr[:, :512]).norm()/zr[:, :512].norm()))
# Base vs adapter on the same held-out tokens.
tgu = ter._w("gu", e).float()
z_base = ((xc * ter.gu_col[e]) @ tgu.T) * ter.gu_row[e] + ter.gu_bias[e]
gb, ub = z_base.chunk(2, -1)
hb = ter.act_fn(gb) * ub
tdn = ter._w("dn", e).float()
yb = ((hb - ter.mu_h[e]) * ter.dn_col[e]) @ tdn.T * ter.dn_row[e] + ter.dn_bias[e]
ya = y2
print("expert0 base rel", float((yb-yr.float()).norm()/yr.float().norm()),
      "adapter rel", float((ya-yr.float()).norm()/yr.float().norm()))
print("gate base rel", float((z_base[:, :512]-zr[:, :512]).norm()/zr[:, :512].norm()),
      "gate ad rel", float((z[:, :512]-zr[:, :512]).norm()/zr[:, :512].norm()))
print("z norm ref/ter", float(zr.norm()), float(z.norm()),
      "h ref/ter", float((mlp.experts.act_fn(zr[:, :512])*zr[:, 512:]).norm()),
      float(h2.norm()), "hc", float(hc.norm()), "mu_h", float(ter.mu_h[e].norm()))
print("y ref/base", float(yr.float().norm()), float((hc @ (ter.dn_row[e][:, None]*ter.dn_col[e][None, :]*ter._w('dn', e).float()).T + ter.dn_bias[e]).norm()))
print("dn_row", float(ter.dn_row[e].abs().mean()), "dn_col", float(ter.dn_col[e].abs().mean()),
      "dn_t absmean", float(ter._w('dn', e).float().abs().mean()), "dn_bias", float(ter.dn_bias[e].norm()))
ad = ter._delta("dn", e, hc)
a_dbg = ter._w("dn_ada", e).float(); b_dbg = ter._w("dn_adb", e).float()
D_dbg = a_dbg @ b_dbg
print("dn adapter norm", float(ad.norm()), "base norm", float(y2.norm()))
print("a", tuple(a_dbg.shape), float(a_dbg.norm()), "b", tuple(b_dbg.shape), float(b_dbg.norm()),
      "D", float(D_dbg.norm()), "hcD", float((hc @ D_dbg.T).norm()),
      "manual delta", float(((hc @ b_dbg.T) @ a_dbg.T).norm()))
