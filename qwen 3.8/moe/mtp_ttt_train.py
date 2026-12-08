#!/usr/bin/env python3
"""FastMTP/TTT-style recursive fine-tune of the Qwen4 MTP head.

Trains the 1-layer MTP head on cached target h_nextn rows (hc-wide target
residual) and token ids, with teacher-forced multi-depth rollouts and
exponential-decay step losses.  Embedding and LM head stay frozen.

  python3 mtp_ttt_train.py --dump ... --latest ... --out ... --steps 300
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from transformers.masking_utils import create_causal_mask
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
)

from moe.qwen4exp_compact import _q4_text_config
from moe.qwen4exp_proxy import dequant_fp8_block


def load_tensor(handles, index, key):
    f = index[key]
    h = handles.setdefault(f, safe_open(f, framework="pt", device="cpu"))
    return h.get_tensor(key)


def deq(handles, index, key):
    w = load_tensor(handles, index, key)
    sk = key + "_scale_inv"
    if sk in index:
        si = load_tensor(handles, index, sk)
        return dequant_fp8_block(w, si)
    return w.float()


class MTPHead(torch.nn.Module):
    def __init__(self, tc):
        super().__init__()
        h = tc.hidden_size
        hc = tc.hc_count
        self.hidden = h
        self.hc = hc
        self.embed = torch.nn.Embedding(tc.vocab_size, h, padding_idx=getattr(tc, "pad_token_id", None))
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(h, eps=tc.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(hc * h, group_size=h, eps=tc.rms_norm_eps)
        self.fc_embedding = torch.nn.Linear(h, h, bias=False)
        self.fc_hidden = torch.nn.Linear(h, h, bias=False)
        self.layer = Qwen4ExpTextDecoderLayer(tc, layer_idx=3)
        self.hc_head = Qwen4ExpTextGatedResidual(tc, use_combine=False)
        self.lm_head = torch.nn.Linear(h, tc.vocab_size, bias=False)
        self.rotary = Qwen4ExpTextRotaryEmbedding(tc)

    def forward(self, h, tok, position_ids):
        e = self.embed(tok).float()
        en = self.pre_fc_norm_embedding(e)                       # [B,S,H]
        hn = self.pre_fc_norm_hidden(h.float()).view(*h.shape[:-1], self.hc, self.hidden)
        en = en.unsqueeze(2).expand_as(hn)                       # repeat over hc streams
        x = (self.fc_embedding(en) + self.fc_hidden(hn)).reshape(*h.shape[:-1], self.hc * self.hidden)
        pos = self.rotary(x, position_ids)
        b, s = x.shape[:2]
        mask = torch.zeros(b, 1, s, s, device=x.device, dtype=x.dtype)
        mask = mask.masked_fill(torch.triu(torch.ones(s, s, device=x.device, dtype=torch.bool), 1), float("-inf"))
        out = self.layer(x, pos, attention_mask=mask, conv_mask=None,
                         past_key_values=None, ple_input_ids=None)
        mixed = self.hc_head(out)
        logits = self.lm_head(mixed.to(self.lm_head.weight.dtype)).float()
        return out, logits


tc_global = None


def build_mtp(tc, model_dir: Path, index_path: Path, dtype=torch.float32):
    global tc_global
    tc_global = tc
    m = MTPHead(tc)
    index = json.load(open(index_path))["weight_map"]
    shard_dir = model_dir / "shards"
    handles = {}

    def get(key):
        f = index[key]
        if f not in handles:
            handles[f] = safe_open(str(shard_dir / f), framework="pt", device="cpu")
        return handles[f]

    def dq(key):
        w = get(key).get_tensor(key)
        sk = key + "_scale_inv"
        if sk in index:
            si = get(sk).get_tensor(sk)
            return dequant_fp8_block(w, si)
        return w.float()

    state = {}
    # non-expert MTP tensors
    for key in index:
        if not key.startswith("mtp.layers.0."):
            continue
        if ".mlp.experts." in key:
            continue
        layer_key = key[len("mtp.layers.0."):]
        state[layer_key] = dq(key)

    # experts: fuse gate/up and stack down
    n_exp = tc.num_experts
    ff = tc.moe_intermediate_size if hasattr(tc, "moe_intermediate_size") else tc.intermediate_size
    gu = torch.empty(n_exp, 2 * ff, tc.hidden_size)
    dn = torch.empty(n_exp, tc.hidden_size, ff)
    for e in range(n_exp):
        g = dq(f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight")
        u = dq(f"mtp.layers.0.mlp.experts.{e}.up_proj.weight")
        d = dq(f"mtp.layers.0.mlp.experts.{e}.down_proj.weight")
        gu[e] = torch.cat([g, u], dim=0)
        dn[e] = d
    state["mlp.experts.gate_up_proj"] = gu
    state["mlp.experts.down_proj"] = dn

    missing, unexpected = m.layer.load_state_dict(state, strict=False)
    print("layer missing", missing)
    print("layer unexpected", unexpected)

    # MTP wrapper tensors
    for src, dst in [
        ("mtp.fc_embedding.weight", "fc_embedding.weight"),
        ("mtp.fc_hidden.weight", "fc_hidden.weight"),
        ("mtp.pre_fc_norm_embedding.weight", "pre_fc_norm_embedding.weight"),
        ("mtp.pre_fc_norm_hidden.weight", "pre_fc_norm_hidden.weight"),
    ]:
        t = dq(src).to(dtype)
        dict(m.named_parameters())[dst].data.copy_(t)
    for name in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"]:
        t = dq("mtp.hyper_connection_mixer." + name).to(dtype)
        dict(m.hc_head.named_parameters())[name].data.copy_(t)

    # target embedding and LM head, frozen
    emb = dq("model.language_model.embed_tokens.weight").to(torch.bfloat16)
    lm = dq("lm_head.weight").to(torch.bfloat16)
    m.embed.weight.data.copy_(emb)
    m.lm_head.weight.data.copy_(lm)
    for p in (m.embed.parameters(), m.lm_head.parameters()):
        for q in p:
            q.requires_grad_(False)
    m = m.to(dtype)
    # keep frozen weights bf16
    m.embed.to(torch.bfloat16)
    m.lm_head.to(torch.bfloat16)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--val-windows", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    tc = _q4_text_config(Path(args.model_dir))
    model = build_mtp(tc, Path(args.model_dir), Path(args.index))
    model.train()
    dev = torch.device(args.device)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in params) / 1e6, "M", flush=True)

    if args.steps == 0:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
              if not k.startswith("embed.") and not k.startswith("lm_head.")}
        torch.save(sd, args.out)
        print("saved initial state", args.out, len(sd), "tensors", flush=True)
        return

    # read dump header, then memory-map the (int32 token, fp16[n_embd]) rows
    with open(args.dump, "rb") as f:
        magic, n_embd, n_ctx = np.fromfile(f, count=3, dtype="<u4")
    assert magic == 0x4D545048, hex(int(magic))
    dt = np.dtype([("tok", "<i4"), ("h", "<f2", (int(n_embd),))])
    mm = np.memmap(args.dump, dtype=dt, mode="r", offset=3 * 4)
    chunks = len(mm) // int(n_ctx)
    mm = mm[: chunks * int(n_ctx)].reshape(chunks, int(n_ctx))
    n_ctx, n_embd = int(n_ctx), int(n_embd)
    starts = list(range(0, n_ctx - args.seq + 1, args.seq))
    print("chunks", chunks, "rows", len(mm.reshape(-1)), "n_embd", n_embd,
          "n_ctx", n_ctx, "seq", args.seq, flush=True)

    # fixed validation windows: evenly spaced chunks, first stride window
    val_chunks = sorted(set(np.linspace(0, chunks - 1, args.val_windows).astype(int).tolist()))
    val_set = set(val_chunks)
    val_windows = [(c, starts[0]) for c in val_chunks]
    print("val windows", len(val_windows), flush=True)

    weights = [args.beta ** k for k in range(args.depth)]
    weights = [w / sum(weights) for w in weights]

    def load_window(c, s):
        w = mm[c, s:s + args.seq]
        t = torch.from_numpy(w["tok"].astype(np.int64))
        h = torch.from_numpy(w["h"].astype(np.float32))
        return t, h

    def batch():
        ts, hs = [], []
        for _ in range(args.batch):
            while True:
                c = int(np.random.randint(0, chunks))
                if c not in val_set:
                    break
            s = starts[int(np.random.randint(0, len(starts)))]
            t, h = load_window(c, s)
            ts.append(t)
            hs.append(h)
        return torch.stack(ts).to(dev), torch.stack(hs).to(dev)

    def save(path):
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
              if not k.startswith("embed.") and not k.startswith("lm_head.")}
        torch.save(sd, path)
        path.with_suffix(".json").write_text(json.dumps({"depth": args.depth, "beta": args.beta,
                                                          "seq": args.seq, "steps": args.steps}, indent=1) + "\n")
        print("saved", path, len(sd), "tensors", flush=True)

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("optimizer: AdamW8bit", flush=True)
    except Exception as e:
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("optimizer: AdamW (8bit unavailable:", e, ")", flush=True)

    def forward_depths(tok, h):
        npos = args.seq - args.depth - 1
        h = h[:, :npos]
        pos = torch.arange(npos, device=dev).view(1, 1, npos).expand(3, tok.shape[0], npos)
        e_tok = tok[:, 1:1 + npos]
        y = [tok[:, 2 + k:2 + k + npos] for k in range(args.depth)]
        cur_h = h
        ces, accs = [], []
        for k in range(args.depth):
            out, logits = model(cur_h, e_tok if k == 0 else y[k - 1], pos)
            ces.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[k].reshape(-1)))
            accs.append((logits.argmax(-1) == y[k]).float().mean())
            cur_h = out
        return ces, accs

    def run_val():
        model.eval()
        tot = torch.zeros(args.depth, device=dev)
        acc = torch.zeros(args.depth, device=dev)
        n = 0
        with torch.no_grad():
            for i in range(0, len(val_windows), 4):
                win = val_windows[i:i + 4]
                ts, hs = zip(*(load_window(c, s) for c, s in win))
                ces, accs = forward_depths(torch.stack(ts).to(dev), torch.stack(hs).to(dev))
                tot += torch.stack(ces)
                acc += torch.stack(accs)
                n += 1
        model.train()
        return (tot / n).tolist(), (acc / n).tolist()

    def fmt(xs):
        return " ".join(f"{x:.3f}" for x in xs)

    if args.eval_only:
        vce, vacc = run_val()
        print(f"eval: ce [{fmt(vce)}] acc [{fmt(vacc)}]", flush=True)
        return

    for step in range(1, args.steps + 1):
        tok, h = batch()
        opt.zero_grad(set_to_none=True)
        ces, accs = forward_depths(tok, h)
        loss = sum(w * ce for w, ce in zip(weights, ces))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{args.steps} loss {float(loss.detach()):.4f} ce [{fmt([float(c.detach()) for c in ces])}]", flush=True)
        if args.save_every and step % args.save_every == 0:
            save(Path(args.out).with_name(Path(args.out).stem + f"-step{step}.pt"))
        if step % args.val_every == 0:
            vce, vacc = run_val()
            print(f"val step {step}: ce [{fmt(vce)}] acc [{fmt(vacc)}]", flush=True)
    save(Path(args.out))


if __name__ == "__main__":
    main()
