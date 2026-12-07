#!/usr/bin/env python3
"""Convert the qwen4exp loop-adapter .pt into the Scion/Basalt loop GGUF.

Usage:
  python3 convert_loop_adapter_to_gguf.py \
      --state qwen4-training/loop-on-pod-300/loop_adapter.pt \
      --config qwen4-training/loop-on-pod-300/loop_config.json \
      --out qwen4-training/loop-on-pod-300/loop_adapter.gguf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402

TARGETS = {
    "linear_attn.in_proj_qkv": ("attn_qkv", "loop2_qkv"),
    "linear_attn.in_proj_z":   ("attn_gate", "loop2_z"),
    "linear_attn.in_proj_a":   ("ssm_alpha", "loop2_a"),
    "linear_attn.in_proj_b":   ("ssm_beta", "loop2_b"),
    "linear_attn.out_proj":    ("ssm_out", "loop2_out"),
    "self_attn.q_proj":        ("attn_q", "loop2_q"),
    "self_attn.k_proj":        ("attn_k", "loop2_k"),
    "self_attn.v_proj":        ("attn_v", "loop2_v"),
    "self_attn.o_proj":        ("attn_output", "loop2_o"),
    "mlp.gate":                ("ffn_gate_inp", "loop2_gate"),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp", "loop2_gate"),
    "mlp.shared_expert.up_proj":   ("ffn_up_shexp", "loop2_up"),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp", "loop2_down"),
}


def f32(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--n-phys", type=int, default=40)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    sd = torch.load(args.state, map_location="cpu")
    core_start = int(cfg["core_start"])
    core_end = int(cfg["core_end"])
    passes = int(cfg.get("num_passes", 2))
    coda_layers = int(cfg.get("coda_lora_layers", 8))
    rank = int(cfg.get("rank", 16))
    alpha = float(cfg.get("alpha", 32.0))
    scale = alpha / max(rank, 1)
    width = core_end - core_start
    assert passes == 2, "this converter writes the trained T=2 adapter"
    assert core_end <= args.n_phys

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), "qwen4exp")

    def add(name: str, arr: np.ndarray) -> None:
        # GGUF stores ne0 fastest; a C-order array with reversed axes is that layout
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32).transpose()))

    # ---- loop.info: start, end, default passes, LoopCD omega 2..8 ----
    info = np.zeros(10, dtype=np.float32)
    info[0], info[1], info[2] = core_start, core_end, passes
    add("loop.info.weight", info)

    dim = args.hc * args.hidden

    def norm1(key: str) -> np.ndarray:
        return 1.0 + f32(sd[key]).reshape(args.hidden, args.hc)

    add("loop2.entry_norm_s.weight", norm1("workspace.0.norm_s.weight"))
    add("loop2.entry_norm_a.weight", norm1("workspace.0.norm_a.weight"))
    add("loop2.entry_a.weight", f32(sd["workspace.0.entry_a"]))
    add("loop2.entry_b.weight", f32(sd["workspace.0.entry_b"]))

    gs = f32(sd["workspace.0.g_state_base"]).reshape(-1)
    gs += f32(sd["workspace.0.g_state_pass"])[0]
    gs += f32(sd["workspace.0.g_state_rem"])[0]
    add("loop2.entry_gs.weight", np.tanh(gs).reshape(args.hidden, args.hc, 1))

    gm = f32(sd["workspace.0.g_mix_base"]).reshape(-1)
    gm += f32(sd["workspace.0.g_mix_pass"])[0]
    gm += f32(sd["workspace.0.g_mix_rem"])[0]
    add("loop2.entry_gm.weight", gm.reshape(args.hidden, args.hc, 1))

    # ---- per-core-step mixers: keyed by the physical core layer (the graph's mx.il) ----
    for i in range(width):
        ip = core_start + i
        p = f"mixers.0.{i}."
        add(f"blk.{ip}.loop2_mix_norm.weight", norm1(p + "norm.weight"))
        add(f"blk.{ip}.loop2_mix_a.weight", f32(sd[p + "mix_a"]))
        add(f"blk.{ip}.loop2_mix_b.weight", f32(sd[p + "mix_b"]))

        gamma = f32(sd[p + "gamma_base"]).reshape(-1)
        gamma += f32(sd[p + "gamma_pass"])[0]
        gamma += f32(sd[p + "gamma_rem"])[0]
        add(f"blk.{ip}.loop2_mix_gamma.weight", gamma.reshape(args.hidden, args.hc, 1))

        dk = f32(sd[p + "dkappa_base"]).reshape(-1)
        dk += f32(sd[p + "dkappa_pass"])[0]
        dk += f32(sd[p + "dkappa_rem"])[0]
        add(f"blk.{ip}.loop2_mix_opd.weight", (1.0 + dk).reshape(args.hidden, args.hc, 1))

    # ---- LoRA pairs ----
    # PyTorch: delta = x @ a.T @ b.T, a [rank,in], b [out,rank].
    # GGUF: a [in,rank], b [rank,out].
    def add_pair(slot: int, target: str, a: torch.Tensor, b: torch.Tensor, gate: torch.Tensor | None) -> None:
        base, tag = TARGETS[target]
        bt = b.float().clone()
        if gate is not None:
            bt *= (gate.float() * scale).unsqueeze(0)
        else:
            bt *= scale
        add(f"blk.{slot}.{base}.{tag}_a", a.float().t().numpy())
        add(f"blk.{slot}.{base}.{tag}_b", bt.t().numpy())

    # core pass 1: the checkpoint's core index is relative to core_start
    for i in range(width):
        ip = core_start + i
        slot = args.n_phys + i
        root = f"core.{i}.targets."
        for target in TARGETS:
            safe = target.replace(".", "__")
            a = sd.get(root + safe + ".lora_a")
            b = sd.get(root + safe + ".lora_b")
            if a is None or b is None:
                continue
            pd = sd.get(root + safe + ".pass_delta")
            rd = sd.get(root + safe + ".rem_delta")
            gate = torch.ones(rank)
            if pd is not None:
                gate += pd[0]
            if rd is not None:
                gate += rd[0]
            add_pair(slot, target, a, b, gate)
        # router
        a = sd.get(f"core.{i}.router.lora_a")
        b = sd.get(f"core.{i}.router.lora_b")
        if a is not None and b is not None:
            gate = torch.ones(rank)
            if f"core.{i}.router.pass_delta" in sd:
                gate += sd[f"core.{i}.router.pass_delta"][0]
            if f"core.{i}.router.rem_delta" in sd:
                gate += sd[f"core.{i}.router.rem_delta"][0]
            add_pair(slot, "mlp.gate", a, b, gate)

    # coda layers: physical slots core_end .. core_end + coda_layers - 1
    for j in range(coda_layers):
        ip = core_end + j
        root = f"coda.{j}.targets."
        for target in TARGETS:
            safe = target.replace(".", "__")
            a = sd.get(root + safe + ".lora_a")
            b = sd.get(root + safe + ".lora_b")
            if a is not None and b is not None:
                add_pair(ip, target, a, b, None)
        a = sd.get(f"coda.{j}.router.lora_a")
        b = sd.get(f"coda.{j}.router.lora_b")
        if a is not None and b is not None:
            add_pair(ip, "mlp.gate", a, b, None)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
