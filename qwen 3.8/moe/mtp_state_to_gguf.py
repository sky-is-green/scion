#!/usr/bin/env python3
"""Export a trained PyTorch Qwen4 MTP head state to a blk.40 GGUF (F16)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import gguf

NORM = {
    "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight",
    "attn_hyper_connection.hc_norm.weight", "mlp_hyper_connection.hc_norm.weight",
    "hc_head.hc_norm.weight",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sd = torch.load(args.state, map_location="cpu")
    sd = {k[len("layer."):]: v for k, v in sd.items() if k.startswith("layer.")} | {
        k: v for k, v in sd.items() if not k.startswith("layer.")}
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)

    def add(name, t, squeeze=False, dtype=np.float16):
        a = t.detach().float().cpu().numpy().astype(dtype)
        if squeeze:
            a = np.squeeze(a)
        w.add_tensor(name, np.ascontiguousarray(a))

    def norm(name):
        return sd[name].float() + 1.0

    # attention
    add("blk.40.attn_q.weight", sd["self_attn.q_proj.weight"])
    add("blk.40.attn_k.weight", sd["self_attn.k_proj.weight"])
    add("blk.40.attn_v.weight", sd["self_attn.v_proj.weight"])
    add("blk.40.attn_output.weight", sd["self_attn.o_proj.weight"])
    add("blk.40.attn_q_norm.weight", norm("self_attn.q_norm.weight"), dtype=np.float32)
    add("blk.40.attn_k_norm.weight", norm("self_attn.k_norm.weight"), dtype=np.float32)
    qk = sd["self_attn.indexer.index_qk_proj.weight"]  # [640,2048]
    add("blk.40.indexer.q_proj.weight", qk[:512])
    add("blk.40.indexer.k_proj.weight", qk[512:])
    add("blk.40.indexer.q_norm.weight", norm("self_attn.indexer.q_layernorm.weight"), dtype=np.float32)
    add("blk.40.indexer.k_norm.weight", norm("self_attn.indexer.k_layernorm.weight"), dtype=np.float32)

    # MoE
    add("blk.40.ffn_gate_inp.weight", sd["mlp.gate.weight"])
    gu = sd["mlp.experts.gate_up_proj"]  # [256,1024,2048]
    add("blk.40.ffn_gate_exps.weight", gu[:, :512])
    add("blk.40.ffn_up_exps.weight", gu[:, 512:])
    add("blk.40.ffn_down_exps.weight", sd["mlp.experts.down_proj"])
    add("blk.40.ffn_gate_shexp.weight", sd["mlp.shared_expert.gate_proj.weight"])
    add("blk.40.ffn_up_shexp.weight", sd["mlp.shared_expert.up_proj.weight"])
    add("blk.40.ffn_down_shexp.weight", sd["mlp.shared_expert.down_proj.weight"])
    add("blk.40.ffn_gate_inp_shexp.weight", sd["mlp.shared_expert_gate.weight"], squeeze=True)

    # hyper-connections
    for src, dst in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
        add(f"blk.40.{dst}_norm.weight", norm(f"{src}.hc_norm.weight"), dtype=np.float32)
        add(f"blk.40.{dst}_down.weight", sd[f"{src}.input_mix_weight_down.weight"])
        add(f"blk.40.{dst}_up.weight", sd[f"{src}.input_mix_weight_up.weight"])
        add(f"blk.40.{dst}_inject.weight", sd[f"{src}.block_inject_weight.weight"])

    # nextn
    add("blk.40.nextn.enorm.weight", norm("pre_fc_norm_embedding.weight"), dtype=np.float32)
    add("blk.40.nextn.hnorm.weight", norm("pre_fc_norm_hidden.weight"), dtype=np.float32)
    eh = torch.cat([sd["fc_embedding.weight"], sd["fc_hidden.weight"]], dim=1)  # [2048,4096]
    add("blk.40.nextn.eh_proj.weight", eh)
    add("blk.40.nextn.hc_head_norm.weight", norm("hc_head.hc_norm.weight"), dtype=np.float32)
    add("blk.40.nextn.hc_head_down.weight", sd["hc_head.input_mix_weight_down.weight"])
    add("blk.40.nextn.hc_head_up.weight", sd["hc_head.input_mix_weight_up.weight"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
