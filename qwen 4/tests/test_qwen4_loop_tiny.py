"""Tiny Qwen4-architecture loop-adapter smoke test.

Runs on CPU with random weights, no checkpoint and no 60 GB download. This is
the local proof that the preserved Qwen4 loop modules attach to the Qwen4
module names and keep the T=1 identity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from transformers import Qwen4ExpTextConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "qwen 3.8"))

from moe.qwen4exp_loop import LoopAdapter, LoopConfig  # noqa: E402
from moe.qwen4exp_proxy import _q4_text_config  # noqa: E402


def tiny_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_budget=8,
        indexer_compress_ratio=2,
        ple_embed_dim=32,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=1,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128,
        vocab_size=128,
        max_position_embeddings=128,
        mtp_num_hidden_layers=0,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
        full_attention_interval=4,
        tie_word_embeddings=False,
    )


def test_loop_identity_and_t2_backward() -> None:
    torch.manual_seed(0)
    model = Qwen4ExpTextModel(tiny_config()).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    ids = torch.randint(1, 128, (1, 8))
    with torch.no_grad():
        base = model(input_ids=ids, use_cache=False).last_hidden_state

    adapter = LoopAdapter(
        model,
        LoopConfig(
            core_start=1,
            core_end=4,
            num_passes=2,
            coda_lora_layers=0,
            rank=4,
            alpha=8.0,
            mixer_rank=8,
            entry_rank=8,
        ),
    )
    assert len(adapter.core) == 3
    assert len(adapter.core[0].targets) == 8  # GDN layer
    assert len(adapter.core[2].targets) == 7  # QSA layer
    adapter.attach()

    adapter.cfg.num_passes = 1
    with torch.no_grad():
        t1 = model(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.equal(t1, base)

    adapter.cfg.num_passes = 2
    out = model(input_ids=ids, use_cache=False).last_hidden_state
    assert out.shape == base.shape
    assert torch.isfinite(out).all()

    out.float().pow(2).mean().backward()
    adapter_params = [p for p in adapter.parameters() if p.requires_grad]
    assert adapter_params
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter_params)
    base_grads = [n for n, p in model.named_parameters()
                  if not n.startswith("loop_adapter.") and p.grad is not None]
    assert base_grads == []


def test_qwen4_config_shim(tmp_path: Path) -> None:
    text = tiny_config().to_dict()
    text["model_type"] = "qwen4_moe_text"
    payload = {"model_type": "qwen4_moe", "text_config": text}
    (tmp_path / "config.json").write_text(json.dumps(payload))

    cfg = _q4_text_config(tmp_path)
    assert cfg.hidden_size == 64
    assert cfg.num_hidden_layers == 4
    assert cfg.num_experts == 4
    assert cfg.linear_num_value_heads == 4
