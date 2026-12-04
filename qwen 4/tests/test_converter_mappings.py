"""Static mapping checks for the Qwen4 converter.

These do not convert weights. They check that the Qwen4 MTP and vision tensor
names map to the names the llama.cpp graph expects. Skipped when the sibling
`scion-llama.cpp` checkout is not present.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

WORK = Path(__file__).resolve().parents[3]
LLAMA = Path(os.environ.get("SCION_LLAMA_CPP", WORK / "scion-llama.cpp"))
if not (LLAMA / "conversion" / "qwen4exp.py").exists():
    pytest.skip("scion-llama.cpp checkout not present", allow_module_level=True)

sys.path.insert(0, str(LLAMA / "gguf-py"))
sys.path.insert(0, str(LLAMA))

from conversion.qwen4exp import Qwen4ExpTextModel, Qwen4ExpVisionModel  # noqa: E402


def _name(model, name: str) -> str | None:
    result = model.filter_tensors((name, lambda: torch.zeros(1)))
    return None if result is None else result[0]


def test_mtp_names() -> None:
    Qwen4ExpTextModel._original_block_count = 40
    Qwen4ExpTextModel.no_mtp = False
    assert _name(Qwen4ExpTextModel, "mtp.fc_embedding.weight") == \
        "model.layers.40.nextn_fc_embedding.weight"
    assert _name(Qwen4ExpTextModel, "mtp.fc_hidden.weight") == \
        "model.layers.40.nextn_fc_hidden.weight"
    assert _name(Qwen4ExpTextModel, "mtp.hyper_connection_mixer.input_mix_weight_up.weight") == \
        "model.layers.40.nextn_hc_head.input_mix_weight_up.weight"
    assert _name(Qwen4ExpTextModel, "mtp.layers.0.self_attn.q_proj.weight") == \
        "model.layers.40.self_attn.q_proj.weight"

    Qwen4ExpTextModel.no_mtp = True
    assert _name(Qwen4ExpTextModel, "mtp.fc_embedding.weight") is None
    assert _name(Qwen4ExpTextModel, "mtp.layers.0.self_attn.q_proj.weight") is None


def test_vision_names() -> None:
    assert _name(Qwen4ExpVisionModel, "model.visual.blocks.0.attn.qkv.weight") == \
        "visual.blocks.0.attn.qkv.weight"
    assert _name(Qwen4ExpVisionModel, "model.visual.merger.linear_fc1.weight") == \
        "visual.merger.linear_fc1.weight"
    assert _name(Qwen4ExpVisionModel, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight") is None
    assert _name(Qwen4ExpVisionModel, "mtp.layers.0.self_attn.q_proj.weight") is None
