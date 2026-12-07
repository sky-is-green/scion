"""Looped Qwen3.8-Flash-Next adapter for the local HF proxy.

A training-side port of the public `alesha-pro/Strata` looped-qwen4exp math:
4-stream hyper-connection workspace entry, cross-pass mixer, pre-folded
per-pass LoRA on the recurrent core, and coda LoRA.  The base model is frozen;
the adapter is the only trainable part.

The module is deliberately independent of the vLLM plugin.  It attaches to a
`Qwen4ExpTextModel` by forward hooks (linears and the router) and replaces the
model's forward with a T-pass schedule.  T=1 falls back to the original
forward exactly, which is the identity gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopConfig:
    core_start: int = 16
    core_end: int = 32
    num_passes: int = 2
    coda_lora_layers: int = 8
    rank: int = 16
    alpha: float = 32.0
    mixer_rank: int = 128
    entry_rank: int = 128
    eps: float = 1e-6


def _rms_per_stream(x: torch.Tensor, hc: int, eps: float = 1e-6) -> torch.Tensor:
    d = x.shape[-1] // hc
    g = x.reshape(*x.shape[:-1], hc, d)
    rms = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True) + eps)
    return rms.expand_as(g).reshape(x.shape)


class GroupedRMSNorm(nn.Module):
    def __init__(self, dim: int, group: int, eps: float = 1e-6):
        super().__init__()
        self.group = int(group)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        g = x.reshape(*shape[:-1], -1, self.group)
        n = g * torch.rsqrt(torch.mean(g * g, dim=-1, keepdim=True) + self.eps)
        return n.reshape(shape) * self.weight


class WorkspaceEntry(nn.Module):
    """Anchor-grounded 4-stream recurrent entry gate (FP32 math)."""

    def __init__(self, hidden: int, hc: int, rank: int, passes: int, eps: float = 1e-6):
        super().__init__()
        self.hidden = int(hidden)
        self.hc = int(hc)
        self.dim = self.hc * self.hidden
        r = min(int(rank), self.dim)
        self.norm_s = GroupedRMSNorm(self.dim, self.hidden, eps)
        self.norm_a = GroupedRMSNorm(self.dim, self.hidden, eps)
        self.entry_a = nn.Parameter(torch.randn(2 * self.dim, r) * 0.02)
        self.entry_b = nn.Parameter(torch.zeros(r, self.dim))
        self.g_state_base = nn.Parameter(torch.zeros(self.dim))
        self.g_state_pass = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.g_state_rem = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.g_mix_base = nn.Parameter(torch.zeros(self.dim))
        self.g_mix_pass = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.g_mix_rem = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor, p_idx: int, rem_idx: int) -> torch.Tensor:
        dt = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * _rms_per_stream(af, self.hc)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a) @ self.entry_b
        gs = self.g_state_base + self.g_state_pass[p_idx] + self.g_state_rem[rem_idx]
        gm = self.g_mix_base + self.g_mix_pass[p_idx] + self.g_mix_rem[rem_idx]
        out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
        return out.to(dt)


class CrossPassMixer(nn.Module):
    """4-stream low-rank cross-pass message (FP32 math)."""

    def __init__(self, hidden: int, hc: int, rank: int, passes: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(hc) * int(hidden)
        r = min(int(rank), self.dim)
        self.norm = GroupedRMSNorm(self.dim, int(hidden), eps)
        self.mix_a = nn.Parameter(torch.randn(self.dim, r) * 0.02)
        self.mix_b = nn.Parameter(torch.zeros(r, self.dim))
        self.gamma_base = nn.Parameter(torch.zeros(self.dim))
        self.gamma_pass = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.gamma_rem = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.dkappa_base = nn.Parameter(torch.zeros(self.dim))
        self.dkappa_pass = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))
        self.dkappa_rem = nn.Parameter(torch.zeros(max(passes - 1, 1), self.dim))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, p_idx: int, rem_idx: int) -> torch.Tensor:
        dt = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a) @ self.mix_b
        xf = x.float()
        g = self.gamma_base + self.gamma_pass[p_idx] + self.gamma_rem[rem_idx]
        dk = self.dkappa_base + self.dkappa_pass[p_idx] + self.dkappa_rem[rem_idx]
        return (xf + dk * xf + g * delta).to(dt)


class LoRALayer(nn.Module):
    """Pre-folded low-rank update, optionally pass/remaining-conditioned."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, passes: int, conditioned: bool = True):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.lora_a = nn.Parameter(torch.randn(self.rank, self.in_dim) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(self.out_dim, self.rank))
        if conditioned:
            self.pass_delta = nn.Parameter(torch.zeros(max(passes - 1, 1), self.rank))
            self.rem_delta = nn.Parameter(torch.zeros(max(passes - 1, 1), self.rank))
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

    def delta(self, x: torch.Tensor, p_idx: int, rem_idx: int, scale: float) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).float()
        a = self.lora_a.float()
        b = self.lora_b.float()
        if self.pass_delta is not None and p_idx >= 0:
            gate = 1.0 + self.pass_delta[p_idx] + self.rem_delta[rem_idx]
        else:
            gate = torch.ones(self.rank, dtype=torch.float32, device=x.device)
        b_eff = b * (gate * scale).unsqueeze(0)
        out = (flat @ a.t()) @ b_eff.t()
        return out.reshape(*x.shape[:-1], self.out_dim).to(x.dtype)


_CORE_TARGETS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


class LayerLoRAs(nn.Module):
    """The LoRA set for one core/coda decoder layer."""

    def __init__(self, layer: nn.Module, cfg: LoopConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.target_names: dict[str, str] = {}
        self.targets = nn.ModuleDict()
        for name in _CORE_TARGETS:
            try:
                mod = layer.get_submodule(name)
            except AttributeError:
                continue
            if not hasattr(mod, "in_features") or not hasattr(mod, "out_features"):
                continue
            safe = name.replace(".", "__")
            self.target_names[safe] = name
            self.targets[safe] = LoRALayer(
                mod.in_features, mod.out_features, cfg.rank, cfg.num_passes,
                conditioned=(kind == "core"),
            )
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "weight"):
            self.router = LoRALayer(gate.hidden_dim, gate.num_experts, cfg.rank,
                                    cfg.num_passes, conditioned=(kind == "core"))
            self.router_name = "mlp.gate"
        else:
            self.router = None
            self.router_name = None
        self._hooks: list = []

    def attach(self, adapter: "LoopAdapter", layer: nn.Module) -> None:
        for safe, lora in self.targets.items():
            name = self.target_names[safe]
            mod = layer.get_submodule(name)
            kind = self.kind
            hook = mod.register_forward_hook(self._make_hook(adapter, lora, kind))
            self._hooks.append(hook)
        if self.router is not None:
            gate = layer.mlp.gate
            # plain references: registering the adapter under the router would
            # make the base model's parameter list own the adapter
            object.__setattr__(gate, "_loop_router_lora", self.router)
            object.__setattr__(gate, "_loop_router_adapter", adapter)
            object.__setattr__(gate, "_loop_router_kind", self.kind)

    @staticmethod
    def _make_hook(adapter: "LoopAdapter", lora: LoRALayer, kind: str):
        def hook(mod, inputs, output):
            if not adapter._active or adapter._kind != kind:
                return output
            if kind == "core" and adapter._pass < 1:
                return output
            x = inputs[0]
            p_idx = adapter._pass - 1 if kind == "core" else -1
            delta = lora.delta(x, p_idx, adapter._rem, adapter.scale)
            if isinstance(output, tuple):
                return (output[0] + delta,) + output[1:]
            return output + delta
        return hook

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


_ROUTER_PATCHED = False
_ROUTER_ORIG = None


def _patch_router() -> None:
    global _ROUTER_PATCHED, _ROUTER_ORIG
    if _ROUTER_PATCHED:
        return
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextTopKRouter
    _ROUTER_ORIG = Qwen4ExpTextTopKRouter.forward

    def forward(self, hidden_states):
        hs = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hs, self.weight)
        lora = getattr(self, "_loop_router_lora", None)
        adapter = getattr(self, "_loop_router_adapter", None)
        kind = getattr(self, "_loop_router_kind", None)
        if lora is not None and adapter is not None and adapter._active and adapter._kind == kind:
            if kind == "coda" or adapter._pass >= 1:
                p_idx = adapter._pass - 1 if kind == "core" else -1
                logits = logits + lora.delta(hs, p_idx, adapter._rem, adapter.scale)
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        top_val, top_idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_val = top_val / top_val.sum(dim=-1, keepdim=True)
        return logits, top_val.to(logits.dtype), top_idx

    Qwen4ExpTextTopKRouter.forward = forward
    _ROUTER_PATCHED = True


class LoopAdapter(nn.Module):
    """Attach to a Qwen4ExpTextModel and train T>=2 passes over [core_start, core_end)."""

    def __init__(self, model, cfg: LoopConfig):
        super().__init__()
        self.cfg = cfg
        self.model = [model]  # a list, so the base model is not registered as a child
        self.scale = cfg.alpha / max(cfg.rank, 1)
        self._active = False
        self._kind = None
        self._pass = 0
        self._rem = 0
        layers = _text_layers(model)
        cs, ce = cfg.core_start, cfg.core_end
        if not (0 <= cs < ce <= len(layers)):
            raise ValueError(f"core [{cs},{ce}) outside {len(layers)} layers")
        self.core_layers = list(layers[cs:ce])
        n_coda = min(cfg.coda_lora_layers, len(layers) - ce)
        self.coda_layers = list(layers[ce:ce + n_coda])
        hc = int(model.config.hc_count)
        hidden = int(model.config.hidden_size)
        self.workspace = nn.ModuleList(
            [WorkspaceEntry(hidden, hc, cfg.entry_rank, cfg.num_passes, cfg.eps)
             for _ in range(max(cfg.num_passes - 1, 0))]
        )
        self.mixers = nn.ModuleList([
            nn.ModuleList([CrossPassMixer(hidden, hc, cfg.mixer_rank, cfg.num_passes, cfg.eps)
                           for _ in self.core_layers])
            for _ in range(max(cfg.num_passes - 1, 0))
        ])
        self.core = nn.ModuleList([LayerLoRAs(l, cfg, "core") for l in self.core_layers])
        self.coda = nn.ModuleList([LayerLoRAs(l, cfg, "coda") for l in self.coda_layers])
        self._orig_forward = None
        self._attached = False

    # ---- attach / detach ----
    def attach(self) -> None:
        if self._attached:
            return
        _patch_router()
        for loras, layer in zip(self.core, self.core_layers):
            loras.attach(self, layer)
        for loras, layer in zip(self.coda, self.coda_layers):
            loras.attach(self, layer)
        self._orig_forward = self.model[0].forward
        self.model[0].forward = self._loop_forward
        self.model[0].loop_adapter = self   # registered child: the optimizer sees it
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        for loras in list(self.core) + list(self.coda):
            loras.detach()
        for layer in list(self.core_layers) + list(self.coda_layers):
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is not None:
                for attr in ("_loop_router_lora", "_loop_router_adapter", "_loop_router_kind"):
                    if hasattr(gate, attr):
                        delattr(gate, attr)
        self.model[0].forward = self._orig_forward
        if getattr(self.model[0], "loop_adapter", None) is self:
            del self.model[0].loop_adapter
        self._attached = False

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    # ---- forward ----
    def _loop_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                      cache=None, inputs_embeds=None, use_cache=None,
                      ple_input_ids=None, **kwargs):
        if self.cfg.num_passes <= 1 or not self._attached:
            return self._orig_forward(input_ids=input_ids, attention_mask=attention_mask,
                                      position_ids=position_ids, cache=cache,
                                      inputs_embeds=inputs_embeds, use_cache=use_cache,
                                      ple_input_ids=ple_input_ids, **kwargs)
        if cache is not None or use_cache:
            raise ValueError("qwen4exp_loop: the training path does not support a KV cache")
        return self._run(input_ids, attention_mask, position_ids, inputs_embeds,
                         ple_input_ids, **kwargs)

    def _run(self, input_ids, attention_mask, position_ids, inputs_embeds,
             ple_input_ids, **kwargs):
        from transformers.masking_utils import (create_causal_mask,
                                                create_recurrent_attention_mask)
        from transformers.modeling_outputs import MoeModelOutputWithPast

        model = self.model[0]
        if inputs_embeds is None:
            inputs_embeds = model.embed_tokens(input_ids)
        if ple_input_ids is None:
            ple_input_ids = input_ids
        b, s = inputs_embeds.shape[0], inputs_embeds.shape[1]
        if position_ids is None:
            position_ids = torch.arange(s, device=inputs_embeds.device).view(1, 1, -1).expand(4, b, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        if position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]
            position_ids = position_ids.expand(3, -1, -1)

        mask_kwargs = {
            "config": model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": text_position_ids,
            "allow_is_causal_skip": False,
        }
        try:
            indexed_mask = create_causal_mask(**mask_kwargs)
        except TypeError:
            # transformers before the past_key_values rename spelled it `cache`
            mask_kwargs["cache"] = mask_kwargs.pop("past_key_values")
            indexed_mask = create_causal_mask(**mask_kwargs)
        masks = {
            "indexed_attention": indexed_mask,
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        conv_mask = masks.get("linear_attention")
        if model.config.ple_layer_ids and conv_mask is not None:
            eos = model.config.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos)

        pos_emb = model.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds.repeat(*([1] * (inputs_embeds.ndim - 1)), model.config.hc_count)

        def call(layer, x):
            return layer(x, position_embeddings=pos_emb,
                         attention_mask=masks["indexed_attention"],
                         conv_mask=conv_mask, cache=None,
                         ple_input_ids=ple_input_ids, **kwargs)

        cs, ce = self.cfg.core_start, self.cfg.core_end
        for layer in model.layers[:cs]:
            hidden = call(layer, hidden)
        anchor = hidden
        for layer in self.core_layers:
            hidden = call(layer, hidden)
        m_prev = hidden
        T = self.cfg.num_passes
        for p in range(1, T):
            self._active, self._kind, self._pass, self._rem = True, "core", p, T - 1 - p
            x = self.workspace[p - 1](anchor, m_prev, p - 1, self._rem)
            for i, layer in enumerate(self.core_layers):
                x = self.mixers[p - 1][i](x, m_prev, p - 1, self._rem)
                x = call(layer, x)
            m_prev = x
        self._active, self._kind, self._pass, self._rem = True, "coda", 0, 0
        hidden = m_prev
        for layer in model.layers[ce:]:
            hidden = call(layer, hidden)
        self._active = False
        hidden = model.hyper_connection_mixer(hidden)
        try:
            return MoeModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)
        except TypeError:
            return MoeModelOutputWithPast(last_hidden_state=hidden, cache=None)

    # ---- checkpoint I/O ----
    @torch.no_grad()
    def load_public(self, path: str | Path) -> int:
        from safetensors.torch import load_file
        state = load_file(str(path))
        n = 0

        def cp(dst: torch.Tensor, key: str, rows: int | None = None,
               transpose: bool = False) -> bool:
            nonlocal n
            if key not in state:
                return False
            src = state[key]
            if transpose:
                src = src.t()
            if rows is not None:
                src = src[:rows]
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(f"{key}: {tuple(src.shape)} vs {tuple(dst.shape)}")
            dst.copy_(src.to(dst.dtype))
            n += 1
            return True

        T = self.cfg.num_passes
        for i, loras in enumerate(self.core):
            for safe, lora in loras.targets.items():
                name = loras.target_names[safe]
                pfx = f"core_steps.{i}.layer.{name}"
                cp(lora.lora_a, pfx + ".lora_a")
                cp(lora.lora_b, pfx + ".lora_b")
                if lora.pass_delta is not None:
                    cp(lora.pass_delta, pfx + ".pass_delta", T - 1)
                    cp(lora.rem_delta, pfx + ".rem_delta", T - 1)
            if loras.router is not None:
                pfx = f"core_steps.{i}.layer.mlp.gate"
                cp(loras.router.lora_a, pfx + ".lora_a")
                cp(loras.router.lora_b, pfx + ".lora_b")
                cp(loras.router.pass_delta, pfx + ".pass_delta", T - 1)
                cp(loras.router.rem_delta, pfx + ".rem_delta", T - 1)
        for j, loras in enumerate(self.coda):
            for safe, lora in loras.targets.items():
                name = loras.target_names[safe]
                pfx = f"coda.{j}.{name}"
                cp(lora.lora_a, pfx + ".lora_a")
                cp(lora.lora_b, pfx + ".lora_b")
            if loras.router is not None:
                pfx = f"coda.{j}.mlp.gate"
                cp(loras.router.lora_a, pfx + ".lora_a")
                cp(loras.router.lora_b, pfx + ".lora_b")
        for p in range(T - 1):
            we = self.workspace[p]
            pfx = "workspace_entry."
            cp(we.entry_a, pfx + "entry_a", transpose=True)
            cp(we.entry_b, pfx + "entry_b", transpose=True)
            cp(we.norm_a.weight, pfx + "norm_a.weight")
            cp(we.norm_s.weight, pfx + "norm_s.weight")
            cp(we.g_state_base, pfx + "g_state_base")
            cp(we.g_state_pass, pfx + "g_state_pass", T - 1)
            cp(we.g_state_rem, pfx + "g_state_rem", T - 1)
            cp(we.g_mix_base, pfx + "g_mix_base")
            cp(we.g_mix_pass, pfx + "g_mix_pass", T - 1)
            cp(we.g_mix_rem, pfx + "g_mix_rem", T - 1)
            for i in range(len(self.core_layers)):
                mx = self.mixers[p][i]
                pfx = f"core_steps.{i}.mixer."
                cp(mx.mix_a, pfx + "mix_a", transpose=True)
                cp(mx.mix_b, pfx + "mix_b", transpose=True)
                cp(mx.norm.weight, pfx + "norm.weight")
                cp(mx.gamma_base, pfx + "gamma")
                cp(mx.dkappa_base, pfx + "delta_kappa")
                cp(mx.gamma_pass, pfx + "gamma_pass", T - 1)
                cp(mx.gamma_rem, pfx + "gamma_rem", T - 1)
                cp(mx.dkappa_pass, pfx + "dkappa_pass", T - 1)
                cp(mx.dkappa_rem, pfx + "dkappa_rem", T - 1)
        return n


def _text_layers(model):
    root = model
    if hasattr(root, "language_model"):
        return root.language_model.layers
    if hasattr(root, "layers"):
        return root.layers
    inner = getattr(root, "model", None)
    if inner is not None:
        if hasattr(inner, "language_model"):
            return inner.language_model.layers
        if hasattr(inner, "layers"):
            return inner.layers
    raise AttributeError(f"cannot find decoder layers on {type(model).__name__}")
