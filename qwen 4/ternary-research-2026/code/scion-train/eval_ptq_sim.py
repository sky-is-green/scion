"""PTQ simulation in exact PyTorch: replace packed experts with merged
(W + fold + adapter) weights quantized+dequantized through the exporter's
Lloyd PTQ1_0 encode (group128), all else exact (BF16 body/PLE, top-8).
Modes evaluated sequentially: exact -> ptq39 -> ptqall, teacher-forced
on first held-out sequences (FINAL / think-concluding / think-internal)."""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer, _encode_slice, unpack_ternary_codes  # noqa: E402
from train_eos_recovery import load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

THINK_END = 248069
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"


def ptq_dequant(w: torch.Tensor) -> torch.Tensor:
    codes, scales = _encode_slice(w.float(), 128, "lloyd")
    t = unpack_ternary_codes(codes).float()
    return (t * scales.float().unsqueeze(-1)).reshape(w.shape)


def q9_dequant(w: torch.Tensor, group: int = 128) -> torch.Tensor:
    """9-level uniform (2-plane ternary range {-4..4}), per-group128 max scale
    round-tripped through fp16."""
    shape = w.shape
    gv = w.float().reshape(*shape[:-1], shape[-1] // group, group)
    scale = (gv.abs().amax(-1, keepdim=True) / 4).clamp_min(1e-12).half().float()
    q = torch.clamp(torch.round(gv / scale.clamp_min(1e-12)), -4, 4)
    return (q * scale).reshape(shape)


def lsq4_dequant(w: torch.Tensor) -> torch.Tensor:
    from qwen4exp_proxy import _encode_slice_lsq4
    codes, scales = _encode_slice_lsq4(w.float(), 128)
    t = unpack_ternary_codes(codes).float()
    return (t * scales.float().unsqueeze(-1)).reshape(w.shape)


def tern2d_dequant(w: torch.Tensor) -> torch.Tensor:
    from s1_layer0_bench import ternarize
    t, a, c = ternarize(w.float())
    return a[:, None] * c[None, :] * t.float()


def int8_dequant(w: torch.Tensor, group: int = 128) -> torch.Tensor:
    shape = w.shape
    gv = w.float().reshape(*shape[:-1], shape[-1] // group, group)
    scale = (gv.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12).half().float()
    q = torch.clamp(torch.round(gv / scale), -127, 127)
    return (q * scale).reshape(shape)


def quant_dequant(w: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "int8":
        return int8_dequant(w)
    if kind == "tern2d":
        return tern2d_dequant(w)
    if kind == "ptq3":
        return ptq_dequant(w)
    if kind == "q9":
        return q9_dequant(w)
    if kind == "lsq4":
        return lsq4_dequant(w)
    raise ValueError(kind)


class SimExperts(torch.nn.Module):
    def __init__(self, d, config, dev, quantizer="ptq3", quantizer_dn=None, expert_kind=None):
        super().__init__()
        self.quantizer = quantizer
        self.quantizer_dn = quantizer_dn or quantizer
        self.expert_kind = expert_kind or {}
        self.num_experts = int(d["gu_pack"].shape[0])
        self.act_fn = ACT2FN[config.hidden_act]
        self.has_ad = bool(d.get("has_adapters", False))
        self.mu_x = d["mu_x"].to(dev, torch.float32)
        self.mu_h = d["mu_h"].to(dev, torch.float32)
        self.gu_fold_v = d["gu_fold_v"].to(dev, torch.float32)
        self.dn_fold_v = d["dn_fold_v"].to(dev, torch.float32)
        self.mu_x_sq = (self.mu_x ** 2).sum().clamp_min(1e-12)
        self.mu_h_sq = (self.mu_h ** 2).sum(-1).clamp_min(1e-12)
        for tag in ("gu", "dn"):
            setattr(self, f"{tag}_pack", d[f"{tag}_pack"].to(dev))
            setattr(self, f"{tag}_n", int(d[f"{tag}_n"]))
            setattr(self, f"{tag}_shape", tuple(d[f"{tag}_shape"]))
            setattr(self, f"{tag}_row", d[f"{tag}_row"].to(dev, torch.float32))
            setattr(self, f"{tag}_col", d[f"{tag}_col"].to(dev, torch.float32))
        if self.has_ad:
            for suf in ("gu_ada", "gu_adb", "dn_ada", "dn_adb"):
                setattr(self, f"{suf}_pack", d[f"{suf}_pack"].to(dev))
                setattr(self, f"{suf}_n", int(d[f"{suf}_n"]))
                setattr(self, f"{suf}_shape", tuple(d[f"{suf}_shape"]))
                setattr(self, f"{suf}_row", d[f"{suf}_row"].to(dev, torch.float32))
                setattr(self, f"{suf}_col", d[f"{suf}_col"].to(dev, torch.float32))

    def _w(self, tag, e):
        return unpack_trits(getattr(self, f"{tag}_pack")[e:e + 1],
                            getattr(self, f"{tag}_n"),
                            getattr(self, f"{tag}_shape"))[0]

    def _ada(self, suf, e):
        tt = unpack_trits(getattr(self, f"{suf}_pack")[e:e + 1],
                          getattr(self, f"{suf}_n"),
                          getattr(self, f"{suf}_shape"))[0].float()
        return getattr(self, f"{suf}_row")[e][:, None] * getattr(self, f"{suf}_col")[e][None, :] * tt

    def _merged(self, tag, e):
        t = self._w(tag, e).float()
        w = getattr(self, f"{tag}_row")[e][:, None] * getattr(self, f"{tag}_col")[e][None, :] * t
        if self.has_ad:
            w = w + self._ada(f"{tag}_ada" if tag == "gu" else "dn_ada", e) @ \
                self._ada(f"{tag}_adb" if tag == "gu" else "dn_adb", e)
        if tag == "gu":
            w = w + self.gu_fold_v[e][:, None] * self.mu_x[None, :] / self.mu_x_sq
        else:
            muh = self.mu_h[e]
            w = w + self.dn_fold_v[e][:, None] * muh[None, :] / (muh ** 2).sum().clamp_min(1e-12)
        kind = self.expert_kind.get((tag, e), self.quantizer if tag == "gu" else self.quantizer_dn)
        return w.float() if kind == "exact" else quant_dequant(w, kind)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            e = int(ei[0])
            pos, tok_idx = torch.where(mask[e])
            cur = hidden_states[tok_idx].float()
            wg = self._merged("gu", e)
            z = (cur * 1.0) @ wg.T  # merged weight already includes scales/fold/adapter
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            wd = self._merged("dn", e)
            y = h @ wd.T
            y = y * top_k_weights[tok_idx, pos, None].float()
            final.index_add_(0, tok_idx, y.to(final.dtype))
        return final


@torch.no_grad()
def evaluate(model, seqs, tok, dev, open_id):
    finals, concl, tinternal, lms = [], [], [], []
    for s in seqs:
        ids = torch.tensor([s["ids"]], device=dev)
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(o.last_hidden_state[0]).float()
        lms.append(float(F.cross_entropy(logits[:-1], ids[0, 1:])))
        fin = logits[-2]
        finals.append((float(fin.max()) - float(fin[EOS]), int((fin > fin[EOS]).sum().item()) + 1))
        open_idx = s["ids"].index(open_id)
        for b in s["boundaries"]:
            p = b["logit_idx"] + 1
            if p <= open_idx:
                continue
            lg = logits[b["logit_idx"]]
            if b["label"] == THINK_END:
                concl.append((float(lg.max()) - float(lg[THINK_END]),
                              int((lg > lg[THINK_END]).sum().item()) + 1,
                              float(lg.max()) - float(lg[EOS])))
            elif b["segment"] == "think":
                tinternal.append(int(lg.argmax().item()) == EOS)
        del o, logits, ids
    def med(xs):
        return statistics.median(xs) if xs else None
    return {
        "lm_ce": statistics.mean(lms),
        "final_gap_median": med([x[0] for x in finals]),
        "final_rank1": sum(x[1] == 1 for x in finals),
        "finals": [(round(a, 2), b) for a, b in finals],
        "concl_thinkend_gap_median": med([x[0] for x in concl]),
        "concl_thinkend_rank1": sum(x[1] == 1 for x in concl),
        "concl_n": len(concl),
        "think_internal_eos_top": f"{sum(tinternal)}/{len(tinternal)}",
    }


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:4]
    # note: merged-weight forward uses raw cur (no centering) -- correct for GGUF semantics
    model = build_model(str(PACKED), True, dev, config)
    model.requires_grad_(False)
    model.eval()
    print("exact:", evaluate(model, seqs, tok, dev, open_id), flush=True)

    def install(layer_list):
        for li in layer_list:
            d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
            model.layers[li].mlp.experts = SimExperts(d, config, dev)
            del d
        torch.cuda.empty_cache()

    t0 = time.time()
    install([39])
    print(f"ptq39 ({time.time()-t0:.0f}s):", evaluate(model, seqs, tok, dev, open_id), flush=True)

    t0 = time.time()
    install(list(range(39)))
    print(f"ptqall ({time.time()-t0:.0f}s):", evaluate(model, seqs, tok, dev, open_id), flush=True)
    print("NOTE merged forward uses uncentered cur -- GGUF semantics; exact-mode fold "
          "term in standard experts is (x.mu)/||mu||^2 * v added to scaled x@W^T, "
          "algebraically identical before PTQ.", flush=True)


if __name__ == "__main__":
    main()
