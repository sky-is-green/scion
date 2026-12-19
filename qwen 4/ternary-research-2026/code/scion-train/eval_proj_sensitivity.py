"""Per-projection + per-expert sensitivity probe (GSQ-RCO-for-ternary step 1):
E2: per-expert PTQ error energy (gate/up hx_diag-weighted, down Frobenius)
E1: projection ablation from PTQ-all base (gu-exact / dn-exact / dn-q9 / gu-q9)
Top16 routing, PtqAware39 step104 adapters, top16-trained config helpers.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

WORK = Path("/home/penis/Desktop/work")
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_ptq_sim import SimExperts  # noqa: E402
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer, unpack_ternary_codes  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from train_ptqaware_full import build_ptq_base, _merged_chunk, PACKED_FOLD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"
TERN32 = WORK / "scion-train-qwen4-2026-12/s1/ternary-32k"


def summ_str(name, r):
    return (f"{name}: FINALfrac={r['FINAL']['frac_top']:.2f} concl={r['think_concluding']['frac_top']:.2f} "
            f"finalint={r['final_internal']['frac_top']:.2f} lm={r['lm_ce']:.3f}")


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 16
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:6]

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    build_ptq_base(model, config, dev, upto=39)
    d39 = torch.load(PACKED_FOLD / "layer39.pack.pt", map_location="cpu")
    experts39 = PtqAwareExperts39(d39, config, dev, rank=16)
    del d39
    experts39.load_state_dict(torch.load(CKPT, map_location="cpu"))
    experts39.requires_grad_(False)
    experts39.alpha = 1.0
    model.layers[39].mlp.experts = experts39
    model.eval()
    orig = {li: model.layers[li].mlp.experts for li in range(39)}

    base = evaluate(model, seqs, tok, dev, open_id)
    print(summ_str("BASE ptqall", base), flush=True)

    # ---- E2: per-expert error energy ----
    t0 = time.time()
    per_layer = []
    top_gu, top_dn = [], []
    for li in range(39):
        mod = orig[li]
        d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
        hx = torch.load(TERN32 / f"layer{li:02d}.pt", map_location="cpu")["hx_diag"].to(dev).float()
        err_gu = torch.zeros(256, device=dev)
        err_dn = torch.zeros(256, device=dev)
        rel_dn = torch.zeros(256, device=dev)
        for s0 in range(0, 256, 32):
            wg = _merged_chunk(d, "gu", s0, s0 + 32, dev)
            codes = mod.gu_codes[s0:s0 + 32]
            t = unpack_ternary_codes(codes).float()
            wq = (t * mod.gu_scales[s0:s0 + 32].float().unsqueeze(-1)).reshape(wg.shape)
            delta = wg - wq
            err_gu[s0:s0 + 32] = (delta ** 2 * hx[None, None, :]).sum(dim=(1, 2))
            del wg, wq, delta, t
            wd = _merged_chunk(d, "dn", s0, s0 + 32, dev)
            codes = mod.dn_codes[s0:s0 + 32]
            t = unpack_ternary_codes(codes).float()
            wq = (t * mod.dn_scales[s0:s0 + 32].float().unsqueeze(-1)).reshape(wd.shape)
            delta = wd - wq
            err_dn[s0:s0 + 32] = (delta ** 2).sum(dim=(1, 2))
            rel_dn[s0:s0 + 32] = err_dn[s0:s0 + 32] / (wd ** 2).sum(dim=(1, 2)).clamp_min(1e-30)
            del wd, wq, delta, t
        del d
        eg = err_gu.cpu().tolist(); ed = rel_dn.cpu().tolist()
        per_layer.append({"layer": li, "gu_err_mean": statistics.mean(eg), "gu_err_p90": sorted(eg)[230],
                          "gu_err_max": max(eg), "dn_rel_mean": statistics.mean(ed),
                          "dn_rel_p90": sorted(ed)[230], "dn_rel_max": max(ed)})
        for e in range(256):
            top_gu.append((eg[e], li, e)); top_dn.append((ed[e], li, e))
        if li % 8 == 0:
            print(f"E2 layer {li} {time.time()-t0:.0f}s gu_mean={per_layer[-1]['gu_err_mean']:.3f} "
                  f"dn_rel_mean={per_layer[-1]['dn_rel_mean']:.4f}", flush=True)
    top_gu.sort(reverse=True); top_dn.sort(reverse=True)
    print("TOP gu experts:", [(round(v, 2), l, e) for v, l, e in top_gu[:15]], flush=True)
    print("TOP dn experts:", [(round(v, 4), l, e) for v, l, e in top_dn[:15]], flush=True)
    print("BOTTOM gu experts:", [(round(v, 2), l, e) for v, l, e in top_gu[-5:]], flush=True)

    # ---- E1: projection ablation ----
    results = {"base": base, "per_layer_err": per_layer,
               "top_gu": top_gu[:50], "top_dn": top_dn[:50]}
    variants = [("gu_exact_dn_ptq", "exact", "ptq3"),
                ("gu_ptq_dn_exact", "ptq3", "exact"),
                ("gu_ptq_dn_q9", "ptq3", "q9"),
                ("gu_q9_dn_ptq", "q9", "ptq3")]
    orig.clear()  # codes freed layer-by-layer as SimExperts replace them
    for name, qgu, qdn in variants:
        for li in range(39):
            d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
            model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer=qgu, quantizer_dn=qdn)
            del d
        torch.cuda.empty_cache()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(summ_str(name, r), flush=True)
        results[name] = r

    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/proj-sensitivity.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    print(f"wrote {out} total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
