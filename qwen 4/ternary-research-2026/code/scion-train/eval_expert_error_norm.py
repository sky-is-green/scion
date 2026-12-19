"""Normalized per-expert PTQ error: gu hx-weighted relative, dn relative.
Ranks experts for allocation; prints distribution stats + top lists."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer, _encode_slice, unpack_ternary_codes  # noqa: E402
from train_ptqaware_full import _merged_chunk, PACKED_FOLD  # noqa: E402

TERN32 = WORK / "scion-train-qwen4-2026-12/s1/ternary-32k"


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 16
    tok = None
    model = build_model(str(PACKED_FOLD), True, dev, config)
    del model  # only for config/device warmup; free memory
    torch.cuda.empty_cache()

    per_layer = []
    all_gu, all_dn = [], []
    t0 = time.time()
    for li in range(39):
        d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
        hx = torch.load(TERN32 / f"layer{li:02d}.pt", map_location="cpu")["hx_diag"].to(dev).float()
        rel_gu = torch.zeros(256, device=dev)
        rel_dn = torch.zeros(256, device=dev)
        for s0 in range(0, 256, 32):
            wg = _merged_chunk(d, "gu", s0, s0 + 32, dev)
            codes, scales = _encode_slice(wg, 128, "lloyd")
            t = unpack_ternary_codes(codes).float()
            wq = (t * scales.float().unsqueeze(-1)).reshape(wg.shape)
            num = ((wg - wq) ** 2 * hx[None, None, :]).sum(dim=(1, 2))
            den = (wg ** 2 * hx[None, None, :]).sum(dim=(1, 2)).clamp_min(1e-30)
            rel_gu[s0:s0 + 32] = num / den
            del wg, wq, t, codes, scales
            wd = _merged_chunk(d, "dn", s0, s0 + 32, dev)
            codes, scales = _encode_slice(wd, 128, "lloyd")
            t = unpack_ternary_codes(codes).float()
            wq = (t * scales.float().unsqueeze(-1)).reshape(wd.shape)
            rel_dn[s0:s0 + 32] = ((wd - wq) ** 2).sum(dim=(1, 2)) / (wd ** 2).sum(dim=(1, 2)).clamp_min(1e-30)
            del wd, wq, t, codes, scales
        del d
        rg = rel_gu.cpu().tolist(); rd = rel_dn.cpu().tolist()
        per_layer.append({"layer": li, "gu_rel_mean": statistics.mean(rg),
                          "gu_rel_p90": sorted(rg)[230], "gu_rel_max": max(rg),
                          "dn_rel_mean": statistics.mean(rd), "dn_rel_p90": sorted(rd)[230],
                          "dn_rel_max": max(rd)})
        all_gu += [(rg[e], li, e) for e in range(256)]
        all_dn += [(rd[e], li, e) for e in range(256)]
        if li % 8 == 0:
            print(f"L{li} gu_rel mean={per_layer[-1]['gu_rel_mean']:.4f} p90={per_layer[-1]['gu_rel_p90']:.4f} "
                  f"dn_rel mean={per_layer[-1]['dn_rel_mean']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    all_gu.sort(reverse=True); all_dn.sort(reverse=True)
    print("TOP gu rel:", [(round(v, 4), l, e) for v, l, e in all_gu[:15]], flush=True)
    print("TOP dn rel:", [(round(v, 4), l, e) for v, l, e in all_dn[:15]], flush=True)
    print("gu rel percentiles: median", statistics.median([x[0] for x in all_gu]),
          "p99", sorted(x[0] for x in all_gu)[int(0.99 * len(all_gu))], flush=True)
    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/expert-error-norm.json"
    out.write_text(json.dumps({"per_layer": per_layer, "top_gu": all_gu[:200],
                               "top_dn": all_dn[:200]}, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
