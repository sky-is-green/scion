"""Ternarize trained layer-39 float EOS adapters (v2-step208) and write a
new packed dir: packed-base-32k-fold with layer 39 replaced by fold+adapter
pack (original fold vectors preserved, matching the trained function).
Other layers hardlinked from packed-base-32k-fold.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))

from pack_scion import pack_trits, unpack_trits  # noqa: E402
from s1_layer0_bench import ternarize  # noqa: E402

SRC = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
ADAPTER = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/layer39-float-step208.pt"
DST = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
LAYER = 39


def ternarize_stack(mats: torch.Tensor):
    """mats [E, r, c] float -> (t int8 [E,r,c], row [E,r], col [E,c])."""
    E = mats.shape[0]
    t = torch.empty(mats.shape, dtype=torch.int8)
    row = torch.empty((E, mats.shape[1]), dtype=torch.float32)
    col = torch.empty((E, mats.shape[2]), dtype=torch.float32)
    for e in range(E):
        te, ae, ce = ternarize(mats[e].float())
        t[e] = te.cpu(); row[e] = ae.cpu(); col[e] = ce.cpu()
    return t, row, col


def main():
    sd = torch.load(ADAPTER, map_location="cpu")
    print({k: tuple(v.shape) for k, v in sd.items()}, flush=True)
    t0 = time.time()
    packed_adapters = {}
    errors = {}
    for tag, akey, bkey in (("gu", "gu_A", "gu_B"), ("dn", "dn_A", "dn_B")):
        A, B = sd[akey].float(), sd[bkey].float()
        ta, aa, ca = ternarize_stack(A)
        tb, ab, cb = ternarize_stack(B)
        # product approx error (sample of experts is fine; compute all cheaply in chunks)
        errs = []
        for s in range(0, A.shape[0], 32):
            orig = A[s:s + 32] @ B[s:s + 32]
            ah = aa[s:s + 32][:, :, None] * ca[s:s + 32][:, None, :] * ta[s:s + 32].float()
            bh = ab[s:s + 32][:, :, None] * cb[s:s + 32][:, None, :] * tb[s:s + 32].float()
            approx = ah @ bh
            errs.append(float(((orig - approx) ** 2).sum() / (orig ** 2).sum().clamp_min(1e-30)))
        errors[tag] = sum(errs) / len(errs)
        for suffix, t, r, c in ((f"{tag}_ada", ta, aa, ca), (f"{tag}_adb", tb, ab, cb)):
            pack, n = pack_trits(t)
            rec = unpack_trits(pack, n, tuple(t.shape[1:]))
            assert torch.equal(rec, t), f"{suffix} round-trip mismatch"
            packed_adapters[f"{suffix}_pack"] = pack
            packed_adapters[f"{suffix}_n"] = n
            packed_adapters[f"{suffix}_shape"] = list(t.shape[1:])
            packed_adapters[f"{suffix}_row"] = r.to(torch.float16)
            packed_adapters[f"{suffix}_col"] = c.to(torch.float16)
        print(f"{tag}: ternarized, product relMSE {errors[tag]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    d = torch.load(SRC / f"layer{LAYER:02d}.pack.pt", map_location="cpu")
    orig_bytes = d["packed_bytes"]
    calc = 0
    for k, v in d.items():
        if torch.is_tensor(v):
            if k.endswith("_pack"):
                calc += v.numel()
            elif k.endswith(("_row", "_col")):
                calc += v.numel() * 2
            elif v.dtype == torch.float32:
                calc += v.numel() * 4
    print(f"orig packed_bytes {orig_bytes} recomputed {calc}", flush=True)
    d.update(packed_adapters)
    d["has_adapters"] = True
    total = 0
    for k, v in d.items():
        if torch.is_tensor(v):
            if k.endswith("_pack"):
                total += v.numel()
            elif k.endswith(("_row", "_col")):
                total += v.numel() * 2
            elif v.dtype == torch.float32:
                total += v.numel() * 4
    d["packed_bytes"] = total
    d["bpw"] = total * 8.0 / d["expert_params"]
    print(f"new packed_bytes {total} bpw {d['bpw']:.3f} (was {orig_bytes})", flush=True)

    DST.mkdir(parents=True, exist_ok=True)
    for li in range(40):
        if li == LAYER:
            continue
        link = DST / f"layer{li:02d}.pack.pt"
        if link.exists() or link.is_symlink():
            link.unlink()
        try:
            os.link(SRC / f"layer{li:02d}.pack.pt", link)
        except OSError:
            import shutil
            shutil.copy2(SRC / f"layer{li:02d}.pack.pt", link)
    torch.save(d, DST / f"layer{LAYER:02d}.pack.pt")
    print(f"wrote {DST} errors={errors} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
