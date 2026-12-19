"""Pack Scion ternary layer files to base-3 (5 trits/byte) and validate.

Input:  s1_full.py layer files (int8 trits in {-1,0,1}, fp32 row/col scales).
Output: one packed file per layer with uint8 base-3 trits, fp16 scales, and
        fp32 centering terms. The trit packing is lossless.

Usage:
  python pack_scion.py --in .../ternary-adapters --out .../packed --layers 0-39
  python pack_scion.py --in .../ternary-adapters-smoke --out .../packed-smoke \
      --layers 0 --verify
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

CHUNK = 32


def _pow3_table():
    lut = torch.empty((256, 5), dtype=torch.uint8)
    for v in range(256):
        x = v
        digits = []
        for _ in range(5):
            digits.append(x % 3)
            x //= 3
        lut[v] = torch.tensor(digits[::-1], dtype=torch.uint8)
    return lut


LUT = _pow3_table()


def pack_trits(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """t [E, ...] int8 {-1,0,1} -> uint8 [E, ceil(numel/E/5)], n_per_expert."""
    e = t.shape[0]
    flat = t.reshape(e, -1)
    n = flat.shape[1]
    pad = (-n) % 5
    if pad:
        flat = torch.cat([flat, torch.zeros((e, pad), dtype=flat.dtype)], 1)
    nbytes = flat.shape[1] // 5
    out = torch.empty((e, nbytes), dtype=torch.uint8)
    for s in range(0, e, CHUNK):
        u = (flat[s:s + CHUNK].to(torch.int16) + 1).to(torch.uint8)
        u = u.reshape(-1, 5)
        b = ((((u[:, 0] * 3 + u[:, 1]) * 3 + u[:, 2]) * 3 + u[:, 3]) * 3
             + u[:, 4])
        out[s:s + CHUNK] = b.reshape(-1, nbytes)
    return out, n


def unpack_trits(pack: torch.Tensor, n: int, shape: tuple[int, ...]) -> torch.Tensor:
    """pack [E, nbytes] -> int8 [E, *shape], inverse of pack_trits for one chunk."""
    e = pack.shape[0]
    lut = LUT.to(pack.device)
    out = torch.empty((e, n), dtype=torch.int8, device=pack.device)
    for s in range(0, e, CHUNK):
        d = lut[pack[s:s + CHUNK].long()].reshape(-1, pack.shape[1] * 5)
        out[s:s + CHUNK] = d[:, :n].to(torch.int8) - 1
    return out.reshape((e, *shape))


def pack_one(path: Path, out_path: Path, verify: bool) -> dict:
    d = torch.load(path, map_location="cpu")
    out = {
        "layer": int(d["layer"]),
        "format": "scion-ternary-2d-v1",
        "rank": int(d.get("adapter_rank", 16)),
        "adapter_svd": str(d.get("adapter_svd", "")),
        "has_adapters": "gu_ad_a_t" in d,
    }
    specs = []
    for tag, tkey, akey, ckey in (
        ("gu", "gate_up_t", "gate_up_a", "gate_up_c"),
        ("dn", "down_t", "down_a", "down_c"),
        ("gu_ada", "gu_ad_a_t", "gu_ad_a_a", "gu_ad_a_c"),
        ("gu_adb", "gu_ad_b_t", "gu_ad_b_a", "gu_ad_b_c"),
        ("dn_ada", "dn_ad_a_t", "dn_ad_a_a", "dn_ad_a_c"),
        ("dn_adb", "dn_ad_b_t", "dn_ad_b_a", "dn_ad_b_c"),
    ):
        if tkey not in d:
            continue
        t = d[tkey]
        shape = tuple(t.shape[1:])
        pack, n = pack_trits(t)
        out[f"{tag}_pack"] = pack
        out[f"{tag}_n"] = n
        out[f"{tag}_shape"] = list(shape)
        out[f"{tag}_row"] = d[akey].to(torch.float16)
        out[f"{tag}_col"] = d[ckey].to(torch.float16)
        specs.append((tag, t, pack, n, shape))
    for k in ("gate_up_bias", "down_bias", "mu_h", "mu_x"):
        if k in d:
            out[k] = d[k].to(torch.float32)

    trit_bytes = sum(v.numel() for k, v in out.items() if k.endswith("_pack"))
    scale_bytes = sum(v.numel() * 2 for k, v in out.items()
                      if k.endswith(("_row", "_col")))
    float_bytes = sum(v.numel() * 4 for k, v in out.items()
                      if k in ("gate_up_bias", "down_bias", "mu_h", "mu_x"))
    # Export fold: the uncentered weight W_hat has no per-expert bias in GGUF.
    # The rank-1 correction d = mu (b - mu W_hat^T)^T / ||mu||^2 makes
    # mu (W_hat + d)^T = b exactly, so x (W_hat + d)^T matches the centered
    # function at the mean input. Store the vector v = b - mu W_hat^T.
    if "gate_up_bias" in d and "mu_x" in d:
        mu_x = d["mu_x"].float()
        e = d["gate_up_t"].shape[0]
        v_gu = torch.empty_like(d["gate_up_bias"], dtype=torch.float32)
        v_dn = torch.empty_like(d["down_bias"], dtype=torch.float32)
        with torch.no_grad():
            for ee in range(e):
                wg = (d["gate_up_a"][ee][:, None] * d["gate_up_c"][ee][None, :]
                      * d["gate_up_t"][ee].float())
                if "gu_ad_a_t" in d:
                    ag = (d["gu_ad_a_a"][ee][:, None] * d["gu_ad_a_c"][ee][None, :]
                          * d["gu_ad_a_t"][ee].float())
                    bg = (d["gu_ad_b_a"][ee][:, None] * d["gu_ad_b_c"][ee][None, :]
                          * d["gu_ad_b_t"][ee].float())
                    wg = wg + ag @ bg
                v_gu[ee] = d["gate_up_bias"][ee] - mu_x @ wg.T
                wd = (d["down_a"][ee][:, None] * d["down_c"][ee][None, :]
                      * d["down_t"][ee].float())
                if "dn_ad_a_t" in d:
                    ad = (d["dn_ad_a_a"][ee][:, None] * d["dn_ad_a_c"][ee][None, :]
                          * d["dn_ad_a_t"][ee].float())
                    bd = (d["dn_ad_b_a"][ee][:, None] * d["dn_ad_b_c"][ee][None, :]
                          * d["dn_ad_b_t"][ee].float())
                    wd = wd + ad @ bd
                v_dn[ee] = d["down_bias"][ee] - d["mu_h"][ee] @ wd.T
        out["gu_fold_v"] = v_gu
        out["dn_fold_v"] = v_dn
        float_bytes += (v_gu.numel() + v_dn.numel()) * 4

    total_bytes = trit_bytes + scale_bytes + float_bytes
    e = d["gate_up_t"].shape[0]
    base_params = e * (math.prod(d["gate_up_t"].shape[1:])
                       + math.prod(d["down_t"].shape[1:]))
    out["packed_bytes"] = total_bytes
    out["expert_params"] = base_params
    out["bpw"] = total_bytes * 8.0 / max(base_params, 1)

    if verify:
        for tag, t, pack, n, shape in specs:
            rec = unpack_trits(pack, n, shape)
            if not torch.equal(rec, t):
                bad = (rec != t).sum().item()
                raise SystemExit(f"{path.name} {tag}: {bad} trits differ")
        print(f"  verify: all {len(specs)} tensors round-trip exactly", flush=True)

    torch.save(out, out_path)
    return {"layer": out["layer"], "bytes": total_bytes, "bpw": out["bpw"],
            "file_bytes": out_path.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    manifest = []
    t0 = time.time()
    for li in layers:
        path = src / f"layer{li:02d}.pt"
        if not path.exists():
            print(f"missing {path}", flush=True)
            continue
        info = pack_one(path, dst / f"layer{li:02d}.pack.pt", args.verify)
        manifest.append(info)
        print(f"layer {li:02d}: {info['bytes']/1e6:.1f} MB payload "
              f"{info['bpw']:.3f} bpw file {info['file_bytes']/1e9:.2f} GB",
              flush=True)
    total = sum(m["bytes"] for m in manifest)
    print(f"\nlayers {len(manifest)} payload {total/1e9:.2f} GB "
          f"avg {sum(m['bpw'] for m in manifest)/max(len(manifest),1):.3f} bpw "
          f"time {time.time()-t0:.1f}s", flush=True)
    json.dump(manifest, open(dst / "manifest.json", "w"), indent=2)


if __name__ == "__main__":
    main()
