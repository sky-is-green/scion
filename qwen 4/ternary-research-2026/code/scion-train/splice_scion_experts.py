"""Splice Scion PTQ1_0 expert tensors into a released Facet GGUF.

Preserves the Facet body, PLE KV/tensors, tokenizer, and head exactly. Only
``blk.N.ffn_{gate,up,down}_exps.weight`` are replaced. The Facet model already
loads in Loom, so the spliced model keeps a known-good container.

Usage:
  python splice_scion_experts.py --facet .../Facet-...small...gguf \
    --scion-dir .../packed-base-32k-fold --out .../scion-spliced.gguf
  # copy-only container test:
  python splice_scion_experts.py --facet ... --copy-only --out .../facet-copy.gguf
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
REPO = WORK / "scion/qwen 3.8/moe"
CALIB = Path(__file__).parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIB))

import gguf  # noqa: E402
from qwen4exp_proxy import _encode_slice  # noqa: E402
import ptq1_0  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402

for _name, _id, _size in (("PTQ1_0", 143, 28), ("Q2_0_G128", 142, 34)):
    if not hasattr(gguf.GGMLQuantizationType, _name):
        setattr(gguf.GGMLQuantizationType, _name, _id)
    _m = getattr(gguf.GGMLQuantizationType, _name)
    gguf.GGMLQuantizationType._value2member_map_[_id] = _m
    gguf.GGML_QUANT_SIZES.setdefault(_m, (128, _size))
PTQ1 = gguf.GGMLQuantizationType.PTQ1_0


class ExpertSource:
    def __init__(self, scion_dir: Path):
        self.dir = Path(scion_dir)
        self.cache = {}
        self.layer = None
        self.n_layers = len(list(self.dir.glob("layer*.pack.pt")))

    def _rec(self, d, tag, e):
        t = unpack_trits(d[f"{tag}_pack"][e:e + 1], int(d[f"{tag}_n"]),
                         tuple(d[f"{tag}_shape"]))[0].float()
        w = (d[f"{tag}_row"][e].float()[:, None]
             * d[f"{tag}_col"][e].float()[None, :] * t)
        if d.get("has_adapters", False):
            def _ada(suffix):
                tt = unpack_trits(d[f"{suffix}_pack"][e:e + 1], int(d[f"{suffix}_n"]),
                                  tuple(d[f"{suffix}_shape"]))[0].float()
                return (d[f"{suffix}_row"][e].float()[:, None]
                        * d[f"{suffix}_col"][e].float()[None, :] * tt)
            A = _ada("gu_ada" if tag == "gu" else "dn_ada")
            B = _ada("gu_adb" if tag == "gu" else "dn_adb")
            w = w + A @ B
        return w

    def _fold(self, d, tag, e):
        v = d[f"{tag}_fold_v"][e].float()
        if tag == "gu":
            mu = d["mu_x"].float()
            return v[:, None] * mu[None, :] / (mu ** 2).sum().clamp_min(1e-12)
        muh = d["mu_h"][e].float()
        return v[:, None] * muh[None, :] / (muh ** 2).sum().clamp_min(1e-12)

    def get(self, layer: int, proj: str):
        if self.layer != layer:
            self.cache = {}
            self.layer = layer
            d = torch.load(self.dir / f"layer{layer:02d}.pack.pt",
                           map_location="cpu")
            n_exp = int(d["gu_pack"].shape[0])
            n_ff = 512
            raw = {"gate": [], "up": [], "down": []}
            for e in range(n_exp):
                wg = self._rec(d, "gu", e) + self._fold(d, "gu", e)
                gate, up = wg[:n_ff], wg[n_ff:2 * n_ff]
                wd = self._rec(d, "dn", e) + self._fold(d, "dn", e)
                for name, mat in (("gate", gate), ("up", up), ("down", wd)):
                    codes, scales = _encode_slice(mat, 128, "lloyd")
                    q, hh, s = ptq1_0.repack_bank_ptq1_0(codes, scales)
                    b = ptq1_0.pack_block_bytes(q, hh, s)
                    raw[name].append(b.numpy())
            for name in raw:
                a = np.stack(raw[name], axis=0)  # [E, N, blocks, 28]
                self.cache[name] = a.reshape(*a.shape[:-2],
                                             a.shape[-2] * a.shape[-1])
            del d
        return self.cache[proj]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facet", required=True)
    ap.add_argument("--scion-dir", default="")
    ap.add_argument("--copy-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.facet)
    arch = reader.get_field("general.architecture").contents()
    writer = gguf.GGUFWriter(args.out, arch, use_temp_file=True)
    n_kv = 0
    for key, f in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        vtype = f.types[0]
        sub = f.types[1] if len(f.types) > 1 else None
        writer.add_key_value(key, f.contents(), vtype, sub_type=sub)
        n_kv += 1
    print(f"copied {n_kv} KV fields, {len(reader.tensors)} tensors", flush=True)

    src = None if args.copy_only else ExpertSource(Path(args.scion_dir))
    t0 = time.time()
    for i, t in enumerate(reader.tensors):
        name = t.name
        if (not args.copy_only and name.startswith("blk.")
                and name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight",
                                   "ffn_down_exps.weight"))):
            layer = int(name.split(".")[1])
            proj = ("gate" if "gate_exps" in name
                    else "up" if "up_exps" in name else "down")
            if layer >= src.n_layers:
                # MTP/draft block beyond the calibrated layers: keep Facet.
                if t.tensor_type in (gguf.GGMLQuantizationType.F32,
                                     gguf.GGMLQuantizationType.F16):
                    writer.add_tensor(name, t.data)
                else:
                    writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)
                continue
            raw = src.get(layer, proj)
            writer.add_tensor(name, raw, raw_dtype=PTQ1)
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(reader.tensors)} tensors "
                      f"{time.time()-t0:.0f}s", flush=True)
        else:
            if t.tensor_type in (gguf.GGMLQuantizationType.F32,
                                 gguf.GGMLQuantizationType.F16):
                writer.add_tensor(name, t.data)
            else:
                writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    size = Path(args.out).stat().st_size
    print(f"wrote {args.out} {size/1e9:.2f} GB in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
