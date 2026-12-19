"""Compare PLE tensors + ple KV metadata: our clean GGUF vs Facet small."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

OURS = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/scion-32k-fold-ptqfull-f16.gguf"
FACET = "/home/penis/Desktop/work/models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_val(f, t):
    sizes = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4),
             5: ("i", 4), 6: ("f", 4), 7: ("B", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
    if t == 8:
        return read_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            return [read_str(f) for _ in range(n)]
        fmt, s = sizes[et]
        return [struct.unpack("<" + fmt, f.read(s))[0] for _ in range(n)]
    fmt, s = sizes[t]
    return struct.unpack("<" + fmt, f.read(s))[0]


def parse(path):
    with open(path, "rb") as f:
        f.read(4)
        _ver, tc, kv = struct.unpack("<IQQ", f.read(20))
        kvs = {}
        for _ in range(kv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kvs[k] = read_val(f, t)
        tensors = []
        for _ in range(tc):
            nm = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((nm, tuple(dims), ty, off))
        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        out = {}
        for nm, dims, ty, off in tensors:
            if "ple" not in nm:
                continue
            f.seek(data_start + off)
            n = int(np.prod(dims)) if dims else 1
            if ty == 0:
                arr = np.frombuffer(f.read(4 * n), dtype="<f4").astype(np.float64)
            elif ty == 1:
                arr = np.frombuffer(f.read(2 * n), dtype="<f2").astype(np.float64)
            else:
                arr = None
            out[nm] = (dims, ty, arr)
    return kvs, out


def main():
    ok, ot = parse(OURS)
    fk, ft = parse(FACET)
    print("PLE KV comparison:")
    for k in sorted(set(ok) | set(fk)):
        if "ple" in k or "embedding_length_per_layer" in k:
            same = ok.get(k) == fk.get(k)
            print(f" {k}: same={same} ours={str(ok.get(k))[:80]} facet={str(fk.get(k))[:80]}")
    print("PLE tensors:")
    for nm in sorted(set(ot) | set(ft)):
        if nm not in ot:
            print(f" {nm}: MISSING in ours"); continue
        if nm not in ft:
            print(f" {nm}: extra in ours"); continue
        od, oty, oa = ot[nm]
        fd, fty, fa = ft[nm]
        if oa is not None and fa is not None:
            d = float(np.abs(oa - fa).max()) if oa.size == fa.size else -1
            corr = float(np.corrcoef(oa, fa)[0, 1]) if oa.size == fa.size and oa.size > 2 else -2
            print(f" {nm}: shape ours={od} facet={fd} type {oty}/{fty} maxdiff={d:.4f} corr={corr:.4f} "
                  f"ours[:3]={oa[:3]} facet[:3]={fa[:3]}")
        else:
            print(f" {nm}: shape ours={od} facet={fd} type {oty}/{fty} (non-float)")


if __name__ == "__main__":
    main()
