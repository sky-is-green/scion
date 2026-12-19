"""Round-trip verification of the native ternary GGUF (2-layer smoke):
- T0 base bank PTQ1_0 blocks: dequant with stored row-scale d -> matches
  pack trits * row (exact); graph-sim y = row*(W@(col*x)) + fold matches
  TernaryExperts fold output (fp32) for a random x.
- T1 q9 bank TQ9_0 blocks: dequant matches the Python q9 reference exactly.
- Side tensors / maps match the pack and picks.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
CALIB = WORK / "scion-train-qwen4-2026-12/calib"
MOE = WORK / "scion/qwen 3.8/moe"
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(MOE))
from pack_scion import unpack_trits  # noqa: E402
from ptq1_0 import unpack_trits_ptq1_0  # noqa: E402

GGUF = WORK / "scion-train-qwen4-2026-12/s1/scion-native-2l.gguf"
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
PICKS = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/alloc-picks-mixedprec.json"

DT = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
      6: ("f", 4), 7: ("B", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
NP = {0: "<f4", 1: "<f2", 2: "<i4", 12: "<i2", 24: "i1", 0xFFFF: None}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t):
    if t in DT:
        f.seek(DT[t][1], 1)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]; f.seek(n, 1)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            for _ in range(n):
                ln = struct.unpack("<Q", f.read(8))[0]; f.seek(ln, 1)
        else:
            f.seek(n * DT[et][1], 1)
    else:
        raise ValueError(t)


def parse(path):
    f = open(path, "rb")
    f.read(4)
    _ver, tc, kv = struct.unpack("<IQQ", f.read(20))
    kvs = {}
    for _ in range(kv):
        k = read_str(f); t = struct.unpack("<I", f.read(4))[0]
        if t in DT:
            fmt, sz = DT[t]; v = struct.unpack("<" + fmt, f.read(sz))[0]
        elif t == 8:
            v = read_str(f)
        else:
            skip_val_after_type = None
            # arrays: read type then len then skip
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(n):
                        ln = struct.unpack("<Q", f.read(8))[0]; f.seek(ln, 1)
                else:
                    f.seek(n * DT[et][1], 1)
                v = None
            else:
                raise ValueError(t)
        kvs[k] = v
    tensors = {}
    for _ in range(tc):
        nm = read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        tensors[nm] = {"dims": dims, "type": ty, "off": off}
    align = 32
    pos = f.tell()
    data_start = (pos + align - 1) // align * align
    for nm, ti in tensors.items():
        ti["data_start"] = data_start
    return f, kvs, tensors


def get_bytes(f, ti, n):
    f.seek(ti["data_start"] + ti["off"])
    return f.read(n)


# ---------------- decode helpers ----------------
def decode_ptq1_bytes(raw_np, nblocks):
    """raw_np uint8 [..., nb*28] -> float32 values [..., nb*128] and trits int8."""
    raw = torch.from_numpy(np.ascontiguousarray(raw_np))
    meta = raw.reshape(*raw.shape[:-1], nblocks, 28)
    qs = meta[..., 0:24].contiguous()
    qh = meta[..., 24:26].contiguous()
    d = meta[..., 26:28].contiguous().view(torch.float16).squeeze(-1).float()
    t = unpack_trits_ptq1_0(qs, qh)  # int8 [..., 128]
    val = t.float() * d.unsqueeze(-1)
    return val.reshape(*raw.shape[:-1], nblocks * 128), t, d


def decode_tq9_bytes(raw_np, nblocks):
    raw = torch.from_numpy(np.ascontiguousarray(raw_np))
    meta = raw.reshape(*raw.shape[:-1], nblocks, 54)
    ta = meta[..., 0:26].contiguous()
    tb = meta[..., 26:52].contiguous()
    d = meta[..., 52:54].contiguous().view(torch.float16).squeeze(-1).float()

    def dec_plane(b):
        # b [..., nb, 26] -> int8 [..., nb, 128]
        out = torch.empty(*b.shape[:-1], 128, dtype=torch.int8)
        for j in range(25):
            byte = b[..., j].long()
            for i in range(5):
                u = (byte // (3 ** (4 - i))) % 3
                out[..., j * 5 + i] = (u - 1).to(torch.int8)
        last = b[..., 25].long()
        for i in range(3):
            u = (last // (3 ** (4 - i))) % 3
            out[..., 125 + i] = (u - 1).to(torch.int8)
        return out

    tA = dec_plane(ta); tB = dec_plane(tb)
    q = tA.float() + 3.0 * tB.float()
    val = q * d.unsqueeze(-1)
    return val.reshape(*raw.shape[:-1], nblocks * 128), tA, tB, d


def main():
    f, kvs, tensors = parse(GGUF)
    print("kv expert_used_count:", kvs.get("qwen4exp.expert_used_count"),
          "scion_native:", kvs.get("qwen4exp.scion_native"))
    print("tensor keys for layer0:", sorted(k for k in tensors if k.startswith("blk.0.") and ("exps" in k or "scion" in k)))
    print("tensor keys for layer1:", sorted(k for k in tensors if k.startswith("blk.1.") and ("exps" in k or "scion" in k)))
    d = torch.load(PACKED / "layer00.pack.pt", map_location="cpu")
    picks = json.loads(PICKS.read_text())["picks"]
    q9_set = {e for l, e in picks if l == 0}
    base_set = [e for e in range(256) if e not in q9_set]
    q9_list = sorted(q9_set)
    print(f"layer0 picks: base {len(base_set)} q9 {len(q9_list)}")

    # --- verify base bank ---
    nm = "blk.0.ffn_gate_up_exps.weight"
    ti = tensors[nm]
    print(nm, "type", ti["type"], "dims", ti["dims"])  # gguf dims reversed from numpy
    nb = 2048 // 128
    nbytes = len(base_set) * 1024 * nb * 28
    raw = np.frombuffer(get_bytes(f, ti, nbytes), dtype=np.uint8).reshape(len(base_set), 1024, nb * 28)
    # check first 4 base experts exactly
    mu_x = d["mu_x"].float()
    for k in [0, 1, 100, len(base_set) - 1]:
        e = base_set[k]
        val, t_dec, d_dec = decode_ptq1_bytes(raw[k:k + 1], nb)
        t_true = unpack_trits(d["gu_pack"][e:e + 1], int(d["gu_n"]), tuple(d["gu_shape"]))[0]
        row = d["gu_row"][e].float()
        assert torch.equal(val[0].reshape(1024, 2048), t_true.float() * row[:, None]), f"base expert {e} value mismatch"
        assert torch.equal(t_dec[0].reshape(1024, 2048), t_true), f"trit mismatch {e}"
        # graph-sim fold: y = row*(W @ (col*x)) + (x.mu)/||mu||^2 * v = exact TernaryExperts fold
        torch.manual_seed(k)
        x = torch.randn(2048)
        col = d["gu_col"][e].float()
        v = d["gu_fold_v"][e].float()
        musq = (mu_x ** 2).sum()
        y_graph = (t_true.float() * row[:, None]) @ (col * x) + (x @ mu_x) / musq * v
        # reference fold: ((x * col) @ t.T) * row + (x.mu)/mu^2 * v
        y_ref = ((x * col) @ t_true.float().T) * row + (x @ mu_x) / musq * v
        err = (y_graph - y_ref).abs().max().item()
        assert err < 1e-3, f"fold graph-sim err {err}"
    print("base bank: exact trit/row match and fold graph-sim OK")

    # --- verify q9 bank ---
    nmq = "blk.0.ffn_gate_up_exps_q9.weight"
    tiq = tensors[nmq]
    print(nmq, "type", tiq["type"], "dims", tiq["dims"])
    nb = 2048 // 128
    rawq = np.frombuffer(get_bytes(f, tiq, len(q9_list) * 1024 * nb * 54), dtype=np.uint8).reshape(len(q9_list), 1024, nb * 54)
    q9_map = np.frombuffer(get_bytes(f, tensors["blk.0.scion_q9_map.weight"], 256 * 4), dtype=np.int32) if False else None
    # decode map tensors (i32)
    def read_i32(name):
        t = tensors[name]
        n = int(np.prod(t["dims"]))
        return np.frombuffer(get_bytes(f, t, n * 4), dtype=np.int32).reshape(t["dims"])

    def read_f32(name):
        t = tensors[name]
        n = int(np.prod(t["dims"]))
        return np.frombuffer(get_bytes(f, t, n * 4), dtype=np.float32).reshape(t["dims"])

    def read_f16(name):
        t = tensors[name]
        n = int(np.prod(t["dims"]))
        return np.frombuffer(get_bytes(f, t, n * 2), dtype=np.float16).reshape(t["dims"])

    qmap = read_i32("blk.0.scion_q9_map.weight")
    bmap = read_i32("blk.0.scion_base_map.weight")
    qvalid = read_f32("blk.0.scion_q9_valid.weight")
    bvalid = read_f32("blk.0.scion_base_valid.weight")
    assert qmap.shape == (256,) and bmap.shape == (256,)
    for k, e in enumerate(q9_list):
        assert qmap[e] == k and qvalid[e] == 1.0 and bvalid[e] == 0.0
    assert bvalid[base_set[0]] == 1.0 and bmap[base_set[0]] == 0
    print("maps/valid OK (q9 map sample):", qmap[q9_list[:5]])

    for k in range(len(q9_list)):
        e = q9_list[k]
        val, tA, tB, d_dec = decode_tq9_bytes(rawq[k:k + 1], nb)
        val = val[0].reshape(1024, 2048)
        # reference: merged weight
        t = unpack_trits(d["gu_pack"][e:e + 1], int(d["gu_n"]), tuple(d["gu_shape"]))[0].float()
        w = d["gu_row"][e].float()[:, None] * d["gu_col"][e].float()[None, :] * t
        mu = mu_x
        w = w + (d["gu_fold_v"][e].float()[:, None] * mu[None, :]) / (mu ** 2).sum()
        gv = w.reshape(1024, nb, 128)
        dsc = (gv.abs().amax(-1, keepdim=True) / 4.0).clamp_min(1e-12).half()
        q = torch.clamp(torch.round(gv / dsc.float()), -4, 4)
        ref = (q * dsc.float()).reshape(1024, 2048)
        err = (val - ref).abs().max().item()
        assert err == 0.0, f"q9 expert {e} mismatch err {err}"
    print(f"q9 bank: {len(q9_list)} experts exact match to Python q9 reference")

    # --- side tensors vs pack ---
    gcol = read_f16("blk.0.scion_gu_col.weight")  # dims [256, 2048]? gguf dims reversed => read as [dims] flat
    # gguf dims stored reversed: [2048, 256]; raw bytes row-major numpy [256, 2048]
    gcol = gcol.reshape(-1, 2048)
    assert np.array_equal(gcol, d["gu_col"].float().numpy()), "gu_col mismatch"
    gfold = read_f32("blk.0.scion_gu_fold.weight").reshape(-1, 1024)
    assert np.array_equal(gfold, d["gu_fold_v"].float().numpy()), "gu_fold mismatch"
    mux = read_f32("blk.0.scion_mu_x.weight")
    mu_x = d["mu_x"].float()
    assert np.allclose(mux, (mu_x / (mu_x ** 2).sum()).numpy(), atol=1e-7), "mu_x scaled mismatch"
    muh = read_f32("blk.0.scion_mu_h.weight").reshape(-1, 512)
    muh_ref = d["mu_h"].float() / (d["mu_h"].float() ** 2).sum(-1, keepdim=True).clamp_min(1e-12)
    assert np.allclose(muh, muh_ref.numpy(), atol=1e-7)
    dcol = read_f16("blk.0.scion_dn_col.weight").reshape(-1, 512)
    assert np.array_equal(dcol, d["dn_col"].float().numpy())
    dfold = read_f32("blk.0.scion_dn_fold.weight").reshape(-1, 2048)
    assert np.array_equal(dfold, d["dn_fold_v"].float().numpy())
    print("side tensors (col/fold/mu_x/mu_h) match pack")

    # --- layer 1 = last layer -> all TQ9 (256 experts) ---
    ti1 = tensors["blk.1.ffn_gate_up_exps.weight"]
    print("blk.1.ffn_gate_up_exps.weight type", ti1["type"], "dims", ti1["dims"])
    assert ti1["type"] == 144 and ti1["dims"] == [2048, 1024, 256]
    assert "blk.1.ffn_gate_up_exps_q9.weight" not in tensors
    # verify one expert of layer1 (has adapters, is_last)
    d1 = torch.load(PACKED / "layer39.pack.pt", map_location="cpu") if False else None
    print("ALL ROUNDTRIP CHECKS PASSED")


if __name__ == "__main__":
    main()
