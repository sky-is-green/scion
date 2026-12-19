"""Summarize the S1 adapter pass log: per-layer calibration-token gain."""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/home/penis/Desktop/work/scion-train-qwen4-2026-12/calib/s1-adapters-full.log")
rows = []
cur = None
for line in path.read_text(errors="ignore").splitlines():
    m = re.match(r"layer (\d+) type", line)
    if m:
        cur = int(m.group(1))
    m = re.search(r"adapters ([\d.]+)s low-token (\d+) out ([\d.]+) -> ([\d.]+) "
                  r"\(([\d.]+)% gain\)", line)
    if m and cur is not None:
        rows.append({"layer": cur, "secs": float(m.group(1)),
                     "low": int(m.group(2)), "base": float(m.group(3)),
                     "ad": float(m.group(4)), "gain": float(m.group(5))})
for r in rows:
    print(f"layer {r['layer']:02d} base {r['base']:.4f} ad {r['ad']:.4f} "
          f"gain {r['gain']:5.1f}% low {r['low']:3d} {r['secs']:.1f}s")
if rows:
    n = len(rows)
    print(f"\nlayers {n} mean base {sum(r['base'] for r in rows)/n:.4f} "
          f"mean ad {sum(r['ad'] for r in rows)/n:.4f} "
          f"mean gain {sum(r['gain'] for r in rows)/n:.1f}% "
          f"min {min(r['gain'] for r in rows):.1f}% "
          f"max {max(r['gain'] for r in rows):.1f}%")
