#!/usr/bin/env python3
"""Paired HellaSwag analysis from two llama-perplexity logs.

The scorer prints a cumulative accuracy per task; recover per-task correctness
from the increments, then run an exact McNemar test (same task order/seed).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

LINE = re.compile(r"^(\d+)\s+([0-9.]+)%")


def correctness(path: Path) -> list[int]:
    correct, prev_n, prev_acc = [], 0, 0.0
    for line in path.read_text(errors="replace").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        n = int(m.group(1))
        acc = float(m.group(2)) / 100.0
        got = round(acc * n - prev_acc * prev_n)
        if got not in (0, 1):
            raise SystemExit(f"{path}: task {n}: increment {got} not 0/1")
        correct.append(got)
        prev_n, prev_acc = n, acc
    return correct


def binom_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    base = correctness(Path(sys.argv[1]))
    lora = correctness(Path(sys.argv[2]))
    n = min(len(base), len(lora))
    base, lora = base[:n], lora[:n]
    acc_b = sum(base) / n
    acc_l = sum(lora) / n
    b = sum(1 for x, y in zip(base, lora) if not x and y)   # wrong -> right
    c = sum(1 for x, y in zip(base, lora) if x and not y)   # right -> wrong
    p = binom_two_sided(b, c)
    print(f"n={n}  base={acc_b*100:.2f}%  sidecar={acc_l*100:.2f}%  "
          f"delta={(acc_l-acc_b)*100:+.2f} pts")
    print(f"discordant: +{b} / -{c}  exact McNemar p={p:.4f}")


if __name__ == "__main__":
    main()
