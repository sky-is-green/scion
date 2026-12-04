#!/usr/bin/env python3
"""Q0 frozen smoke for the Scion-FlashNext-176B-A6B Q6_K Strata baseline.

Three requests, greedy, fixed caps: short prompt, 128-token generation, ~4k prompt.
Records timings, VRAM, engine RSS, and a stable hash of the output.
"""
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "scion-flashnext-176b-a6b-q6k"
OUT = Path("results/qfn/q0-smoke.json")
LOG = Path("logs/qfn-q0-server.log")
VRAM = {f"card{i}": f"/sys/class/drm/card{i}/device/mem_info_vram_used" for i in (0, 1)}


def vram_mib():
    out = {}
    for k, p in VRAM.items():
        try:
            out[k] = int(Path(p).read_text().strip()) // 1024 // 1024
        except OSError:
            out[k] = None
    return out


def engine_pid():
    r = subprocess.run(["pgrep", "-f", r"build-hip/strata --serve"], capture_output=True, text=True)
    pids = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
    return pids[0] if pids else None


def rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def ask(name, prompt, max_tokens, budget):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "reasoning_budget_tokens": budget,
    }
    before_log = LOG.read_text(errors="replace") if LOG.exists() else ""
    v0 = vram_mib()
    t0 = time.time()
    req = urllib.request.Request(BASE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    wall = time.time() - t0
    msg = data["choices"][0]["message"]
    rec = {
        "name": name,
        "request": {k: body[k] for k in ("max_tokens", "temperature", "reasoning_budget_tokens")},
        "prompt_chars": len(prompt),
        "wall_s": round(wall, 3),
        "usage": data.get("usage"),
        "timings": data.get("timings"),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "content": msg.get("content"),
        "reasoning_content": msg.get("reasoning_content"),
        "vram_before_mib": v0,
        "vram_after_mib": vram_mib(),
        "engine_rss_mib": rss_mib(engine_pid()) if engine_pid() else None,
    }
    canon = json.dumps({"content": rec["content"], "reasoning": rec["reasoning_content"]}, sort_keys=True, ensure_ascii=False)
    rec["output_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    new = LOG.read_text(errors="replace")[len(before_log):] if LOG.exists() else ""
    cache = [ln.strip() for ln in new.splitlines() if "expert cache" in ln and "hit" in ln]
    rec["cache_lines"] = cache[-2:]
    return rec


def main():
    filler = "\n".join(
        f"Line {i:04d}: the quick brown fox jumps over the lazy dog and keeps running through the quiet valley."
        for i in range(1, 334)
    )
    long_prompt = filler + "\n\nThe access code is 7431-QFN. Reply with only the access code."
    cases = [
        ("short", "Reply with the single word: ready.", 32, 4),
        ("gen128", "Write a haiku about autumn leaves. Then explain it in one sentence.", 128, 16),
        ("prompt4k", long_prompt, 64, 8),
    ]
    out = {"model": MODEL, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cases": []}
    for name, prompt, cap, budget in cases:
        rec = ask(name, prompt, cap, budget)
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in ("name", "wall_s", "usage", "finish_reason", "output_sha256", "vram_after_mib", "engine_rss_mib")}, ensure_ascii=False))
        print("  content:", (rec["content"] or "")[:160].replace("\n", " "))
        print("  cache:", rec["cache_lines"])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
