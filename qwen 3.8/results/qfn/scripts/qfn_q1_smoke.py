#!/usr/bin/env python3
"""Q1 paired smoke: short, 128-token, and 8.4k-prompt greedy requests."""
import hashlib, json, subprocess, sys, time, urllib.request
from pathlib import Path

ARM = sys.argv[1]
BASE = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "scion-qfn-loop-" + ARM
OUT = Path(f"results/qfn/q1-smoke-{ARM}.json")
LOG = Path(f"logs/qfn-q1-{ARM}-server.log")


def vram():
    return {f"card{i}": int(Path(f"/sys/class/drm/card{i}/device/mem_info_vram_used").read_text()) // 1048576
            for i in (0, 1)}


def pid():
    r = subprocess.run(["pgrep", "-f", r"build-hip/strata --serve"], capture_output=True, text=True)
    p = [int(x) for x in r.stdout.split() if x.isdigit()]
    return p[0] if p else None


def rss(p):
    try:
        for line in Path(f"/proc/{p}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def ask(name, prompt, cap, budget):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": cap,
            "temperature": 0, "stream": False, "reasoning_budget_tokens": budget}
    before = LOG.read_text(errors="replace")
    t0 = time.time()
    req = urllib.request.Request(BASE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    m = d["choices"][0]["message"]
    rec = {"name": name, "wall_s": round(wall, 3), "usage": d.get("usage"), "timings": d.get("timings"),
           "finish_reason": d["choices"][0].get("finish_reason"), "content": m.get("content"),
           "reasoning_content": m.get("reasoning_content"), "vram_mib": vram(),
           "engine_rss_mib": rss(pid()) if pid() else None}
    canon = json.dumps({"content": rec["content"], "reasoning": rec["reasoning_content"]}, sort_keys=True, ensure_ascii=False)
    rec["output_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    new = LOG.read_text(errors="replace")[len(before):]
    rec["server_tail"] = [x.strip() for x in new.splitlines() if "[strata] done" in x or "budget reached" in x][-3:]
    return rec


def main():
    filler = "\n".join(f"Line {i:04d}: the quick brown fox jumps over the lazy dog and keeps running through the quiet valley."
                       for i in range(1, 334))
    cases = [("short", "Reply with the single word: ready.", 32, 4),
             ("gen128", "Write a haiku about autumn leaves. Then explain it in one sentence.", 128, 16),
             ("prompt8k", filler + "\n\nThe access code is 7431-QFN. Reply with only the access code.", 64, 8)]
    out = {"arm": ARM, "config": f"configs/qfn-q1-loop-{ARM}.json", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cases": []}
    for name, prompt, cap, budget in cases:
        rec = ask(name, prompt, cap, budget)
        out["cases"].append(rec)
        print(json.dumps({k: rec[k] for k in ("name", "wall_s", "usage", "finish_reason", "output_sha256", "vram_mib", "engine_rss_mib")}))
        print("  content:", (rec["content"] or "")[:140].replace("\n", " "))
        print("  tail:", rec["server_tail"])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
