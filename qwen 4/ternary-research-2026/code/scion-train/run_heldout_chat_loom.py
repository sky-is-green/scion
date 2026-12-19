"""Run the 24 held-out prompts through Loom greedy chat; measure stop rate."""
import json
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:1241/v1/chat/completions"
CORPUS = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-corpus.json")
OUT = sys.argv[1] if len(sys.argv) > 1 else ""
MAXTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 1024


def post(body, timeout=1200):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    rows_in = [r for r in json.load(open(CORPUS)) if r["split"] == "heldout"]
    out = []
    for it in rows_in:
        body = {"model": "qwen4", "messages": [{"role": "user", "content": it["question"]}],
                "max_tokens": MAXTOK, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
                "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True}}
        t0 = time.time()
        try:
            data = post(body)
            ch = data["choices"][0]
            msg = ch.get("message", {})
            row = {"i": it["i"], "question": it["question"],
                   "finish_reason": ch.get("finish_reason"),
                   "content": msg.get("content") or "",
                   "reasoning": msg.get("reasoning_content") or "",
                   "usage": data.get("usage", {}), "wall_s": time.time() - t0}
        except Exception as e:
            row = {"i": it["i"], "question": it["question"], "finish_reason": f"error:{e}",
                   "content": "", "reasoning": "", "usage": {}, "wall_s": time.time() - t0}
        out.append(row)
        ok = row["finish_reason"] == "stop" and row["content"].strip()
        print(f"{it['i']:3d} stop={row['finish_reason']:6s} ok={ok} "
              f"tok={row['usage'].get('completion_tokens')} {row['wall_s']:.1f}s "
              f"q={it['question'][:50]!r} c={row['content'][:80]!r}", flush=True)
        if OUT:
            Path(OUT).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    stops = sum(r["finish_reason"] == "stop" for r in out)
    good = sum(1 for r in out if r["finish_reason"] == "stop" and r["content"].strip())
    print(f"SUMMARY stop {stops}/{len(out)} content_nonempty {good}/{len(out)}")


if __name__ == "__main__":
    main()
