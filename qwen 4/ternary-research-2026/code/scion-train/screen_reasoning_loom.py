"""Quick screen: run a few frozen reasoning-panel items through Loom (panel
settings: thinking high, temp 1.0 top_p 0.95 top_k 20; small cap)."""
import json
import sys
import time
import urllib.request
import os
from pathlib import Path

URL = "http://127.0.0.1:1241/v1/chat/completions"
ITEMS = Path("/home/penis/Desktop/work/scion/qwen 4/eval/qwen4-hard-v1/reasoning.jsonl")
IDX = [int(x) for x in sys.argv[1].split(",")]
MAXTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
OUT = sys.argv[3] if len(sys.argv) > 3 else ""


def post(body, timeout=1800):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    rows = [json.loads(l) for l in open(ITEMS)]
    out = []
    for i in IDX:
        it = rows[i]
        temp = float(os.environ.get("SCREEN_TEMP", "1.0"))
        topp = float(os.environ.get("SCREEN_TOPP", "0.95"))
        topk = int(os.environ.get("SCREEN_TOPK", "20"))
        body = {"model": "qwen4", "messages": [{"role": "user", "content": it["prompt"]}],
                "max_tokens": MAXTOK, "temperature": temp, "top_p": topp, "top_k": topk,
                "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True}}
        t0 = time.time()
        data = post(body)
        ch = data["choices"][0]
        msg = ch.get("message", {})
        rec = {"id": it["id"], "source": it["source"], "answer": it.get("answer"),
               "finish_reason": ch.get("finish_reason"),
               "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
               "usage": data.get("usage", {}), "wall_s": time.time() - t0}
        out.append(rec)
        print(f"{it['id']} finish={rec['finish_reason']} tok={rec['usage'].get('completion_tokens')} "
              f"{rec['wall_s']:.0f}s ans={it.get('answer')!r} content={rec['content'][-160:]!r}", flush=True)
        print(f"   reasoning tail: {rec['reasoning'][-200:]!r}", flush=True)
        if OUT:
            Path(OUT).write_text(json.dumps(out, indent=2))
    print("stops", sum(r["finish_reason"] == "stop" for r in out), "/", len(out))


if __name__ == "__main__":
    main()
