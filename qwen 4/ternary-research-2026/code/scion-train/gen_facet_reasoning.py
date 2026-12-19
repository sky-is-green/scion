"""Generate Facet reasoning traces for synthetic problems (greedy, thinking on).

Filters to stopped + numerically-correct answers. Writes facet-reasoning-corpus.json
incrementally. Usage: gen_facet_reasoning.py [limit] [concurrency]
"""
import json
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "http://127.0.0.1:1241/v1/chat/completions"
import os
PROBS = Path(os.environ.get("REASON_PROBS", "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-reasoning-problems.json"))
OUT = Path(os.environ.get("REASON_OUT", "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-reasoning-corpus.json"))


def post(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def extract_numbers(text):
    text = text.replace(",", "").replace("**", "").replace("$", "")
    return re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", text)


def check(expected, content):
    if isinstance(expected, str) and "/" in expected:
        return expected in content.replace(" ", "")
    try:
        exp = float(expected)
    except Exception:
        return False
    nums = extract_numbers(content)
    if not nums:
        return False
    # last number is usually the final answer; accept if any of last 3 matches
    for tok in nums[-3:]:
        try:
            v = float(tok)
        except Exception:
            try:
                a, b = tok.split("/")
                v = float(a) / float(b)
            except Exception:
                continue
        if abs(v - exp) < 1e-4:
            return True
    return False


def one(it):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": it["question"]}],
            "max_tokens": 2048, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
            "stream": False,
            "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True}}
    t0 = time.time()
    data = post(body)
    ch = data["choices"][0]
    msg = ch.get("message", {})
    content = msg.get("content") or ""
    ok = ch.get("finish_reason") == "stop" and check(it["expected"], content)
    return {**it, "content": content, "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": ch.get("finish_reason"), "usage": data.get("usage", {}),
            "wall_s": time.time() - t0, "correct": ok}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    conc = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    items = json.load(open(PROBS))
    if limit:
        items = items[:limit]
    rows = []
    if OUT.exists():
        try:
            rows = json.load(open(OUT))
        except Exception:
            rows = []
    done = {r["i"] for r in rows}
    todo = [it for it in items if it["i"] not in done]
    print(f"problems {len(items)} already {len(done)} todo {len(todo)} conc {conc}", flush=True)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {ex.submit(one, it): it for it in todo}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = {**it, "content": "", "reasoning": "", "finish_reason": f"error:{e}",
                       "usage": {}, "wall_s": 0, "correct": False}
            with lock:
                rows.append(row)
                rows.sort(key=lambda r: r["i"])
                OUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
            print(f"i={it['i']:3d} [{it['split']}] correct={row['correct']} "
                  f"finish={row['finish_reason']} ctok={row['usage'].get('completion_tokens')} "
                  f"rtok~{len(row['reasoning'])//4} {row['wall_s']:.0f}s q={it['question'][:60]!r}", flush=True)
    ok = [r for r in rows if r["correct"]]
    print(f"DONE rows={len(rows)} correct={len(ok)} train_ok={sum(r['correct'] and r['split']=='train' for r in rows)} "
          f"heldout_ok={sum(r['correct'] and r['split']=='heldout' for r in rows)}")


if __name__ == "__main__":
    main()
