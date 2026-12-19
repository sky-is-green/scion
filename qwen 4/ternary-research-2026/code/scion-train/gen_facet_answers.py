"""Generate short Facet-quality answers (greedy) for the self-consistent
EOS diagnostic (A2). Panel-style settings: thinking on, effort high.
Writes s1/facet-endings.json with content + reasoning + finish_reason.
"""
import json
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:1241/v1/chat/completions"
OUT = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-endings.json")
QUESTIONS = [
    "What is the capital of France?",
    "What is 2 + 2?",
    "What colour is the sky on a clear day?",
    "Name the largest planet in the solar system.",
    "What is the capital of Japan?",
    "What is the largest ocean on Earth?",
    "Name a mammal that lives in the ocean.",
    "What is the main ingredient in bread?",
    "What is the boiling point of water at sea level?",
    "Who wrote Romeo and Juliet?",
    "What is the square root of 81?",
    "How many sides does a hexagon have?",
    "What is 15 minus 8?",
    "What does CPU stand for?",
    "What is the freezing point of water in Celsius?",
    "Name the closest star to Earth.",
]


def post(body, timeout=600):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    rows = []
    for i, q in enumerate(QUESTIONS):
        body = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": q}],
            "max_tokens": 512,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "stream": False,
            "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True},
        }
        t0 = time.time()
        data = post(body)
        choice = data["choices"][0]
        msg = choice.get("message", {})
        row = {
            "i": i, "question": q,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
            "wall_s": time.time() - t0,
        }
        rows.append(row)
        print(f"{i:02d} finish={row['finish_reason']} usage={row['usage']} "
              f"{row['wall_s']:.1f}s content={row['content'][:120]!r}", flush=True)
        OUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"wrote {OUT} n={len(rows)} stops={sum(r['finish_reason']=='stop' for r in rows)}")


if __name__ == "__main__":
    main()
