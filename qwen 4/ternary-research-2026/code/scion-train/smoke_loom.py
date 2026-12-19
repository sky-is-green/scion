"""Loom short-chat smoke: greedy, thinking on, held-out prompts."""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:1241/v1/chat/completions"
QUESTIONS = [
    "Who painted the Mona Lisa?",
    "What is the capital of Germany?",
    "What is 3 cubed?",
    "Who wrote Pride and Prejudice?",
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
]
OUT = sys.argv[1] if len(sys.argv) > 1 else ""


def post(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    rows = []
    for q in QUESTIONS:
        body = {"model": "qwen4", "messages": [{"role": "user", "content": q}],
                "max_tokens": 512, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
                "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True}}
        t0 = time.time()
        data = post(body)
        ch = data["choices"][0]
        msg = ch.get("message", {})
        row = {"question": q, "content": msg.get("content") or "",
               "reasoning": msg.get("reasoning_content") or "",
               "finish_reason": ch.get("finish_reason"), "usage": data.get("usage", {}),
               "wall_s": time.time() - t0}
        rows.append(row)
        print(f"finish={row['finish_reason']} usage={row['usage']} {row['wall_s']:.1f}s q={q!r}", flush=True)
        print(f"  content={row['content'][:250]!r}", flush=True)
        if OUT:
            with open(OUT, "w") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"stops {sum(r['finish_reason']=='stop' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
