"""Generate the EOS-recovery corpus with Facet-quality (Loom, greedy).

128 short prompts: 32 diagnostic Q&A + 32 varied manual + 16 capitals +
48 arithmetic. Deterministic shuffle (seed 123), 24 held out.
Panel-style settings: thinking on, reasoning effort high, temp 0.
Writes s1/facet-corpus.json (incremental).
"""
import json
import random
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:1241/v1/chat/completions"
OUT = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-corpus.json")

DIAG_32 = [
    "What is the capital of France?", "What is 2 + 2?", "What is 7 * 6?",
    "What colour is the sky on a clear day?",
    "Name the largest planet in the solar system.",
    "What is the boiling point of water at sea level?",
    "How many days are in a week?", "What is the chemical symbol for gold?",
    "Who wrote Romeo and Juliet?", "What is the square root of 81?",
    "What is the opposite of hot?", "How many sides does a hexagon have?",
    "What is the capital of Japan?", "What is 15 minus 8?",
    "Name one primary colour.", "What is the largest ocean on Earth?",
    "What does CPU stand for?", "How many minutes are in an hour?",
    "What is the freezing point of water in Celsius?",
    "Who painted the Mona Lisa?", "What is 9 squared?",
    "Name a mammal that lives in the ocean.", "What is the capital of Italy?",
    "What is 100 divided by 4?", "What gas do plants absorb from the air?",
    "How many hours are in a day?", "What is the plural of mouse?",
    "What is the capital of Germany?", "What is 3 cubed?",
    "Name the closest star to Earth.", "What is the main ingredient in bread?",
    "What is the capital of Spain?",
]
MANUAL_32 = [
    "Explain photosynthesis in two sentences.",
    "What is gravity, in simple terms?",
    "Name three colours in a rainbow.",
    "Translate 'good morning' to French.",
    "How many minutes are in three hours?",
    "What is the largest mammal in the world?",
    "Who wrote Pride and Prejudice?",
    "What is the chemical symbol for oxygen?",
    "Name a bird that cannot fly.",
    "What gas do humans need to breathe in order to live?",
    "How many continents are there on Earth?",
    "What is the opposite of 'ancient'?",
    "Give a synonym for 'happy'.",
    "What is the past tense of 'run'?",
    "What does DNA stand for?",
    "How many legs does a spider have?",
    "What is the main source of energy for Earth?",
    "Name a fruit that is yellow.",
    "Who was the first president of the United States?",
    "What is the longest river in the world?",
    "Explain why the moon shines at night, in one or two sentences.",
    "What is a noun? Answer in one sentence.",
    "How do you make a cup of tea? Answer briefly in two sentences.",
    "What is the difference between a virus and a bacterium, in one sentence?",
    "Name one renewable energy source and say why it is useful.",
    "What does 'bilingual' mean?",
    "How many seconds are in a minute?",
    "What is the smallest prime number?",
    "What does a thermometer measure?",
    "Name one metal that is liquid at room temperature.",
    "Why is the sky blue? Answer in one or two sentences.",
    "What is the main job of the heart?",
]
CAPITALS = ["Canada", "Australia", "Brazil", "Egypt", "India", "China", "Russia",
            "Mexico", "South Korea", "Norway", "Sweden", "Poland", "Greece",
            "Turkey", "Argentina", "Kenya"]


def arithmetic():
    rng = random.Random(42)
    out = []
    templates = [
        ("What is {a} + {b}?", lambda a, b: a + b),
        ("What is {a} - {b}?", lambda a, b: a - b),
        ("What is {a} * {b}?", lambda a, b: a * b),
        ("What is {a} divided by {b}?", None),
    ]
    for i in range(48):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(13, 480), rng.randint(7, 390)
            q = f"What is {a} + {b}?"
        elif kind == 1:
            a, b = rng.randint(40, 900), rng.randint(5, 380)
            q = f"What is {a} - {b}?"
        elif kind == 2:
            a, b = rng.randint(6, 24), rng.randint(6, 19)
            q = f"What is {a} * {b}?"
        else:
            b = rng.randint(3, 19)
            a = b * rng.randint(4, 30)
            q = f"What is {a} divided by {b}?"
        out.append(q)
    return out


def build_items():
    qs = DIAG_32 + MANUAL_32 + [f"What is the capital of {c}?" for c in CAPITALS] + arithmetic()
    rng = random.Random(123)
    idx = list(range(len(qs)))
    rng.shuffle(idx)
    heldout = set(idx[:24])
    items = []
    for j, q in enumerate(qs):
        items.append({"i": j, "question": q, "split": "heldout" if j in heldout else "train"})
    return items


def post(body, timeout=600):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    items = build_items()
    print(f"prompts {len(items)} train {sum(i['split']=='train' for i in items)} "
          f"heldout {sum(i['split']=='heldout' for i in items)}", flush=True)
    rows = []
    for it in items:
        body = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": it["question"]}],
            "max_tokens": 768,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "stream": False,
            "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True},
        }
        t0 = time.time()
        try:
            data = post(body)
            choice = data["choices"][0]
            msg = choice.get("message", {})
            row = {**it, "content": msg.get("content") or "",
                   "reasoning": msg.get("reasoning_content") or "",
                   "finish_reason": choice.get("finish_reason"),
                   "usage": data.get("usage", {}), "wall_s": time.time() - t0}
        except Exception as e:
            row = {**it, "content": "", "reasoning": "", "finish_reason": f"error:{e}",
                   "usage": {}, "wall_s": time.time() - t0}
        rows.append(row)
        print(f"{it['i']:03d} [{it['split']}] finish={row['finish_reason']} "
              f"ctok={row['usage'].get('completion_tokens')} {row['wall_s']:.1f}s "
              f"q={it['question'][:60]!r}", flush=True)
        OUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    stops = sum(r["finish_reason"] == "stop" for r in rows)
    print(f"DONE stops {stops}/{len(rows)} train_stops "
          f"{sum(r['finish_reason']=='stop' and r['split']=='train' for r in rows)} "
          f"heldout_stops {sum(r['finish_reason']=='stop' and r['split']=='heldout' for r in rows)}")


if __name__ == "__main__":
    main()
