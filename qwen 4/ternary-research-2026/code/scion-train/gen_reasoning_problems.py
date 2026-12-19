"""Generate synthetic reasoning problems (non-eval) with known answers.

Categories: multi-digit arithmetic, linear equations, word problems,
geometry basics, percentages/ratios, sequences. Deterministic seed.
Writes facet-reasoning-problems.json with train/heldout split.
"""
import json
import random
from pathlib import Path

OUT = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-reasoning-problems.json")


def gen(seed=2026):
    rng = random.Random(seed)
    items = []

    def add(cat, q, ans):
        items.append({"category": cat, "question": q, "expected": ans})

    # arithmetic
    for _ in range(60):
        kind = rng.choice(["add", "sub", "mul", "div", "square", "mixed"])
        if kind == "add":
            a, b = rng.randint(47, 980), rng.randint(36, 870)
            add("arith", f"What is {a} + {b}?", a + b)
        elif kind == "sub":
            a, b = rng.randint(80, 990), rng.randint(17, 780)
            add("arith", f"What is {a} - {b}?", a - b)
        elif kind == "mul":
            a, b = rng.randint(13, 49), rng.randint(6, 39)
            add("arith", f"What is {a} * {b}?", a * b)
        elif kind == "div":
            b = rng.randint(6, 29) * rng.choice([1, 1, 2])
            q0 = rng.randint(7, 80)
            a = b * q0
            add("arith", f"What is {a} divided by {b}?", q0)
        elif kind == "square":
            a = rng.randint(12, 38)
            add("arith", f"What is {a} squared?", a * a)
        else:
            a, b, c = rng.randint(20, 300), rng.randint(6, 40), rng.randint(5, 60)
            add("arith", f"What is {a} + {b} * {c}?", a + b * c)

    # linear equations ax + b = c
    for _ in range(36):
        a = rng.randint(2, 19)
        x = rng.randint(3, 40)
        b = rng.randint(-30, 60)
        c = a * x + b
        if b >= 0:
            q = f"Solve for x: {a}x + {b} = {c}."
        else:
            q = f"Solve for x: {a}x - {-b} = {c}."
        add("algebra", q, x)
    for _ in range(16):
        a, d = rng.randint(2, 12), rng.randint(2, 12)
        x = rng.randint(2, 30)
        b = rng.randint(1, 40)
        # ax + b = dx + e  -> e = ax+b-dx
        e = a * x + b - d * x
        if e <= 0:
            continue
        add("algebra", f"Solve for x: {a}x + {b} = {d}x + {e}.", x)

    # word problems
    templates = []
    for _ in range(52):
        kind = rng.choice(["distance", "area", "perim", "average", "percent", "age", "ratio", "buy"])
        if kind == "distance":
            v, t = rng.randint(30, 110), rng.randint(2, 9)
            add("word", f"A car travels at {v} kilometres per hour for {t} hours. How many kilometres does it travel?", v * t)
        elif kind == "area":
            a, b = rng.randint(6, 40), rng.randint(5, 35)
            add("word", f"A rectangle is {a} metres long and {b} metres wide. What is its area in square metres?", a * b)
        elif kind == "perim":
            a, b = rng.randint(6, 40), rng.randint(5, 35)
            add("word", f"A rectangle is {a} cm long and {b} cm wide. What is its perimeter in cm?", 2 * (a + b))
        elif kind == "average":
            vals = [rng.randint(10, 95) for _ in range(4)]
            s = sum(vals)
            if s % 4:
                vals[0] += (4 - s % 4) % 4
                s = sum(vals)
            add("word", f"What is the average of {vals[0]}, {vals[1]}, {vals[2]} and {vals[3]}?", s // 4)
        elif kind == "percent":
            base = rng.choice([80, 120, 200, 240, 300, 400, 500])
            pct = rng.choice([10, 15, 20, 25, 30, 40, 50, 60, 75])
            add("word", f"What is {pct}% of {base}?", base * pct // 100)
        elif kind == "age":
            a = rng.randint(6, 30)
            add("word", f"Sara is {a} years old. Her mother is three times as old as Sara. How old is her mother?", 3 * a)
        elif kind == "ratio":
            u = rng.randint(3, 18)
            add("word", f"A mixture needs flour and sugar in the ratio 3 to 2. If you use {3*u} cups of flour, how many cups of sugar do you need?", 2 * u)
        else:
            n, p = rng.randint(3, 25), rng.randint(4, 30)
            add("word", f"Tom buys {n} notebooks at ${p} each and pays with a $500 bill. How much change does he get, in dollars?", 500 - n * p)

    # sequences / factors
    for _ in range(24):
        kind = rng.choice(["seq", "sum", "gcd"])
        if kind == "seq":
            a, d = rng.randint(2, 40), rng.randint(2, 15)
            n = rng.randint(6, 15)
            add("seq", f"An arithmetic sequence starts at {a} and increases by {d} each time. What is the {n}th term?", a + (n - 1) * d)
        elif kind == "sum":
            n = rng.randint(10, 40)
            add("seq", f"What is the sum of the integers from 1 to {n}?", n * (n + 1) // 2)
        else:
            g = rng.randint(4, 20)
            a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
            import math as _m
            add("seq", f"What is the greatest common divisor of {a} and {b}?", _m.gcd(a, b))

    # small combinatorics / probability (integer or simple fraction answers as text)
    for _ in range(16):
        kind = rng.choice(["perm", "choose", "probcount"])
        if kind == "perm":
            n = rng.randint(4, 7)
            import math as _m
            add("combo", f"In how many ways can 4 books be arranged in a row if there are {n} different books to choose from and order matters? Each book is used at most once.", _m.perm(n, 4))
        elif kind == "choose":
            n, k = rng.randint(5, 9), rng.randint(2, 3)
            import math as _m
            add("combo", f"How many ways can a committee of {k} people be chosen from a group of {n} people?", _m.comb(n, k))
        else:
            red = rng.randint(2, 9)
            blue = rng.randint(2, 9)
            tot = red + blue
            add("combo", f"A bag has {red} red balls and {blue} blue balls. One ball is drawn at random. What is the probability, as a fraction in lowest terms, that it is red? Answer as a fraction like 3/7.", f"{red//__import__('math').gcd(red,tot)}/{tot//__import__('math').gcd(red,tot)}")

    rng.shuffle(items)
    n_held = max(12, int(0.18 * len(items)))
    held = set(rng.sample(range(len(items)), n_held))
    out = []
    for i, it in enumerate(items):
        out.append({"i": i, "split": "heldout" if i in held else "train", **it})
    return out


def main():
    items = gen()
    OUT.write_text(json.dumps(items, indent=2))
    from collections import Counter
    print("total", len(items), Counter(x["split"] for x in items), Counter(x["category"] for x in items))
    for x in items[:5]:
        print(x)


if __name__ == "__main__":
    main()
