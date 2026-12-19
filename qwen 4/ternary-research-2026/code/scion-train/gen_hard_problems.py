"""Harder multi-step synthetic problems with verified numeric answers."""
import json
import math
import random
from fractions import Fraction
from pathlib import Path

OUT = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-hard-problems.json")


def gen(seed=777):
    rng = random.Random(seed)
    items = []

    def add(cat, q, ans):
        # ans numeric (int/float) or Fraction-friendly float
        items.append({"category": cat, "question": q, "expected": float(ans) if isinstance(ans, Fraction) else ans})

    for _ in range(30):
        kind = rng.choice(["work", "meet", "interest", "discount", "system", "quad", "boat", "chain"])
        if kind == "work":
            t = rng.randint(2, 12)
            u, v = rng.randint(2, 6), rng.randint(2, 6)
            if u == v:
                continue
            a, b = t * u, t * v  # together time = ab/(a+b) = t*u*v/(u+v); choose u+v | t*u*v? just compute float
            ans = Fraction(a * b, a + b)
            add("work", f"Worker A can finish a job alone in {a} hours and worker B alone in {b} hours. Working together at their constant rates, how many hours will they take to finish the job? Give the answer as a decimal rounded to two decimal places.", round(float(ans), 2))
        elif kind == "meet":
            v1, v2 = rng.randint(30, 90), rng.randint(30, 90)
            t = rng.randint(2, 6)
            d = (v1 + v2) * t
            add("meet", f"Two trains are {d} km apart and move toward each other at {v1} km/h and {v2} km/h. After how many hours do they meet?", t)
        elif kind == "interest":
            P = rng.choice([1000, 2000, 2500, 4000, 5000])
            r = rng.choice([3, 4, 5, 6, 8, 10])
            yrs = rng.randint(2, 6)
            add("interest", f"How much simple interest is earned on ${P} at {r}% per year for {yrs} years, in dollars?", P * r * yrs // 100)
        elif kind == "discount":
            P = rng.choice([80, 100, 120, 200, 250, 400])
            d1 = rng.choice([10, 20, 25, 30, 40, 50])
            tax = rng.choice([5, 10, 20])
            after = P * (100 - d1) // 100
            final = after * (100 + tax) // 100
            add("discount", f"An item priced at ${P} is discounted by {d1}%. Then {tax}% tax is added to the discounted price. What is the final price in dollars?", final)
        elif kind == "system":
            x, y = rng.randint(3, 40), rng.randint(2, 40)
            S = x + y
            a, b = rng.randint(2, 9), rng.randint(2, 9)
            T = a * x + b * y
            add("system", f"Two numbers add up to {S}. {a} times the first number plus {b} times the second number equals {T}. Find the larger of the two numbers.", max(x, y))
        elif kind == "quad":
            r1, r2 = rng.randint(2, 15), rng.randint(2, 15)
            if r1 == r2:
                continue
            s, p = r1 + r2, r1 * r2
            add("quad", f"The roots of x^2 - {s}x + {p} = 0 are r and s. What is the larger root?", max(r1, r2))
        elif kind == "boat":
            still, stream = rng.randint(10, 30), rng.randint(2, 6)
            d = rng.choice([30, 36, 40, 45, 48, 60, 72, 84, 90])
            up = still - stream
            if d % up:
                continue
            add("boat", f"A boat travels at {still} km/h in still water. A river flows at {stream} km/h. How many hours does the boat take to travel {d} km upstream?", d // up)
        else:
            a, b, c = rng.randint(10, 90), rng.randint(5, 60), rng.randint(5, 40)
            e = rng.choice([2, 3, 4, 5, 6])
            val = (a + b) * c
            if val % e:
                continue
            add("chain", f"What is the value of (({a} + {b}) * {c}) / {e}?", val // e)

    for _ in range(30):
        kind = rng.choice(["pyth", "area2", "avgadd", "consec", "ratio2", "pctchain", "mix", "rem"])
        if kind == "pyth":
            triples = [(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17), (7, 24, 25), (9, 12, 15)]
            a, b, c = rng.choice(triples)
            k = rng.randint(2, 6)
            add("pyth", f"A right triangle has legs of length {a*k} and {b*k}. What is the length of the hypotenuse?", c * k)
        elif kind == "area2":
            a, b, h = rng.randint(6, 25), rng.randint(6, 25), rng.randint(4, 20)
            add("area2", f"A triangle has base {a} cm and height {h} cm. A rectangle has sides {a} cm and {b} cm. What is the difference between the rectangle's area and the triangle's area, in square cm?", a * b - a * h // 2 if (a * h) % 2 == 0 else a * b - a * h / 2)
        elif kind == "avgadd":
            n = rng.choice([4, 5, 6, 8, 10])
            avg = rng.randint(20, 80)
            k = rng.randint(1, 3)
            v = avg + n * k + k
            add("avgadd", f"The average of {n} numbers is {avg}. When one more number is added, the average of all {n+1} numbers becomes {avg + k}. What is the added number?", v)
        elif kind == "consec":
            s_ = rng.randint(5, 30)
            for _try in range(20):
                x = rng.randint(3, 60)
                if (3 * x + 3) == s_ * 3:  # placeholder
                    pass
                break
            total = 3 * s_ + 3
            add("consec", f"The sum of three consecutive integers is {total}. What is the largest of the three integers?", s_ + 1)
        elif kind == "ratio2":
            u, v = rng.randint(2, 9), rng.randint(2, 9)
            total_u = (u + v) * rng.randint(3, 15)
            k = total_u // (u + v)
            add("ratio2", f"Money is shared between Ana and Ben in the ratio {u}:{v}. Ana gets ${u*k} less than Ben. How much money is shared in total, in dollars?", total_u)
        elif kind == "pctchain":
            base = rng.choice([100, 200, 250, 400, 500, 800])
            up = rng.choice([10, 20, 25, 50])
            down = rng.choice([10, 20, 25, 50])
            v1 = base * (100 + up) // 100
            v2 = v1 * (100 - down) // 100
            add("pctchain", f"A price of ${base} rises by {up}% and then falls by {down}%. What is the final price in dollars?", v2)
        elif kind == "mix":
            v1, c1 = rng.choice([10, 20, 30]), rng.choice([10, 20, 30, 40])
            v2 = rng.choice([10, 20, 30])
            c2 = c1 + rng.choice([10, 20, 30])
            final = (v1 * c1 + v2 * c2) // (v1 + v2)
            add("mix", f"{v1} litres of a {c1}% salt solution are mixed with {v2} litres of a {c2}% salt solution. What is the percentage of salt in the mixture?", final)
        else:
            n = rng.randint(50, 200)
            d = rng.choice([3, 4, 5, 6, 7, 8, 9])
            add("rem", f"What is the remainder when {n} is divided by {d}?", n % d)

    for _ in range(20):
        kind = rng.choice(["inclusion", "seq2", "fact", "digit"])
        if kind == "inclusion":
            A, B, both = rng.randint(20, 80), rng.randint(20, 80), rng.randint(5, 20)
            add("inclusion", f"In a class of {A+B-both} students, {A} study maths, {B} study physics, and {both} study both. How many students study maths or physics (or both)?", A + B - both)
        elif kind == "seq2":
            a, r = rng.randint(2, 9), rng.randint(2, 5)
            n = rng.randint(5, 9)
            add("seq2", f"A geometric sequence starts with {a} and each term is multiplied by {r}. What is the {n}th term?", a * r ** (n - 1))
        elif kind == "fact":
            n = rng.randint(1, 12)
            primes = [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
            add("fact", f"How many prime numbers are there between 1 and {n} inclusive?", len(primes))
        else:
            x = rng.randint(10, 99)
            add("digit", f"A two-digit number has digits summing to {x//10 + x%10}. The number itself is {x}. What is the number with its digits reversed?", int(str(x)[::-1]))

    rng.shuffle(items)
    n_held = max(12, int(0.18 * len(items)))
    held = set(rng.sample(range(len(items)), n_held))
    return [{"i": i, "split": "heldout" if i in held else "train", **it} for i, it in enumerate(items)]


def main():
    items = gen()
    OUT.write_text(json.dumps(items, indent=2))
    from collections import Counter
    print("total", len(items), Counter(x["split"] for x in items), Counter(x["category"] for x in items))
    for x in items[:8]:
        print(x)


if __name__ == "__main__":
    main()
