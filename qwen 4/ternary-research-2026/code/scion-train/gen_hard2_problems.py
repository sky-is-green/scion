"""Harder multi-step problems (v2) designed for long Facet traces."""
import json
import math
import random
from pathlib import Path

OUT = Path("/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/facet-hard2-problems.json")


def gen(seed=4242):
    rng = random.Random(seed)
    items = []

    def add(cat, q, ans):
        items.append({"category": cat, "question": q, "expected": ans})

    for _ in range(240):
        kind = rng.choice(["embed", "sys3", "twostep", "cases", "crt", "divsum2",
                           "optim", "recurrence", "prob2", "work3", "similar", "poly"])
        if kind == "embed":
            # find x from equation, then evaluate expression in x
            a = rng.randint(3, 15); x = rng.randint(4, 30); b = rng.randint(5, 60)
            c = a * x + b
            p, q0 = rng.randint(2, 9), rng.randint(3, 40)
            add("embed", f"Solve {a}x + {b} = {c} for x, then compute {p}x + {q0}. What is the computed value?", p * x + q0)
        elif kind == "sys3":
            x, y = rng.randint(3, 25), rng.randint(3, 25)
            s = x + y
            d = abs(x - y)
            add("sys3", f"Two positive integers differ by {d} and their sum is {s}. What is the larger integer?", max(x, y))
        elif kind == "twostep":
            price = rng.choice([40, 60, 80, 120, 150, 200])
            n1, p1 = rng.randint(2, 9), rng.randint(3, 15)
            n2, p2 = rng.randint(2, 9), rng.randint(2, 12)
            total = price + n1 * p1 + n2 * p2
            add("twostep", f"A jacket costs ${price}. Maria also buys {n1} shirts at ${p1} each and {n2} pairs of socks at ${p2} each. How much does she spend in total, in dollars?", total)
        elif kind == "cases":
            A, B, C = rng.randint(15, 40), rng.randint(15, 40), rng.randint(5, 20)
            AB, AC, BC, ABC = 5, 4, 3, 2
            total = A + B + C - AB - AC - BC + ABC
            add("cases", f"In a survey, {A} people like tea, {B} like coffee, and {C} like juice. {AB} like tea and coffee, {AC} like tea and juice, {BC} like coffee and juice, and {ABC} like all three. How many people like at least one of the three drinks?", total)
        elif kind == "crt":
            m, n = rng.choice([(3, 5), (4, 7), (5, 6), (3, 7), (4, 9)])
            r1, r2 = rng.randint(0, m - 1), rng.randint(0, n - 1)
            x = next(v for v in range(200) if v % m == r1 and v % n == r2)
            add("crt", f"Find the smallest positive integer that leaves a remainder of {r1} when divided by {m} and a remainder of {r2} when divided by {n}.", x)
        elif kind == "divsum2":
            n = rng.choice([36, 48, 60, 72, 84, 90, 96, 108, 120])
            s = sum(d for d in range(1, n) if n % d == 0)
            add("divsum2", f"Find the sum of all proper divisors of {n}.", s)
        elif kind == "optim":
            # maximize xy given x+y=S (integers) -> floor(S^2/4)
            S = rng.randint(20, 60)
            add("optim", f"Two positive integers x and y satisfy x + y = {S}. What is the maximum possible value of the product x*y?", (S // 2) * (S - S // 2))
        elif kind == "recurrence":
            a0, p, q0 = rng.randint(1, 9), rng.randint(2, 4), rng.randint(1, 9)
            seq = [a0]
            for _i in range(6):
                seq.append(p * seq[-1] + q0)
            n = rng.randint(3, 6)
            add("recurrence", f"A sequence is defined by a1 = {a0} and a(n+1) = {p}*a(n) + {q0}. What is a{n+1}?", seq[n])
        elif kind == "prob2":
            r, b = rng.randint(2, 9), rng.randint(2, 9)
            tot = r + b
            add("prob2", f"A bag has {r} red and {b} blue marbles. Two marbles are drawn without replacement. How many equally likely outcomes are there in total?", tot * (tot - 1) // 2 * 2 // 2 * (tot * (tot - 1)) // (tot * (tot - 1)) * (tot * (tot - 1)))
            items[-1]["expected"] = tot * (tot - 1)
        elif kind == "work3":
            t = rng.randint(2, 6)
            a = rng.choice([t * 2, t * 3, t * 4])
            b = rng.choice([t * 2, t * 3, t * 6])
            c = rng.choice([t * 3, t * 4, t * 6])
            from fractions import Fraction
            ans = Fraction(1, 1) / (Fraction(1, a) + Fraction(1, b) + Fraction(1, c))
            if ans.denominator != 1:
                continue
            add("work3", f"Pipe A fills a tank in {a} hours, pipe B in {b} hours, and pipe C in {c} hours. Working together, how many hours do they take to fill the tank?", int(ans))
        elif kind == "similar":
            k = rng.randint(2, 9)
            base = rng.randint(3, 12)
            add("similar", f"Two similar triangles have corresponding sides of {base} cm and {base*k} cm. The smaller triangle has area {rng.randint(2,9)*base} square cm. What is the area of the larger triangle in square cm?", None)
            # fix: area scales by k^2; set smaller area explicitly
            small_area = rng.randint(4, 30)
            items[-1]["question"] = f"Two similar triangles have corresponding sides of {base} cm and {base*k} cm. The smaller triangle has area {small_area} square cm. What is the area of the larger triangle in square cm?"
            items[-1]["expected"] = small_area * k * k
        else:
            # quadratic roots sum/product then evaluate
            r1, r2 = rng.randint(2, 12), rng.randint(2, 12)
            if r1 == r2:
                continue
            s, pr = r1 + r2, r1 * r2
            add("poly", f"For the quadratic x^2 - {s}x + {pr} = 0, let the roots be u and v. Compute u^2 + v^2.", r1 * r1 + r2 * r2)

    rng.shuffle(items)
    n_held = max(12, int(0.18 * len(items)))
    held = set(rng.sample(range(len(items)), n_held))
    return [{"i": i, "split": "heldout" if i in held else "train", **it} for i, it in enumerate(items)]


def main():
    items = gen()
    OUT.write_text(json.dumps(items, indent=2))
    from collections import Counter
    print("total", len(items), Counter(x["split"] for x in items), Counter(x["category"] for x in items))
    for x in items[:6]:
        print(x)


if __name__ == "__main__":
    main()
