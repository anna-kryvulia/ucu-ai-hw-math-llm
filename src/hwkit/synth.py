"""Own synthetic problems with exact answers, for the fine-tuning data of notebook 04.

Only skills whose statements in train.csv follow at most a few fixed templates are generated (for example
"Обчисли: 77 × 52" or "Скороти дріб 28/42 повністю. Який чисельник має скорочений дріб?"). The templates and
number ranges were read from train.csv only; the code is my own (no external generators or copies of the data).

    problems = make_problems(per_skill=80, seed=7, exclude=set(train["statement"]) | set(test["statement"]))

`label(skill, statement)` computes the exact answer of such a statement with Python's Fraction. It labels the
synthetic problems and is checked against the known answers of train.csv (`check_labels`). It is never applied
to test problems: test answers come from the model only (competition rule).
"""
from __future__ import annotations

import math
import random
import re
from fractions import Fraction

import pandas as pd

from .answers import has_decimal, render

_NUM = re.compile(r"\d+(?:,\d+)?")


# ----- exact answers -----
def _numbers(statement: str) -> list[Fraction]:
    return [Fraction(x.replace(",", ".")) for x in _NUM.findall(statement)]


def _value(skill: str, st: str) -> Fraction:
    v = _numbers(st)
    if skill in ("D-ADD", "N-ADD-MULTI"):
        return v[0] + v[1]
    if skill in ("D-SUB", "N-SUB-MULTI"):
        return v[0] - v[1]
    if skill == "N-MUL-MULTI":
        return v[0] * v[1]
    if skill == "N-DIV-MULTI":
        return v[0] / v[1]
    if skill == "D-MUL10":
        return v[0] * v[1] if "×" in st else v[0] / v[1]
    if skill == "F-MIXED":
        a, b = int(v[0]), int(v[1])
        return Fraction(a // b) if "цілу частину" in st else Fraction(a % b, b)
    if skill == "F-REDUCE":
        a, b = int(v[0]), int(v[1])
        g = math.gcd(a, b)
        return Fraction(g if "найбільше число" in st else a // g if "чисельник" in st else b // g)
    if skill == "N-DIVREM":
        a, b = int(v[0]), int(v[1])
        return Fraction(a // b if "неповну частку" in st else a % b)
    if skill == "N-DIVTEST":
        *xs, d = map(int, v)
        return Fraction(sum(x % d == 0 for x in xs))
    if skill == "N-GCD":
        return Fraction(math.gcd(int(v[0]), int(v[1])))
    if skill == "N-LCM":
        return Fraction(math.lcm(int(v[0]), int(v[1])))
    if skill == "N-ORDER":
        return v[0] + v[1] * v[2] if "+" in st else v[0] - v[1] * v[2]
    if skill == "N-ROUND":
        n = int(v[0])
        place = 10 if "десятків" in st else 100 if "сотень" in st else 1000
        return Fraction((n + place // 2) // place * place)
    raise ValueError(f"no synthetic problems for skill {skill}")


def label(skill: str, statement: str) -> str:
    """Canonical exact answer of a statement of one of the generated skills (format rule of answers.canonical)."""
    return render(_value(skill, statement), has_decimal(statement))


def check_labels(train: pd.DataFrame) -> pd.DataFrame:
    """Share of train.csv rows of every generated skill whose known answer `label` reproduces (should be 1.0)."""
    rows = train[train["skill"].isin(GENERATORS)]
    ok = [label(r.skill, r.statement) == r.answer for r in rows.itertuples()]
    return rows.assign(ok=ok).groupby("skill")["ok"].agg(["size", "mean"]).rename(
        columns={"size": "train rows", "mean": "answers reproduced"})


# ----- statements -----
def _dec(units: int, places: int) -> str:
    """units / 10**places written with a decimal comma: _dec(2983, 3) -> "2,983"."""
    s = str(units).rjust(places + 1, "0")
    return f"{s[:-places]},{s[-places:]}"


def _decimal(rng: random.Random, lo: int, hi: int, places: int) -> str:
    """A decimal in [lo, hi) / 10**places with a non-zero last digit."""
    while True:
        u = rng.randrange(lo, hi)
        if u % 10:
            return _dec(u, places)


def _with_zero(rng: random.Random, lo: int, hi: int) -> int:
    """A number in [lo, hi), half of the time with a zero digit inside (303, 6802), like the division problems."""
    while True:
        q = rng.randrange(lo, hi)
        if rng.random() < 0.5 or "0" in str(q)[1:-1]:
            return q


def _d_add(rng):
    return f"Обчисли: {_decimal(rng, 11, 100, 1)} + {_decimal(rng, 11, 100, 1)}"


def _d_sub(rng):
    a = _decimal(rng, 200, 3000, 2)
    top = int(float(a.replace(",", ".")) * 10)
    return f"Обчисли: {a} - {_decimal(rng, 10, top, 1)}"


def _d_mul10(rng):
    k = rng.choice([10, 100, 1000])
    if rng.random() < 0.5:
        places = rng.choice([1, 2, 3])
        return f"Обчисли: {_decimal(rng, 10 ** places // 10 or 1, 10 ** (places + 3), places)} × {k}"
    if rng.random() < 0.3:
        return f"Обчисли: {rng.randrange(10, 1000)} : {k}"
    places = rng.choice([1, 2, 3])
    return f"Обчисли: {_decimal(rng, 10 ** places // 10 or 1, 10 ** (places + 3), places)} : {k}"


def _f_mixed(rng):
    b = rng.randrange(2, 11)
    a = rng.randrange(b + 1, 12 * b)
    while a % b == 0:
        a = rng.randrange(b + 1, 12 * b)
    if rng.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {a}/{b}."
    return f"Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?"


def _f_reduce(rng):
    while True:
        q = rng.randrange(2, 13)
        p = rng.randrange(1, q)
        g = rng.randrange(2, 21)
        if math.gcd(p, q) == 1 and p * g >= 4 and q * g <= 240:
            break
    a, b = p * g, q * g
    return rng.choice([f"Скороти дріб {a}/{b} повністю. Який чисельник має скорочений дріб?",
                       f"Скороти дріб {a}/{b} повністю. Який знаменник має скорочений дріб?",
                       f"На яке найбільше число можна скоротити дріб {a}/{b}?"])


def _n_add(rng):
    return f"Обчисли: {rng.randrange(120, 900)} + {rng.randrange(120, 900)}"


def _n_sub(rng):
    a = rng.randrange(200, 1000)
    return f"Обчисли: {a} - {rng.randrange(100, a)}"


def _n_mul(rng):
    return f"Обчисли: {rng.randrange(19, 500)} × {rng.randrange(13, 100)}"


def _n_div(rng):
    d = rng.randrange(2, 10)
    return f"Обчисли: {_with_zero(rng, 101, 10000) * d} : {d}"


def _n_divrem(rng):
    b = rng.randrange(3, 13)
    a = rng.randrange(40, 310)
    while a % b == 0:
        a = rng.randrange(40, 310)
    return (f"Знайди неповну частку від ділення {a} на {b}." if rng.random() < 0.55
            else f"Знайди остачу від ділення {a} на {b}.")


def _n_divtest(rng):
    d = rng.choice([2, 3, 5, 9, 10])
    k = rng.randrange(1, 6)                  # 1 to 5 of the 8 numbers are divisible, as in train
    xs = []
    while len(xs) < 8:
        x = rng.randrange(100, 1000)
        if (x % d == 0) == (len(xs) < k) and x not in xs:
            xs.append(x)
    rng.shuffle(xs)
    return f"Скільки з чисел {', '.join(map(str, xs))} діляться на {d}?"


def _n_gcd(rng):
    while True:
        g, x, y = rng.randrange(2, 21), rng.randrange(1, 13), rng.randrange(1, 13)
        if x != y and math.gcd(x, y) == 1 and 8 <= g * x <= 180 and 8 <= g * y <= 180:
            return f"Знайди найбільший спільний дільник чисел {g * x} і {g * y}."


def _n_lcm(rng):
    while True:
        g, x, y = rng.randrange(1, 10), rng.randrange(1, 13), rng.randrange(1, 13)
        if x != y and math.gcd(x, y) == 1 and 4 <= g * x <= 81 and 4 <= g * y <= 81:
            return f"Знайди найменше спільне кратне чисел {g * x} і {g * y}."


def _n_order(rng):
    b, c = rng.randrange(3, 19), rng.randrange(3, 10)
    if rng.random() < 0.4:
        return f"Обчисли: {rng.randrange(20, 100)} + {b} × {c}"
    return f"Обчисли: {rng.randrange(b * c + 1, b * c + 60)} - {b} × {c}"


def _n_round(rng):
    word, place = rng.choice([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
    digits = rng.randrange(len(str(place)), 7)
    n = rng.randrange(10 ** (digits - 1), 10 ** digits)
    if n % place == 0:
        n += rng.randrange(1, place)
    return f"Округли число {n} до {word}."


GENERATORS = {
    "D-ADD": _d_add, "D-MUL10": _d_mul10, "D-SUB": _d_sub, "F-MIXED": _f_mixed, "F-REDUCE": _f_reduce,
    "N-ADD-MULTI": _n_add, "N-DIV-MULTI": _n_div, "N-DIVREM": _n_divrem, "N-DIVTEST": _n_divtest,
    "N-GCD": _n_gcd, "N-LCM": _n_lcm, "N-MUL-MULTI": _n_mul, "N-ORDER": _n_order, "N-ROUND": _n_round,
    "N-SUB-MULTI": _n_sub,
}


def make_problems(per_skill: int, seed: int, exclude: set[str] = frozenset()) -> pd.DataFrame:
    """`per_skill` new problems of every generated skill: id, skill, statement, answer. Statements in `exclude`
    (the competition's train and test statements) and repeats are skipped."""
    rng = random.Random(seed)
    rows, seen = [], set(exclude)
    for skill, make in GENERATORS.items():
        n = 0
        while n < per_skill:
            st = make(rng)
            if st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "statement": st, "answer": label(skill, st)})
            n += 1
    return pd.DataFrame(rows)
