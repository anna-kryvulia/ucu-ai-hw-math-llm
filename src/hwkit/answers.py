"""Answers in the canonical Kaggle format, and reading the final answer out of a model's text.

Canonical format (the same as train.csv):
    integer   1220      (no spaces or separators)
    decimal   17.7      (dot, no trailing zeros: 3.5, not 3.50)
    fraction  9/10      (a/b in lowest terms)

Which of decimal / fraction: in train, a non-integer answer is a decimal exactly when the statement contains a
decimal number (e.g. "1,012 : 1000" -> 0.001012) and a fraction otherwise ("926 : 1000" -> 463/500); this holds
for all 160 non-integer train answers (notebook 01). canonical(text, statement) writes the model's number in that
form. These functions only rewrite a number the model already gave (formatting). They never compute an answer from
the problem statement, which the competition rules forbid.

    extract_answer("... Відповідь: 1 220,50 грн")   # -> "1 220,50"
    canonical("1 220,50")                            # -> "1220.5"
    canonical("0.926", "Обчисли: 926 : 1000")        # -> "463/500"
"""
from __future__ import annotations

import re
from fractions import Fraction

FALLBACK = "0"            # written when the model gives no usable answer (the row must still be present)

# spaces that may appear inside a number: normal, no-break, thin, narrow no-break
_SPACES = "\u0020\u00a0\u2009\u202f"
# a number: optional minus, digits possibly grouped by spaces, optional decimal part, optional /denominator
_NUMBER = re.compile(rf"-?\d+(?:[{_SPACES}]\d{{3}})*(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_DECIMAL_IN_TEXT = re.compile(r"\d[.,]\d")
_ANSWER_MARK = re.compile(r"(?:Відповідь|Answer)\s*[:：]?", re.IGNORECASE)
_FRACTION_REPR = re.compile(r"Fraction\((-?\d+),\s*(-?\d+)\)")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
MAX_DECIMALS = 8          # a longer decimal is a float artefact (0.30000000000000004, 0.3333333333)


def _clean(text: str) -> str:
    """Unicode minus to "-", and Python's Fraction(3, 4) to 3/4."""
    return _FRACTION_REPR.sub(r"\1/\2", str(text).replace("\u2212", "-"))


def parse_number(text: str | None) -> Fraction | None:
    """The first number in `text` as an exact fraction, or None. "1 220,5" -> 2441/2, "6/8" -> 3/4."""
    if text is None:
        return None
    m = _NUMBER.search(_clean(text))
    if not m:
        return None
    s = re.sub(rf"[{_SPACES}]", "", m.group(0)).replace(",", ".")
    if "/" in s:
        num, den = s.split("/")
        if Fraction(den) == 0:
            return None
        value = Fraction(num) / Fraction(den)
        # Fraction(0.5888) in a program prints the float's exact binary value, 662929865148937/1125899906842624
        # (a float artefact, like a long decimal); train answers have denominators up to 500000
        if value.denominator > 10**8:
            value = value.limit_denominator(10**6)
        return value
    value = Fraction(s)
    if "." in s and len(s.split(".")[1]) > MAX_DECIMALS:
        value = value.limit_denominator(10**6)
    return value


def render(value: Fraction, decimal: bool) -> str:
    """Write a number as an integer, a decimal (when `decimal` and it terminates) or a fraction a/b."""
    if value.denominator == 1:
        return str(value.numerator)
    den = value.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    if decimal and den == 1:                      # only 2s and 5s in the denominator: a finite decimal
        digits = 0
        while (value * 10**digits).denominator != 1:
            digits += 1
        sign = "-" if value < 0 else ""
        scaled = abs(value.numerator * 10**digits // value.denominator)
        whole, frac = divmod(scaled, 10**digits)
        return f"{sign}{whole}.{str(frac).zfill(digits).rstrip('0')}"
    return f"{value.numerator}/{value.denominator}"


def has_decimal(text: str) -> bool:
    return bool(_DECIMAL_IN_TEXT.search(text))


def canonical(text: str | None, statement: str | None = None) -> str | None:
    """The canonical form of the first number in `text`, or None if there is no number.

    With `statement`, a non-integer is written as a decimal if the statement has a decimal number, else as a
    fraction. Without it, the number keeps its own kind: "17,70" -> "17.7", "6/8" -> "3/4", "4/2" -> "2".
    """
    value = parse_number(text)
    if value is None:
        return None
    if statement is not None:
        decimal = has_decimal(statement)
    else:
        decimal = "/" not in _NUMBER.search(_clean(text)).group(0)
    return render(value, decimal)


def extract_answer(output: str | None) -> str | None:
    """The answer part of a model output, before canonical(): the first line with a number after the last
    "Відповідь:" (or "Answer:"), else the last \\boxed{...}, else the last number in the output."""
    if not output:
        return None
    marks = list(_ANSWER_MARK.finditer(output))
    if marks:
        for line in output[marks[-1].end():].splitlines():
            if _NUMBER.search(line):
                return line.strip()
    boxed = _BOXED.findall(output)
    if boxed:
        return boxed[-1]
    numbers = _NUMBER.findall(output)
    return numbers[-1] if numbers else None


def parse_output(output: str | None, statement: str | None = None) -> str | None:
    """Model output -> canonical answer, or None when there is none."""
    return canonical(extract_answer(output), statement)


def same_value(a: str | None, b: str | None) -> bool:
    """True when two answers are the same number, whatever their format (0.5 and 1/2)."""
    va, vb = parse_number(a), parse_number(b)
    return va is not None and va == vb
