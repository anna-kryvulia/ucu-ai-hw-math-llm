"""Answers in the canonical Kaggle format, and reading the final answer out of a model's text.

Canonical format (the same as train.csv):
    integer   1220      (no spaces or separators)
    decimal   17.7      (dot, no trailing zeros: 3.5, not 3.50)
    fraction  9/10      (a/b in lowest terms)

These functions only rewrite a number the model already gave (formatting). They never compute an answer
from the problem statement, which the competition rules forbid.

    extract_answer("... Відповідь: 1 220,50 грн")   # -> "1 220,50"
    canonical("1 220,50")                            # -> "1220.5"
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

FALLBACK = "0"            # written when the model gives no usable answer (the row must still be present)

# spaces that may appear inside a number: normal, no-break, thin, narrow no-break
_SPACES = "\u0020\u00a0\u2009\u202f"
# a number: optional minus, digits possibly grouped by spaces, optional decimal part, optional /denominator
_NUMBER = re.compile(rf"[-\u2212]?\d+(?:[{_SPACES}]\d{{3}})*(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_ANSWER_MARK = re.compile(r"(?:Відповідь|Answer)\s*[:：]?", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def canonical(text: str | None) -> str | None:
    """The canonical form of the first number in `text`, or None if there is no number.

    "1 220" -> "1220", "17,70" -> "17.7", "6/8" -> "3/4", "4/2" -> "2", "5.0" -> "5", "-3" -> "-3".
    A decimal stays a decimal and a fraction stays a fraction: "0.5" is not turned into "1/2".
    """
    if text is None:
        return None
    m = _NUMBER.search(str(text).replace("\u2212", "-"))
    if not m:
        return None
    s = m.group(0)
    if "/" in s:
        num, den = (re.sub(rf"[{_SPACES}]", "", part) for part in s.split("/"))
        if int(den) == 0:
            return None
        f = Fraction(int(num), int(den))
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    s = re.sub(rf"[{_SPACES}]", "", s).replace(",", ".")
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def extract_answer(output: str | None) -> str | None:
    """The answer part of a model output, before canonical(): the text after the last "Відповідь:"
    (or "Answer:"), else the last \\boxed{...}, else the last number in the output."""
    if not output:
        return None
    marks = list(_ANSWER_MARK.finditer(output))
    if marks:
        for line in output[marks[-1].end():].splitlines():     # first line after the mark that has a number
            if _NUMBER.search(line):
                return line.strip()
    boxed = _BOXED.findall(output)
    if boxed:
        return boxed[-1]
    numbers = _NUMBER.findall(output)
    return numbers[-1] if numbers else None


def parse_output(output: str | None) -> str | None:
    """Model output -> canonical answer, or None when there is none."""
    return canonical(extract_answer(output))


def is_correct(pred: str | None, gold: str) -> bool:
    return pred is not None and str(pred) == str(gold)
