"""Kaggle submission files: same ids, order and columns as sample_submission.csv, checked before saving.

    make_submission(test["id"], answers, run.dir / "submission.csv", P.data)

Missing answers (None) are written as answers.FALLBACK so that every row is present.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from .answers import FALLBACK, canonical

CANONICAL = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")


def make_submission(ids: Iterable, answers: Iterable, out_path: str | Path, data_root: str | Path) -> pd.DataFrame:
    sample = pd.read_csv(Path(data_root) / "sample_submission.csv", dtype=str)
    sub = pd.DataFrame({"id": [str(i) for i in ids], "answer": list(answers)})
    n_missing = int(sub["answer"].isna().sum())
    sub["answer"] = sub["answer"].fillna(FALLBACK).astype(str)
    check_submission(sub, sample)
    sub = sub.set_index("id").loc[sample["id"]].reset_index()     # same row order as the sample
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"submission saved: {out_path}  ({len(sub)} rows, {n_missing} without an answer -> {FALLBACK})")
    return sub


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    assert list(sub.columns) == list(sample.columns), f"columns {list(sub.columns)} != {list(sample.columns)}"
    assert sub["id"].is_unique, "duplicate ids"
    missing = set(sample["id"]) - set(sub["id"])
    extra = set(sub["id"]) - set(sample["id"])
    assert not missing and not extra, f"{len(missing)} ids missing, {len(extra)} unknown ids"
    bad = [a for a in sub["answer"] if not CANONICAL.fullmatch(a) or canonical(a) != a]
    assert not bad, f"{len(bad)} answers not in the canonical format, e.g. {bad[:5]}"
