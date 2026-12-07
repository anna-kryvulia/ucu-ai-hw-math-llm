"""The fixed validation split made in notebooks/01_eda.ipynb, and the validation metric.

    train = load_split(train)                 # adds the column fold; validation = fold 0
    val = train[train["fold"] == 0]
    run.log_metrics("val", scores(val, pred))

Every comparison (models, prompts, fine-tuning) uses the same fold 0, as the task asks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .env import REPO_ROOT

SPLIT_FILE = REPO_ROOT / "results" / "split.csv"


def load_split(train: pd.DataFrame, path: str | Path = SPLIT_FILE) -> pd.DataFrame:
    """Adds the column fold to train (matched by id)."""
    split = pd.read_csv(path, dtype={"id": str})
    clash = [c for c in split.columns if c != "id" and c in train.columns]
    out = train.drop(columns=clash).merge(split, on="id", how="left", validate="one_to_one")
    assert out["fold"].notna().all(), "some train ids are missing from the split file"
    return out


def correct(df: pd.DataFrame, pred) -> np.ndarray:
    """1 where the canonical prediction equals the reference answer exactly, else 0."""
    pred = pd.Series(list(pred), index=df.index).astype("string")
    return (pred.fillna("") == df["answer"].astype(str)).to_numpy().astype(int)


def scores(df: pd.DataFrame, pred) -> dict:
    """Accuracy, its standard error, the share of rows with no answer, and accuracy per skill."""
    ok = correct(df, pred)
    n = len(ok)
    acc = float(ok.mean())
    no_answer = float(pd.Series(list(pred)).isna().mean())
    per_skill = pd.Series(ok, index=df.index).groupby(df["skill"]).mean().round(4).to_dict()
    return {"accuracy": acc, "se": float(np.sqrt(acc * (1 - acc) / n)), "n": n, "no_answer": no_answer,
            "per_skill": per_skill}


def per_skill_table(df: pd.DataFrame, preds: dict[str, list]) -> pd.DataFrame:
    """One row per skill, one column per method: accuracy on df. preds = {method name: predictions}."""
    cols = {name: pd.Series(correct(df, p), index=df.index).groupby(df["skill"]).mean() for name, p in preds.items()}
    table = pd.DataFrame(cols)
    table.insert(0, "n", df["skill"].value_counts())
    table.loc["ALL"] = [len(df)] + [correct(df, p).mean() for p in preds.values()]
    table["n"] = table["n"].astype(int)
    return table
