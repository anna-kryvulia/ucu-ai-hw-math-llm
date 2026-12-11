"""LoRA fine-tuning (SFT) on verified teacher solutions; the training itself runs in hwkit.sft_worker.

    stats = train_lora(model_id, "train.jsonl", run.dir, merged_dir, cfg["sft"])
    hist = history(run.dir)                     # loss per optimizer step
    ensure_merged(model_id, run.dir, merged_dir)  # rebuilds the merged model in a new session from the adapter
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from .env import REPO_ROOT
from .llm import worker_error


def _run(args: list[str], log_file: Path, what: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with open(log_file, "w") as log:
        proc = subprocess.run([sys.executable, "-m", "hwkit.sft_worker", *args], stdout=log,
                              stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        raise worker_error(what, proc.returncode, log_file)


def train_lora(model: str, data: str | Path, out: str | Path, merged: str | Path, cfg: dict,
               dummy: bool = False) -> dict:
    """Trains a LoRA adapter on `data` (jsonl of chat messages), saves it in out/adapter and the merged model in
    `merged`. Returns the training statistics. The log goes to out/train.log."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    _run(["--model", model, "--data", str(data), "--out", str(out), "--merged", str(merged),
          "--config", json.dumps(cfg)] + (["--dummy"] if dummy else []), out / "train.log", "training")
    stats = json.loads((out / "train_stats.json").read_text())
    print(f"{Path(model).name} LoRA: {stats['examples']} examples, {stats['steps']}/{stats['planned_steps']} steps, "
          f"{stats['trainable_params']:,} trainable parameters, {(time.time() - start) / 60:.1f} min")
    return stats


def ensure_merged(model: str, out: str | Path, merged: str | Path, dummy: bool = False) -> None:
    """The merged model lives outside the saved outputs (8.6 GB); in a new session rebuild it from the adapter."""
    merged = Path(merged)
    if dummy or list(merged.glob("*.safetensors")):
        return
    print(f"rebuilding the merged model in {merged} from {Path(out) / 'adapter'}")
    _run(["--model", model, "--out", str(out), "--merged", str(merged), "--merge-only"], Path(out) / "merge.log",
         "merging")


def history(out: str | Path) -> pd.DataFrame:
    with open(Path(out) / "history.jsonl") as f:
        return pd.DataFrame([json.loads(line) for line in f])
