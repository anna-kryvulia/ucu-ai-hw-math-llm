"""LoRA fine-tuning worker (supervised fine-tuning, SFT), started by hwkit.sft.train_lora() in its own process.

    python -m hwkit.sft_worker --model <hf id> --data train.jsonl --out <dir> --merged <dir> --config '<json>'

Each line of train.jsonl: {"messages": [{"role": "user", ...}, {"role": "assistant", "content": <solution>}]}.
The loss is computed on the solution tokens only: the prompt is the context the model sees, not something to learn.

LoRA (low-rank adaptation): the base weights stay frozen; next to each chosen linear layer W (d_out x d_in) two small
matrices are trained, A (r x d_in) and B (d_out x r), and the layer computes W x + (alpha / r) B A x. With r = 16
that is about 30M trainable numbers instead of 4.3B.

Precision: a T4 has no bfloat16 and Gemma 3 overflows in float16, so the frozen weights stay in float32 (17 GB),
split over the two T4s (device_map="auto": the first layers on GPU 0, the rest on GPU 1). One problem at a time
(no padding), gradients summed over `grad_accum` problems per optimizer step; gradient checkpointing keeps only the
layer inputs and recomputes the rest in the backward pass, so the activations fit.

Writes into <out>: adapter/ (LoRA weights and tokenizer), history.jsonl (loss per step), train_stats.json; and the
base model with the LoRA merged in, as float16 safetensors (8.6 GB, 4x finer than bfloat16 for the small LoRA
change), into <merged> for vLLM. With --merge-only it rebuilds <merged> from <out>/adapter.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

# Kaggle has torchao 0.10, which older PEFT versions reject with an error even though it is not used here (it is
# for quantized models): hide it from this process
sys.modules["torchao"] = None

LOG_EVERY = 5               # optimizer steps between log lines
DEVICE_MAP = os.environ.get("HWKIT_DEVICE_MAP", "auto")     # "cpu" for a test on a Mac (auto picks mps and crashes)


def log(msg: str) -> None:
    print(msg, flush=True)


def load_examples(path: Path, tok, max_len: int) -> tuple[list[tuple[list[int], list[int]]], int]:
    """(prompt token ids, solution token ids) per example; examples longer than max_len tokens are skipped."""
    examples, skipped = [], 0
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        # the solution as the chat template writes it, with its end-of-turn marker, so the model learns to stop
        target = full[len(prompt):] if full.startswith(prompt) else msgs[-1]["content"] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(t_ids) > max_len:
            skipped += 1
            continue
        examples.append((p_ids, t_ids))
    return examples, skipped


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up for `warmup` steps, then linear decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def train(args, cfg: dict) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(cfg["seed"])
    out = Path(args.out)
    tok = AutoTokenizer.from_pretrained(args.model)
    examples, skipped = load_examples(Path(args.data), tok, cfg["max_len"])
    log(f"{len(examples)} examples, {skipped} longer than {cfg['max_len']} tokens skipped")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map=DEVICE_MAP,
                                                 attn_implementation="eager")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                      target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    log(f"trainable LoRA parameters: {n_train:,}")
    takes_token_types = "token_type_ids" in inspect.signature(model.get_base_model().forward).parameters

    accum, epochs = cfg["grad_accum"], cfg["epochs"]
    total = math.ceil(len(examples) / accum) * epochs
    warmup = max(1, int(total * cfg["warmup_ratio"]))
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, total))
    device = model.get_input_embeddings().weight.device
    rng = random.Random(cfg["seed"])
    model.train()
    step, start, stopped = 0, time.time(), False
    with open(out / "history.jsonl", "w") as hist:
        for epoch in range(epochs):
            order = list(range(len(examples)))
            rng.shuffle(order)
            for b in range(0, len(order), accum):
                batch = order[b:b + accum]
                n_tokens = sum(len(examples[i][1]) for i in batch)
                loss_sum = 0.0
                for i in batch:
                    p_ids, t_ids = examples[i]
                    ids = torch.tensor([p_ids + t_ids], device=device)
                    extra = {"token_type_ids": torch.zeros_like(ids)} if takes_token_types else {}
                    # logits only for the positions that predict the solution tokens (the 262k-word vocabulary
                    # makes logits for every position expensive)
                    res = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                logits_to_keep=len(t_ids) + 1, **extra)
                    logits = res.logits[0, :-1].float()
                    target = torch.tensor(t_ids, device=logits.device)
                    loss = F.cross_entropy(logits, target, reduction="sum") / n_tokens   # mean over the batch tokens
                    loss.backward()
                    loss_sum += loss.item()
                torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                minutes = (time.time() - start) / 60
                hist.write(json.dumps({"step": step, "epoch": round(step * epochs / total, 3), "loss": loss_sum,
                                       "lr": sched.get_last_lr()[0], "minutes": round(minutes, 2)}) + "\n")
                hist.flush()
                if step % LOG_EVERY == 0 or step == total:
                    log(f"step {step}/{total} epoch {epoch + 1} loss {loss_sum:.4f} {minutes:.1f} min "
                        f"(about {minutes / step * (total - step):.0f} min left)")
                if minutes > cfg["max_minutes"]:
                    log(f"time budget of {cfg['max_minutes']} min reached at step {step}/{total}: stopping")
                    stopped = True
                    break
            if stopped:
                break

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    stats = {"examples": len(examples), "skipped_long": skipped, "solution_tokens": sum(len(t) for _, t in examples),
             "trainable_params": n_train, "steps": step, "planned_steps": total, "stopped_early": stopped,
             "minutes": round((time.time() - start) / 60, 1)}
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2))
    log(json.dumps(stats))
    save_merged(model.merge_and_unload(), tok, args.model, Path(args.merged))


def merge_only(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map=DEVICE_MAP)
    model = PeftModel.from_pretrained(base, Path(args.out) / "adapter")
    save_merged(model.merge_and_unload(), tok, args.model, Path(args.merged))


def save_merged(model, tok, base_id: str, merged: Path) -> None:
    """Base + LoRA in float16 safetensors, with the base model's other files (processor, chat template) for vLLM."""
    import torch
    from huggingface_hub import snapshot_download

    merged.mkdir(parents=True, exist_ok=True)
    base_dir = Path(snapshot_download(base_id, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"]))
    for f in base_dir.iterdir():
        if f.is_file() and not f.name.endswith(".index.json"):
            (merged / f.name).unlink(missing_ok=True)
            shutil.copyfile(f, merged / f.name)        # contents only: files in the HF cache are read-only
    model.to(torch.float16).save_pretrained(merged, max_shard_size="5GB")
    tok.save_pretrained(merged)
    log(f"merged model saved to {merged}")


def dummy(args) -> None:
    """No model: a fake adapter and loss history, to test the notebook on a laptop."""
    out = Path(args.out)
    (out / "adapter").mkdir(parents=True, exist_ok=True)
    (out / "adapter" / "adapter_config.json").write_text("{}")
    with open(out / "history.jsonl", "w") as f:
        for s in range(1, 11):
            f.write(json.dumps({"step": s, "epoch": s / 5, "loss": 1 / s, "lr": 1e-4, "minutes": s / 10}) + "\n")
    (out / "train_stats.json").write_text(json.dumps({"examples": 0, "skipped_long": 0, "solution_tokens": 0,
                                                      "trainable_params": 0, "steps": 10, "planned_steps": 10,
                                                      "stopped_early": False, "minutes": 1.0}))
    Path(args.merged).mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--merged", required=True, type=Path)
    ap.add_argument("--config", default="{}", type=json.loads)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--dummy", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dummy:
        dummy(args)
    elif args.merge_only:
        merge_only(args)
    else:
        train(args, args.config)


if __name__ == "__main__":
    main()
