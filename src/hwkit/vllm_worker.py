"""Generation worker, started by hwkit.llm.generate() in its own process.

    python -m hwkit.vllm_worker --model <hf id or path> --input requests.jsonl --output outputs.jsonl --engine vllm

Engines:
    vllm    vLLM, tensor-parallel over all visible GPUs (Kaggle "GPU T4 x2"). A T4 has no bfloat16 and vLLM
            refuses float16 for Gemma 3 (activations overflow), so Gemma runs in float32: 17 GB of weights, split
            over the two T4s. The teacher Qwen3 runs in float16 (--dtype float16).
    hf      Hugging Face transformers in float32 with device_map="auto"; slower fallback when vLLM is missing.
    dummy   no model: answers "Відповідь: 0" or a program printing 0; tests the pipeline on a laptop.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def load_requests(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def run_vllm(model: str, reqs: list[dict], max_model_len: int, seed: int, dtype: str = "float32",
             chat_kwargs: dict | None = None) -> tuple[list[list[str]], int, int]:
    import torch
    from vllm import LLM, SamplingParams

    gpus = max(torch.cuda.device_count(), 1)
    # Memory per 15 GB T4 in float32 (measured on Kaggle): 8.6 GB weights, 1 GB activations, 0.2 GB CUDA graphs
    # (recorded GPU programs for decoding), and the sampler's peak: logits over the 262k-token vocabulary for every
    # running sequence, 2.5 GB at 128 sequences. The KV cache gets what is left (vLLM's default, utilization 1.0),
    # so at most 64 sequences at a time and 2048 tokens per step leave about 2 GB for it.
    llm = LLM(model=model, dtype=dtype, tensor_parallel_size=gpus, max_model_len=max_model_len,
              max_num_seqs=64, max_num_batched_tokens=2048,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0}, seed=seed)
    params = [SamplingParams(n=r["n"], temperature=r["temperature"], top_p=r["top_p"], max_tokens=r["max_tokens"],
                             seed=seed + i if r["temperature"] > 0 else None) for i, r in enumerate(reqs)]
    outs = llm.chat([r["messages"] for r in reqs], sampling_params=params, use_tqdm=False,
                    chat_template_kwargs=chat_kwargs or None)
    texts = [[c.text for c in o.outputs] for o in outs]
    tokens = sum(len(c.token_ids) for o in outs for c in o.outputs)
    return texts, tokens, gpus


def hf_batches(reqs: list[dict], lengths: list[int], budget: int):
    """Batches for the transformers engine: requests with the same sampling setting, sorted by prompt length, cut
    so that (sequences in the batch) x (longest prompt + new tokens) stays within `budget` tokens. Few-shot prompts
    with n=8 samples are long and many, so they get small batches; short zero-shot prompts get big ones."""
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(reqs):
        groups.setdefault((r["n"], r["temperature"], r["top_p"], r["max_tokens"]), []).append(i)
    for setting, ids in groups.items():
        n, max_tokens = setting[0], setting[3]
        batch: list[int] = []
        for i in sorted(ids, key=lambda i: lengths[i]):
            if batch and (len(batch) + 1) * n * (lengths[i] + max_tokens) > budget:
                yield setting, batch
                batch = []
            batch.append(i)
        if batch:
            yield setting, batch


def run_hf(model: str, reqs: list[dict], max_model_len: int, seed: int, dtype: str = "float32",
           chat_kwargs: dict | None = None, budget: int = 16384):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype), device_map="auto")
    lm.eval()
    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                       **(chat_kwargs or {})) for r in reqs]
    lengths = [len(ids) for ids in tok(prompts, add_special_tokens=False)["input_ids"]]
    texts: list[list[str]] = [[] for _ in reqs]
    tokens = 0

    def run(setting: tuple, ids: list[int]) -> None:
        """Generates one batch; when it does not fit in GPU memory, its two halves separately."""
        nonlocal tokens
        n, temp, top_p, max_tokens = setting
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(lm.device)
        try:
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=max_tokens, do_sample=temp > 0,
                                  temperature=temp if temp > 0 else None, top_p=top_p if temp > 0 else None,
                                  top_k=None, num_return_sequences=n, pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            if len(ids) == 1:
                raise
            gen = None
        if gen is None:                                # split outside the except block, so the memory is freed
            del enc
            torch.cuda.empty_cache()
            print(f"out of memory on a batch of {len(ids)} x {n}: splitting it", flush=True)
            run(setting, ids[:len(ids) // 2])
            run(setting, ids[len(ids) // 2:])
            return
        new = gen[:, enc["input_ids"].shape[1]:]
        decoded = tok.batch_decode(new, skip_special_tokens=True)
        tokens += int((new != tok.pad_token_id).sum())
        for j, i in enumerate(ids):
            texts[i] = decoded[j * n:(j + 1) * n]

    done, start = 0, time.time()
    for setting, ids in hf_batches(reqs, lengths, budget):
        run(setting, ids)
        done += len(ids)
        print(f"{done}/{len(reqs)} requests, {(time.time() - start) / 60:.1f} min", flush=True)   # to worker.log
    return texts, tokens, max(torch.cuda.device_count(), 1)


def run_dummy(reqs: list[dict]):
    def answer(r):
        text = r["messages"][0]["content"]
        return "```python\nprint(0)\n```" if "Python" in text else "Відповідь: 0"
    return [[answer(r)] * r["n"] for r in reqs], 0, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--chat-template-kwargs", default="{}", type=json.loads)
    args = ap.parse_args()

    reqs = load_requests(args.input)
    start = time.time()
    if args.engine == "vllm":
        texts, tokens, gpus = run_vllm(args.model, reqs, args.max_model_len, args.seed, args.dtype,
                                       args.chat_template_kwargs)
    elif args.engine == "hf":
        texts, tokens, gpus = run_hf(args.model, reqs, args.max_model_len, args.seed, args.dtype,
                                     args.chat_template_kwargs)
    else:
        texts, tokens, gpus = run_dummy(reqs)
    with open(args.output, "w") as f:
        for r, t in zip(reqs, texts):
            f.write(json.dumps({"key": r["key"], "outputs": t}, ensure_ascii=False) + "\n")
    stats = {"engine": args.engine, "model": args.model, "gpus": gpus, "requests": len(reqs),
             "samples": sum(len(t) for t in texts), "output_tokens": tokens, "seconds": round(time.time() - start, 1)}
    (args.output.parent / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
