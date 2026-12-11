"""Prompts, generation and answer parsing for the prompting and fine-tuning notebooks.

Strategies (one chat prompt per problem, in Ukrainian):
    direct        answer only, no reasoning
    cot           chain-of-thought: write the steps, then "Відповідь: <число>"
    tool          the model writes a Python program that prints the answer; we run it (tool use)
    fewshot_*     the same, with k solved problems of the same skill shown first as earlier chat turns
    sc_*          self-consistency: n sampled solutions, majority vote over their answers

Generation runs in a separate process (hwkit.vllm_worker), so the GPU memory is freed after each model and the
notebook output stays short (the engine log goes to a file).

    reqs = [request(f"cot|{r.id}", messages("cot", r.statement)) for r in val.itertuples()]
    out = generate(model_name, reqs, workdir, engine="vllm")     # {key: [text, ...]}
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .answers import canonical, extract_answer
from .env import REPO_ROOT

FORMAT = ("У відповіді напиши лише число без одиниць вимірювання. Десятковий дріб пиши з крапкою або комою, "
          "звичайний дріб як a/b.")
INSTRUCTIONS = {
    "direct": "Розв'яжи задачу. Не пиши розв'язання, напиши лише один рядок: Відповідь: <число>. " + FORMAT,
    "cot": ("Розв'яжи задачу крок за кроком: коротко запиши кожну дію з обчисленням. Обчислюй уважно, особливо "
            "додавання й віднімання багатоцифрових чисел, дії з десятковими дробами, округлення і скорочення "
            "дробів. Останнім рядком напиши: Відповідь: <число>. " + FORMAT),
    "tool": ("Розв'яжи задачу, написавши коротку програму на Python. Програма має обчислити відповідь і надрукувати "
             "лише її одним викликом print. Для звичайних дробів використовуй fractions.Fraction. Нічого не "
             "зчитуй з клавіатури. Запиши програму в блоці ```python ... ```."),
}
KINDS = ("direct", "cot", "tool")
VLLM_VERSION = "0.34.0"
_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


# ----- prompts -----
def kind_of(strategy: str) -> str:
    """'sc_fewshot_tool' -> 'tool'."""
    return strategy.split("_")[-1]


def messages(kind: str, statement: str, examples: list[tuple[str, str]] = ()) -> list[dict]:
    """Chat messages for one problem. `examples` = [(statement, solution), ...] shown as earlier turns; the
    instruction is written once, in the first user turn, so all problems of a skill share the same prefix
    (the engine then reuses its computation for that prefix)."""
    instr = INSTRUCTIONS[kind] + "\n\n"
    msgs = []
    for i, (q, a) in enumerate(examples):
        msgs.append({"role": "user", "content": (instr if i == 0 else "") + f"Задача: {q}"})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": ("" if examples else instr) + f"Задача: {statement}"})
    return msgs


def request(key: str, msgs: list[dict], max_tokens: int = 768, n: int = 1, temperature: float = 0.0,
            top_p: float = 1.0) -> dict:
    return {"key": key, "messages": msgs, "max_tokens": max_tokens, "n": n, "temperature": temperature,
            "top_p": top_p}


# ----- generation -----
def install_vllm(venv: str | Path, version: str = VLLM_VERSION) -> str | None:
    """Installs vLLM into its own virtual environment on top of the preinstalled packages, so the torch build it
    needs does not replace the notebook's. Returns that environment's python, or None when the GPU driver is too
    old for vLLM's CUDA 13 build or the install fails (the notebook then uses the transformers engine)."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("no GPU in this session: turn on Settings > Accelerator > GPU T4 x2 and restart")
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    m = re.search(r"CUDA Version:\s*([\d.]+)", smi)
    cuda = float(m.group(1)) if m else 0.0
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split("\n")
    gpus = [g for g in gpus if g]
    print(f"GPUs: {gpus}, the driver supports CUDA up to {cuda}")
    if cuda < 13.0:
        print("vLLM needs CUDA 13: using the transformers engine instead")
        return None
    py = Path(venv) / "bin" / "python"
    if not py.exists():
        # Kaggle's Python has no ensurepip, so the environment is made without pip, and the notebook's own pip
        # installs into it (pip --python <interpreter>)
        made = subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(venv)],
                              capture_output=True, text=True)
        if made.returncode != 0:
            print("could not create a virtual environment for vLLM:\n" + made.stderr[-1000:])
            return None
    start = time.time()
    pip = subprocess.run([sys.executable, "-m", "pip", "--python", str(py), "install", "-q", f"vllm=={version}"],
                         capture_output=True, text=True)
    if pip.returncode != 0:
        print("vLLM install failed:\n" + pip.stderr[-2000:])
        return None
    check = subprocess.run([str(py), "-c", "import vllm, torch; print(vllm.__version__, torch.__version__, "
                            "torch.cuda.is_available())"], capture_output=True, text=True)
    print(f"vLLM installed in {(time.time() - start) / 60:.1f} min: vllm, torch, cuda = {check.stdout.strip()}")
    if check.returncode != 0 or not check.stdout.strip().endswith("True"):
        return None
    site = subprocess.run([str(py), "-c", "import os, vllm; print(os.path.dirname(vllm.__file__))"],
                          capture_output=True, text=True).stdout.strip()
    return str(py) if patch_vllm_tile_size(Path(site) / _ATTENTION_FILE) else None


# vLLM's Triton attention kernel loads a 16 x 256 query tile and 32 x 256 key and value tiles (head size 256 for
# Gemma 3). In float32 that is 80 KB of GPU shared memory, but a T4 has 64 KB per block, so the kernel cannot start.
# With 16-token key/value tiles it needs 48 KB. The patch changes only float32 (element size 4 bytes).
_ATTENTION_FILE = "v1/attention/ops/triton_unified_attention.py"
_TILE_MARK = '    """Select tile size with Gemma3-specific optimization."""\n'
_TILE_PATCH = ("    if element_size == 4:  # hwkit: float32 tiles must fit the 64 KB shared memory of a T4\n"
               "        return 16\n")


def patch_vllm_tile_size(path: str | Path) -> bool:
    """Makes vLLM's attention kernel use 16-token tiles in float32 (see above). True when patched."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    if _TILE_PATCH in text:
        return True
    if text.count(_TILE_MARK) != 1:
        print(f"could not patch the attention tile size in {path}: using the transformers engine instead")
        return False
    path.write_text(text.replace(_TILE_MARK, _TILE_MARK + _TILE_PATCH))
    print("patched vLLM's attention kernel: 16-token tiles in float32, to fit the T4's 64 KB shared memory")
    return True


def generate(model: str, requests: list[dict], workdir: str | Path, engine: str = "vllm",
             max_model_len: int = 4096, seed: int = 42, python: str | None = None, dtype: str = "float32",
             chat_template_kwargs: dict | None = None) -> dict[str, list[str]]:
    """Runs the requests through `model` in a worker process and returns {key: [generated texts]}.
    `python`: the interpreter of the vLLM environment (install_vllm), default this one.
    `dtype`: float32 for Gemma 3 (it overflows in float16); float16 is fine for Qwen3.
    `chat_template_kwargs`: e.g. {"enable_thinking": False} for Qwen3 without its thinking mode.
    Results are kept in workdir/outputs.jsonl: when it already holds every key, nothing runs again."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_file, in_file, log_file = workdir / "outputs.jsonl", workdir / "requests.jsonl", workdir / "worker.log"
    keys = {r["key"] for r in requests}
    if out_file.exists():
        done = _read_outputs(out_file)
        if keys <= done.keys():
            print(f"{Path(model).name} {workdir.name}: {len(keys)} requests already generated, loaded from disk")
            return {k: done[k] for k in keys}
    with open(in_file, "w") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cmd = [python or sys.executable, "-m", "hwkit.vllm_worker", "--model", model, "--input", str(in_file),
           "--output", str(out_file), "--engine", engine, "--max-model-len", str(max_model_len), "--seed", str(seed),
           "--dtype", dtype, "--chat-template-kwargs", json.dumps(chat_template_kwargs or {})]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "VLLM_LOGGING_LEVEL": "INFO",
           "TOKENIZERS_PARALLELISM": "false"}
    if engine == "hf":                                 # less fragmented GPU memory for batches of varying size
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    start = time.time()
    with open(log_file, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        raise worker_error("generation", proc.returncode, log_file)
    done = _read_outputs(out_file)
    stats = json.loads((workdir / "stats.json").read_text())
    print(f"{Path(model).name} {workdir.name}: {len(keys)} requests, {stats['samples']} samples, {stats['output_tokens']:,} output "
          f"tokens, {stats['engine']} on {stats['gpus']} GPU(s), {(time.time() - start) / 60:.1f} min")
    return {k: done[k] for k in keys}


def worker_error(what: str, code: int, log_file: Path) -> RuntimeError:
    """The error lines of a worker's whole log, then its end: the root cause is often far above the end (vLLM's
    engine process fails first, then the caller)."""
    lines = log_file.read_text().splitlines()
    errors = list(dict.fromkeys(ln.strip() for ln in lines if re.search(r"Error|Exception|error:", ln)
                                and not ln.lstrip().startswith(("raise ", "File "))))
    return RuntimeError(f"{what} failed (exit {code}); error lines of {log_file}:\n" + "\n".join(errors[:25])
                        + "\n--- last lines:\n" + "\n".join(lines[-15:]))


def _read_outputs(path: Path) -> dict[str, list[str]]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["key"]] = r["outputs"]
    return out


# ----- tool use: run the model's program -----
def extract_code(output: str | None) -> str | None:
    """The last ```python block of the output (or the text after an unclosed ```python)."""
    if not output:
        return None
    blocks = _CODE.findall(output)
    if blocks:
        return blocks[-1]
    if "```" in output:                               # cut off before the closing fence
        return output.split("```", 1)[1].removeprefix("python").removeprefix("py")
    return None


def run_code(code: str | None, timeout: float = 10.0) -> str | None:
    """Runs the program in a fresh, isolated Python process; returns the last printed line, or None."""
    if not code:
        return None
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[-1] if proc.returncode == 0 and lines else None


def run_codes(codes: list[str | None], workers: int = 8) -> list[str | None]:
    """run_code for many programs in parallel; identical programs run once."""
    unique = list({c for c in codes if c})
    with ThreadPoolExecutor(workers) as pool:
        results = dict(zip(unique, pool.map(run_code, unique)))
    return [results.get(c) if c else None for c in codes]


# ----- answers -----
def answers(kind: str, outputs: list[str], statements: list[str]) -> list[str | None]:
    """Canonical answer of each output. For `tool`, the program is run and its printed result is the answer."""
    if kind == "tool":
        raw = run_codes([extract_code(o) for o in outputs])
    else:
        raw = [extract_answer(o) for o in outputs]
    return [canonical(r, s) for r, s in zip(raw, statements)]


def vote(candidates: list[str | None]) -> str | None:
    """Majority vote over answers (None = no answer is ignored); ties go to the answer seen first."""
    counts = Counter(c for c in candidates if c is not None)
    return counts.most_common(1)[0][0] if counts else None
