# Instructions for Claude (UCU AI 2026, HW4)

Read this file first. It holds everything decided in earlier homeworks, so the user does not have to explain it
again. `WORKFLOW.md` describes the repo layout and the helper code.

## The user

- Student of the UCU AI 2026 course, works on a Mac.
- Background in ML is limited: explain every term fully, in plain words, the first time it appears.
- Explanations and tutoring in Ukrainian, with key terms left in English. Code, notebooks, configs, README and the
  report in English.
- Texts meant for the report: plain words, no fancy symbols (arrows, the ≈ sign, long dashes).

## How to work with the user

- **Do not execute code yourself.** Write the code and give the commands; the user runs the notebooks and pastes
  the output. If the next piece of code depends on an earlier output, ask the user to run it first. Small checks
  (reading outputs, `grep`, listing files) and short smoke tests are fine; remove everything a smoke test creates
  (runs, figures, rows in `experiments.csv`).
- On the Mac use `python3`, not `python`. Give each shell command in its own ```bash block.
- Command sequences: give the full sequence once. When the user runs the commands one by one, reply only if
  something is wrong; otherwise a one-line "Ok.".
- The user commits and pushes. Give the git commands; do not commit on your own. Never `git add -f`, never
  `git add docs/`.
- Notebooks: every code cell starts with a one-line comment saying what it does; no empty cells.
- **Notebooks must run without errors or warnings** (graded). Fix the cause of a warning instead of hiding it.
  `env.setup()` logs every distinct warning; the last cell of each notebook prints `env.warnings_summary(P)`, which
  should be empty. Lines like `MallocStackLogging` in executed notebooks come from the macOS terminal, not Python:
  strip them from the outputs.
- Fold bonus tasks into the main tasks instead of separate notebooks.
- Training runs on GPU on Kaggle (30 GPU hours per week) or Colab; the Mac is for EDA, stacking, results and the
  report.
- Runtime estimates: a smoke test on a small sample underestimates the real run. Do not read an executed notebook
  before `nbconvert` has finished (check the process with `pgrep`).
- **No models, libraries or tools of Russian origin.** Check the origin before suggesting anything.
  - Known cases: WBF / `ensemble-boxes` (Russian author), Albumentations (mostly Russian founders), CatBoost
    (Yandex), ruBERT and other Russian-made models.
  - Checked and fine so far: scikit-learn (Inria, France), PyTorch (Meta), Hugging Face `transformers` (US),
    XLM-RoBERTa (Meta AI), `shap` (Lundberg, US).

## Study notes

- Claude keeps `docs/study_notes.md`: explanations of every step for the user (theory in plain words, result tables,
  likely defense questions). Update it after each notebook.
- It is AI-written: git-ignored and **never committed**. Keep the line `/docs/study_notes.md` in `.gitignore`.

## Report

- Check the current course rule on AI help each homework. In HW3 the report first had to be written without AI
  tools; from 2026-11-24 AI help was allowed. If AI help is used, the report says so.
- Never add deliberate typos or other tricks to hide AI help.
- Keep it in the user's voice: plain first person. Stay within the page limit; count words of text without tables
  and figures (about 1,100 words is two pages).
- Plots and tables go inline in the sections, no appendix (the user's preference).
- Name the selected Kaggle submission files and give validation, public and private scores.
- State exactly what each number is measured on (for example, which data the stacker is trained on).
- Export to PDF: open `report.md` on GitHub and print it to PDF from the browser, or use the VS Code extension
  "Markdown PDF" (yzane). Do not commit the PDF unless the user wants it.

## Defense preparation

- Tutoring part by part (task and EDA, validation, baseline, model, own experiments, final model, xAI, results).
- Each part: Claude explains, the user asks, the user gives a 1–2 minute pitch (the defense starts with the student
  explaining each part), Claude gives feedback (what was good, what was wrong, what was missing), then 1–3
  realistic professor questions (what / why / how did you do X, which numbers). Skip unusual questions.
- Walk through figures in the order they appear in the report, and explain every method (for example SHAP) with a
  small numeric example first.

## HW4 deliverables and grading

- Code and report in a public GitHub repo made from the homework template; report published via GitHub Pages;
  repo link to the LMS. Report: 1–2 pages of text (tables and figures may go in an appendix, but the user prefers
  them inline); longer reports lose points. A notebook with outputs does not replace the report.
- **Report rule for HW4: "AI tools may be used for writing code, but not for writing the report."** Claude does not
  write report text. Claude may give results tables, numbers, figures, and feedback on what is missing or unclear.
- Fine-tuned model (LoRA adapter or merged weights) must be published on Hugging Face with a model card (base model,
  training data and how synthetic data was made, training setup, validation accuracy) and linked in the report.
  Required for the fine-tuning points.
- Late: any lateness up to a week is -50%. Late = LMS link or any push after the deadline. Commit everything before.
- One-on-one defense: approach, report, code. The defense can lower any part, including the leaderboard.
- Points off for long unfiltered printouts, runtime errors, unstructured code.

| Part | Points | What they expect |
|---|---|---|
| Private leaderboard | 2 | Normalized to 1.0–2.0 by private standing |
| Inference and prompting | 2 | Gemma-3-4B and MamayLM-4B on the same val split; at least 3 prompting strategies (zero-shot, CoT, few-shot from train, plan-then-solve, self-consistency, tool use); accuracy per skill; analysis of typical errors |
| Fine-tuning | 3 | At least one fine-tuned model (LoRA SFT on teacher solutions checked against the answer, or DPO with `typical_errors` as rejected), compared with the best prompting result on the same split; published on HF |
| Report and defense | 3 | 1–2 pages: methodology, results incl. failed attempts, final model with run instructions; explaining the work |
| Bonus | +3 | Distillation from Qwen3; reasoning model (GRPO on verifiable answers); own synthetic data with verified answers and measured effect. Other ideas agreed in advance |

Competition rules:

- Test answers must come from `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` (base or
  fine-tuned). Other open models (e.g. Qwen3) only as teachers for training data.
- The model solves the problem. Tool use is allowed (model writes an expression or Python code that we execute).
  Hand-written solvers, regexes or templates that compute answers without the model are not allowed. Normalizing
  the model's answer to the canonical format is fine.
- No proprietary LLMs (GPT, Claude, Gemini) to label, generate or solve data.
- No external copies of the data (public source "Kmit Math 5", its generators). Own synthetic data (own code or open
  models) is allowed and encouraged.
- No tuning on test rows. Use one fixed validation split from `train.csv` for all comparisons.
- Independent work; cite external code and ideas.
- Origin check: Gemma (Google, US); MamayLM (INSAIT, Bulgaria); Qwen3 (Alibaba, China). Still check every library
  (vLLM, Unsloth, PEFT, TRL) before use.

## HW4 facts

- Kaggle competition: https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026
  ("Ukrainian School Math with Small LLMs"). Task: make a 4B LLM solve grade-5 math word problems in Ukrainian.
- Files: `train.csv` 1,526 rows (`id`, `skill` (29 codes, e.g. D-ADD), `skill_title`, `statement`, `answer`,
  `steps` (intermediate values, empty for one-step problems), `hints` (3 graded hints), `typical_errors` (wrong
  answers with the misconception)); `test.csv` 3,561 rows (`id`, `skill`, `skill_title`, `statement`);
  `sample_submission.csv` (`id,answer`). Split is random, stratified by skill; same 29 skills in train and test.
- Labels: a numeric answer per problem. Canonical format: integer without separators (`1220`); decimal with a dot,
  no trailing zeros (`3.5`); fraction `a/b` in lowest terms (`9/10`). A correct number in another format is wrong,
  so normalize the output. Write a value (e.g. 0) for every row; keep the sample-submission order.
- Metric: accuracy (exact match after canonical format). Same on validation.
- Reference (no fine-tuning, Ukrainian CoT prompt ending with `Відповідь: <число>`, greedy): Gemma-3-4B 81.1%,
  MamayLM 84.3%, Qwen3-4B no-thinking 97.5% (reference only). Weak spots: multi-digit add/subtract, decimals,
  rounding, reducing fractions. On 2026-12-07 the public LB top was 1.000 (5 teams), many at 0.996+.
- Compute: Kaggle T4 16 GB, no bfloat16; Gemma 3 can overflow in float16 (use a library that handles it, e.g.
  Unsloth, or check outputs are not empty or garbled). Use vLLM / batched generation.
- Answer kind rule (holds for all 160 non-integer train answers): a non-integer answer is a decimal when the
  statement contains a decimal number, else a fraction a/b (`926 : 1000` gives `463/500`). `answers.canonical(text,
  statement)` applies it to the model's number (formatting only).
- Validation: `results/split.csv`, 4 folds stratified by skill, fold 0 = 382 rows; folds 1-3 = few-shot pool and
  fine-tuning data. Standard error about 0.015 at accuracy 0.90.
- Engine: vLLM refuses float16 for Gemma 3 and T4 has no bfloat16, so vLLM runs in float32 with tensor parallel
  over Kaggle "GPU T4 x2", installed in its own venv (needs a driver for CUDA 13; else the transformers fallback).
  HF token as Kaggle secret `HF_TOKEN` (google/gemma-3-4b-it is gated; MamayLM is not). Kaggle (driver CUDA 13.0,
  Python 3.13) has no `ensurepip`: the venv is made `--without-pip` and filled with `pip --python <venv python>`.
  The transformers fallback is slow (zero-shot stage, 1,494 greedy requests: Gemma 42 min, MamayLM 29 min) and ran
  out of memory on few-shot prompts with n=8 at a fixed batch of 16; it now batches by a token budget.
  vLLM 0.34 on T4 in float32: its Triton attention kernel needs 80 KB shared memory (T4 has 64 KB) with Gemma's head
  size 256, so `install_vllm` patches `_get_tile_size` in the installed vLLM to 16-token tiles for float32 (48 KB).
  No FlashAttention on T4 (compute capability 7.5), no GPU P2P (custom all-reduce off). Memory per T4: weights
  8.6 GB, activations 1 GB, CUDA graphs 0.2 GB, sampler peak 2.5 GB at 128 sequences (262k vocabulary in float32),
  so the KV cache was only 0.55 GB; now `max_num_seqs=64`, `max_num_batched_tokens=2048`, default utilization.
- Prompting results (02, Kaggle notebook `annakryvulia/notebook5e355f5048`): best on val MamayLM `sc_mix` 0.958
  (few-shot, 8 CoT + 8 tool samples); its test run took 337 min. Zero-shot outputs came from the transformers
  engine (first run, `notebookaf6aa9421a`), later stages from vLLM.
- Fine-tuning (03): Qwen3-8B teacher (float16, thinking off) on folds 1-3, verified, shortest correct per problem
  and format; LoRA r16 SFT of MamayLM in float32 (own loop in `hwkit/sft_worker.py`, PEFT); merged float16 for
  vLLM; test with at most 4 samples per format (`test_sc_n`).
  Result (Kaggle `annakryvulia/notebookfe2467f1ea`, 2.9 h): teacher greedy val cot 0.984, tool 0.728; 2,029
  verified examples, 127 steps, 49 min; fine-tuned val cot 0.966 (before 0.861), sc_mix_n4 0.990, sc_mix_n8
  0.992; test sc_mix_n4 (87 min) in `sft_mamay_sc_mix_n4.csv`. Prompting `prompt_mamay_sc_mix.csv`: public 0.958.
  `sft_mamay_sc_mix_n4.csv` public 0.983. Adapter with model card published (public):
  https://huggingface.co/kryvulia/MamayLM-4B-uk-math-lora
- Bonus (04, `synth.yaml`): own synthetic problems (`hwkit/synth.py`), 80 per skill for the 15 skills with at most 3
  templates in train (rule chosen so it does not depend on val errors); exact answers via Fraction, the label code
  reproduces 100% of train answers of those skills; statements of train/test skipped. Qwen3-8B solves them, verified;
  LoRA retrained on 03 data plus them (one change); val compared with 03 per problem. `run_test: false` by default.
  Result (Kaggle `annakryvulia/notebookf37523fb9c`, 2.8 h): 2,018 synthetic examples (4,047 total, 253 steps,
  1.9 h); val cot 0.979 (03: 0.966), tool 0.885 (0.856), sc_mix_n4 0.987 (0.990), sc_mix_n8 0.987 (0.992).
  Generated skills (209 val rows): tool fixed 13 / broken 2 (sign test p 0.007), cot 8 / 4. N-ROUND cot 1.00 to
  0.87 (teacher cot 0.80, tool 0.01 on its synthetic problems, 81 examples). Final model stays 03; 04 not on test.
- Leaderboard: public 30% (1,068 rows) / private 70% (2,493 rows); 5 submissions per day; select up to 2 finals.
- Deadlines (23:59 Kyiv, UTC+2): Kaggle final submission 2026-12-12; report and code (LMS) 2026-12-13; defense
  scheduled separately.
- Local data lives in `<repo>/data/` (git-ignored), where `env.py` looks for it.

## Repo and workflow (reuse from HW3)

- **HW4 repo is made from the course template** (`anna-kryvulia/ucu-ai-hw-math-llm`, GitHub Pages renders
  `report.md`). Template rule: only `report.md` and `images/` may change among the template files; any change to
  `index.html`, `assets/`, `.github/` annuls the grade. Do not touch those, `.nojekyll`, or the template
  `README.md`; the project description (final submissions, diagram, results, setup, notebook order) goes into
  `WORKFLOW.md` and the report instead of `README.md`. Adding new folders (code, notebooks) is fine.
- GitHub Pages uploads the whole repo, so keep big files out of git.

- Same layout as HW3: numbered notebooks (`notebooks/01_eda.ipynb`, ...), one YAML config per run in
  `configs/experiments/` (`base:` inherits another config), shared helpers in `src/hwkit/` (`env`, `config`,
  `tracker` with crash-safe stages, `download`, `submission`, `split`), scripts `status.py`, `collect_results.py`,
  `clean_notebook.py`. Small results go to `results/` (committed); `data/` and `outputs/` stay local.
- Kaggle notebooks: push the repo first (the first cell clones it and installs `requirements.txt`).
  1. *New Notebook* from the competition page (the data is attached), *File → Import Notebook*, turn on the GPU and
     Internet.
  2. To continue from an earlier run: *Add Input → Your Work →* its saved version.
  3. *Save Version → Save & Run All*.
  4. Download and collect the outputs:

     ```bash
     kaggle kernels output <user>/<kernel> -p ~/Downloads/kaggle-run --file-pattern "^outputs/"
     ```

     ```bash
     rsync -a ~/Downloads/kaggle-run/outputs/runs/ outputs/runs/
     ```

     ```bash
     PYTHONPATH=src python3 scripts/collect_results.py --src ~/Downloads/kaggle-run/outputs
     ```

- At the end write the project description (in HW4 not in `README.md`, see above): final submissions, a diagram of the final model, a results table (validation /
  public / private), setup, notebook order (where it runs, time, inputs, outputs), Kaggle steps, repo layout, and
  external code, models and ideas with citations.

## Lessons from HW3 (AI-generated text detection, text classification)

- **Validation like the test set paid off.** No group column: groups were rebuilt by TF-IDF cosine links
  (thresholds set so that errors add extra links rather than miss real ones) and connected components; 10
  stratified group folds, fold 0 = validation; test-like domain weights. Validation matched both the public and the
  private score within 0.006 for all 7 submissions, in the same order.
- **Save predictions on val and test for every run, at the finest level** (per chunk, per token), not only
  summaries. New features were then computed on the Mac in minutes instead of new GPU runs.
- **Stacking:** base models trained on folds 1–9; the stacker trained on their predictions for fold 0, scored
  out-of-fold with group folds inside fold 0, then refit on all of fold 0 for test. A gradient-boosting stacker with
  the domain beat a linear one.
- **Match the model to where the signal is.** The hard class (fusion) was local: the gains came from reading every
  chunk (+0.04), max/min over chunks instead of the mean, a token-level tagger, and short windows and sentence
  features.
- **More training data for the encoder** gave the largest single gain (40k → 245k texts: +0.038).
- **Check an idea cheaply before spending GPU time** (pairs in test: 49% in validation, 0.7% in test, so dropped).
- **Know the noise level:** random features moved the score by up to 0.0008, the public LB by about ±0.002; smaller
  gains are noise.
- **Final selection:** the best model on validation plus a simpler fallback without tuning.
- Failed attempts (class weights, seams, domain indicators in TF-IDF) were kept and reported: they count.
- Compute: about 12 GPU hours on a Kaggle T4 and 2.5 hours on the Mac in total.

## Lessons from HW2 (object detection)

- **Validation must look like the test set.** In HW2 the val frames had much larger resolutions than test, and
  plain val mAP was misleading; a "test-like" val subset fixed that.
- **Avoid leakage in the split.** Data that shares a source (same document, author, prompt, video) must not be
  split between train and val.
- **Do not tune on the public leaderboard.** It is a small part of the test set; the grade uses the private part.
  Choose settings on validation, and pick the final submissions on Kaggle.
- One change per experiment against a baseline, so each effect is measured on its own.
- pandas pitfall: `df.clip` is a DataFrame method, not a column; use `df["clip"]` style for columns whose names
  clash with methods.
- Kaggle: "Copy & Edit" to make your own copy; "Save Version" to keep outputs; attach a saved version's output as an
  input of the next session to continue training.
