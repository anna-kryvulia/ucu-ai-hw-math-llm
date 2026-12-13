# HW4: Ukrainian school math with small LLMs

Kaggle competition [Ukrainian School Math with Small LLMs](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026)
(UCU AI 2026, homework 4): a 4B language model solves grade-5 math word problems in Ukrainian; the metric is the
accuracy of the exact canonical answer. The report is [`report.md`](report.md) (published by GitHub Pages).

## Final model and submissions

The final model is MamayLM-Gemma-3-4B-IT with a LoRA adapter trained on verified solutions of the teacher
Qwen3-8B (distillation). Adapter and model card:
[huggingface.co/kryvulia/MamayLM-4B-uk-math-lora](https://huggingface.co/kryvulia/MamayLM-4B-uk-math-lora).
Each test problem gets 4 sampled step-by-step solutions and 4 sampled Python programs; the programs are run,
every answer is put into the canonical format, and the most frequent answer is submitted.

```mermaid
flowchart LR
    T["train.csv folds 1-3<br/>1,144 problems"] --> Q["Qwen3-8B teacher<br/>4 solutions per problem<br/>CoT and Python"]
    Q --> V["keep a solution only if its<br/>answer equals the known one<br/>(programs are run)"]
    V --> S["2,029 shortest correct<br/>solutions"]
    S --> L["LoRA SFT of MamayLM<br/>r 16, 1 epoch, 49 min"]
    L --> M["fine-tuned MamayLM"]
    P["test problem"] --> M
    M --> C["4 CoT samples<br/>answer from the last line"]
    M --> R["4 Python samples<br/>run, printed answer"]
    C --> N["canonical format<br/>(1220, 3.5, 9/10)"]
    R --> N
    N --> W["majority vote"] --> A["answer"]
```

Submissions (validation = fold 0 of `results/split.csv`, 382 problems; public = 30% of test, private = 70%):

| file | model and strategy | validation | public | private |
|---|---|---|---|---|
| [`sft_mamay_sc_mix_n4.csv`](submissions/sft_mamay_sc_mix_n4.csv) | fine-tuned MamayLM, zero-shot prompts, vote over 4 CoT + 4 program samples | 0.990 | 0.983 | 0.975 |
| [`prompt_mamay_sc_mix.csv`](submissions/prompt_mamay_sc_mix.csv) | base MamayLM, 3 few-shot examples, vote over 8 CoT + 8 program samples | 0.958 | 0.958 | 0.963 |

The first is the best model on validation; the second is the fallback without fine-tuning.

## Results on validation

Accuracy on fold 0 (382 problems; one standard error is about 0.010 at 0.96 and 0.005 at 0.99). All numbers are
in [`results/experiments.csv`](results/experiments.csv).

| strategy | Gemma-3-4B | MamayLM-4B | MamayLM + LoRA |
|---|---|---|---|
| direct (answer only) | 0.681 | 0.715 | |
| tool (Python program, we run it) | 0.780 | 0.738 | 0.856 |
| cot (step by step) | 0.846 | 0.861 | 0.966 |
| few-shot tool (3 solved problems of the same skill) | 0.924 | 0.893 | |
| few-shot cot | 0.927 | 0.903 | |
| self-consistency, few-shot tool (8 samples) | 0.927 | 0.911 | |
| self-consistency, few-shot cot (8 samples) | 0.937 | 0.940 | |
| self-consistency, mix (8 cot + 8 tool) | 0.955 | 0.958 | |
| self-consistency, cot (4 / 8 samples) | | | 0.974 / 0.971 |
| self-consistency, tool (4 / 8 samples) | | | 0.872 / 0.877 |
| self-consistency, mix (4 + 4 / 8 + 8 samples) | | | **0.990** / 0.992 |

The teacher Qwen3-8B (thinking off, greedy, same zero-shot prompts) scored 0.984 with cot and 0.728 with tool;
it is used only to write training solutions, never to answer test problems.

### Bonus: own synthetic problems (notebook 04)

1,200 generated problems (80 for each of the 15 skills with at most 3 statement templates in train), exact answers
by our own code (checked to reproduce 100% of the train answers of these skills), solved by the teacher and
verified like the train data: 2,018 more training solutions. The LoRA was retrained on the 03 data plus these, with
nothing else changed (one change), and compared with 03 on the same validation problems:

| strategy | 03 (train.csv only) | 04 (plus synthetic) | difference |
|---|---|---|---|
| cot | 0.966 | 0.979 | +0.013 |
| tool | 0.856 | 0.885 | +0.029 |
| self-consistency, cot (4 / 8 samples) | 0.974 / 0.971 | 0.979 / 0.982 | +0.005 / +0.010 |
| self-consistency, tool (4 / 8 samples) | 0.872 / 0.877 | 0.893 / 0.898 | +0.021 / +0.021 |
| self-consistency, mix (4 + 4 / 8 + 8 samples) | 0.990 / 0.992 | 0.987 / 0.987 | -0.003 / -0.005 |

Per problem on the 209 validation problems of the generated skills: greedy tool answers fixed 13, broken 2 (sign
test p = 0.007); greedy cot fixed 8, broken 4. Single answers improved, the vote did not (1 to 2 problems, within
noise), so the final model stays the 03 one and the 04 model was not run on test. N-ROUND got worse with cot
(1.00 to 0.87): the teacher solved its synthetic problems least often (cot 0.80, tool 0.01), so it got only 81
examples. Figures: [`images/synth_loss.png`](images/synth_loss.png),
[`images/synth_per_skill.png`](images/synth_per_skill.png).

## Notebooks

Run them in this order. Each notebook ends with its generation time and the list of warnings (empty).

| notebook | where | time | inputs | outputs |
|---|---|---|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Mac (CPU) | 1 min | competition data | `results/split.csv` (4 folds stratified by skill, fold 0 = validation), `images/eda_skills.png` |
| [`02_prompting.ipynb`](notebooks/02_prompting.ipynb) | Kaggle, GPU T4 x2 | 8.3 h of generation, 5.6 h of it the test run | data, split | validation accuracy of 8 strategies x 2 models, per-skill tables and error analysis, `prompt_mamay_sc_mix.csv` |
| [`03_finetune.ipynb`](notebooks/03_finetune.ipynb) | Kaggle, GPU T4 x2 | 2.9 h (teacher 23 min, training 49 min, validation 23 min, test 87 min) | data, split | teacher solutions, LoRA adapter with model card, validation of the fine-tuned model, `sft_mamay_sc_mix_n4.csv` |
| [`04_synthetic.ipynb`](notebooks/04_synthetic.ipynb) (bonus) | Kaggle, GPU T4 x2 | 2.8 h (teacher 22 min, training 1.9 h, validation 24 min) | data, split, `results/runs/sft_mamay/train_solutions.csv` | 1,200 own synthetic problems (15 skills), verified teacher solutions, LoRA trained on 03 data plus them, validation compared with 03 per problem |

The zero-shot stage of `02` was generated in an earlier run with the transformers engine (Gemma 42 min, MamayLM
29 min) and restored from its output; all other stages use vLLM.

### Running on Kaggle

1. Push the repo to GitHub (the first cell clones it and installs `requirements.txt`).
2. *New Notebook* on the competition page (the data is attached), *File, Import Notebook*, choose the notebook.
3. Settings: accelerator *GPU T4 x2*, *Internet on*. Optional secret `HF_TOKEN` (needed for the gated
   `google/gemma-3-4b-it` in `02`).
4. To continue an interrupted run: *Add Input, Your Work*, choose the saved version; finished stages are restored.
5. *Save Version, Save & Run All*. Then download and collect the outputs on the Mac:

```bash
kaggle kernels output <user>/<kernel> -p ~/Downloads/kaggle-run --file-pattern "^outputs/(experiments\.csv|submissions/|figures/|runs/[^/]+/(config\.yaml|stages\.json|metrics\.json|predictions/|history\.jsonl|train_stats\.json|synthetic_[a-z]+\.csv|adapter/))"
```

```bash
PYTHONPATH=src python3 scripts/collect_results.py --src ~/Downloads/kaggle-run/outputs
```

### Engine notes (Kaggle T4)

- The T4 has no bfloat16 and Gemma 3 overflows in float16, so the models run in float32 with vLLM 0.34 split over
  both GPUs (tensor parallel). vLLM is installed into its own virtual environment (`llm.install_vllm`).
- vLLM's Triton attention kernel needs 80 KB of shared memory per block in float32 with Gemma's head size 256; a T4
  has 64 KB. `llm.patch_vllm_tile_size` changes the tile size to 16 tokens for float32 in the installed copy.
- Memory per T4: 8.6 GB weights, so at most 64 sequences and 2,048 tokens per engine step, to leave room for the KV
  cache.
- Training: the frozen base model in float32 spread over both GPUs, own training loop with PEFT LoRA
  (`hwkit/sft_worker.py`); the merged model is saved in float16 only for vLLM, which runs it in float32.

## Rules followed

- Test answers come only from MamayLM (base or fine-tuned). Qwen3-8B only wrote training solutions for folds 1-3.
- Answers are computed by the model: either in its text or by running the program it wrote (tool use).
  `answers.canonical` only changes the format of the model's number (decimal or fraction, lowest terms).
- No proprietary LLMs for data, no external copies of the problems, no test rows for training or tuning. All
  choices were made on fold 0.

## External code, models and ideas

- Models: [Gemma 3](https://huggingface.co/google/gemma-3-4b-it) (Google, Gemma Team 2025, arXiv:2503.19786);
  [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) (INSAIT);
  [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Qwen Team 2025, arXiv:2505.09388), teacher only.
- Libraries: [vLLM](https://github.com/vllm-project/vllm) (Kwon et al. 2023, PagedAttention, arXiv:2309.06180);
  Hugging Face [transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft);
  PyTorch; pandas, matplotlib, scikit-learn.
- Ideas: chain-of-thought prompting (Wei et al. 2022, arXiv:2201.11903); self-consistency, majority vote over
  sampled solutions (Wang et al. 2022, arXiv:2203.11171); program-aided solving, the model writes code that we run
  (Gao et al. 2022, PAL, arXiv:2211.10435); LoRA (Hu et al. 2021, arXiv:2106.09685); fine-tuning a student on a
  teacher's solutions that are checked against the known answer (rejection sampling, as in STaR, Zelikman et al.
  2022, arXiv:2203.14465).
- The repo layout and helpers (`env`, `config`, `tracker`, `download`, `submission`) come from earlier homeworks
  of this course. The code was written with the help of an AI assistant (Claude).

# Workflow details

## Layout

```
report.md       the report; published as a website by GitHub Pages (template from the course)
index.html, assets/, .github/, .nojekyll, README.md
                course template files: never change them (any change annuls the grade)
images/         figures for the report
notebooks/      one notebook per task, numbered 01_, 02_, ... (copy _template.ipynb)
configs/        experiments/<run_id>.yaml, one config per experiment (`base:` inherits another config)
src/hwkit/      helpers shared by all notebooks
  env.py          detects Mac / Colab / Kaggle, sets data + output folders, seed, warning log
  config.py       YAML configs with `base:` inheritance
  tracker.py      runs: stages done, history, metrics, experiments.csv (crash-safe)
  download.py     gets the competition data (Kaggle API) on Colab or the Mac
  answers.py      canonical answer format (1220, 17.7, 9/10); reads the answer out of a model output
  llm.py          prompts per strategy, generation in a worker process, running the model's programs, voting
  vllm_worker.py  the generation process: vLLM (float32 on 2 x T4), transformers fallback, dummy for tests
  sft.py          LoRA fine-tuning in a worker process; rebuilds the merged model from the adapter
  sft_worker.py   the training process: LoRA on the frozen float32 model over 2 x T4, merge for vLLM
  synth.py        own synthetic problems with exact answers (notebook 04, training data only)
  split.py        load_split(): fixed validation split (fold 0); scores(): accuracy, per skill
  submission.py   writes and checks the Kaggle submission CSV
scripts/        status, collect_results, clean_notebook
results/        small files committed to git: experiments.csv, runs/<id>/ metrics, split.csv
submissions/    submitted CSVs
data/, outputs/ local only, git-ignored
```

## Where things run

- **Mac:** EDA, results, report. Data goes to `data/` (git-ignored).
- **Kaggle / Colab:** model inference and fine-tuning (T4 GPU). Push to GitHub first: the setup cell of each
  notebook clones the repo and installs `requirements.txt`.
  - Kaggle: create the notebook from the competition page (the data is attached), turn on Internet and
    the GPU. Outputs go to `/kaggle/working/outputs`. To keep them, *Save Version*, then attach that
    version's output to the next session: finished runs are restored automatically.
  - Colab: put `KAGGLE_API_TOKEN` in Colab Secrets; the data is downloaded once and cached on Google
    Drive (`MyDrive/ucu-hw4/`), and outputs are saved on Drive.

## Generation

`llm.generate()` writes the requests to `outputs/runs/gen_<model>/gen/<stage>/requests.jsonl`, starts
`hwkit.vllm_worker` in its own process (the engine log goes to `worker.log` there, not to the notebook) and reads
`outputs.jsonl`. A stage that is already on disk is loaded instead of generated again. On Kaggle vLLM is installed
into its own virtual environment (`llm.install_vllm`), so its torch build does not replace the notebook's.
To test a notebook's pipeline on the Mac without a GPU:

```bash
HWKIT_ENGINE=dummy python3 -m jupyter nbconvert --to notebook --execute notebooks/02_prompting.ipynb --output-dir /tmp
```

## Fine-tuning

`03_finetune.ipynb`: the teacher (Qwen3-8B, float16, thinking off) solves folds 1-3; solutions whose answer equals
the known one are kept (`runs/sft_mamay/train.jsonl`); `sft.train_lora()` trains the LoRA adapter in
`hwkit.sft_worker` (log in `runs/sft_mamay/train.log`) and saves the adapter in `runs/sft_mamay/adapter/` (with
the model card `README.md`) and the merged model in the cache folder for vLLM. Test the training code on the Mac
with a tiny random model:

```bash
HWKIT_DEVICE_MAP=cpu PYTHONPATH=src python3 -m hwkit.sft_worker --model yujiepan/gemma-3-tiny-random --data <train.jsonl> --out /tmp/sft --merged /tmp/sft_merged --config '<json of the sft: section>'
```

## Runs

Each run lives in `outputs/runs/<run_id>/` with `config.yaml`, `stages.json`, `history.csv`,
`metrics.json`, `checkpoints/` and `predictions/`. Guard each step:

```python
run = Run("cot_mamay", cfg, P)
if not run.is_done("generate_val"):
    ...                                   # generate, save run.pred_path("val") with the full outputs
    run.mark_done("generate_val")
if not run.is_done("eval_val"):
    run.log_metrics("val", scores(val, preds))
    run.mark_done("eval_val")
```

Re-running a notebook then skips finished work. `status(P)` shows what is done.

Save the full model output for every val and test row, not only the parsed answer: new answer parsing,
voting and error analysis can then be done on the Mac without new GPU runs.

## Results into the repo

```bash
PYTHONPATH=src python3 scripts/collect_results.py --src "<Kaggle or Drive outputs folder>"
```

Copies metrics, histories and configs (not checkpoints or predictions) into `results/`, and figures into `images/`.

```bash
python3 scripts/clean_notebook.py notebooks/02_something.ipynb
```

Removes Kaggle's progress-bar widgets, which GitHub cannot render.
