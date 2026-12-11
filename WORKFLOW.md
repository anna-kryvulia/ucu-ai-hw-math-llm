# HW4 workflow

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
