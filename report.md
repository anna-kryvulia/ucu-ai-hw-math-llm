---
title: Homework 4
author: Anna Kryvulia
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

A small open language model that solves grade-5 math word problems in Ukrainian. Train has 1,526 problems and test has 3,561, in 29 skills. The metric is exact-match accuracy after the answer is put into the canonical format (`1220`, `3.5`, `9/10`). By the rules, test answers can come only from Gemma-3-4B or MamayLM-4B, and Qwen3-8B can be used only as a teacher

Link to HF:
https://huggingface.co/kryvulia/MamayLM-4B-uk-math-lora

## Method

### EDA

1) Unlike previous homeworks, there is no imbalance between sets: all skill types have the same share in train and test

2) Most of the answers are integers (1,366). Decimals are rare (136) and only few answers are fractions (24)
Decimals and fractions appear only in the decimal and fraction skill types, which is expected

<img src="images/eda_skills.png" alt="Test problems by skill and answer format" width="500">

3) Statements are made from templates, they share the same text and only differ by numbers. Word problems ("Текстові задачі") have the most templates

### Validation

Train was split into 4 folds stratified by skill. Fold 0 (382 problems) is the validation set, folds 1-3 (1,144 problems) were used for few-shot examples and for training. Standard error is about 0.010 at accuracy 0.96, so differences below 1-2 points can be noise. All choices were made on validation, never on test

### Answer normalization

The model's number is put into the canonical format (no spaces, dot instead of comma, reduced fractions). A non-integer answer is written as a decimal if the statement has a decimal number, and as a fraction a/b otherwise. This rule holds for all 160 non-integer answers in train. The code only changes the format, the number itself always comes from the model

### Prompting

Both models were used: Gemma-3-4B-it and MamayLM-Gemma-3-4B. Models ran on the same validation data

Such strategies were tested:
| strategy | what the model sees and does |
|---|---|
| `direct` | answer only, no reasoning |
| `cot` | chain-of-thought: writes the steps, then `Відповідь: <число>` |
| `tool` | writes a Python program that prints the answer; I run it (tool use) |
| `fewshot_cot`, `fewshot_tool` | the same, after 3 solved problems of the same skill (the model's own correct solutions of folds 1-3 problems) |
| `sc_fewshot_cot`, `sc_fewshot_tool` | self-consistency: 8 sampled few-shot solutions, majority vote |
| `sc_mix` | majority vote over the 16 samples of both |

For error analysis wrong answers were classified into: no answer, correct number in another format, one of the typical_errors of the problem, or other. Also accuracy was measured for different skills separately

### Fine-tuning

For fine-tuning I have chosen distillation from Qwen3-8B into MamayLM, because it has higher zero-shot `cot` accuracy than Gemma (0.861 vs 0.846) and is adapted to Ukrainian

Problems of folds 1 to 3 were solved using Qwen3-8B in 2 formats: CoT and Python program. Only correct answers (based on program execution) and shortest ones among them were kept

Then MamayLM was trained on these solutions with LoRA SFT, where the loss is counted only on solution tokens. Settings: r - 16, alpha - 32, learning rate - 2e-4, 1 epoch, 16 problems per step, 5% warm-up. Training ran in float32 on two T4 GPUs (T4 has no bfloat16, and Gemma 3 overflows in float16). After training LoRA was merged into the model weights and saved in float16 for vLLM

The fine-tuned model was evaluated on the same validation with zero-shot prompts: greedy `cot` and `tool`, and majority vote over 4 or 8 samples of each format. On test I used 4 samples per format because of time

### Synthetic data (bonus)

For 15 skills with at most 3 sentence templates in train I generated new problems with my own code. It takes a template from train and puts in random numbers from the same ranges. Answers are computed exactly in Python, and the same function gave 100% correct answers on all train problems of these skills. It is used only for training problems, never on test

The teacher solved 1,200 new problems and only correct solutions were kept. MamayLM was trained again with only the data changed (2,029 + 2,018 examples), so the difference shows the effect of synthetic data

## Results

### Prompting

| strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| `direct` | 0.681 | 0.715 |
| `cot` | 0.846 | 0.861 |
| `tool` | 0.780 | 0.738 |
| `fewshot_cot` | 0.927 | 0.903 |
| `fewshot_tool` | 0.924 | 0.893 |
| `sc_fewshot_cot` | 0.937 | 0.940 |
| `sc_fewshot_tool` | 0.927 | 0.911 |
| `sc_mix` | 0.955 | **0.958** |

Few-shot examples gave the biggest gain for both models. With `sc_mix` the models are almost the same (0.955 vs 0.958, less than one standard error), and both are much higher than the organizers' reference (MamayLM, CoT, greedy: 0.843). But self-consistency is expensive: `sc_mix` on test needed 57k solutions and 337 minutes.

Error analysis for `sc_mix` (382 problems):

| | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| correct | 365 | 366 |
| one of the problem's `typical_errors` | 1 | 4 |
| other wrong answer | 16 | 12 |
| no answer or wrong format | 0 | 0 |

No error comes from the answer format, so the normalization works. Only 5 errors are typical student errors from the list (MamayLM: `forget_carry` 2, `cut_off` 1, `rule_for_three` 1)

| errors by skill (`sc_mix`) | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| N-GCD | 2 | 7 |
| F-MIXED | 4 | 0 |
| F-REDUCE | 3 | 2 |
| N-ROUND | 2 | 2 |
| U-MASS | 2 | 2 |
| other skills | 4 | 3 |

MamayLM fails most in N-GCD: it takes the highest power of a prime factor, like for LCM (0.46 with zero-shot `cot`). Gemma has most errors in F-MIXED

### Fine-tuning

| teacher format | folds 1-3 | validation | at least 1 of 4 correct | examples kept |
|---|---|---|---|---|
| CoT | 0.980 | 0.984 | 0.997 | 1,140 |
| program | 0.726 | 0.728 | 0.777 | 889 |

Qwen3 writes bad programs for some skills (N-GCD 3%, N-LCM 0%, G-AREA 0%, N-ROUND 2% correct), so for them the student got only CoT examples. Training: 2,029 examples, 127 steps, 29.8M LoRA parameters, 49 minutes

| MamayLM on validation | before (zero-shot) | after fine-tuning |
|---|---|---|
| `cot` | 0.861 | 0.966 |
| `tool` | 0.738 | 0.856 |
| vote, 4 CoT | | 0.974 |
| vote, 4 CoT + 4 programs | | **0.990** |
| vote, 8 CoT + 8 programs | | 0.992 |
| best prompting (`sc_mix`, 16 samples) | 0.958 | |

One greedy CoT solution after fine-tuning is already better than the best prompting with 16 samples. The biggest gain is N-GCD: 0.46 to 1.00. With 8 + 8 samples only 3 errors are left: 2 in F-REDUCE and 1 in N-ADD-MULTI (886 + 815 = 1601, a lost carry)

### Synthetic data

| strategy | without synthetic | with synthetic | difference |
|---|---|---|---|
| `cot` | 0.966 | 0.979 | +0.013 |
| `tool` | 0.856 | 0.885 | +0.029 |
| vote, 4 + 4 | 0.990 | 0.987 | -0.003 |
| vote, 8 + 8 | 0.992 | 0.987 | -0.005 |

On 209 validation problems of the 15 skills `tool` fixed 13 problems and broke 2 (sign test p = 0.007, so the effect is real). `cot` fixed 8 and broke 4 (p = 0.39, can be chance). Voting did not improve, because the model already had only 3-4 errors and 1-2 problems is less than one standard error

What did not work: N-ROUND fell from 1.00 to 0.87. The teacher solved synthetic rounding problems worst (CoT 0.80, program 0.01), so it got only 81 examples, and the model now confuses the digit place (99432 to thousands gives 99400)

### Leaderboard

| submission | validation | public | private |
|---|---|---|---|
| MamayLM + LoRA, vote 4 CoT + 4 programs (`sft_mamay_sc_mix_n4.csv`) | 0.990 | 0.983 | **0.975** |
| MamayLM, few-shot, vote 8 + 8 (`prompt_mamay_sc_mix.csv`) | 0.958 | 0.958 | 0.963 |

The order of models is the same on validation, public and private, so choosing on validation worked. The fine-tuned model has 0.978 on the whole test and 0.990 on validation, which is about 2.4 standard errors. Part of it is chance (only 4 errors on validation), part is choosing the best of several strategies on the same validation

## Final model and how to run
 
The final model is MamayLM with the LoRA adapter (link above):
 
1) Qwen3-8B solves folds 1-3 (CoT and programs), only correct solutions are kept
2) MamayLM is trained on them with LoRA SFT
3) For each test problem it writes 4 CoT solutions and 4 programs, the programs are run
4) The most frequent canonical answer is submitted
 
| notebook | where | time |
|---|---|---|
| `01_eda.ipynb` | Mac (CPU) | 1 min |
| `02_prompting.ipynb` | Kaggle, GPU T4 x2, Internet on | 8.3 h (5.6 h of it the test run) |
| `03_finetune.ipynb` (final model) | Kaggle, GPU T4 x2, Internet on | 2.9 h |
| `04_synthetic.ipynb` (bonus) | Kaggle, GPU T4 x2, Internet on | 2.8 h |
 
The full instructions are in [WORKFLOW.md](WORKFLOW.md)
## Conclusion

Prompting gave 0.958, but only with 16 solutions per problem. Distillation from Qwen3-8B worked much better: one greedy solution gives 0.966, and a vote over 4 CoT solutions and 4 programs gives 0.975 on private

Synthetic data helped single answers (`tool` +0.029), but not voting, and N-ROUND got worse. So the final model is the one without synthetic data
