# Skill-MoE reliability: how stable are skill profiles and routing decisions?

Course project for INFO 762 (Biomedical NLP and LLMs). It studies the reliability of
the skill profiles used by
[Skill-Based Mixture-of-Experts (Skill-MoE)](https://arxiv.org/abs/2503.05641),
which routes each question to 3 expert LLMs chosen from a pool according to
per-skill scores estimated on a small validation set.

**Question.** Skill-MoE builds its profiles from 504 (MedMCQA) and 350 (MMLU-Pro)
validation questions. If the validation set were slightly different, would the same
experts be chosen, and would accuracy change?

**What this repository does**

1. Rebuilds the skill profiles for MedMCQA and MMLU-Pro with 14 open models.
2. Resamples the validation set 100 times (bootstrap) and measures how much the
   skill rankings and the selected experts change.
3. Compares three per-skill scores: the paper's correct-minus-incorrect count,
   normalized skill accuracy, and Beta-binomial smoothing towards each model's
   overall accuracy.
4. Rebuilds profiles from 25, 50, 75 and 100% of the validation set.
5. Compares skill routing with fixed top-3 models, the best single model and
   random selection on 1,000 test questions per dataset.

Keywords, the keyword mapping and the model answers are generated once and held
fixed, and the router is deterministic, so the only thing that varies between
conditions is the skill profile.

![Overview of the reliability study](figures/flow_diagram.png)

*Overview (schematic; the cells, bars and dots are illustrative, not real data).
(a) Keywords, the keyword mapping and all model answers are generated once and
frozen. (b) For each resample of the validation set, the skill profile is
rebuilt, scored with one of three variants, and used by a deterministic router
to select three experts per test question. Most skills are supported by a single
validation question, and some are unseen in a given resample (hatched columns).
For an unseen skill, the normalized and Beta-binomial scores fall back to the
model's global accuracy; the original score contributes 0. (c) Each condition is
evaluated for routing stability and majority-vote accuracy. A vector version is
in `figures/flow_diagram.pdf`.*

## Contents

- [Two ways to reproduce](#two-ways-to-reproduce)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Hugging Face access (no credentials are stored here)](#hugging-face-access-no-credentials-are-stored-here)
- [Path A: reproduce the analysis from the saved outputs](#path-a-reproduce-the-analysis-from-the-saved-outputs)
- [Path B: reproduce everything from scratch](#path-b-reproduce-everything-from-scratch)
- [What the analysis computes](#what-the-analysis-computes)
- [Main results](#main-results)
- [Differences from the original Skill-MoE pipeline](#differences-from-the-original-skill-moe-pipeline)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Acknowledgements and licences](#acknowledgements-and-licences)

## Two ways to reproduce

| | Path A: analysis only | Path B: from scratch |
|---|---|---|
| What runs | Step 5 on the saved model outputs in `outputs/` | Steps 1 to 5, including all 14 models |
| Hardware | Any CPU | NVIDIA GPU(s); tested on 48 GB cards (the largest models have 9B parameters) |
| Time | About 1 minute | About 1.5 hours on 2 x RTX 6000 Ada (48 GB), plus model downloads |
| Disk | Under 100 MB | About 275 GB for model weights |
| Accounts | None | Hugging Face account with access to 3 gated models |
| Result | Exactly the numbers in `results/` | Close to them, not identical (see the note in Path B) |

Path A is enough to check every table and figure. Path B regenerates the keywords
and model answers.

## Repository layout

```
.
├── common.py                 shared settings: model list, prompts, answer parsing, paths
├── 01_prepare_data.py        step 1: copy validation sets, sample 1,000 test questions
├── 02_annotate_keywords.py   step 2: keyword (skill) annotation with Qwen2.5-7B-Instruct
├── 03_run_model.py           step 3: one model answers the validation and test questions
├── run_all_models.sh         step 3 for all 14 models, one queue per GPU
├── 04_map_keywords.py        step 4: map test keywords to validation skills (Sentence-BERT)
├── 05_analysis.py            step 5: bootstrap, validation-size and baseline experiments
├── requirements.txt
├── CITATION.cff
├── figures/                  overview flow diagram (PNG, PDF)
├── data/                     question files from the original Skill-MoE repository
├── outputs/                  saved outputs of steps 1 to 4 (inputs of step 5)
│   └── {MedMCQA,MMLU_Pro}/
│       ├── val.json, test.json
│       ├── val_keywords.json, test_keywords.json
│       ├── vocab.json, test_keywords_mapped.json
│       └── val_preds/, test_preds/    one {Model}.json per model
└── results/                  saved outputs of step 5 (tables and figures)
    └── {MedMCQA,MMLU_Pro}/
```

## Installation

Tested with Python 3.10 on Linux, CUDA GPUs, vLLM 0.7.1, PyTorch 2.5.1 and
transformers 4.49.0.

```bash
git clone https://github.com/Shehan-Irteza-Pranto/Skill-MoE-reliability.git
cd Skill-MoE-reliability

conda create -n skillmoe python=3.10 -y
conda activate skillmoe
```

For Path A only (CPU, small install):

```bash
pip install numpy pandas matplotlib
```

For Path B (GPU, installs vLLM and PyTorch):

```bash
pip install -r requirements.txt
```

## Hugging Face access (no credentials are stored here)

This repository contains no tokens, API keys or passwords, and none should be
committed to it. Path A needs no account. For Path B, use your own Hugging Face
account:

1. **Create an account** at <https://huggingface.co/join>.
2. **Request access to the three gated models** while logged in. Open each page and
   accept its terms:

   | Model | Approval |
   |---|---|
   | <https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct> | manual review by Meta; request this first, it can take from minutes to a day |
   | <https://huggingface.co/google/gemma-2-9b-it> | after accepting Google's terms |
   | <https://huggingface.co/ContactDoctor/Bio-Medical-Llama-3-8B> | automatic after submitting the form |

   The other 11 models are open and need no approval.
3. **Create an access token** at <https://huggingface.co/settings/tokens>:
   "Create new token", type **Read**. Copy it once; treat it like a password.
4. **Install the Hugging Face command-line tool** (`hf`) in the `skillmoe`
   environment:

   ```bash
   pip install -U "huggingface_hub<1.0"
   ```

   The `<1.0` bound keeps it compatible with the pinned transformers version.
5. **Give the token to this machine** in one of two ways:

   ```bash
   hf auth login          # paste the token when asked; it is saved in ~/.cache/huggingface/token
   ```

   or, for the current shell only:

   ```bash
   export HF_TOKEN=<your token>
   ```

6. **Check it worked:**

   ```bash
   hf auth whoami
   ```

Keep the token out of the repository: do not paste it into any script, notebook or
`.env` file that is tracked by git. `.gitignore` already excludes `.env` files and
token files as a safeguard.

Model weights are downloaded automatically on first use into the standard Hugging
Face cache (`~/.cache/huggingface`). To put them on a larger disk:

```bash
export SKILLMOE_MODEL_DIR=/path/with/275GB/free
```

## Path A: reproduce the analysis from the saved outputs

```bash
python 05_analysis.py
```

This reads `outputs/`, prints every table, and rewrites `results/{task}/*.csv` and
`*.png`. All random seeds are fixed, so the CSV files come out identical to the ones
in this repository; `git status` should show no changed CSV files afterwards.

To write somewhere else and leave `results/` untouched:

```bash
SKILLMOE_RES_DIR=results_check python 05_analysis.py
```

Options (`python 05_analysis.py --help`): number of bootstrap resamples, number of
experts `k`, prior strength `kappa`, validation fractions, and seed.

**Running the tests.** `python tests/test_analysis.py` (or `python -m pytest tests`
if pytest is installed) checks the three scoring formulas on a hand-worked example,
the unseen-skill fallback, and that routing returns the same experts every time. It
takes a few seconds and needs no saved outputs.

## Path B: reproduce everything from scratch

Write to a new output folder so the saved outputs stay available for comparison.
Set these in every shell you use:

```bash
conda activate skillmoe
export SKILLMOE_OUT_DIR=$PWD/outputs_new
export SKILLMOE_RES_DIR=$PWD/results_new
```

| Step | Command | Needs | Time | Produces |
|---|---|---|---|---|
| 1 | `python 01_prepare_data.py` | CPU | seconds | `val.json`, `test.json` (1,000 sampled test questions) |
| smoke test | `CUDA_VISIBLE_DEVICES=0 python 03_run_model.py --agent Phi --limit 20` | 1 GPU | a few minutes | `_smoke/` only; checks the install and downloads |
| 2 | `CUDA_VISIBLE_DEVICES=0 python 02_annotate_keywords.py` | 1 GPU | a few minutes | `val_keywords.json`, `test_keywords.json` |
| 3 | `nohup bash run_all_models.sh > logs_run.txt 2>&1 &` | all GPUs | about 1.5 h on 2 GPUs | `{val,test}_preds/{Model}.json` |
| 4 | `python 04_map_keywords.py` | CPU | about a minute | `vocab.json`, `test_keywords_mapped.json` |
| 5 | `python 05_analysis.py` | CPU | about a minute | `results_new/{task}/*.csv`, `*.png` |

Notes on step 3:

- It finds the GPUs by itself and runs one model per GPU at a time, so the same
  command works with one GPU or several. Inside a Slurm job (for example on
  Cheaha) it uses the GPUs allocated to the job (`CUDA_VISIBLE_DEVICES`); otherwise
  it uses every GPU that `nvidia-smi` lists. To choose the GPUs yourself:
  `GPUS="0 1" nohup bash run_all_models.sh > logs_run.txt 2>&1 &`.
- With one GPU the 14 models run one after another, so step 3 takes about twice as
  long as on two GPUs. With no GPU the script stops at once with `No GPU found`.
- Progress: `tail -f logs/run_all.log`. The last lines say `All queues done` and how
  many models failed. Per-model output is in `logs/<Model>.log`. The script exits
  with a non-zero status if any model failed.
- It is safe to re-run: finished models are skipped. To run one model on its own, for
  example after a licence was approved:
  `CUDA_VISIBLE_DEVICES=0 python 03_run_model.py --agent BioLlama`.
- Step 5 works with whatever models have finished (at least 4).

Other notes:

- Run step 2 only once per output folder. Keywords are sampled at temperature 0.7,
  so annotating again changes the skills. The script refuses to overwrite existing
  keyword files unless `--force` is given.
- **Path B will not reproduce `results/` digit for digit.** Step 1 is deterministic
  (the sampled test questions are identical). Steps 2 and 3 sample from the models
  at temperature 0.7 with a fixed seed, but GPU generation is not bit-reproducible
  across hardware, drivers and batch composition, so some keywords and answers will
  differ. Model accuracies should land within a few points of
  `results/{task}/val_accuracy.csv`, and the conclusions should hold.

### Adding the two excluded R1 models

The paper's pool also contains two DeepSeek-R1 distilled models, which are left out
here. To include them (not run for the saved results):

1. Add them to `AGENT_MAP` in `common.py`:

   ```python
   "QwenR1": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
   "LlamaR1": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
   ```

   Both are open models (no access request). Together they need about 31 GB of
   disk.
2. Check the answer parsing on a few questions first, because these models write a
   long reasoning trace before the answer. The script prints how many answers
   were unparsed:

   ```bash
   CUDA_VISIBLE_DEVICES=0 python 03_run_model.py --agent QwenR1 --limit 20
   ```

3. Run each model (expect 1 to 2 hours each on one 48 GB GPU):

   ```bash
   CUDA_VISIBLE_DEVICES=0 python 03_run_model.py --agent QwenR1
   CUDA_VISIBLE_DEVICES=1 python 03_run_model.py --agent LlamaR1
   ```

4. Rerun step 5 with a new results folder, so the 14-model results are kept:

   ```bash
   SKILLMOE_RES_DIR=results_16 python 05_analysis.py
   ```

Steps 1, 2 and 4 of the pipeline do not need to be repeated: the questions, keywords
and keyword mapping do not depend on the model pool. The paper's validation accuracy
for the two models can be added to `PAPER_VAL_ACC` in `common.py`; without it that
column is left empty for them.

## What the analysis computes

Held fixed in every condition: the keywords, the test-to-validation keyword
mapping, the model answers, and a deterministic router (the top 3 experts by
routing weight; ties broken by overall strength, then model order).

Scoring methods (only the per-skill score differs):

- `original`: number correct minus number incorrect on the skill, as in the paper
- `normalized`: 2 x skill accuracy - 1
- `beta_binomial`: skill accuracy shrunk towards the model's overall validation
  accuracy with prior strength `--kappa` (default 5)

A skill with no questions in a resample contributes 0 for `original` and falls back
to the model's overall accuracy for the other two.

| File in `results/{task}/` | Content |
|---|---|
| `val_accuracy.csv` | each model's validation and test accuracy next to the paper's reported validation accuracy |
| `full_data.csv` | test metrics with profiles from the full validation set, plus baselines |
| `method_agreement.csv` | how often the scoring methods select different experts |
| `bootstrap_runs.csv`, `bootstrap_summary.csv` | 100 bootstrap resamples: accuracy and stability |
| `paired_vs_original.csv` | per-resample accuracy difference from the original scoring |
| `skill_stability.csv`, `skill_stability_by_freq.csv` | ranking stability per skill and by skill frequency |
| `size_runs.csv`, `size_summary.csv` | profiles from 25/50/75/100% of the validation set (100 subsamples each) |
| `fig_skill_stability.png`, `fig_routing_accuracy.png`, `fig_validation_size.png` | figures |

Metrics:

- `majority_acc`: accuracy of the majority vote of the 3 selected experts (a
  three-way tie goes to the top-ranked expert)
- `mean_expert_acc`, `any_correct`: mean accuracy of the 3 experts; at least one of
  them correct
- `jaccard_vs_full`, `exact_match_vs_full`: overlap of the selected experts with the
  selection made from the full validation set
- `pairwise_jaccard_between_resamples`: overlap of the selected experts between two
  resamples
- `skill_tau_vs_full`: Kendall tau between a skill's model ranking and its
  full-data ranking (0 when the skill is absent from the resample)
- `missing_keyword_rate`: % of test keywords whose skill has no validation question
  in the resample
- `fallback_question_rate`: % of test questions for which every skill is missing

## Main results

14 models, 1,000 test questions per dataset, 100 bootstrap resamples.
Full tables are in `results/`.

| | MedMCQA | MMLU-Pro |
|---|---|---|
| Validation skills / skills backed by a single question | 1,191 / 900 | 1,149 / 931 |
| Test questions keeping the same 3 experts under resampling (original scoring) | 31% | 41% |
| Same, with Beta-binomial scoring | 35% | 69% |
| Majority-vote accuracy, original skill routing (bootstrap mean) | 55.7 | 57.1 |
| Majority-vote accuracy, Beta-binomial routing | 56.0 | 57.9 |
| Majority-vote accuracy, fixed top-3 models | 56.9 | 57.6 |
| Majority-vote accuracy, random 3 models (full validation set) | 50.4 | 47.6 |
| Test keywords with no skill data at 25% of the validation set | 38% | 49% |

In short: most skills rest on a single validation question, so expert selection
changes for most test questions when the validation set is resampled. Accuracy
changes little, because skill routing performs about the same as always using the
three strongest models. Shrinking skill scores towards overall model accuracy makes
routing more stable without losing accuracy.

Figures for both datasets (click a figure to enlarge it):

| | MedMCQA | MMLU-Pro |
|---|---|---|
| Skill-ranking stability by skill frequency | ![MedMCQA skill-ranking stability](results/MedMCQA/fig_skill_stability.png) | ![MMLU-Pro skill-ranking stability](results/MMLU_Pro/fig_skill_stability.png) |
| Majority-vote accuracy with 95% bootstrap intervals | ![MedMCQA routing accuracy](results/MedMCQA/fig_routing_accuracy.png) | ![MMLU-Pro routing accuracy](results/MMLU_Pro/fig_routing_accuracy.png) |

Accuracy and routing stability against validation-set size, MedMCQA then MMLU-Pro:

![MedMCQA validation-set size](results/MedMCQA/fig_validation_size.png)

![MMLU-Pro validation-set size](results/MMLU_Pro/fig_validation_size.png)

## Differences from the original Skill-MoE pipeline

- **14 models instead of 16.** The two DeepSeek-R1 distilled models are left out
  because their long reasoning traces make them slow. See
  [Adding the two excluded R1 models](#adding-the-two-excluded-r1-models).
- **No aggregator.** Routing is evaluated by majority vote of the selected experts,
  to isolate the effect of the profiles. Accuracies are therefore not comparable
  with the paper's final numbers.
- **Deterministic routing.** The original code samples experts in proportion to
  their weight; here the top 3 are taken, so repeated runs give the same selection.
- **Regenerated keywords and answers.** The authors' pre-generated outputs were not
  available, so keywords and model answers were generated with this code. Most
  models are within about 3.5 points of the paper's validation accuracy; the
  largest gaps on MedMCQA are Mistral (62.9 here, 46.4 in the paper) and InternLM
  (46.2 here, 55.6 in the paper). See `results/{task}/val_accuracy.csv`.
- **1,000 sampled test questions per dataset** (stratified by category for
  MMLU-Pro), not the full test sets.
- **QwenMath** uses `Qwen/Qwen2.5-Math-7B-Instruct`, the model listed in the paper.

## Limitations

- **The aggregator was not run.** Skill-MoE passes the experts' answers to an
  aggregator model that writes the final answer. Here the experts are combined by
  majority vote, so the results show how profile noise affects expert selection
  and the vote, not how it affects the full system's final accuracy.
- **14 of the paper's 16 models.** The two DeepSeek-R1 distilled models are
  excluded. Stability and accuracy could differ with the full pool.
- **Validation accuracy does not match the paper for every model.** On MedMCQA the
  largest gaps are Mistral (62.9 here, 46.4 in the paper), InternLM (46.2 vs 55.6)
  and QwenMath (28.2 vs 36.9); on MMLU-Pro the largest is BioLlama (31.4 vs 37.7).
  The skill profiles studied here are therefore not the paper's exact profiles.
  All models are listed in `results/{task}/val_accuracy.csv`.
- **One generation run.** Keywords and model answers were generated once. The
  bootstrap measures the effect of resampling validation questions, not the
  run-to-run variation of keyword annotation or model answers.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `403 Client Error` / `GatedRepoError` in `logs/<Model>.log` | Access to that gated model has not been granted to your account yet. Accept the terms on the model page, wait for approval, then rerun that model. |
| `401 Unauthorized` | No token found, or it is invalid. Run `hf auth login` again. |
| CUDA out of memory | Another process is using the GPU (`nvidia-smi`), or the GPU is too small for the model. Check that the job was given the GPU it is using, or choose a free one with `GPUS="0"`. |
| `tail: cannot open 'logs/run_all.log'` right after starting step 3 | The log is created a moment after launch. Run the `tail` command again. |
| Step 2 says keyword files already exist | Intended; see the note on running step 2 once. Use a new `SKILLMOE_OUT_DIR`, or `--force` to replace them. |
| Step 5 says fewer than 4 models have outputs | Step 3 has not finished enough models, or `SKILLMOE_OUT_DIR` points to a different folder than the one used in step 3. |
| Disk fills up during step 3 | Set `SKILLMOE_MODEL_DIR` to a disk with about 275 GB free and rerun; finished models are skipped. |

## Citation

If you use this repository, please cite the Skill-MoE paper that it builds on:

```bibtex
@article{chen2025skillmoe,
  title={Skill-Based Mixture-of-Experts: Adaptive Routing for Heterogeneous Reasoning via Inferred Skills},
  author={Chen, Justin Chih-Yao and Yun, Sukwon and Stengel-Eskin, Elias and Chen, Tianlong and Bansal, Mohit},
  journal={arXiv preprint arXiv:2503.05641},
  year={2025}
}
```

and the two datasets:

```bibtex
@inproceedings{pal2022medmcqa,
  title={MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering},
  author={Pal, Ankit and Umapathi, Logesh Kumar and Sankarasubbu, Malaikannan},
  booktitle={Proceedings of the Conference on Health, Inference, and Learning},
  series={Proceedings of Machine Learning Research},
  volume={174},
  pages={248--260},
  year={2022},
  publisher={PMLR}
}

@article{wang2024mmlupro,
  title={MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark},
  author={Wang, Yubo and Ma, Xueguang and Zhang, Ge and Ni, Yuansheng and Chandra, Abhranil and Guo, Shengyu and Ren, Weiming and Arulraj, Aaran and He, Xuan and Jiang, Ziyan and Li, Tianle and Ku, Max and Wang, Kai and Zhuang, Alex and Fan, Rongqi and Yue, Xiang and Chen, Wenhu},
  journal={arXiv preprint arXiv:2406.01574},
  year={2024}
}
```

To cite this repository itself, use the "Cite this repository" button on GitHub
(generated from `CITATION.cff`), or:

```bibtex
@misc{skillmoe_reliability2026,
  title={Skill-MoE reliability: stability of skill profiles and routing decisions},
  author={Pranto, Shehan Irteza},
  year={2026},
  howpublished={\url{https://github.com/Shehan-Irteza-Pranto/Skill-MoE-reliability}},
  note={INFO 762 course project}
}
```

If you report numbers produced with any of the 14 language models, also follow the
citation and licence terms on each model's Hugging Face page (the model IDs are
listed in `common.py`).

## Acknowledgements and licences

- The question files in `data/`, the prompts and the answer-parsing logic in
  `common.py` come from the original
  [Skill-MoE repository](https://github.com/dinobby/Skill-MoE) (MIT licence; a copy
  of its licence is in `data/LICENSE-Skill-MoE`).
- The questions originate from the MedMCQA and MMLU-Pro datasets and remain subject
  to those datasets' own terms.
- Each language model is downloaded from Hugging Face under its own licence; no
  model weights are distributed with this repository.
