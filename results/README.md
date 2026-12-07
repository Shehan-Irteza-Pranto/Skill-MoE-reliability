# Result files

`05_analysis.py` writes the same set of files for each task, in `results/MedMCQA/`
and `results/MMLU_Pro/`. This page describes each file and its columns.

All accuracies and rates are percentages (0-100). Jaccard and Kendall tau values are
on their natural scales (0 to 1 and -1 to 1). Defaults: k = 3 experts per question,
100 bootstrap resamples, seed 0.

## Common terms

**Methods** (the `method` column):

| Value | Meaning |
|---|---|
| `original` | Skill-MoE scoring: #correct - #incorrect on each skill |
| `normalized` | 2 x accuracy - 1 on each skill |
| `beta_binomial` | Skill accuracy shrunk towards the model's global accuracy (kappa = 5) |
| `top_k_global` | Baseline: the same k models with the best validation accuracy for every question |
| `best_single` | Baseline: the single model with the best validation accuracy |
| `random_k` | Baseline: k models drawn at random per question (only in `full_data.csv`) |
| `oracle_any_model` | Upper bound: a question counts if any of the 14 models answers it correctly (only in `full_data.csv`) |

**Metrics** (used in several files):

| Column | Meaning |
|---|---|
| `majority_acc` | Test accuracy of the majority vote of the selected experts (ties go to the highest-ranked expert) |
| `mean_expert_acc` | Mean test accuracy of the selected experts |
| `any_correct` | Share of test questions where at least one selected expert is correct |
| `jaccard_vs_full` | Mean Jaccard overlap between the experts selected from this resample and those selected from the full validation set |
| `exact_match_vs_full` | Share of test questions that get exactly the same expert set as with the full validation set |
| `skill_tau_vs_full` | Mean over skills of Kendall tau-b between the model ranking on that skill in this resample and in the full validation set. A skill absent from the resample counts as 0 |
| `global_tau_vs_full` | Kendall tau-b between the models' global validation accuracy ranking in this resample and in the full validation set (same for every method) |
| `missing_keyword_rate` | Share of test keyword uses whose skill has no validation question in this resample |
| `fallback_question_rate` | Share of test questions (among those with keywords) for which none of the skills is present in this resample |
| `pairwise_jaccard_between_resamples` | Mean Jaccard overlap of the selected experts between every pair of resamples (resample vs resample, not vs the full set) |

The stability columns (`jaccard_vs_full` to `fallback_question_rate`) are empty for
the two baselines, which do not use skill profiles.

## Files

### `val_accuracy.csv`
One row per model.

| Column | Meaning |
|---|---|
| `model` | Model name |
| `val_acc`, `test_acc` | Accuracy on the validation and test questions in this reproduction |
| `paper_val_acc` | Validation accuracy reported in Table 9 of the Skill-MoE paper |
| `val_minus_paper` | `val_acc - paper_val_acc` |

### `full_data.csv`
Test metrics when profiles are built from the full validation set (no resampling).
One row per method, including the baselines. Columns: `method`, `majority_acc`,
`mean_expert_acc`, `any_correct`. `random_k` is the mean over 200 random draws;
`oracle_any_model` only has `any_correct`.

### `method_agreement.csv`
How much the three scoring methods differ on the full validation set. One row per
pair of methods.

| Column | Meaning |
|---|---|
| `method_a`, `method_b` | The two methods compared |
| `same_expert_set_pct` | Share of test questions where both methods select the same expert set |
| `mean_jaccard` | Mean Jaccard overlap of the two expert sets |
| `questions_changed` | Number of test questions where the expert sets differ |
| `within_skill_rank_tau` | Mean Kendall tau-b between the two methods' model rankings within each skill |

### `bootstrap_runs.csv`
Raw bootstrap results: one row per resample (`rep`, 0-99) and method, with the
metric columns listed above.

### `bootstrap_summary.csv`
`bootstrap_runs.csv` summarised per method. Each metric has four columns:
`<metric>_mean`, `<metric>_std`, `<metric>_p2.5` and `<metric>_p97.5` (the last two
are the bounds of the 95% percentile interval). The final column is
`pairwise_jaccard_between_resamples`.

### `paired_vs_original.csv`
Paired comparison with the `original` method on the same bootstrap resamples. One row
per other method.

| Column | Meaning |
|---|---|
| `mean_diff_vs_original` | Mean difference in `majority_acc` (method minus original), in percentage points |
| `p2.5`, `p97.5` | 95% percentile interval of that difference |
| `pct_resamples_better` | Share of resamples where the method beats `original` |

### `skill_stability.csv`
One row per skill, sorted by how often the skill occurs in the validation set.

| Column | Meaning |
|---|---|
| `skill` | Skill (keyword) |
| `val_questions` | Number of validation questions with this skill |
| `test_keyword_uses` | Number of times the skill is used by test questions |
| `presence_rate` | Fraction of bootstrap resamples (0-1) that contain at least one question with this skill |
| `tau_original`, `tau_normalized`, `tau_beta_binomial` | Mean Kendall tau-b, over resamples, between the model ranking on this skill and the full-data ranking |

### `skill_stability_by_freq.csv`
`skill_stability.csv` averaged over groups of skills with the same frequency.
`questions_per_skill` is the group (1, 2, 3-4, 5-9, 10+ validation questions) and
`n_skills` the number of skills in it; the other columns are group means.

### `size_runs.csv`
Raw results of the validation-size experiment. Profiles are built from a random
25%, 50% or 75% of the validation set (100 draws each, without replacement) and from
100% (one run). Columns: `fraction`, `n_val` (number of validation questions kept),
`rep`, `method`, then the metric columns.

### `size_summary.csv`
`size_runs.csv` summarised per `fraction`, `n_val` and `method`, with the same
`_mean`, `_std`, `_p2.5`, `_p97.5` columns as `bootstrap_summary.csv`. The standard
deviation is empty at 100%, where there is a single run.

### Figures

| File | Shows |
|---|---|
| `fig_skill_stability.png` | Skill-ranking stability by skill frequency (from `skill_stability_by_freq.csv`) |
| `fig_routing_accuracy.png` | Majority-vote accuracy with 95% bootstrap intervals for each method and baseline |
| `fig_validation_size.png` | Accuracy and routing stability against validation-set size (from `size_summary.csv`) |
