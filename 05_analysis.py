"""Step 5 (CPU, about a minute): all profile-stability experiments, computed offline.

Inputs (from steps 1-4): per-question correctness of every model on the validation
and test questions, the keywords of every question, and the fixed test->validation
keyword mapping. No model is run here.

What is held fixed across every condition (so only the profile changes):
  * keywords and the keyword mapping (built once from the full validation set);
  * the model answers (generated once);
  * routing is deterministic: the top-k experts by routing weight, ties broken by
    global strength and then model order. The original code samples experts at random.

Scoring methods (only the per-skill score changes; the router is the same):
  original       score = (#correct - #incorrect) on the skill, as in the paper
  normalized     score = 2*accuracy - 1 on the skill (removes the count weighting)
  beta_binomial  score = 2*p - 1, p = (#correct + kappa*a) / (n + kappa), where a is the
                 model's global validation accuracy (shrinks rare skills towards it)
A skill with no questions in the current resample contributes 0 for `original`,
and falls back to the model's global accuracy for the other two.

Experiments:
  bootstrap  100 resamples of the validation set (with replacement)
  size       profiles from 25/50/75/100% of the validation set (without replacement)
Baselines: fixed top-k models by validation accuracy, best single model, random k.

Outputs: results/{task}/*.csv and *.png
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from common import MODELS, OUT_DIR, PAPER_VAL_ACC, RES_DIR, TASKS, read_json

METHODS = ["original", "normalized", "beta_binomial"]
METRICS = ["majority_acc", "mean_expert_acc", "any_correct", "jaccard_vs_full",
           "exact_match_vs_full", "skill_tau_vs_full", "global_tau_vs_full",
           "missing_keyword_rate", "fallback_question_rate"]
FREQ_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10**9, "10+")]


# ------------------------------------------------------------------ data loading

class TaskData:
    def __init__(self, task):
        d = OUT_DIR / task
        self.task = task
        val, test = read_json(d / "val.json"), read_json(d / "test.json")
        val_kw = read_json(d / "val_keywords.json")
        test_kw = read_json(d / "test_keywords_mapped.json")
        self.vocab = read_json(d / "vocab.json")
        skill_id = {s: i for i, s in enumerate(self.vocab)}

        self.models, missing = [], []
        for m in MODELS:
            ok = all((d / f"{s}_preds" / f"{m}.json").exists() for s in ("val", "test"))
            (self.models if ok else missing).append(m)
        if missing:
            print(f"[{task}] WARNING: no outputs for {missing}; continuing with {len(self.models)} models")
        if len(self.models) < 4:
            raise SystemExit(f"[{task}] need outputs from at least 4 models, found {len(self.models)}")

        def load(split, n):
            recs = [read_json(d / f"{split}_preds" / f"{m}.json") for m in self.models]
            for m, r in zip(self.models, recs):
                if len(r) != n:
                    raise SystemExit(f"[{task}] {m} has {len(r)} {split} answers, expected {n}")
            correct = np.array([[x["is_correct"] for x in r] for r in recs], dtype=float)
            code = lambda p: ord(p) - 65 if len(p) == 1 else -1      # "N/A" -> -1
            preds = np.array([[code(x["pred"]) for x in r] for r in recs])
            return correct, preds

        self.Cv, _ = load("val", len(val))             # [models, val questions]
        self.Ct, self.Pt = load("test", len(test))     # [models, test questions]
        self.gold_t = np.array([ord(s["gold_answer"]) - 65 for s in test])
        self.M, self.Nv, self.Nt, self.S = len(self.models), len(val), len(test), len(self.vocab)

        self.Kv = np.zeros((self.Nv, self.S))          # validation question has skill
        for i, kws in enumerate(val_kw):
            for w in set(kws):
                self.Kv[i, skill_id[w]] = 1
        self.Tq = np.zeros((self.Nt, self.S))          # test question keyword counts
        for i, kws in enumerate(test_kw):
            for w in kws:
                self.Tq[i, skill_id[w]] += 1
        self.has_kw = self.Tq.sum(1) > 0
        self.skill_freq = self.Kv.sum(0)


# ------------------------------------------------------------------ profiles and routing

def profile_stats(D, w):
    """w[i] = how many times validation question i is in the sample."""
    n = w @ D.Kv                        # questions per skill            [S]
    c = (D.Cv * w) @ D.Kv               # correct answers per model/skill [M, S]
    a = (D.Cv @ w) / w.sum()            # global accuracy per model       [M]
    return n, c, a


def score_table(method, n, c, a, kappa):
    """Per-skill score of every model, shape [M, S]. Higher is better.

    Inputs come from profile_stats(): n[s] = validation questions with skill s,
    c[m, s] = how many of them model m answered correctly, a[m] = model m's global
    validation accuracy.

      original       c - (n - c) = 2c - n          (#correct - #incorrect; grows with n)
      normalized     (2c - n) / n = 2 * (c / n) - 1   (skill accuracy rescaled to [-1, 1])
      beta_binomial  2 * (c + kappa * a) / (n + kappa) - 1
                     (skill accuracy shrunk towards a; kappa acts as kappa extra
                     questions answered at the global accuracy)

    Unseen skill (n = 0): original gives 0; normalized and beta_binomial both give
    2a - 1, the model's global accuracy on the same [-1, 1] scale.
    """
    original = 2 * c - n
    if method == "original":
        return original
    if method == "normalized":
        return np.where(n > 0, original / np.maximum(n, 1), (2 * a - 1)[:, None])
    if method == "beta_binomial":
        return 2 * (c + kappa * a[:, None]) / (n + kappa) - 1
    raise ValueError(method)


def global_strength(n, c):
    """Global competency, as in the original normalize_to_probability(temperature=0.5).

    Returns g[m], one weight per model, summing to 1:
      x[m] = sum over skills of (2c - n)     (the model's total `original` score)
      if any x[m] is negative, shift all of them so the smallest becomes 1
      g[m] = x[m]^2 / sum(x^2)               (temperature 0.5 means power 1 / 0.5 = 2)
    If every x[m] is 0, all models get the same weight 1 / M.
    It is always computed from the `original` counts, so it is the same for the three
    scoring methods.
    """
    x = (2 * c - n).sum(1)
    if x.min() < 0:
        x = x - x.min() + 1
    x = x ** 2
    return x / x.sum() if x.sum() > 0 else np.full(len(x), 1 / len(x))


def route(score, g, Tq, k):
    """Deterministic version of recruit_agents(): top-k experts per test question.

    score[m, s] is a score table, g[m] the global strength, Tq[q, s] how many times
    test question q uses skill s. For question q and model m:

      local[q, m]  = sum over skills of Tq[q, s] * score[m, s]
      weight[q, m] = local * g  if local > 0, else 0       (some model has local > 0)
      weight[q, m] = (local - min over models of local + 1) * g   (no model has local > 0)

    Weights are rounded to 12 decimals so floating-point noise cannot decide the order.
    The k models with the largest weight are returned, best first. Tie-breaking rule:
    equal weights are ordered by larger global strength g, then by position in the
    model list. Nothing is random, so the same inputs always give the same experts.
    """
    local = Tq @ score.T                                        # [Nt, M]
    positive = local > 0
    w_pos = np.where(positive, local, 0) * g
    w_shift = (local - local.min(1, keepdims=True) + 1) * g     # used when no model is positive
    weights = np.round(np.where(positive.any(1, keepdims=True), w_pos, w_shift), 12)
    tiebreak = np.lexsort((np.arange(len(g)), -g))              # by global strength, then model order
    top = np.argsort(-weights[:, tiebreak], axis=1, kind="stable")[:, :k]
    return tiebreak[top]                                        # [Nt, k] model indices, best first


def routing_metrics(D, sel):
    q = np.arange(D.Nt)[:, None]
    correct, preds = D.Ct[sel, q], D.Pt[sel, q]                 # [Nt, k]
    votes = np.stack([(preds == preds[:, [j]]).sum(1) for j in range(sel.shape[1])], axis=1)
    winner = preds[np.arange(D.Nt), votes.argmax(1)]            # ties -> highest-ranked expert
    return {"majority_acc": 100 * np.mean(winner == D.gold_t),
            "mean_expert_acc": 100 * correct.mean(),
            "any_correct": 100 * correct.max(1).mean()}


def indicator(sel, M):
    ind = np.zeros((sel.shape[0], M), dtype=bool)
    ind[np.arange(sel.shape[0])[:, None], sel] = True
    return ind


def kendall_tau_columns(X, Y):
    """Kendall tau-b between the model rankings in each column of X and Y ([models, skills])."""
    i, j = np.triu_indices(X.shape[0], 1)
    dx = np.sign(np.round(X[i] - X[j], 12))
    dy = np.sign(np.round(Y[i] - Y[j], 12))
    den = np.sqrt((dx ** 2).sum(0) * (dy ** 2).sum(0))
    return np.where(den > 0, (dx * dy).sum(0) / np.where(den > 0, den, 1), np.nan)


# ------------------------------------------------------------------ one condition

def evaluate_profile(D, w, k, kappa):
    """Build profiles from sample weights w and route every test question with each method."""
    n, c, a = profile_stats(D, w)
    g = global_strength(n, c)
    out = {"n": n, "a": a, "scores": {}, "sel": {}}
    for method in METHODS:
        out["scores"][method] = score_table(method, n, c, a, kappa)
        out["sel"][method] = route(out["scores"][method], g, D.Tq, k)
    out["rankable"] = {m: np.isfinite(kendall_tau_columns(sc, sc)) for m, sc in out["scores"].items()}
    order = np.lexsort((np.arange(D.M), -a))                     # by validation accuracy
    out["sel"]["top_k_global"] = np.tile(order[:k], (D.Nt, 1))
    out["sel"]["best_single"] = np.tile(order[:1], (D.Nt, 1))
    return out


def run_condition(D, weights, ref, k, kappa, extra):
    """Evaluate many resamples against the full-validation reference `ref`."""
    rows, tau_store = [], {m: [] for m in METHODS}
    inds = {m: [] for m in METHODS}
    present_store = []
    for rep, w in enumerate(weights):
        cur = evaluate_profile(D, w, k, kappa)
        present = cur["n"] > 0
        present_store.append(present)
        missing_kw = 100 * D.Tq[:, ~present].sum() / max(D.Tq.sum(), 1)
        fallback_q = 100 * np.mean(D.Tq[D.has_kw][:, present].sum(1) == 0) if D.has_kw.any() else 0.0
        global_tau = kendall_tau_columns(cur["a"][:, None], ref["a"][:, None])[0]
        for method, sel in cur["sel"].items():
            row = {**extra, "rep": rep, "method": method, **routing_metrics(D, sel)}
            if method in METHODS:
                a_ind, r_ind = indicator(sel, D.M), indicator(ref["sel"][method], D.M)
                inter, union = (a_ind & r_ind).sum(1), (a_ind | r_ind).sum(1)
                # Per-skill agreement with the full-data ranking. A skill that is absent from
                # the resample (or whose scores are all tied) carries no ranking information and
                # counts as 0; NaN only where the full-data ranking itself is all ties.
                tau = kendall_tau_columns(cur["scores"][method], ref["scores"][method])
                tau = np.where(np.isnan(tau) & ref["rankable"][method], 0.0, tau)
                tau_store[method].append(tau)
                inds[method].append(a_ind)
                row.update({"jaccard_vs_full": np.mean(inter / union),
                            "exact_match_vs_full": 100 * np.mean(inter == k),
                            "skill_tau_vs_full": np.nanmean(tau) if np.isfinite(tau).any() else np.nan,
                            "global_tau_vs_full": global_tau,
                            "missing_keyword_rate": missing_kw,
                            "fallback_question_rate": fallback_q})
            rows.append(row)

    pairwise = {}
    for method in METHODS:                      # agreement between resamples (not vs the reference)
        A = np.stack(inds[method]).astype(np.float32)             # [R, Nt, M]
        if len(A) < 2:
            pairwise[method] = np.nan
            continue
        inter_q = np.einsum("bqm,cqm->bcq", A, A)
        jac = (inter_q / (2 * k - inter_q)).mean(2)
        iu = np.triu_indices(len(A), 1)
        pairwise[method] = float(jac[iu].mean())
    return rows, tau_store, np.array(present_store), pairwise


def summarize(df, by):
    cols = [c for c in METRICS if c in df.columns]
    g = df.groupby(by, sort=False)[cols]
    parts = {"mean": g.mean(), "std": g.std(ddof=1),
             "p2.5": g.quantile(0.025), "p97.5": g.quantile(0.975)}
    out = pd.concat(parts, axis=1).swaplevel(axis=1)
    out = out[[(c, s) for c in cols for s in parts]]
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index()


# ------------------------------------------------------------------ figures

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {"original": ("#257de0", "o", "Original (+1/-1)"),
         "normalized": ("#f47230", "s", "Normalized accuracy"),
         "beta_binomial": ("#00b894", "^", "Beta-binomial"),
         "top_k_global": (MUTED, "D", "Fixed top-k (global)"),
         "best_single": (MUTED, "D", "Best single model"),
         "random_k": (MUTED, "D", "Random k")}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def make_figures(task, out_dir, by_freq, boot, random_ci, size_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Skill-ranking stability by how often the skill appears in the validation set.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(by_freq))
    for m in METHODS:
        color, marker, label = STYLE[m]
        ax.plot(x, by_freq[f"tau_{m}"], color=color, marker=marker, markersize=7, linewidth=2, label=label)
    ax.set_xticks(x, [f"{b}\n({n} skills)" for b, n in zip(by_freq["questions_per_skill"], by_freq["n_skills"])])
    _style(ax, f"{task}: skill-ranking stability under bootstrap",
           "Validation questions per skill", "Mean Kendall tau vs full-data ranking")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(); fig.savefig(out_dir / "fig_skill_stability.png", dpi=200); plt.close(fig)

    # 2. Routing accuracy with 95% bootstrap intervals.
    order = METHODS + ["top_k_global", "best_single", "random_k"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for y, m in enumerate(order[::-1]):
        color, marker, _ = STYLE[m]
        if m == "random_k":
            mean, lo, hi = random_ci
        else:
            v = boot.loc[boot.method == m, "majority_acc"]
            mean, lo, hi = v.mean(), v.quantile(0.025), v.quantile(0.975)
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(mean, y, marker=marker, color=color, markersize=8)
        ax.annotate(f"{mean:.1f}", (hi, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)), [STYLE[m][2] for m in order[::-1]])
    ax.tick_params(axis="y", labelcolor=INK)
    _style(ax, f"{task}: test accuracy of the selected experts",
           "Majority-vote accuracy (%), mean and 95% interval", "")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    fig.tight_layout(); fig.savefig(out_dir / "fig_routing_accuracy.png", dpi=200); plt.close(fig)

    # 3. Effect of validation-set size (two separate panels, one axis each).
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("majority_acc", "Majority-vote accuracy (%)", "Routing accuracy"),
              ("jaccard_vs_full", "Jaccard overlap with full-data experts", "Routing stability")]
    for ax, (metric, ylabel, title) in zip(axes, panels):
        methods = METHODS + (["top_k_global"] if metric == "majority_acc" else [])
        for m in methods:
            color, marker, label = STYLE[m]
            s = size_summary[size_summary.method == m]
            ax.errorbar(100 * s["fraction"], s[f"{metric}_mean"], yerr=s[f"{metric}_std"].fillna(0),
                        color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                        linestyle="--" if m == "top_k_global" else "-", label=label)
        ax.set_xticks(100 * np.sort(size_summary["fraction"].unique()))
        _style(ax, f"{task}: {title}", "Validation set used (%)", ylabel)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(); fig.savefig(out_dir / "fig_validation_size.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ main

def analyse(task, args):
    D = TaskData(task)
    out_dir = RES_DIR / task
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    k, kappa = args.k, args.kappa
    print(f"\n===== {task}: {D.M} models, {D.Nv} validation, {D.Nt} test, {D.S} skills =====")

    # --- model accuracies, compared with the paper's Table 9
    acc = pd.DataFrame({"model": D.models,
                        "val_acc": 100 * D.Cv.mean(1), "test_acc": 100 * D.Ct.mean(1),
                        "paper_val_acc": [PAPER_VAL_ACC[task].get(m, np.nan) for m in D.models]})
    acc["val_minus_paper"] = acc.val_acc - acc.paper_val_acc
    acc.round(2).to_csv(out_dir / "val_accuracy.csv", index=False)

    # --- reference: profiles from the full validation set
    ref = evaluate_profile(D, np.ones(D.Nv), k, kappa)
    full_rows = [{"method": m, **routing_metrics(D, sel)} for m, sel in ref["sel"].items()]
    rand = pd.DataFrame([routing_metrics(D, np.argsort(rng.random((D.Nt, D.M)), axis=1)[:, :k])
                         for _ in range(args.n_random)])
    random_ci = (rand.majority_acc.mean(), rand.majority_acc.quantile(0.025), rand.majority_acc.quantile(0.975))
    full_rows.append({"method": "random_k", **rand.mean().to_dict()})
    full_rows.append({"method": "oracle_any_model", "majority_acc": np.nan, "mean_expert_acc": np.nan,
                      "any_correct": 100 * D.Ct.max(0).mean()})
    full = pd.DataFrame(full_rows)
    full.round(2).to_csv(out_dir / "full_data.csv", index=False)

    # --- do the scoring methods change anything? (full validation set)
    agree = []
    for i, m1 in enumerate(METHODS):
        for m2 in METHODS[i + 1:]:
            a_ind, b_ind = indicator(ref["sel"][m1], D.M), indicator(ref["sel"][m2], D.M)
            inter, union = (a_ind & b_ind).sum(1), (a_ind | b_ind).sum(1)
            tau = kendall_tau_columns(ref["scores"][m1], ref["scores"][m2])
            agree.append({"method_a": m1, "method_b": m2,
                          "same_expert_set_pct": 100 * np.mean(inter == k),
                          "mean_jaccard": np.mean(inter / union),
                          "questions_changed": int(np.sum(inter < k)),
                          "within_skill_rank_tau": np.nanmean(tau)})
    agree = pd.DataFrame(agree)
    agree.round(4).to_csv(out_dir / "method_agreement.csv", index=False)

    # --- experiment 1+2: bootstrap
    idx = rng.integers(0, D.Nv, size=(args.n_boot, D.Nv))
    W = np.stack([np.bincount(r, minlength=D.Nv) for r in idx]).astype(float)
    rows, tau_store, present, pairwise = run_condition(D, W, ref, k, kappa, {})
    boot = pd.DataFrame(rows)
    boot.to_csv(out_dir / "bootstrap_runs.csv", index=False)
    boot_summary = summarize(boot, "method")
    boot_summary["pairwise_jaccard_between_resamples"] = boot_summary.method.map(pairwise)
    boot_summary.round(4).to_csv(out_dir / "bootstrap_summary.csv", index=False)

    wide = boot.pivot(index="rep", columns="method", values="majority_acc")
    paired = []
    for m in [c for c in wide.columns if c != "original"]:
        diff = wide[m] - wide["original"]
        paired.append({"method": m, "mean_diff_vs_original": diff.mean(),
                       "p2.5": diff.quantile(0.025), "p97.5": diff.quantile(0.975),
                       "pct_resamples_better": 100 * np.mean(diff > 0)})
    paired = pd.DataFrame(paired)
    paired.round(3).to_csv(out_dir / "paired_vs_original.csv", index=False)

    # --- per-skill stability
    skill = pd.DataFrame({"skill": D.vocab, "val_questions": D.skill_freq.astype(int),
                          "test_keyword_uses": D.Tq.sum(0).astype(int),
                          "presence_rate": present.mean(0)})
    with warnings.catch_warnings():          # skills never drawn give an all-NaN column
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in METHODS:
            skill[f"tau_{m}"] = np.nanmean(np.array(tau_store[m]), axis=0)
    skill.sort_values("val_questions", ascending=False).round(4).to_csv(out_dir / "skill_stability.csv", index=False)
    by_freq = []
    for lo, hi, label in FREQ_BINS:
        s = skill[(skill.val_questions >= lo) & (skill.val_questions <= hi)]
        if len(s):
            by_freq.append({"questions_per_skill": label, "n_skills": len(s),
                            "presence_rate": s.presence_rate.mean(),
                            **{f"tau_{m}": s[f"tau_{m}"].mean() for m in METHODS}})
    by_freq = pd.DataFrame(by_freq)
    by_freq.round(4).to_csv(out_dir / "skill_stability_by_freq.csv", index=False)

    # --- experiment 3: validation-set size
    size_rows = []
    for frac in args.fractions:
        m_keep = max(1, int(round(frac * D.Nv)))
        reps = 1 if m_keep == D.Nv else args.n_rep
        Wf = np.zeros((reps, D.Nv))
        for r in range(reps):
            Wf[r, rng.choice(D.Nv, m_keep, replace=False)] = 1
        r_rows, _, _, pw = run_condition(D, Wf, ref, k, kappa, {"fraction": frac, "n_val": m_keep})
        for row in r_rows:
            row["pairwise_jaccard_between_resamples"] = pw.get(row["method"], np.nan)
        size_rows.extend(r_rows)
    size = pd.DataFrame(size_rows)
    size.to_csv(out_dir / "size_runs.csv", index=False)
    size_summary = summarize(size, ["fraction", "n_val", "method"])
    size_summary.round(4).to_csv(out_dir / "size_summary.csv", index=False)

    make_figures(task, out_dir, by_freq, boot, random_ci, size_summary)

    # --- console report
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nModel accuracy (validation vs paper Table 9):")
    print(acc.round(2).to_string(index=False))
    print("\nFull validation set, test metrics:")
    print(full.round(2).to_string(index=False))
    print("\nAgreement between scoring methods (full validation set):")
    print(agree.round(3).to_string(index=False))
    show = ["method", "majority_acc_mean", "majority_acc_std", "jaccard_vs_full_mean",
            "exact_match_vs_full_mean", "skill_tau_vs_full_mean", "pairwise_jaccard_between_resamples"]
    print(f"\nBootstrap ({args.n_boot} resamples):")
    print(boot_summary[show].round(3).to_string(index=False))
    print("\nPaired difference in majority-vote accuracy vs original:")
    print(paired.round(3).to_string(index=False))
    print("\nSkill-ranking stability by skill frequency:")
    print(by_freq.round(3).to_string(index=False))
    show = ["fraction", "method", "majority_acc_mean", "majority_acc_std", "jaccard_vs_full_mean",
            "missing_keyword_rate_mean", "fallback_question_rate_mean"]
    print("\nValidation-set size:")
    print(size_summary.loc[size_summary.method.isin(METHODS + ["top_k_global"]), show].round(3).to_string(index=False))
    print(f"\nSaved tables and figures to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--k", type=int, default=3, help="experts per question")
    ap.add_argument("--kappa", type=float, default=5.0, help="Beta-binomial prior strength")
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--n-rep", type=int, default=100, help="repetitions per validation-set fraction")
    ap.add_argument("--n-random", type=int, default=200, help="draws for the random-k baseline")
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for task in args.tasks:
        analyse(task, args)
