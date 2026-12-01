"""Step 1 (CPU, seconds): copy the validation sets and sample 1,000 test questions per task.

Writes outputs/{task}/val.json and outputs/{task}/test.json.
MMLU-Pro is sampled evenly across its 14 categories; MedMCQA has no category
field, so it is a plain random sample. The seed is fixed so the sample never changes.
"""
import argparse
import random
from collections import defaultdict

from common import DATA_DIR, N_TEST_SAMPLE, OUT_DIR, TASKS, read_json, write_json


def sample_test(samples, n, rng):
    for i, s in enumerate(samples):
        s["orig_idx"] = i
    if n >= len(samples):
        return samples
    if "category" not in samples[0]:
        return sorted(rng.sample(samples, n), key=lambda s: s["orig_idx"])

    by_cat = defaultdict(list)
    for s in samples:
        by_cat[s["category"]].append(s)
    cats = sorted(by_cat)
    quota = {c: n // len(cats) for c in cats}
    for c in rng.sample(cats, n - sum(quota.values())):   # spread the remainder
        quota[c] += 1
    picked = []
    for c in cats:
        picked.extend(rng.sample(by_cat[c], quota[c]))
    return sorted(picked, key=lambda s: s["orig_idx"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-test", type=int, default=N_TEST_SAMPLE)
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = ap.parse_args()

    for task in TASKS:
        out_test = OUT_DIR / task / "test.json"
        if out_test.exists() and not args.force:
            print(f"[{task}] {out_test} already exists, keeping it (use --force to resample)")
            continue
        rng = random.Random(args.seed)
        val = read_json(DATA_DIR / f"{task}_train.json")     # the repo calls validation "train"
        test = sample_test(read_json(DATA_DIR / f"{task}_test.json"), args.n_test, rng)
        write_json(val, OUT_DIR / task / "val.json")
        write_json(test, out_test)
        print(f"[{task}] validation: {len(val)}  test sample: {len(test)}")
