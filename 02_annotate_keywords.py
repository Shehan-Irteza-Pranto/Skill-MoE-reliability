"""Step 2 (GPU): annotate skills (keywords) for every validation and test question.

Follows the paper: the keyword LLM (Qwen2.5-7B-Instruct) is asked 5 times per
question at temperature 0.7, and only keywords that appear more than once are kept.

Run this ONCE. Keyword sampling is random, so re-running would change the skills
and break the "hold everything else fixed" requirement. Existing files are kept
unless --force is given.

Writes outputs/{task}/val_keywords.json and outputs/{task}/test_keywords.json
(one list of keywords per question, in the same order as val.json / test.json).
"""
import argparse
from collections import Counter

from common import (KEYWORD_AGENT, OUT_DIR, TASKS, get_keywords, keyword_prompt,
                    load_llm, read_json, to_chat, write_json)


def annotate(llm, tokenizer, samples, k):
    from vllm import SamplingParams

    prompts = to_chat(tokenizer, [keyword_prompt(s["question"]) for s in samples])
    # n=k gives k independent samples per question (the original loops k times instead).
    params = SamplingParams(temperature=0.7, max_tokens=256, n=k, seed=0)
    outputs = llm.generate(prompts, params)
    result = []
    for out in outputs:
        kws = []
        for completion in out.outputs:
            kws.extend(get_keywords(completion.text))
        kws = [w for w in kws if 0 < len(w) <= 20]
        result.append([w for w, count in Counter(kws).items() if count > 1])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    todo = [(t, s) for t in args.tasks for s in ("val", "test")
            if args.force or not (OUT_DIR / t / f"{s}_keywords.json").exists()]
    if not todo:
        print("All keyword files already exist. Nothing to do (use --force to redo).")
        raise SystemExit(0)

    llm, tokenizer = load_llm(KEYWORD_AGENT, args.gpus)
    for task, split in todo:
        samples = read_json(OUT_DIR / task / f"{split}.json")
        keywords = annotate(llm, tokenizer, samples, args.k)
        write_json(keywords, OUT_DIR / task / f"{split}_keywords.json")
        empty = sum(1 for k in keywords if not k)
        unique = len({w for k in keywords for w in k})
        print(f"[{task}/{split}] {len(samples)} questions, {unique} unique keywords, "
              f"{empty} questions with no keyword")
