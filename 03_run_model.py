"""Step 3 (GPU): run ONE model on the validation set and the sampled test set of each task.

The model is loaded once and answers every question with zero-shot chain-of-thought
(same prompt, temperature 0.7 and 4096 max tokens as the paper).

Writes outputs/{task}/{split}_preds/{agent}.json: one record per question with
the parsed answer letter, whether it is correct, and the full response.
Finished files are skipped, so the script can be re-run safely after a crash.

Quick check before the full run:
    python 03_run_model.py --agent Phi --limit 20
(writes to outputs/_smoke/ and does not touch the real outputs)
"""
import argparse

from common import (MODELS, NUM_CHOICES, OUT_DIR, TASKS, cot_prompt, get_alphabet_choice,
                    load_llm, read_json, to_chat, write_json)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=MODELS)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N questions")
    args = ap.parse_args()

    base = OUT_DIR / "_smoke" if args.limit else OUT_DIR
    jobs = []
    for task in args.tasks:
        for split in args.splits:
            out_path = base / task / f"{split}_preds" / f"{args.agent}.json"
            if out_path.exists():
                print(f"[{args.agent}] {task}/{split}: already done, skipping")
            else:
                jobs.append((task, split, out_path))
    if not jobs:
        raise SystemExit(0)

    from vllm import SamplingParams
    llm, tokenizer = load_llm(args.agent, args.gpus)
    params = SamplingParams(temperature=0.7, max_tokens=4096, seed=0)

    for task, split, out_path in jobs:
        samples = read_json(OUT_DIR / task / f"{split}.json")
        if args.limit:
            samples = samples[:args.limit]
        prompts = to_chat(tokenizer, [cot_prompt(s["question"]) for s in samples])
        outputs = llm.generate(prompts, params)

        records = []
        for s, out in zip(samples, outputs):
            text = out.outputs[0].text
            pred = get_alphabet_choice(text, NUM_CHOICES[task])
            records.append({"pred": pred,
                            "is_correct": int(pred == s["gold_answer"]),
                            "response": text})
        write_json(records, out_path)
        acc = 100 * sum(r["is_correct"] for r in records) / len(records)
        na = sum(r["pred"] == "N/A" for r in records)
        print(f"[{args.agent}] {task}/{split}: accuracy {acc:.2f}% on {len(records)} questions "
              f"({na} unparsed) -> {out_path}")
