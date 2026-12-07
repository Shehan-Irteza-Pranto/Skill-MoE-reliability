"""Step 4 (CPU, about a minute): map each test keyword to the closest validation keyword.

Same method as the paper: Sentence-BERT (all-MiniLM-L6-v2) cosine similarity,
nearest neighbour. The skill vocabulary is built from the FULL validation set and
the mapping is computed once, so it stays fixed across every bootstrap resample,
subset size and scoring method in step 5.

Runs on the CPU by default, so it does not compete for GPU memory with step 3 (the
embedding model is small). Pass --device cuda to use a GPU instead.

Writes outputs/{task}/vocab.json and outputs/{task}/test_keywords_mapped.json.
"""
import argparse

import numpy as np

from common import OUT_DIR, TASKS, read_json, write_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda / cuda:N")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    emb_model = SentenceTransformer("all-MiniLM-L6-v2", device=args.device)

    for task in args.tasks:
        val_kw = read_json(OUT_DIR / task / "val_keywords.json")
        test_kw = read_json(OUT_DIR / task / "test_keywords.json")
        vocab = sorted({w for kws in val_kw for w in kws})
        test_unique = sorted({w for kws in test_kw for w in kws})

        v = emb_model.encode(vocab, normalize_embeddings=True)
        t = emb_model.encode(test_unique, normalize_embeddings=True)
        nearest = np.argmax(t @ v.T, axis=1)
        mapping = {w: vocab[j] for w, j in zip(test_unique, nearest)}

        # Duplicates are kept on purpose (two test keywords may map to the same skill),
        # as in the original recruit_agents.py.
        mapped = [[mapping[w] for w in kws] for kws in test_kw]
        write_json(vocab, OUT_DIR / task / "vocab.json")
        write_json(mapped, OUT_DIR / task / "test_keywords_mapped.json")
        exact = sum(w in set(vocab) for w in test_unique)
        print(f"[{task}] {len(vocab)} validation skills; {len(test_unique)} unique test keywords, "
              f"{exact} already in the vocabulary, the rest mapped to the nearest skill")
