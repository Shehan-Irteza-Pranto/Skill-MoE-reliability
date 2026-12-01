"""Shared settings and helpers for the skill-profile stability experiments.

Everything here is self-contained: nothing is imported from the original
Skill-MoE repository. Prompts and answer parsing are copied from it (agent.py,
utils.py) so that model outputs are comparable with the paper.
"""
import json
import os
import re
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"   # question files copied from the original Skill-MoE repository
OUT_DIR = Path(os.environ.get("SKILLMOE_OUT_DIR", EXP_DIR / "outputs"))   # model outputs, keywords, sampled data
RES_DIR = Path(os.environ.get("SKILLMOE_RES_DIR", EXP_DIR / "results"))   # tables and figures from the analysis

# Where model weights are downloaded (about 275 GB for all 14 models).
# Default: the standard Hugging Face cache. Override with: export SKILLMOE_MODEL_DIR=/some/path
MODEL_DIR = os.environ.get("SKILLMOE_MODEL_DIR") or None

TASKS = ["MedMCQA", "MMLU_Pro"]
NUM_CHOICES = {"MedMCQA": 4, "MMLU_Pro": 10}
N_TEST_SAMPLE = 1000

# The paper's pool minus the two DeepSeek-R1 distilled models (QwenR1, LlamaR1),
# which are excluded because their long reasoning traces make them very slow.
AGENT_MAP = {
    "BioLlama": "ContactDoctor/Bio-Medical-Llama-3-8B",
    "DeepSeekMath": "deepseek-ai/deepseek-math-7b-instruct",
    "Exaone": "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct",
    "Gemma": "google/gemma-2-9b-it",
    "GLM": "THUDM/glm-4-9b-chat",
    "Granite": "ibm-granite/granite-3.1-8b-instruct",
    "InternLM": "internlm/internlm3-8b-instruct",
    "Llama": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "Mathstral": "mistralai/Mathstral-7B-v0.1",
    "Mistral": "mistralai/Mistral-Nemo-Instruct-2407",
    "Phi": "microsoft/Phi-3.5-mini-instruct",
    "Qwen": "Qwen/Qwen2.5-7B-Instruct",
    "QwenCode": "Qwen/Qwen2.5-Coder-7B-Instruct",
    # The original code uses "Qwen/Qwen2.5-Math-7B"; the paper's Table 8 lists the Instruct model.
    "QwenMath": "Qwen/Qwen2.5-Math-7B-Instruct",
}
MODELS = list(AGENT_MAP)
KEYWORD_AGENT = "Qwen"  # the paper's "Keyword LLM"

# Context-length overrides copied from the original repo.
MAX_MODEL_LEN = {"Phi": 16000, "Mistral": 16000, "DeepSeekMath": 4096}

# Validation accuracy reported in the paper (Table 9), for a sanity check.
PAPER_VAL_ACC = {
    "MMLU_Pro": {"BioLlama": 37.71, "DeepSeekMath": 32.57, "Exaone": 52.29, "Gemma": 53.71,
                 "GLM": 50.29, "Granite": 43.43, "InternLM": 43.14, "Llama": 46.00,
                 "Mathstral": 34.57, "Mistral": 45.14, "Phi": 46.57, "Qwen": 54.00,
                 "QwenCode": 46.29, "QwenMath": 31.71},
    "MedMCQA": {"BioLlama": 42.86, "DeepSeekMath": 35.71, "Exaone": 56.35, "Gemma": 64.29,
                "GLM": 58.33, "Granite": 56.15, "InternLM": 55.56, "Llama": 66.87,
                "Mathstral": 52.38, "Mistral": 46.43, "Phi": 65.87, "Qwen": 67.06,
                "QwenCode": 50.79, "QwenMath": 36.90},
}


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    tmp.replace(path)


# ---- prompts (verbatim from the original agent.py) -------------------------

def keyword_prompt(question):
    return (
        f"Question: {question}\n"
        f"What are the core knowledge, subjects or skills needed to solve this problem? "
        f"List 2-5 keywords separated in comma. "
        f"Example keywords: psychology, virology, behavioral theory, microbiology, "
        f"diplomacy, political science, property law, finance, business. "
        f"Give ONLY the keywords, no other words or explanation. "
        f"Follow this format: Keywords: <keyword1>, <keyword2>..."
    )


def cot_prompt(question):
    return (
        f"Question: {question}\n"
        f"Provide your step-by-step reasoning first, and then print \"The answer is (X)\", "
        f"where X is the answer choice (one capital letter), at the end of your response."
    )


# ---- parsing (same logic as the original utils.py) -------------------------

def get_keywords(output):
    keywords = output.split("Keywords:")[-1].split(",")
    return [k.strip().lower().replace(".", "") for k in keywords]


def get_alphabet_choice(text, num_choice=4):
    choices = "|".join(chr(65 + i) for i in range(num_choice))
    if not text:
        return "N/A"
    match = re.findall(rf"([{choices}])\)", text)   # prefer "X)"
    if not match:
        match = re.findall(rf"([{choices}])", text)
    return match[-1] if match else "N/A"


# ---- model loading -----------------------------------------------------------

def load_llm(agent, gpus=1):
    """Load one model with vLLM (downloads it on first use)."""
    from transformers import AutoTokenizer
    from vllm import LLM

    model_id = AGENT_MAP[agent]
    if MODEL_DIR:
        Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    kwargs = dict(model=model_id, download_dir=MODEL_DIR,
                  tensor_parallel_size=gpus, trust_remote_code=True, seed=0)
    if agent in MAX_MODEL_LEN:
        kwargs["max_model_len"] = MAX_MODEL_LEN[agent]
    llm = LLM(**kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, cache_dir=MODEL_DIR)
    return llm, tokenizer


def to_chat(tokenizer, prompts):
    return [
        tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                      tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
