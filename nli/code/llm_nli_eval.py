"""
llm_nli_eval.py
===============
Evaluates Llama 3.2 (via Ollama) on the SNLI Natural Language Inference task
and compares it against the Bowman/LSTM reference accuracy.

The label convention matches data/snli.py:
    0 = entailment
    1 = neutral
    2 = contradiction

The SNLI dev set is loaded directly from the jsonl files (no model vocab
needed), so this script is self-contained and does not depend on snli_train.py
or a saved checkpoint.

Usage:
    # Make sure Ollama is running:
    #   ollama serve

    # Quick test on 100 examples, all 3 strategies:
    python llm_nli_eval.py --data_path data/snli_1.0/ --max_samples 100

    # Full dev set with Bowman reference accuracy:
    python llm_nli_eval.py --data_path data/snli_1.0/ --bowman_acc 0.837

    # Single strategy:
    python llm_nli_eval.py --data_path data/snli_1.0/ --strategy fewshot --max_samples 200
"""

import argparse
import json
import os
import re
import time
import requests
from tqdm import tqdm

# ── Ollama config ──────────────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

# ── Label maps (matches data/snli.py LABEL_ITOS) ──────────────────────────────
LABEL_ITOS = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL_STOI = {v: k for k, v in LABEL_ITOS.items()}


# ── Prompt strategies ─────────────────────────────────────────────────────────

def make_prompt_direct(premise: str, hypothesis: str) -> str:
    """
    Zero-shot prompt. Forces a single-word answer.
    """
    return (
        "You are an expert in Natural Language Inference (NLI).\n"
        "Given a premise and a hypothesis, classify their relationship.\n"
        "The relationship must be exactly one of: entailment, neutral, contradiction.\n\n"
        "Definitions:\n"
        "  entailment    - the hypothesis is definitely true given the premise\n"
        "  neutral       - the hypothesis may or may not be true given the premise\n"
        "  contradiction - the hypothesis is definitely false given the premise\n\n"
        f"Premise:    {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        "Respond with a single word only (entailment, neutral, or contradiction):\n"
    )


def make_prompt_fewshot(premise: str, hypothesis: str) -> str:
    """
    Few-shot prompt with one worked example per class before the question.
    Grounds the model on the exact label vocabulary and output format.
    """
    return (
        "You are an expert in Natural Language Inference (NLI).\n"
        "Classify the relationship between a premise and hypothesis as exactly one of:\n"
        "  entailment, neutral, or contradiction.\n\n"
        "Examples:\n"
        "  Premise:    A man is playing guitar on stage.\n"
        "  Hypothesis: A person is performing music.\n"
        "  Label: entailment\n\n"
        "  Premise:    A woman is cooking dinner.\n"
        "  Hypothesis: The woman is making pasta.\n"
        "  Label: neutral\n\n"
        "  Premise:    Two dogs are running in a field.\n"
        "  Hypothesis: The animals are sleeping.\n"
        "  Label: contradiction\n\n"
        "Now classify:\n"
        f"  Premise:    {premise}\n"
        f"  Hypothesis: {hypothesis}\n"
        "  Label:"
    )


def make_prompt_cot(premise: str, hypothesis: str) -> str:
    """
    Chain-of-thought prompt. Model reasons step by step, then ends with
    'LABEL: <word>' on the last line, which we extract.
    """
    return (
        "You are an expert in Natural Language Inference (NLI).\n"
        "Classify the relationship as entailment, neutral, or contradiction.\n\n"
        "Think step by step, then on the very last line write:\n"
        "  LABEL: <one of entailment / neutral / contradiction>\n\n"
        f"Premise:    {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        "Your reasoning:\n"
    )


STRATEGY_PROMPTS = {
    "direct":  make_prompt_direct,
    "fewshot": make_prompt_fewshot,
    "cot":     make_prompt_cot,
}


# ── Ollama query ───────────────────────────────────────────────────────────────

def query_ollama(prompt: str, temperature: float = 0.0) -> str:
    """
    Query local Ollama. temperature=0 for deterministic, reproducible output.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 150,
        },
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot reach Ollama at localhost:11434. Is `ollama serve` running?"
        )


# ── Answer parsing ─────────────────────────────────────────────────────────────

def parse_label(response: str, strategy: str) -> int:
    """
    Extract integer label (0/1/2) from model response.
    Returns -1 if unparseable (counted as incorrect).

    For CoT: looks for explicit 'LABEL: <word>' tag first.
    For all strategies: scans for first label keyword as fallback.
    Checks 'contradiction' before 'neutral'/'entailment' to avoid
    substring false-matches ('contradicted' still matches, which is fine).
    """
    text = response.lower().strip()

    if strategy == "cot":
        match = re.search(r"label\s*:\s*(entailment|neutral|contradiction)", text)
        if match:
            return LABEL_STOI[match.group(1)]

    # Scan for first label word (contradiction checked first — longest word)
    for label_word in ["contradiction", "entailment", "neutral"]:
        if label_word in text:
            return LABEL_STOI[label_word]

    return -1


# ── SNLI data loader ───────────────────────────────────────────────────────────

def load_snli_dev(data_path: str, max_samples: int = None):
    """
    Load the SNLI dev set from the raw jsonl file.
    Returns list of (premise, hypothesis, label_int).
    Skips examples where gold_label == '-' (annotator disagreement).
    """
    jsonl_path = os.path.join(data_path, "snli_1.0_dev.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(
            f"Could not find {jsonl_path}.\n"
            "Make sure --data_path points to your snli_1.0/ directory."
        )

    examples = []
    with open(jsonl_path) as f:
        for line in f:
            ex = json.loads(line)
            gold = ex.get("gold_label", "-")
            if gold not in LABEL_STOI:
                continue
            examples.append((ex["sentence1"], ex["sentence2"], LABEL_STOI[gold]))
            if max_samples and len(examples) >= max_samples:
                break

    return examples


# ── Evaluation loop ────────────────────────────────────────────────────────────

def evaluate(examples, strategy: str, verbose: bool = False):
    make_prompt = STRATEGY_PROMPTS[strategy]

    correct     = 0
    unparseable = 0
    per_class   = {0: [0, 0], 1: [0, 0], 2: [0, 0]}   # [correct, total]
    errors      = []

    for premise, hypothesis, true_label in tqdm(examples, desc=f"[{strategy}]"):
        prompt   = make_prompt(premise, hypothesis)
        response = query_ollama(prompt)
        pred     = parse_label(response, strategy)

        per_class[true_label][1] += 1

        if pred == -1:
            unparseable += 1
        elif pred == true_label:
            correct += 1
            per_class[true_label][0] += 1
        else:
            errors.append((premise, hypothesis, LABEL_ITOS[true_label], LABEL_ITOS.get(pred, "?")))
            if verbose:
                print(f"  [WRONG] true={LABEL_ITOS[true_label]} pred={LABEL_ITOS.get(pred,'?')}")
                print(f"    P: {premise}")
                print(f"    H: {hypothesis}")
                print(f"    Response: {response!r}\n")

    total = len(examples)
    return {
        "accuracy":        correct / total if total else 0.0,
        "correct":         correct,
        "total":           total,
        "unparseable":     unparseable,
        "unparseable_pct": unparseable / total if total else 0.0,
        "per_class": {
            LABEL_ITOS[k]: (v[0] / v[1] if v[1] else 0.0, v[1])
            for k, v in per_class.items()
        },
        "error_sample": errors[:5],
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main(args):
    W = 68
    print(f"\n{'='*W}")
    print("  LLM NLI Evaluation — Llama 3.2 via Ollama")
    print(f"{'='*W}")

    if args.bowman_acc is not None:
        print(f"\n  Bowman/LSTM reference accuracy: {args.bowman_acc:.3f}")
    else:
        print("\n  Bowman/LSTM reference accuracy: (pass --bowman_acc <value>)")

    print(f"\n  Loading SNLI dev set from: {args.data_path}")
    examples = load_snli_dev(args.data_path, max_samples=args.max_samples)
    print(f"  Loaded {len(examples)} examples\n")

    all_results = {}
    for strategy in args.strategy:
        print(f"{'─'*W}")
        print(f"  Strategy: {strategy.upper()}")
        print(f"{'─'*W}")
        t0 = time.time()
        results = evaluate(examples, strategy, verbose=args.verbose)
        elapsed = time.time() - t0

        all_results[strategy] = results

        print(f"\n  Accuracy    : {results['accuracy']:.3f}  ({results['correct']}/{results['total']})")
        print(f"  Unparseable : {results['unparseable']} ({results['unparseable_pct']*100:.1f}%)")
        print(f"  Time        : {elapsed:.1f}s  ({elapsed/results['total']:.2f}s/example)")
        print(f"\n  Per-class accuracy:")
        for lbl, (acc, n) in results["per_class"].items():
            print(f"    {lbl:<15}: {acc:.3f}  (n={n})")
        if results["error_sample"]:
            print(f"\n  Sample errors:")
            for p, h, true, pred in results["error_sample"]:
                print(f"    true={true}, pred={pred}")
                print(f"      P: {p[:70]}")
                print(f"      H: {h[:70]}")
        print()

    print(f"{'='*W}")
    print("  FINAL SUMMARY")
    print(f"{'='*W}")
    if args.bowman_acc is not None:
        print(f"  {'Bowman/LSTM':<28}: {args.bowman_acc:.3f}")
    for strategy, r in all_results.items():
        label = f"Llama 3.2 ({strategy})"
        delta = ""
        if args.bowman_acc is not None:
            diff = r["accuracy"] - args.bowman_acc
            delta = f"  ({diff:+.3f} vs Bowman)"
        print(f"  {label:<28}: {r['accuracy']:.3f}{delta}")
    print(f"{'='*W}\n")

    # Save to JSON for the report
    out = {
        "model": MODEL_NAME,
        "n_examples": len(examples),
        "bowman_reference_acc": args.bowman_acc,
        "results": {
            s: {k: v for k, v in r.items() if k != "error_sample"}
            for s, r in all_results.items()
        },
    }
    with open("llm_nli_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("  Results saved to llm_nli_results.json")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Llama 3.2 on SNLI via Ollama",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_path", default="data/snli_1.0/",
                        help="Path to snli_1.0/ directory with snli_1.0_dev.jsonl")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Cap number of dev examples (None = full ~9927)")
    parser.add_argument("--strategy", nargs="+",
                        choices=["direct", "fewshot", "cot"],
                        default=["direct", "fewshot", "cot"],
                        help="Prompting strategy/strategies to run")
    parser.add_argument("--bowman_acc", type=float, default=None,
                        help="Bowman/LSTM val acc from snli_eval.py --eval")
    parser.add_argument("--verbose", action="store_true",
                        help="Print wrong/unparseable examples during eval")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
