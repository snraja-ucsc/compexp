"""
finetune_llama_nli.py
---------------------
Finetunes LLaMA 3.2 1B on SNLI for NLI classification using LoRA.
Uses HuggingFace AutoModelForSequenceClassification + PEFT (LoRA).
Optimised for Mac M4 with MPS backend (24GB unified memory).

Usage:
    # Install dependencies first (see bottom of file)
    python finetune_llama_nli.py \
        --data_path data/snli_1.0/ \
        --model_name meta-llama/Llama-3.2-1B \
        --output_dir models/llama_nli/ \
        --epochs 3 \
        --batch_size 8 \
        --max_train_samples 50000

Requirements:
    pip install transformers peft datasets accelerate torch scikit-learn

HuggingFace login required (LLaMA is a gated model):
    huggingface-cli login
"""

import argparse
import json
import os
import time
import numpy as np
import torch
from pathlib import Path

# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Finetune LLaMA 3.2 for NLI classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_path", default="data/snli_1.0/",
                        help="Path to snli_1.0/ directory")
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-1B",
                        help="HuggingFace model ID")
    parser.add_argument("--output_dir", default="models/llama_nli/",
                        help="Where to save the finetuned model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Per-device batch size (reduce to 4 if OOM)")
    parser.add_argument("--max_length", type=int, default=64,
                        help="Max token length for premise + hypothesis")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--max_train_samples", type=int, default=10000,
                        help="Cap training examples (full SNLI train = ~550k)")
    parser.add_argument("--max_eval_samples", type=int, default=5000,
                        help="Cap dev examples for faster eval during training")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank (higher = more params, slower)")
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--bowman_acc", type=float, default=0.775,
                        help="Bowman reference accuracy for comparison")
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip training, just evaluate a saved model")
    return parser.parse_args()


# ── Label maps (matches compexp/nli convention) ───────────────────────────────

LABEL2ID = {"entailment": 0, "neutral": 1, "contradiction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = 3


# ── Data loading ──────────────────────────────────────────────────────────────

def load_snli_jsonl(path, split, max_samples=None):
    """Load SNLI from raw jsonl files."""
    fpath = Path(path) / f"snli_1.0_{split}.jsonl"
    if not fpath.exists():
        raise FileNotFoundError(f"Not found: {fpath}")

    examples = []
    with open(fpath) as f:
        for line in f:
            ex = json.loads(line)
            if ex["gold_label"] not in LABEL2ID:
                continue  # skip '-' examples
            examples.append({
                "premise":    ex["sentence1"],
                "hypothesis": ex["sentence2"],
                "label":      LABEL2ID[ex["gold_label"]],
            })
            if max_samples and len(examples) >= max_samples:
                break
    return examples


def make_hf_dataset(examples, tokenizer, max_length):
    """Convert list of dicts to a HuggingFace Dataset with tokenization."""
    from datasets import Dataset

    def tokenize(batch):
        return tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    ds = Dataset.from_list(examples)
    ds = ds.map(tokenize, batched=True, batch_size=500,
                desc="Tokenizing")
    ds = ds.rename_column("label", "labels")
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, classification_report
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    report = classification_report(
        labels, preds,
        target_names=["entailment", "neutral", "contradiction"],
        output_dict=True,
    )
    return {
        "accuracy": acc,
        "entailment_f1":    report["entailment"]["f1-score"],
        "neutral_f1":       report["neutral"]["f1-score"],
        "contradiction_f1": report["contradiction"]["f1-score"],
    }


# ── LLaMA MLP activation capture ──────────────────────────────────────────────

class MLPActivationRecorder:
    """Collects the first N final-token MLP activations during eval/inference."""

    def __init__(self, n_neurons=20):
        self.n_neurons = n_neurons
        self.batches = []

    def hook(self, module, inputs, output):
        # The final transformer block MLP is selected because it is the last
        # feed-forward transformation before the classifier consumes the LLaMA
        # sequence representation. This keeps the analysis on MLP units, not
        # attention heads, and makes it close to the classification decision.
        hidden = output[0] if isinstance(output, tuple) else output

        # For sequence classification, the final token carries the composed
        # premise+hypothesis representation used by decoder-only LLaMA models.
        # We store only output[:, -1, :] and only the first 20 neurons to keep
        # the activation file small and MPS-friendly.
        final_token = hidden[:, -1, :self.n_neurons]
        self.batches.append(final_token.detach().float().cpu())

    def tensor(self):
        if not self.batches:
            return None
        return torch.cat(self.batches, dim=0)


def get_final_mlp_layer(model):
    """
    Return the last LLaMA MLP layer.

    LoRA remains compatible with this analysis because PEFT inserts small
    trainable adapter weights into the base model modules; forward hooks still
    observe the actual post-LoRA activations produced by the wrapped model.
    """
    try:
        return model.model.layers[-1].mlp
    except AttributeError:
        # PEFT wraps the sequence classifier, so the required LLaMA path lives
        # one level deeper after get_peft_model(...).
        return model.base_model.model.model.layers[-1].mlp


def save_llama_compositional_explanations(
    activations,
    examples,
    pred_labels,
    output_path,
    n_neurons=20,
    top_k=5,
):
    """
    Minimal LLM adaptation of the Task 2/4 explanation idea.

    The LSTM pipeline explains hidden units against hand-built token/sentence
    features. Here each LLaMA MLP neuron is summarized by the SNLI examples
    that activate it most strongly, plus its mean activation over the eval set.
    """
    n_units = min(n_neurons, activations.shape[1])
    records = []

    for neuron_idx in range(n_units):
        neuron_acts = activations[:, neuron_idx]
        k = min(top_k, neuron_acts.shape[0])
        top_values, top_indices = torch.topk(neuron_acts, k=k)

        top_examples = []
        for value, example_idx in zip(top_values.tolist(), top_indices.tolist()):
            ex = examples[example_idx]
            top_examples.append({
                "activation": float(value),
                "premise": ex["premise"],
                "hypothesis": ex["hypothesis"],
                "gold_label": ID2LABEL[ex["label"]],
                "predicted_label": ID2LABEL[int(pred_labels[example_idx])],
            })

        records.append({
            "neuron_index": neuron_idx,
            "average_activation": float(neuron_acts.mean().item()),
            "top_activating_examples": top_examples,
        })

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2)

    return records


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        DataCollatorWithPadding,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    # ── Device setup ──────────────────────────────────────────────────────────
    if torch.backends.mps.is_available():
        device = "mps"
        print("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = "cuda"
        print("Using CUDA GPU")
    else:
        device = "cpu"
        print("Using CPU (slow)")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # LLaMA has no pad token by default — use eos token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Data ──────────────────────────────────────────────────────────────────
    print(f"\nLoading SNLI data from: {args.data_path}")
    train_examples = load_snli_jsonl(args.data_path, "train",
                                     max_samples=args.max_train_samples)
    dev_examples   = load_snli_jsonl(args.data_path, "dev",
                                     max_samples=args.max_eval_samples)
    print(f"  Train: {len(train_examples)} examples")
    print(f"  Dev:   {len(dev_examples)} examples")

    print("Tokenizing datasets...")
    train_ds = make_hf_dataset(train_examples, tokenizer, args.max_length)
    dev_ds   = make_hf_dataset(dev_examples,   tokenizer, args.max_length)

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\nLoading model: {args.model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        dtype=torch.float32,   # float32 for MPS stability
        ignore_mismatched_sizes=True,
    )

    # Fix pad token in model config
    model.config.pad_token_id = tokenizer.pad_token_id

    # ── LoRA ──────────────────────────────────────────────────────────────────
    print("Applying LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        # Target the attention projection layers
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training arguments ────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",           # disable wandb
        use_mps_device=(device == "mps"),
        dataloader_num_workers=0,   # MPS requires 0 workers
        fp16=False,                 # MPS doesn't support fp16
        bf16=True,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    if not args.eval_only:
        print(f"\n{'='*60}")
        print("Starting finetuning...")
        print(f"{'='*60}\n")
        t0 = time.time()
        trainer.train()
        elapsed = time.time() - t0
        print(f"\nTraining complete in {elapsed/60:.1f} minutes")
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Model saved to: {args.output_dir}")

    # ── Final evaluation ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Final Evaluation on full dev set")
    print(f"{'='*60}")

    # Eval on full dev set (not capped)
    full_dev = load_snli_jsonl(args.data_path, "dev")
    full_dev_ds = make_hf_dataset(full_dev, tokenizer, args.max_length)

    activation_recorder = MLPActivationRecorder(n_neurons=20)
    final_mlp = get_final_mlp_layer(model)
    hook_handle = final_mlp.register_forward_hook(activation_recorder.hook)
    try:
        pred_output = trainer.predict(full_dev_ds, metric_key_prefix="eval")
    finally:
        hook_handle.remove()

    results = pred_output.metrics
    logits = pred_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    pred_labels = np.argmax(logits, axis=-1)

    mlp_activations = activation_recorder.tensor()
    if mlp_activations is None:
        raise RuntimeError("No MLP activations were captured during evaluation.")

    activations_path = Path(args.output_dir) / "mlp_activations.pt"
    torch.save(mlp_activations, activations_path)
    print(f"MLP activations saved to: {activations_path}")

    explanations_path = Path(args.output_dir) / "llama_compositional_explanations.json"
    explanation_records = save_llama_compositional_explanations(
        mlp_activations,
        full_dev,
        pred_labels,
        explanations_path,
        n_neurons=20,
    )
    print(f"LLM compositional explanations saved to: {explanations_path}")

    llama_acc = results["eval_accuracy"]

    print(f"\n{'='*60}")
    print("  FINAL COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Bowman LSTM':<30} {args.bowman_acc:.3f}")
    print(f"  {'LLaMA 3.2 1B + LoRA':<30} {llama_acc:.3f}  "
          f"({'↑' if llama_acc > args.bowman_acc else '↓'}"
          f"{abs(llama_acc - args.bowman_acc):.3f} vs Bowman)")
    print(f"  Entailment F1:    {results['eval_entailment_f1']:.3f}")
    print(f"  Neutral F1:       {results['eval_neutral_f1']:.3f}")
    print(f"  Contradiction F1: {results['eval_contradiction_f1']:.3f}")
    print(f"{'='*60}\n")

    # Save results to JSON
    out = {
        "model": args.model_name,
        "lora_r": args.lora_r,
        "epochs": args.epochs,
        "train_samples": len(train_examples),
        "bowman_acc": args.bowman_acc,
        "llama_acc": llama_acc,
        "full_results": {k: float(v) for k, v in results.items()},
        "mlp_activations_path": str(activations_path),
        "llama_compositional_explanations_path": str(explanations_path),
        "n_explained_neurons": len(explanation_records),
    }
    results_path = Path(args.output_dir) / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args)


# ── SETUP INSTRUCTIONS ────────────────────────────────────────────────────────
# Run these in your nli_env virtual environment:
#
# 1. Activate env:
#    source ~/nli_env/bin/activate
#
# 2. Install dependencies:
#    pip install transformers peft datasets accelerate scikit-learn
#
# 3. Login to HuggingFace (needed for gated LLaMA model):
#    huggingface-cli login
#    (get token from https://huggingface.co/settings/tokens)
#    (accept LLaMA license at https://huggingface.co/meta-llama/Llama-3.2-1B)
#
# 4. Run finetuning (from compexp/nli/code/):
#    python finetune_llama_nli.py \
#        --data_path data/snli_1.0/ \
#        --output_dir models/llama_nli/ \
#        --epochs 3 \
#        --batch_size 8 \
#        --max_train_samples 50000
#
# Estimated time on M4 with MPS: ~60-90 minutes for 50k samples, 3 epochs
# To go faster: reduce --max_train_samples to 20000 (~25-30 min)
# To go slower but more accurate: use --max_train_samples 0 (full 550k, ~8-10h)
