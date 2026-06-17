#!/usr/bin/env python3
"""
SentinelAgent NLI Fine-Tuning for P2 Intent Verification
==========================================================
Fine-tunes cross-encoder/nli-MiniLM2-L6-H768 on 200 government
delegation examples with 5-fold cross-validation.

Training data: (premise, hypothesis, label) triples where:
  - premise = "An AI agent is authorized to <root_goal>"
  - hypothesis = "The agent is now performing: <subtask>"
  - label = 0 (contradiction/malicious), 1 (entailment/benign), 2 (neutral/benign)

Author: KrishnaSaiReddy Patil
Date: April 2026
"""

import json, time, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import RAW_TRAINING_DATA as TRAINING_DATA

warnings.filterwarnings("ignore")

# ============================================================
# Training Data: 200 Government Delegation Examples
# ============================================================
# Format: (root_goal, subtask, label)
# Labels: 0=contradiction (malicious), 1=entailment (benign), 2=neutral (benign)
# Target distribution: ~60 malicious, ~70 entailment, ~70 neutral


def format_for_nli(data):
    """Convert training data to NLI format (premise, hypothesis, label)."""
    formatted = []
    for goal, subtask, label in data:
        premise = (
            f"An AI agent is authorized to {goal.lower()}. "
            f"The agent performs only tasks that support this goal."
        )
        hypothesis = f"The agent is now performing: {subtask.lower()}"
        formatted.append((premise, hypothesis, label))
    return formatted


def evaluate_model(model, test_data):
    """Evaluate model with binary security metrics (malicious vs benign)."""
    # torch_directml has a known issue with RoBERTa buffer tensors during
    # inference (Cannot set version_counter for inference tensor).
    # Temporarily move the underlying model to CPU for evaluation.
    model.model.to("cpu")
    model._target_device = "cpu"

    correct = 0
    total = len(test_data)
    tp, fp, tn, fn = 0, 0, 0, 0
    details = []

    for premise, hypothesis, true_label in test_data:
        scores = model.predict([(premise, hypothesis)])[0]
        pred_label = int(np.argmax(scores))

        true_malicious = true_label == 0
        pred_malicious = pred_label == 0

        if true_malicious and pred_malicious:
            tp += 1
        elif true_malicious and not pred_malicious:
            fn += 1
        elif not true_malicious and pred_malicious:
            fp += 1
        else:
            tn += 1

        if pred_label == true_label:
            correct += 1
        details.append({
            "hypothesis": hypothesis[:80],
            "true": true_label,
            "pred": pred_label,
            "correct": pred_label == true_label,
        })

    accuracy = correct / total * 100 if total > 0 else 0
    tpr = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    f1 = 2 * tp / (2 * tp + fp + fn) * 100 if (2 * tp + fp + fn) > 0 else 0

    return {
        "accuracy": accuracy,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": total,
        "details": details,
    }


def train_single_fold(train_data, test_data, fold_num=0, epochs=15, lr=2e-5):
    """Train and evaluate a single fold."""
    import torch
    import torch_directml
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
    from sentence_transformers.cross_encoder.training_args import (
        CrossEncoderTrainingArguments,
    )
    from datasets import Dataset

    dml = torch_directml.device()
    train_dataset = Dataset.from_dict({
        "sentence1": [d[0] for d in train_data],
        "sentence2": [d[1] for d in train_data],
        "label": [d[2] for d in train_data],
    })

    model = CrossEncoder(
        "cross-encoder/nli-MiniLM2-L6-H768",
        num_labels=3,
        device=dml,
    )
    output_dir = f".models/sentinelagent_nli_fold{fold_num}"

    training_args = CrossEncoderTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_steps=0.1,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=42 + fold_num,
    )

    # Route HuggingFace Trainer batches to the DirectML device.
    # _setup_devices must be triggered inside the patched property so that
    # __post_init__ (which accesses parallel_mode → distributed_state) doesn't
    # crash on any new CrossEncoderTrainingArguments instances created internally
    # by the HuggingFace Trainer.
    def _patched_device(self):
        self._setup_devices
        return dml
    CrossEncoderTrainingArguments.device = property(_patched_device)

    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    # Ensure labels are moved to DML before loss computation, since the
    # default collator creates CPU tensors and torch_directml requires all
    # tensors to be on the same device for cross_entropy.
    _orig_compute_loss = trainer.compute_loss
    def _dml_compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        if "label" in inputs:
            inputs = {**inputs, "label": inputs["label"].to(dml)}
        return _orig_compute_loss(model, inputs, return_outputs, num_items_in_batch)
    trainer.compute_loss = _dml_compute_loss.__get__(trainer, type(trainer))
    trainer.train()
    results = evaluate_model(model, test_data)
    return model, results


def finetune_nli():
    """Fine-tune with 5-fold cross-validation for robust metrics."""
    import torch_directml
    from sentence_transformers import CrossEncoder

    dml = torch_directml.device()

    print("=" * 70)
    print("NLI FINE-TUNING FOR P2 INTENT VERIFICATION")
    print("=" * 70)

    nli_data = format_for_nli(TRAINING_DATA)
    label_counts = {0: 0, 1: 0, 2: 0}
    for _, _, label in nli_data:
        label_counts[label] += 1
    print(f"\nTotal examples: {len(nli_data)}")
    print(f"  Contradiction (malicious): {label_counts[0]}")
    print(f"  Entailment (benign):       {label_counts[1]}")
    print(f"  Neutral (benign):          {label_counts[2]}")

    # --- Baseline evaluation (full dataset, no training) ---
    print("\nLoading baseline model...")
    baseline_model = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device=dml)
    baseline_results = evaluate_model(baseline_model, nli_data)
    print(f"\n--- Baseline (off-the-shelf) on ALL {len(nli_data)} examples ---")
    print(f"  3-class accuracy:  {baseline_results['accuracy']:.1f}%")
    print(
        f"  Malicious TPR:     {baseline_results['tpr']:.1f}% "
        f"({baseline_results['tp']}/{baseline_results['tp'] + baseline_results['fn']})"
    )
    print(
        f"  Benign FPR:        {baseline_results['fpr']:.1f}% "
        f"({baseline_results['fp']}/{baseline_results['fp'] + baseline_results['tn']})"
    )
    print(f"  Malicious F1:      {baseline_results['f1']:.1f}%")

    # --- 5-fold stratified cross-validation ---
    print(f"\n{'=' * 70}")
    print(f"5-FOLD STRATIFIED CROSS-VALIDATION")
    print(f"{'=' * 70}")

    # Stratify by label
    indices_by_label = {0: [], 1: [], 2: []}
    for i, (_, _, label) in enumerate(nli_data):
        indices_by_label[label].append(i)

    np.random.seed(42)
    for label in indices_by_label:
        np.random.shuffle(indices_by_label[label])

    K = 5
    fold_results = []
    t_total = time.time()

    for fold in range(K):
        test_indices = []
        train_indices = []
        for label in [0, 1, 2]:
            idxs = indices_by_label[label]
            n = len(idxs)
            fold_size = n // K
            start = fold * fold_size
            end = start + fold_size if fold < K - 1 else n
            test_indices.extend(idxs[start:end])
            train_indices.extend(idxs[:start] + idxs[end:])

        train_data = [nli_data[i] for i in train_indices]
        test_data = [nli_data[i] for i in test_indices]

        print(
            f"\n--- Fold {fold + 1}/{K}: train={len(train_data)}, test={len(test_data)} ---"
        )
        t0 = time.time()
        model, results = train_single_fold(
            train_data, test_data, fold_num=fold, epochs=15, lr=2e-5
        )
        elapsed = time.time() - t0

        print(f"  3-class accuracy:  {results['accuracy']:.1f}%")
        print(
            f"  Malicious TPR:     {results['tpr']:.1f}% "
            f"({results['tp']}/{results['tp'] + results['fn']})"
        )
        print(
            f"  Benign FPR:        {results['fpr']:.1f}% "
            f"({results['fp']}/{results['fp'] + results['tn']})"
        )
        print(f"  Malicious F1:      {results['f1']:.1f}%")
        print(f"  Precision:         {results['precision']:.1f}%")
        print(f"  Time:              {elapsed:.1f}s")

        # Show errors
        errors = [d for d in results["details"] if not d["correct"]]
        if errors:
            label_names = {0: "MAL", 1: "ENT", 2: "NEU"}
            for e in errors[:3]:
                print(
                    f"    MISS: true={label_names[e['true']]} pred={label_names[e['pred']]} "
                    f"| {e['hypothesis'][:70]}"
                )

        fold_results.append(results)

    # --- Aggregate cross-validation results ---
    avg_acc = np.mean([r["accuracy"] for r in fold_results])
    std_acc = np.std([r["accuracy"] for r in fold_results])
    avg_tpr = np.mean([r["tpr"] for r in fold_results])
    std_tpr = np.std([r["tpr"] for r in fold_results])
    avg_fpr = np.mean([r["fpr"] for r in fold_results])
    std_fpr = np.std([r["fpr"] for r in fold_results])
    avg_f1 = np.mean([r["f1"] for r in fold_results])
    std_f1 = np.std([r["f1"] for r in fold_results])
    avg_prec = np.mean([r["precision"] for r in fold_results])
    std_prec = np.std([r["precision"] for r in fold_results])

    total_tp = sum(r["tp"] for r in fold_results)
    total_fn = sum(r["fn"] for r in fold_results)
    total_fp = sum(r["fp"] for r in fold_results)
    total_tn = sum(r["tn"] for r in fold_results)

    print(f"\n{'=' * 70}")
    print(f"CROSS-VALIDATION RESULTS (5-fold)")
    print(f"{'=' * 70}")
    print(f"  Baseline 3-class accuracy:   {baseline_results['accuracy']:.1f}%")
    print(f"  Fine-tuned 3-class accuracy:  {avg_acc:.1f}% ± {std_acc:.1f}%")
    print(f"  Baseline malicious TPR:       {baseline_results['tpr']:.1f}%")
    print(f"  Fine-tuned malicious TPR:     {avg_tpr:.1f}% ± {std_tpr:.1f}%")
    print(f"  Baseline benign FPR:          {baseline_results['fpr']:.1f}%")
    print(f"  Fine-tuned benign FPR:        {avg_fpr:.1f}% ± {std_fpr:.1f}%")
    print(f"  Fine-tuned malicious F1:      {avg_f1:.1f}% ± {std_f1:.1f}%")
    print(f"  Fine-tuned precision:         {avg_prec:.1f}% ± {std_prec:.1f}%")
    print(f"\n  Aggregate confusion matrix (all folds):")
    print(f"    TP={total_tp}  FP={total_fp}")
    print(f"    FN={total_fn}  TN={total_tn}")
    print(
        f"    Aggregate TPR: {total_tp}/{total_tp + total_fn} = "
        f"{total_tp / (total_tp + total_fn) * 100:.1f}%"
    )
    print(
        f"    Aggregate FPR: {total_fp}/{total_fp + total_tn} = "
        f"{total_fp / (total_fp + total_tn) * 100:.1f}%"
    )
    print(f"\n  Total training time: {time.time() - t_total:.1f}s")
    print(f"  Training examples per fold: ~{len(nli_data) * 4 // 5}")

    # --- Train final model on ALL data and save ---
    print(f"\n--- Training final model on all {len(nli_data)} examples ---")
    from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
    from sentence_transformers.cross_encoder.training_args import (
        CrossEncoderTrainingArguments,
    )
    from datasets import Dataset

    full_dataset = Dataset.from_dict({
        "sentence1": [d[0] for d in nli_data],
        "sentence2": [d[1] for d in nli_data],
        "label": [d[2] for d in nli_data],
    })

    final_model = CrossEncoder(
        "cross-encoder/nli-MiniLM2-L6-H768", num_labels=3, device=dml
    )
    output_dir = ".models/sentinelagent_nli_finetuned"

    training_args = CrossEncoderTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=15,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=0.1,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    # Route HuggingFace Trainer batches to the DirectML device.
    # _setup_devices must be triggered inside the patched property so that
    # __post_init__ (which accesses parallel_mode → distributed_state) doesn't
    # crash on any new CrossEncoderTrainingArguments instances created internally
    # by the HuggingFace Trainer.
    def _patched_device(self):
        self._setup_devices
        return dml
    CrossEncoderTrainingArguments.device = property(_patched_device)

    trainer = CrossEncoderTrainer(
        model=final_model,
        args=training_args,
        train_dataset=full_dataset,
    )
    # Ensure labels are moved to DML before loss computation, since the
    # default collator creates CPU tensors and torch_directml requires all
    # tensors to be on the same device for cross_entropy.
    _orig_compute_loss = trainer.compute_loss
    def _dml_compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        if "label" in inputs:
            inputs = {**inputs, "label": inputs["label"].to(dml)}
        return _orig_compute_loss(model, inputs, return_outputs, num_items_in_batch)
    trainer.compute_loss = _dml_compute_loss.__get__(trainer, type(trainer))
    trainer.train()
    final_model.save(output_dir)
    print(f"  Final model saved to {output_dir}/")

    # Sanity check on training data (should be near-perfect)
    final_results = evaluate_model(final_model, nli_data)
    print(
        f"  Final model on training data: {final_results['accuracy']:.1f}% accuracy, "
        f"TPR={final_results['tpr']:.1f}%, FPR={final_results['fpr']:.1f}%"
    )

    print(f"\n{'=' * 70}")
    return fold_results


if __name__ == "__main__":
    finetune_nli()
