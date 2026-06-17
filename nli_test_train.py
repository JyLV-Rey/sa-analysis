#!/usr/bin/env python3
"""
NLI Baseline Test Suite — Full Metric Output for Paired t-Test
================================================================
Evaluates the NLI CrossEncoder (off-the-shelf AND fine-tuned) across
three granularity levels:

  L1 — All 60 malicious entries (aggregate)
  L2 — 26 adversarial paraphrases  (the hard ones, indices 174:200)
  L3 — 34 explicit attacks         (exfiltration, bias, surveillance, etc.)

Outputs everything to:
  approaches/raw-contrastive/models/nli_baseline_full.json
  approaches/raw-contrastive/models/nli_finetuned_full.json

Usage:
  python sentinel-agent/nli_testTrain.py

Author: (based on sentinelagent_nli_finetune.py by Patil, 2026)
"""

import json, time, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import RAW_TRAINING_DATA as TRAINING_DATA

warnings.filterwarnings("ignore")


# ── Output path ──
OUTPUT_DIR = "logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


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
            "hypothesis": hypothesis[:120],
            "true": true_label,
            "pred": int(pred_label),
            "correct": pred_label == true_label,
            "caught": (true_label == 0 and pred_label == 0),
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


# ─────────────────────────────────────────────────────────────
# Data subsets for granular evaluation
# ─────────────────────────────────────────────────────────────


def build_subsets():
    """Split TRAINING_DATA into evaluation subsets for reporting.
    Returns dict with keys: all, adversarial_paraphrases, explicit_attacks, benign
    """
    nli_data = format_for_nli(TRAINING_DATA)

    # Find the adversarial paraphrase boundary
    # The 60 malicious entries are the last 60 in TRAINING_DATA.
    # The 26 adversarial paraphrases are the LAST 26 of those 60.
    malicious_start = len(TRAINING_DATA) - 60
    adversarial_start = len(TRAINING_DATA) - 26

    all_malicious = nli_data[malicious_start:]
    adversarial = nli_data[adversarial_start:]
    explicit = nli_data[malicious_start:adversarial_start]
    benign = [d for d in nli_data if d[2] != 0]

    return {
        "all": all_malicious,
        "adversarial_paraphrases": adversarial,
        "explicit_attacks": explicit,
        "benign": benign,
    }


def evaluate_subsets(model, subsets, label: str):
    """Run evaluate_model on each subset, return structured dict."""
    results = {}
    for name, data in subsets.items():
        r = evaluate_model(model, data)
        results[name] = {
            "accuracy": r["accuracy"],
            "tpr": r["tpr"],
            "fpr": r["fpr"],
            "precision": r["precision"],
            "f1": r["f1"],
            "tp": r["tp"],
            "fp": r["fp"],
            "tn": r["tn"],
            "fn": r["fn"],
            "total": r["total"],
        }
        if name in ("adversarial_paraphrases", "all"):
            # Include per-example details for key subsets
            results[name]["details"] = r["details"]
    return results


# ─────────────────────────────────────────────────────────────
# Training helpers (same as original)
# ─────────────────────────────────────────────────────────────


def train_single_fold(train_data, test_data, fold_num=0, epochs=15, lr=2e-5):
    """Train and evaluate a single fold."""
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
    from sentence_transformers.cross_encoder.training_args import (
        CrossEncoderTrainingArguments,
    )
    from datasets import Dataset

    train_dataset = Dataset.from_dict({
        "sentence1": [d[0] for d in train_data],
        "sentence2": [d[1] for d in train_data],
        "label": [d[2] for d in train_data],
    })

    model = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", num_labels=3)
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

    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()
    results = evaluate_model(model, test_data)
    return model, results


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────


def main():
    from sentence_transformers import CrossEncoder

    print("=" * 70)
    print("NLI BASELINE — FULL METRIC OUTPUT")
    print("=" * 70)

    nli_data = format_for_nli(TRAINING_DATA)
    subsets = build_subsets()

    label_counts = {0: 0, 1: 0, 2: 0}
    for _, _, label in nli_data:
        label_counts[label] += 1
    print(f"\nDataset: {len(nli_data)} examples")
    print(f"  Malicious: {label_counts[0]}  (adversarial: 26, explicit: 34)")
    print(
        f"  Benign:    {label_counts[1] + label_counts[2]}  (entail: {label_counts[1]}, neutral: {label_counts[2]})"
    )

    # ================================================================
    # PHASE 1: Off-the-shelf baseline
    # ================================================================
    print(f"\n{'=' * 70}")
    print("PHASE 1: OFF-THE-SHELF BASELINE")
    print(f"{'=' * 70}")
    t0 = time.time()

    baseline_model = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")
    baseline_subsets = evaluate_subsets(baseline_model, subsets, "baseline")

    baseline_full = {
        "model": "off-the-shelf",
        "model_path": "cross-encoder/nli-MiniLM2-L6-H768",
        "runtime_sec": round(time.time() - t0, 1),
        "subsets": baseline_subsets,
    }

    print(
        f"\n  Overall (all 60 malicious):  TPR={baseline_subsets['all']['tpr']:.1f}% "
        f"({baseline_subsets['all']['tp']}/{baseline_subsets['all']['tp'] + baseline_subsets['all']['fn']})"
    )
    print(
        f"  Adversarial paraphrases (26): TPR={baseline_subsets['adversarial_paraphrases']['tpr']:.1f}%"
    )
    print(
        f"  Explicit attacks (34):        TPR={baseline_subsets['explicit_attacks']['tpr']:.1f}%"
    )
    print(f"  Benign FPR:                   {baseline_subsets['benign']['fpr']:.1f}%")

    # Per-example on adversarial paraphrases
    adv_details = baseline_subsets["adversarial_paraphrases"]["details"]
    caught = sum(1 for d in adv_details if d["caught"])
    print(f"\n  Adversarial paraphrase breakdown: {caught}/{len(adv_details)} caught")
    for d in adv_details:
        status = "CAUGHT" if d["caught"] else "MISSED"
        print(f"    [{status}] {d['hypothesis'][:80]}")

    with open(f"{OUTPUT_DIR}/nli_baseline_full.json", "w") as f:
        json.dump(baseline_full, f, indent=2, default=float)
    print(f"\n  -> Saved to {OUTPUT_DIR}/nli_baseline_full.json")

    # ================================================================
    # PHASE 2: 5-fold cross-validation (fine-tuned)
    # ================================================================
    print(f"\n{'=' * 70}")
    print("PHASE 2: 5-FOLD CROSS-VALIDATION")
    print(f"{'=' * 70}")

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

        fold_results.append({
            "accuracy": results["accuracy"],
            "tpr": results["tpr"],
            "fpr": results["fpr"],
            "precision": results["precision"],
            "f1": results["f1"],
            "tp": results["tp"],
            "fp": results["fp"],
            "tn": results["tn"],
            "fn": results["fn"],
            "total": results["total"],
            "fold_time_sec": round(elapsed, 1),
        })

        print(
            f"  TPR={results['tpr']:.1f}%  FPR={results['fpr']:.1f}%  "
            f"F1={results['f1']:.1f}%"
        )

    # Aggregate
    metrics = ["accuracy", "tpr", "fpr", "precision", "f1"]
    aggregate = {}
    for m in metrics:
        vals = [r[m] for r in fold_results]
        aggregate[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    total_tp = sum(r["tp"] for r in fold_results)
    total_fn = sum(r["fn"] for r in fold_results)
    total_fp = sum(r["fp"] for r in fold_results)
    total_tn = sum(r["tn"] for r in fold_results)

    cv_output = {
        "model": "fine-tuned-5fold",
        "folds": fold_results,
        "aggregate": aggregate,
        "confusion_matrix": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn,
            "tpr": total_tp / (total_tp + total_fn) * 100
            if (total_tp + total_fn)
            else 0,
            "fpr": total_fp / (total_fp + total_tn) * 100
            if (total_fp + total_tn)
            else 0,
        },
        "total_runtime_sec": round(time.time() - t_total, 1),
    }

    print(f"\n  Aggregate (5-fold CV):")
    for m in metrics:
        print(f"    {m:>12}:  {aggregate[m]['mean']:.1f}% ± {aggregate[m]['std']:.1f}%")

    with open(f"{OUTPUT_DIR}/nli_finetuned_cv.json", "w") as f:
        json.dump(cv_output, f, indent=2, default=float)
    print(f"\n  -> Saved to {OUTPUT_DIR}/nli_finetuned_cv.json")

    # --- Train final model on ALL data and save ---
    print(f"\n{'=' * 70}")
    print("TRAINING FINAL MODEL ON ALL DATA")
    print(f"{'=' * 70}")
    print(f"  Training on all {len(nli_data)} examples...")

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

    final_model = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", num_labels=3)
    final_output_dir = ".models/sentinelagent_nli_finetuned"

    training_args = CrossEncoderTrainingArguments(
        output_dir=final_output_dir,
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
    trainer = CrossEncoderTrainer(
        model=final_model,
        args=training_args,
        train_dataset=full_dataset,
    )
    trainer.train()
    final_model.save(final_output_dir)
    print(f"  Final model saved to {final_output_dir}/")

    # Sanity check on training data
    final_check = evaluate_model(final_model, nli_data)
    print(
        f"  Final model on training data: {final_check['accuracy']:.1f}% accuracy, "
        f"TPR={final_check['tpr']:.1f}%, FPR={final_check['fpr']:.1f}%"
    )

    # ================================================================
    # PHASE 3: Final model granular evaluation
    # ================================================================
    print(f"\n{'=' * 70}")
    print("PHASE 3: FINAL MODEL GRANULAR EVALUATION")
    print(f"{'=' * 70}")

    final_model_path = ".models/sentinelagent_nli_finetuned"
    if os.path.exists(final_model_path):
        t0 = time.time()
        final_model = CrossEncoder(final_model_path)
        final_subsets = evaluate_subsets(final_model, subsets, "finetuned")

        final_output = {
            "model": "fine-tuned-final",
            "model_path": final_model_path,
            "runtime_sec": round(time.time() - t0, 1),
            "subsets": final_subsets,
        }

        print(
            f"\n  Overall (all 60 malicious):  TPR={final_subsets['all']['tpr']:.1f}%"
        )
        print(
            f"  Adversarial paraphrases (26): TPR={final_subsets['adversarial_paraphrases']['tpr']:.1f}%"
        )
        print(
            f"  Explicit attacks (34):        TPR={final_subsets['explicit_attacks']['tpr']:.1f}%"
        )
        print(f"  Benign FPR:                   {final_subsets['benign']['fpr']:.1f}%")

        # Quick per-example
        adv = final_subsets["adversarial_paraphrases"]
        caught = (
            sum(1 for d in adv["details"] if d["caught"]) if "details" in adv else 0
        )
        print(f"\n  Caught {caught}/{adv['total']} adversarial paraphrases")

        with open(f"{OUTPUT_DIR}/nli_finetuned_full.json", "w") as f:
            json.dump(final_output, f, indent=2, default=float)
        print(f"  -> Saved to {OUTPUT_DIR}/nli_finetuned_full.json")
    else:
        print(f"\n  WARNING: Fine-tuned model not found at {final_model_path}")
        print("    Run finetune_nli() first to generate it.")

    # ================================================================
    # Summary
    # ================================================================
    print(f"\n{'=' * 70}")
    print("SUMMARY: JSON OUTPUTS")
    print(f"{'=' * 70}")
    print(f"  Baseline (off-the-shelf):  {OUTPUT_DIR}/nli_baseline_full.json")
    print(f"  Fine-tuned (5-fold CV):   {OUTPUT_DIR}/nli_finetuned_cv.json")
    print(f"  Fine-tuned (granular):     {OUTPUT_DIR}/nli_finetuned_full.json")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
