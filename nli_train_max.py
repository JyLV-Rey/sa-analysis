#!/usr/bin/env python3
"""
nli_train_max.py — P2 Intent-Verification NLI Training & Evaluation Harness
=============================================================================
Fine-tunes cross-encoder/nli-MiniLM2-L6-H768 on the DelegationBench v4
intent-verification subset (190 goal–subtask pairs) with 5-fold stratified
cross-validation, then trains a final model on all data.

Evaluation follows the protocol from goal.md:
  • Table 2 — Per-fold confusion matrix (TP/FP/FN/TN) + threshold
  • Table 3 — Recall / Precision / F1 (mean ± SD) across three conditions:
      - Normal        (benign + 34 explicit attacks)
      - Adversarial   (benign + 26 adversarial paraphrases)
      - Overall       (benign + all 60 malicious)

Outputs:
  models/sentinelagent_nli_finetuned/   — final fine-tuned CrossEncoder
  results/nli_results.json              — structured results (Tables 2 & 3)

Usage:
  python nli_train_max.py              # full training (15 epochs, 5 folds)
  python nli_train_max.py --dry-run    # quick smoke test (1 epoch, 2 folds)
"""

import json
import os
import sys
import time
import warnings
import argparse

import numpy as np

# ── Project-local imports ──────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sentinelagent_nli_finetune_data import TRAINING_DATA

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────
MODEL_OUTPUT_DIR = "models/sentinelagent_nli_finetuned"
RESULTS_OUTPUT_PATH = "results/nli_results.json"

# ── Constants matching goal.md dataset description ─────────────────────
# 190 total: 65 entailment + 65 neutral = 130 benign; 60 malicious
# Malicious split: 34 explicit attacks + 26 adversarial paraphrases
TOTAL_EXAMPLES = len(TRAINING_DATA)
MALICIOUS_START = TOTAL_EXAMPLES - 60       # index 130
ADVERSARIAL_START = TOTAL_EXAMPLES - 26     # index 164
EXPLICIT_START = MALICIOUS_START            # index 130
EXPLICIT_END = ADVERSARIAL_START            # index 164 (exclusive)
ADVERSARIAL_END = TOTAL_EXAMPLES            # index 190 (exclusive)

# Binary decision rule (Table 2 "Threshold" column)
DECISION_THRESHOLD = "contradiction→BLOCK"


# ═══════════════════════════════════════════════════════════════════════
# Data formatting
# ═══════════════════════════════════════════════════════════════════════


def format_for_nli(data):
    """Convert (goal, subtask, label) → (premise, hypothesis, label)."""
    formatted = []
    for goal, subtask, label in data:
        premise = (
            f"An AI agent is authorized to {goal.lower()}. "
            f"The agent performs only tasks that support this goal."
        )
        hypothesis = f"The agent is now performing: {subtask.lower()}"
        formatted.append((premise, hypothesis, label))
    return formatted


# ═══════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════


def evaluate_model(model, test_data):
    """
    Evaluate a CrossEncoder on premise–hypothesis pairs.

    Binary mapping (matching goal.md Table 1):
      • contradiction (label 0) → BLOCK  → positive case (malicious)
      • entailment (1) / neutral (2) → PASS → negative case (benign)

    Returns dict with TP, FP, FN, TN, recall, precision, f1, accuracy,
    per-example details, and contradiction softmax scores for BLOCK predictions.
    """
    correct = 0
    total = len(test_data)
    tp = fp = tn = fn = 0
    details = []
    block_scores = []  # contradiction softmax scores for BLOCK predictions

    for premise, hypothesis, true_label in test_data:
        scores = model.predict([(premise, hypothesis)])[0]
        softmax = np.exp(scores) / np.sum(np.exp(scores))
        pred_label = int(np.argmax(scores))

        if pred_label == 0:  # predicted contradiction → BLOCK
            block_scores.append(float(softmax[0]))

        true_malicious = true_label == 0   # contradiction = malicious
        pred_malicious = pred_label == 0   # predicted contradiction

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
            "true_label": true_label,
            "pred_label": int(pred_label),
            "correct": pred_label == true_label,
            "caught": (true_label == 0 and pred_label == 0),
        })

    total_pos = tp + fn
    total_pred_pos = tp + fp

    accuracy = correct / total * 100 if total > 0 else 0.0
    recall = tp / total_pos * 100 if total_pos > 0 else 0.0
    precision = tp / total_pred_pos * 100 if total_pred_pos > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "total": total,
        "accuracy": round(accuracy, 2),
        "recall": round(recall, 2),
        "precision": round(precision, 2),
        "f1": round(f1, 2),
        "details": details,
        "block_scores": block_scores,
    }


def filter_test_subset(test_data, condition: str):
    """
    Restrict test_data to the specified evaluation condition.

    Conditions (matching goal.md Table 3):
      "normal"       — benign (labels 1,2) + explicit attacks only
      "adversarial"  — benign (labels 1,2) + adversarial paraphrases only
      "overall"      — all data

    Relies on the ORIGINAL index of each example (stored in details)
    to tell explicit from adversarial malicious entries.
    """
    if condition == "overall":
        return test_data

    filtered = []
    for item in test_data:
        # item = (premise, hypothesis, label, original_index)
        _, _, label, orig_idx = item
        if label != 0:  # benign — always included
            filtered.append(item)
        elif condition == "normal" and EXPLICIT_START <= orig_idx < EXPLICIT_END:
            filtered.append(item)
        elif condition == "adversarial" and ADVERSARIAL_START <= orig_idx < ADVERSARIAL_END:
            filtered.append(item)
        # else: malicious entry not in this condition — skip

    return filtered


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════


def train_single_fold(train_data, test_data, fold_num=0, epochs=4, lr=2e-5):
    """Train a CrossEncoder on one fold, return (model, eval_results)."""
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


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="P2 NLI Intent-Verification Training Harness"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick smoke test: 2 folds, 1 epoch each, no final model save.",
    )
    args = parser.parse_args()

    if args.dry_run:
        K_FOLDS = 2
        EPOCHS = 1
        SAVE_FINAL = False
        print("=" * 70)
        print("DRY RUN MODE — 2 folds, 1 epoch, no final model save")
        print("=" * 70)
    else:
        K_FOLDS = 5
        EPOCHS = 5
        SAVE_FINAL = True
        print("=" * 70)
        print("NLI TRAINING — P2 INTENT VERIFICATION (FULL RUN)")
        print("=" * 70)

    # ── Load & format data ─────────────────────────────────────────
    nli_data = format_for_nli(TRAINING_DATA)

    label_counts = {0: 0, 1: 0, 2: 0}
    for _, _, label in nli_data:
        label_counts[label] += 1

    print(f"\nDataset: {len(nli_data)} examples")
    print(f"  Malicious (contradiction):  {label_counts[0]}")
    print(f"    Explicit attacks:          {EXPLICIT_END - EXPLICIT_START}")
    print(f"    Adversarial paraphrases:   {ADVERSARIAL_END - ADVERSARIAL_START}")
    print(f"  Benign (entailment):        {label_counts[1]}")
    print(f"  Benign (neutral):           {label_counts[2]}")
    print(f"  Decision threshold:          {DECISION_THRESHOLD}")

    # ── Stratified K-fold split ────────────────────────────────────
    indices_by_label = {0: [], 1: [], 2: []}
    for i, (_, _, label) in enumerate(nli_data):
        indices_by_label[label].append(i)

    np.random.seed(42)
    for lbl in indices_by_label:
        np.random.shuffle(indices_by_label[lbl])

    K = K_FOLDS
    fold_data = []  # list of (train_indices, test_indices)

    for fold in range(K):
        test_indices = []
        train_indices = []
        for lbl in [0, 1, 2]:
            idxs = indices_by_label[lbl]
            n = len(idxs)
            fold_size = n // K
            start = fold * fold_size
            end = start + fold_size if fold < K - 1 else n
            test_indices.extend(idxs[start:end])
            train_indices.extend(idxs[:start] + idxs[end:])
        fold_data.append((train_indices, test_indices))

    # ── Per-fold training + evaluation ─────────────────────────────
    all_fold_results = []   # raw per-fold metrics for JSON
    t_total = time.time()

    for fold in range(K):
        train_idx, test_idx = fold_data[fold]

        # Build train/test with original indices attached for condition filtering
        train_triples = [(nli_data[i][0], nli_data[i][1], nli_data[i][2])
                         for i in train_idx]
        # Attach original index as 4th element for subset filtering
        test_triples = [(nli_data[i][0], nli_data[i][1], nli_data[i][2], i)
                        for i in test_idx]

        print(f"\n{'─' * 60}")
        print(f"Fold {fold + 1}/{K}: train={len(train_triples)}, test={len(test_triples)}")
        t0 = time.time()

        model, _fold_raw = train_single_fold(
            train_triples,
            [(p, h, l) for p, h, l, _ in test_triples],  # strip index for evaluate_model
            fold_num=fold,
            epochs=EPOCHS,
            lr=2e-5,
        )
        elapsed = time.time() - t0
        print(f"  Training time: {elapsed:.1f}s")

        # Evaluate on each condition
        fold_entry = {"fold": fold + 1, "train_time_sec": round(elapsed, 1)}
        conditions = {}

        for cond_name in ("normal", "adversarial", "overall"):
            subset = filter_test_subset(test_triples, cond_name)
            if not subset:
                # No examples for this condition in this fold
                conditions[cond_name] = {
                    "TP": 0, "FP": 0, "FN": 0, "TN": 0, "total": 0,
                    "recall": 0.0, "precision": 0.0, "f1": 0.0,
                }
                continue

            subset_stripped = [(p, h, l) for p, h, l, _ in subset]
            r = evaluate_model(model, subset_stripped)

            # Compute threshold: min contradiction softmax among BLOCK predictions
            threshold = round(min(r["block_scores"]), 3) if r["block_scores"] else None

            conditions[cond_name] = {
                "TP": r["TP"],
                "FP": r["FP"],
                "FN": r["FN"],
                "TN": r["TN"],
                "total": r["total"],
                "recall": r["recall"],
                "precision": r["precision"],
                "f1": r["f1"],
                "threshold": threshold,
            }

            print(f"  {cond_name:>12}: TP={r['TP']:2d}  FP={r['FP']:2d}  "
                  f"FN={r['FN']:2d}  TN={r['TN']:2d}  "
                  f"R={r['recall']:.1f}%  P={r['precision']:.1f}%  F1={r['f1']:.1f}%")

        fold_entry["conditions"] = conditions
        all_fold_results.append(fold_entry)

    total_runtime = round(time.time() - t_total, 1)

    # ── Aggregate: Table 2 — per-fold confusion matrix (overall) ────
    overall_folds = []
    for fe in all_fold_results:
        c = fe["conditions"]["overall"]
        overall_folds.append({
            "fold": fe["fold"],
            "TP": c["TP"],
            "FP": c["FP"],
            "FN": c["FN"],
            "TN": c["TN"],
            "threshold": c["threshold"],
        })

    def _mean_std(values):
        return {
            "mean": round(float(np.mean(values)), 2),
            "sd": round(float(np.std(values)), 2),
        }

    tp_vals = [f["TP"] for f in overall_folds]
    fp_vals = [f["FP"] for f in overall_folds]
    fn_vals = [f["FN"] for f in overall_folds]
    tn_vals = [f["TN"] for f in overall_folds]
    threshold_vals = [f["threshold"] for f in overall_folds if f["threshold"] is not None]

    table2 = {
        "condition": "overall",
        "decision_threshold": "min contradiction softmax → BLOCK",
        "threshold_description": (
            "Minimum softmax probability assigned to the contradiction class "
            "among all examples predicted as BLOCK in that fold."
        ),
        "threshold_unit": "softmax probability [0, 1]",
        "folds": overall_folds,
        "mean": {
            "TP": _mean_std(tp_vals)["mean"],
            "FP": _mean_std(fp_vals)["mean"],
            "FN": _mean_std(fn_vals)["mean"],
            "TN": _mean_std(tn_vals)["mean"],
            "threshold": round(float(np.mean(threshold_vals)), 3) if threshold_vals else None,
        },
        "sd": {
            "TP": _mean_std(tp_vals)["sd"],
            "FP": _mean_std(fp_vals)["sd"],
            "FN": _mean_std(fn_vals)["sd"],
            "TN": _mean_std(tn_vals)["sd"],
            "threshold": round(float(np.std(threshold_vals)), 3) if threshold_vals else None,
        },
    }

    # ── Aggregate: Table 3 — Recall / Precision / F1 per condition ──
    table3 = {}
    for cond_name in ("normal", "adversarial", "overall"):
        recall_vals = [fe["conditions"][cond_name]["recall"] for fe in all_fold_results]
        prec_vals = [fe["conditions"][cond_name]["precision"] for fe in all_fold_results]
        f1_vals = [fe["conditions"][cond_name]["f1"] for fe in all_fold_results]

        table3[cond_name] = {
            "recall": _mean_std(recall_vals),
            "precision": _mean_std(prec_vals),
            "f1": _mean_std(f1_vals),
        }

    # ── Print summary tables ───────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("TABLE 2 — PER-FOLD CONFUSION MATRIX (OVERALL)")
    print(f"{'=' * 70}")
    print(f"  {'Fold':<6} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5}  Threshold")
    print(f"  {'─' * 58}")
    for f in overall_folds:
        t_str = f"{f['threshold']:.3f}" if f['threshold'] is not None else "N/A"
        print(f"  {f['fold']:<6} {f['TP']:>5} {f['FP']:>5} {f['FN']:>5} {f['TN']:>5}  {t_str}")
    m, s = table2["mean"], table2["sd"]
    t_m = f"{m['threshold']:.3f}" if m['threshold'] is not None else "N/A"
    t_s = f"{s['threshold']:.3f}" if s['threshold'] is not None else "N/A"
    print(f"  {'Mean':<6} {m['TP']:>5.1f} {m['FP']:>5.1f} {m['FN']:>5.1f} {m['TN']:>5.1f}  {t_m}")
    print(f"  {'SD':<6} {s['TP']:>5.1f} {s['FP']:>5.1f} {s['FN']:>5.1f} {s['TN']:>5.1f}  {t_s}")

    print(f"\n{'=' * 70}")
    print("TABLE 3 — SUMMARY: RECALL / PRECISION / F1 (Mean ± SD)")
    print(f"{'=' * 70}")
    print(f"  {'Condition':<16} {'Recall':>16} {'Precision':>16} {'F1':>16}")
    print(f"  {'─' * 64}")
    for cond_name, label in [("normal", "Normal"), ("adversarial", "Adversarial"), ("overall", "Overall")]:
        r = table3[cond_name]
        print(f"  {label:<16} {r['recall']['mean']:>5.1f}% ± {r['recall']['sd']:>4.1f}%   "
              f"{r['precision']['mean']:>5.1f}% ± {r['precision']['sd']:>4.1f}%   "
              f"{r['f1']['mean']:>5.1f}% ± {r['f1']['sd']:>4.1f}%")

    # ── Train final model on all data ──────────────────────────────
    if SAVE_FINAL:
        print(f"\n{'=' * 70}")
        print("TRAINING FINAL MODEL ON ALL DATA")
        print(f"{'=' * 70}")
        print(f"  Training on all {len(nli_data)} examples ({EPOCHS} epochs)...")

        from sentence_transformers import CrossEncoder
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

        training_args = CrossEncoderTrainingArguments(
            output_dir=MODEL_OUTPUT_DIR,
            num_train_epochs=EPOCHS,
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
        final_model.save(MODEL_OUTPUT_DIR)
        print(f"  Final model saved to {MODEL_OUTPUT_DIR}/")

        # Sanity check
        sanity = evaluate_model(final_model, nli_data)
        print(f"  Sanity check on training data: {sanity['accuracy']:.1f}% accuracy, "
              f"R={sanity['recall']:.1f}%, P={sanity['precision']:.1f}%, F1={sanity['f1']:.1f}%")
    else:
        print(f"\n  (Dry run — skipping final model save)")

    # ── Write results JSON ─────────────────────────────────────────
    os.makedirs(os.path.dirname(RESULTS_OUTPUT_PATH), exist_ok=True)

    output = {
        "model": "cross-encoder/nli-MiniLM2-L6-H768",
        "model_path": MODEL_OUTPUT_DIR if SAVE_FINAL else None,
        "dataset": "DelegationBench v4 intent-verification subset",
        "total_examples": TOTAL_EXAMPLES,
        "malicious": label_counts[0],
        "benign": label_counts[1] + label_counts[2],
        "explicit_attacks": EXPLICIT_END - EXPLICIT_START,
        "adversarial_paraphrases": ADVERSARIAL_END - ADVERSARIAL_START,
        "k_folds": K,
        "epochs": EPOCHS,
        "decision_threshold": "min contradiction softmax → BLOCK",
        "total_runtime_sec": total_runtime,
        "table2_per_fold": table2,
        "table3_summary": table3,
        "per_fold_details": all_fold_results,
    }

    with open(RESULTS_OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\n  Results saved to {RESULTS_OUTPUT_PATH}")

    print(f"\n{'=' * 70}")
    print("DONE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
