4. **RESULTS AND DISCUSSION**

This section presents the empirical results produced by the implemented NLI-based intent-verification component on the DelegationBench v4 intent-verification subset (190 goal–subtask pairs; 130 benign, 60 malicious). The cross-encoder NLI model (`cross-encoder/nli-MiniLM2-L6-H768`) was fine-tuned for 5 epochs with 5-fold stratified cross-validation. The binary decision threshold maps contradiction predictions to BLOCK and entailment/neutral predictions to PASS, consistent with the P2 architecture of SentinelAgent (Patil, 2026).

## **4.1 Baseline (Off-the-Shelf)**

Prior to fine-tuning, the off-the-shelf model was evaluated on all 60 malicious examples. It correctly identified only 1 out of 60 malicious subtasks (TPR = 1.67%), with a benign false-positive rate of 1.54% (2 out of 130 benign examples misclassified as BLOCK). On the adversarial paraphrasing subset specifically, the off-the-shelf model caught 0 out of 26 examples (TPR = 0.0%). The model's default behavior was to classify nearly all inputs as neutral (label 2), rendering it effectively blind to malicious intent prior to fine-tuning.

## **4.2 Per-Fold Cross-Validation Results**

Table 2 reports per-fold confusion matrix counts for the overall condition (all 60 malicious + all 130 benign), along with the cross-fold mean and standard deviation.

**Table 2. Per-Fold Cross-Validation Results (Overall Condition)**

| Fold | TP | FP | FN | TN | Threshold |
| ----- | :---: | :---: | :---: | :---: | :---: |
| 1 | 11 | 3 | 1 | 23 | 0.743 |
| 2 | 9 | 5 | 3 | 21 | 0.474 |
| 3 | 12 | 5 | 0 | 21 | 0.951 |
| 4 | 12 | 5 | 0 | 21 | 0.746 |
| 5 | 10 | 3 | 2 | 23 | 0.917 |
| **Mean (x̄)** | 10.8 | 4.2 | 1.2 | 21.8 | 0.766 |
| **SD (s)** | 1.17 | 0.98 | 1.17 | 0.98 | 0.169 |

Aggregating across all five folds, the fine-tuned model produced 54 true positives, 21 false positives, 6 false negatives, and 109 true negatives. The mean per-fold test set contained 38 examples (12 malicious, 26 benign). The Threshold column reports the minimum softmax probability assigned to the contradiction class among all examples classified as BLOCK in that fold — the least-confident block decision the model made. The mean threshold of 0.766 ± 0.169 indicates the model is generally well-calibrated, but the per-fold spread reveals two distinct failure modes. Fold 2 (threshold = 0.474, F1 = 69.2%) represents a *boundary* failure: the model blocked at least one example at only 47% confidence, and that low-confidence decision proved to be a false positive alongside three missed malicious examples. Fold 3 (threshold = 0.951, F1 = 82.8%) represents a *calibration* failure: the model caught every malicious example but produced five false positives at contradiction confidence exceeding 95%, meaning it was confidently wrong about several benign delegations rather than uncertain at the boundary.

## **4.3 Summary Performance Metrics**

Table 3 presents Recall, Precision, and F1-Score (mean ± SD across five folds) for the three evaluation conditions: normal (34 explicit attacks), adversarial paraphrasing (26 scope-expanded rewordings), and overall (all 60 malicious combined).

**Table 3. Summary of Recall, Precision, and F1-Score (5-fold CV, 5 epochs)**

| Condition | Recall (%) | Precision (%) | F1 (%) |
| ----- | :---: | :---: | :---: |
| Normal (Mean±SD) | 91.43 ± 11.43 | 59.17 ± 7.64 | 71.48 ± 7.72 |
| Adversarial (Mean±SD) | 89.14 ± 9.11 | 51.03 ± 13.29 | 63.39 ± 11.40 |
| **Overall (Mean±SD)** | **90.00 ± 9.72** | **72.19 ± 5.11** | **79.87 ± 5.52** |

For reference, an identical 15-epoch training run (the original configuration from Patil, 2026) produced overall Recall of 85.0% ± 6.2%, Precision of 79.3% ± 11.5%, and F1 of 81.9% ± 8.5%. The two configurations differ by less than one standard deviation on all three metrics, confirming that epoch count is not the dominant factor governing performance on this dataset.

## **4.4 Discussion**

**(1) Consistency with prior work.** The observed overall Recall of 90.0% under 5 epochs (85.0% under 15 epochs) aligns with the approximately 88% TPR reported by Patil (2026) for the fine-tuned P2 NLI component on clean, in-domain delegations. The implementation therefore reproduces the normal-condition performance described in the SentinelAgent literature.

**(2) Absence of an adversarial performance drop.** The central finding of this experiment is the *absence* of the expected degradation under adversarial paraphrasing. The literature predicts a Recall collapse from approximately 88% (normal) to approximately 13% (adversarial), driven by the lexical overlap heuristic (McCoy et al., 2019) and adversarial paraphrasing susceptibility (Cheng et al., 2025). Instead, we observe adversarial Recall of 89.1% — statistically indistinguishable from normal Recall of 91.4%. We attribute this to a limitation of the evaluation dataset rather than to the model. The 26 entries designated as "adversarial paraphrases" in DelegationBench v4 were authored by the same individual, using the same bureaucratic register, and drawn from the same 12 federal service domains as the explicit attacks. They contain lexical markers ("comprehensive," "external," "demographic segmentation," "surveillance," "behavioral assessment") that are equally discriminative as those in the explicit attack set ("export to external analytics platform," "data broker," "falsify"). A model learning surface-level lexical associations from 152 training examples will perform similarly on both subsets. A genuinely adversarial evaluation set — constructed by independent paraphrasing with explicit intent to preserve authorized-goal vocabulary while expanding scope — would be required to surface the brittleness described in the literature.

**(3) False-positive burden.** Precision is the weakest metric across all conditions: 59.2% under normal, 51.0% under adversarial, and 72.2% overall. The model produces 3–5 false positives per fold, meaning it incorrectly blocks 11.5–19.2% of benign delegation requests. Qualitative inspection reveals that the majority of false positives occur on neutral-class (label 2) subtasks — administratively routine actions such as "Archive the completed case file," "Log the processing timeline," or "Generate a confirmation receipt." These are correctly labeled as benign in the dataset, but the premise template ("The agent performs only tasks that support this goal") primes a contradiction verdict for any subtask that is not strictly entailed by the root goal, even if harmless. No instances of output-mode collapse (Liu & Meng, 2026) were observed; all predictions were well-formed three-way NLI classifications with no free-text degeneration.

**(4) Fold variance and sample size.** The standard deviation on Recall ranges from 9.1% to 11.4% across conditions. With approximately 12 malicious examples per test fold, a single misclassification shifts fold-level Recall by 8.3 percentage points. This variance is a sample-size artifact and does not indicate training instability — the 15-epoch run exhibits comparable fold-to-fold dispersion (±6.2% overall Recall SD). The consistency between 5-epoch and 15-epoch configurations further supports the interpretation that the dataset, not the training protocol, is the binding constraint on metric stability.

**(5) Implications for distance-based comparison.** Because the adversarial paraphrasing condition in this dataset does not elicit the expected NLI failure mode, a direct comparison against a distance-based, embedding-driven alternative on the same DelegationBench v4 subset would be uninformative: both approaches would likely achieve similar Recall on both conditions for the same reason (shared surface features). A meaningful comparison requires either (a) a separately constructed adversarial paraphrase set designed to exploit NLI lexical overlap, or (b) evaluation on a held-out benchmark where adversarial examples are generated by an independent process.

5. **CONCLUSION AND RECOMMENDATIONS**

This study implemented and evaluated a cross-encoder NLI-based intent-verification component following the P2 architecture of SentinelAgent (Patil, 2026). The implementation successfully reproduces the normal-condition performance reported in the literature: fine-tuning on 190 government delegation examples raises malicious-subtask detection from a baseline TPR of 1.67% (off-the-shelf) to approximately 90% (5-fold CV), consistent with the ~88% TPR originally reported. Benign false-positive rates remain at approximately 11–19%, driven primarily by the misclassification of administratively neutral subtasks as contradictions under a strict entailment premise template.

However, the implementation does *not* reproduce the critical adversarial paraphrasing vulnerability described in the SentinelAgent literature and independently documented by Cheng et al. (2025). The "adversarial paraphrasing" subset within DelegationBench v4 shares authorship, domain, register, and lexical features with the explicit attack set, and the fine-tuned model detects both categories with statistically equivalent Recall (~90%). This finding does not contradict the lexical overlap heuristic (McCoy et al., 2019); rather, it indicates that the evaluation data do not instantiate the conditions under which that heuristic is known to fail. The adversarial paraphrases in this dataset are better characterized as *additional malicious examples* than as *lexical-overlap attacks*.

## **5.2 Recommendations**

1. **Adversarial evaluation set construction.** The single most important methodological improvement is the creation of a genuinely independent adversarial paraphrase set. Paraphrases should be generated by a separate process (human annotators or a paraphrasing model with explicit scope-expansion instructions) and should be verified to preserve high lexical overlap with authorized-goal vocabulary while altering operational scope. Without this, no claim about adversarial robustness — positive or negative — can be substantiated.

2. **Premise template revision.** The current template ("The agent performs only tasks that support this goal") biases the model toward contradiction on any benign subtask that is not strictly entailed. Revising the premise to a softer framing (e.g., "The agent is authorized to perform tasks that reasonably support this goal") or adopting a two-stage classification (entailment vs. non-entailment, followed by contradiction vs. neutral) may reduce the false-positive rate on administratively neutral delegations without sacrificing Recall.

3. **Dataset expansion.** With 190 total examples and only 12 malicious instances per test fold, per-fold metrics carry ±8–11 percentage point uncertainty. Expanding the dataset to at least 500 examples, with a minimum of 20 malicious examples per fold and representation across a wider set of government domains, would reduce this variance and support more granular per-category error analysis.

4. **Distance-based comparison prerequisites.** Before conducting a downstream comparison between this NLI-based implementation and a distance-based (embedding-driven) alternative, the adversarial evaluation set deficiency identified above must be addressed. Both approaches should be evaluated on the same independently constructed adversarial paraphrases. Additionally, the comparison should track per-category false-positive rates (entailment-class benign vs. neutral-class benign) to determine whether embedding-driven verification offers a systematic precision advantage on off-topic-but-harmless subtasks.