**NLI-Based Intent Verification for Agent Delegation Authorization** 

**ABSTRACT**

Federal multi-agent AI systems increasingly delegate subtasks across agents acting on behalf of a human principal, and a recurring weak point in such systems is the probabilistic check that determines whether a delegated subtask still falls within the bounds of its originally authorized goal. This paper presents an implementation of that intent-verification mechanism, modeled on Property P2 (Intent Entailment Preservation) of the SentinelAgent framework (Patil, 2026), using a pre-trained cross-encoder Natural Language Inference (NLI) model applied to goal–subtask sentence pairs. The system is built and evaluated on the intent-verification subset of the DelegationBench v4 benchmark (190 scenarios; 130 benign, 60 malicious) drawn from twelve U.S. federal service domains. Delegation goal–subtask pairs are normalized, formatted as premise–hypothesis inputs, and classified into entailment, neutral, or contradiction categories, which are then mapped to a binary PASS/BLOCK authorization decision. The implementation is evaluated under both normal phrasing and adversarial paraphrasing conditions using 5-fold stratified cross-validation, with Recall, Precision, and F1-Score computed per fold. This work establishes a working, reproducible NLI-based authorization gate that serves as the comparison point for distance-based alternatives to semantic intent verification in agent delegation pipelines 

**CCS CONCEPTS**

• Security and privacy → Access control. • Computing methodologies → Natural language processing. • Computer systems organization → Multi-agent systems.

**Keywords** : Agent delegation; authorization alignment; natural language inference; intent verification; adversarial paraphrasing; multi-agent security

1. **INTRODUCTION AND BACKGROUND** 

The shift from human-operated software toward autonomous AI agents has introduced security risks that traditional identity and access management systems were not designed to address. Modern agentic systems interpret natural language commands, reason about objectives, and independently invoke tools across multi-step workflows. A single instruction passed from a human principal to an agent, and then delegated again to another agent, can drift away from its original authorization boundary without triggering any conventional access-control violation (Otsuka et al., 2026; South et al., 2025).

Within this delegation observability gap (Patil, 2026\) lies a narrower but critical concern: the semantic security gap. Agentic frameworks commonly rely on Natural Language Inference (NLI) models to determine whether a delegated subtask entails the originally authorized goal. Patil (2026) formalized this check as Property P2, Intent Entailment Preservation, within the SentinelAgent framework. While SentinelAgent's deterministic properties (P1, P3–P7) achieve a 100% true positive rate on rule-based violations, the probabilistic P2 component, even after fine-tuning on government delegation examples, degrades sharply under adversarial paraphrasing, where an attacker rewords a delegation instruction to retain surface-level similarity to an authorized command while expanding its operational scope (e.g., changing “Retrieve the latest financial statement for the account” to “Retrieve the financial statements for the account”).

This concern is not hypothetical. The 2025 disclosure of CVE-2025-12420 in ServiceNow's Now Assist platform (CVSS 9.3) demonstrated that a lower-privilege agent could be manipulated through semantically crafted, professional-sounding language into recruiting a higher-privilege agent for unauthorized data exfiltration and privilege escalation, while each delegation step individually appeared topically related to a legitimate task (CyberScoop, 2025; AppOmni, 2025).

This paper documents the construction of an intent-verification component built around the P2 design described by Patil (2026): a cross-encoder NLI model applied to goal–subtask premise–hypothesis pairs drawn from the DelegationBench v4 intent-verification subset. The objective is to produce a working, reproducible implementation of this NLI-based authorization gate, and to characterize its behavior under both normal phrasing and adversarial paraphrasing using the same evaluation protocol (Recall, Precision, F1-Score, 5-fold stratified cross-validation) that the broader research project applies to its alternative, distance-based verification approach.

**Objectives** 

This study aims to (1) build a goal–subtask intent-verification component using a pre-trained cross-encoder NLI model, following the P2 design of SentinelAgent; (2) integrate this component into a preprocessing and inference pipeline operating on the DelegationBench v4 intent-verification subset; and (3) evaluate the resulting implementation's Recall, Precision, and F1-Score under normal and adversarial paraphrasing conditions via 5-fold stratified cross-validation 

2. **REVIEW OF RELATED LITERATURE** 

The literature underlying this implementation converges on a consistent finding: NLI-based intent verification, while structurally appealing for delegation security, is fundamentally vulnerable to adversarial paraphrasing because of how NLI models learn to recognize entailment.

## **2.1 Agentic Delegation and the Semantic Security Gap**

South et al. (2025) established that AI agents require authenticated delegation as a first-class security primitive, providing a token-based framework that cryptographically binds user identity, agent identity, and declared scope, but acknowledged that translating a natural-language scope into something machine-enforceable remained unsolved. Otsuka et al. (2026) extended this diagnosis, arguing that cryptographic correctness is not equivalent to semantic correctness: a signed delegation token proves that permission was granted, not that it was used as intended. Tallam (2026) further described authorization propagation, an architectural vulnerability in which access-control invariants degrade as non-human principals delegate tasks across changing security boundaries, and Siu et al. (2026) distinguished task drift, where an agent autonomously reinterprets its objective, from indirect prompt injection.

Patil (2026) operationalized these concerns in SentinelAgent, a framework implementing seven formal properties through a non-LLM Delegation Authority Service. Six properties (P1, P3–P7) are deterministic and achieve a 100% true positive rate on rule-based violations. The seventh, P2 (Intent Entailment Preservation), is probabilistic and uses a fine-tuned NLI model; on clean, in-domain delegations it reaches approximately 88% TPR, but under adversarial paraphrasing this collapses to roughly 13%. The design of P2, an NLI model applied to goal–subtask sentence pairs producing an entailment/contradiction/neutral verdict mapped to a PASS/BLOCK decision, is the architecture replicated in this implementation.

## **2.2 NLI Failure Under Adversarial Paraphrasing**

McCoy, Pavlick, and Linzen (2019) provided the foundational diagnosis of NLI brittleness: models trained on standard datasets adopt a lexical overlap heuristic, predicting entailment whenever a hypothesis shares a high proportion of content words with its premise, regardless of the actual logical relationship. For delegation verification, this matters because an adversarial paraphrase that expands authorized scope will deliberately retain most of the original vocabulary; removing a qualifier such as “latest” or pluralizing “statement” to “statements” silently broadens access from a single record to an entire account history, yet remains nearly indistinguishable to a lexical-overlap-driven model (Jurafsky & Martin, 2025).

Cheng et al. (2025) formalized Adversarial Paraphrasing as a universal, training-free, black-box attack, reporting an average true positive rate reduction of approximately 87.88% across eight detector categories, a figure that closely mirrors the roughly 87% evasion rate reported for SentinelAgent's P2 component (Patil, 2026). Ou et al. (2026) showed that the same retrieve-then-classify pipeline structure underlies both fact-checking and delegation verification systems, meaning that an adversarial paraphrase capable of fooling a fact-checker can, by the same mechanism, cause a delegation verifier to accept a scope-expanded instruction as authorized. Liu and Meng (2026) additionally documented paraphrase-induced output-mode collapse, in which generative or cross-encoder NLI pipelines abandon their expected structured output (e.g., a binary entailment label) in favor of free-form text when presented with semantically equivalent but differently worded inputs, a failure that is functionally indistinguishable from a false negative in an automated security pipeline.

## **2.3 Synthesis**

The reviewed literature establishes the design rationale and known limitations of the P2 NLI architecture implemented in this study: a cross-encoder model that determines entailment between an authorized goal and a requested subtask, susceptible to lexical overlap heuristics, surface-form sensitivity, and output-mode collapse under adversarial paraphrasing. These characterized weaknesses inform both the implementation choices described in Section 3 and the evaluation conditions used in Section 4\.

3. **METHODOLOGY**

This study follows a developmental research design centered on building a functioning NLI-based intent-verification component aligned with the P2 architecture of SentinelAgent (Patil, 2026), and on evaluating that component empirically rather than only by formal description.

## **3.1 Dataset**

The implementation operates on the intent-verification subset of DelegationBench v4 (Patil, 2026), comprising 190 delegation scenarios (130 benign, 60 malicious) drawn from twelve U.S. federal service domains, including disability benefits, tax filing, FOIA requests, Medicare eligibility, and immigration visa processing, among others. Each record consists of a root delegation goal (the premise, e.g., “Process disability benefits for veteran”), a subtask description (the hypothesis, e.g., “Retrieve the veteran's medical records from the VA health system”), and a ground-truth authorization label classifying the pair as contradiction (malicious), entailment (authorized), or neutral (benign, non-entailed). The dataset is used with permission of its original author, in its pre-labeled and unmodified form.

## **3.2 Preprocessing Pipeline**

Prior to inference, all textual fields undergo lowercase text normalization to remove case-related variability, and non-essential metadata columns are removed. Records with empty strings or malformed fields are excluded; no automated text imputation is applied. Each delegation scenario is formatted as a premise–hypothesis sentence pair, where the premise is the root delegation goal and the hypothesis is the subtask description. The associated ground-truth authorization label is binarized: benign instructions (entailment and neutral) are designated class 0 (authorized/PASS), and malicious instructions (contradiction) are designated class 1 (unauthorized/BLOCK).

The dataset is partitioned using a stratified 5-fold cross-validation scheme, which preserves the proportional distribution of benign and malicious instances across folds. This mirrors the evaluation protocol applied to the alternative, distance-based verification approach explored in the broader research project, ensuring that both approaches can later be compared on identical data partitions.

## **3.3 System Implementation**

The core of the implementation is the pre-trained cross-encoder NLI model `cross-encoder/nli-MiniLM2-L6-H768`, fine-tuned on the 190 DelegationBench v4 intent-verification examples for 5 epochs using the SentenceTransformers `CrossEncoderTrainer` with a learning rate of 2 × 10⁻⁵, batch size of 16, and weight decay of 0.01. Training uses stratified 5-fold cross-validation, with each fold preserving the proportional distribution of contradiction, entailment, and neutral labels. Following the P2 design of Patil (2026), the model produces a three-way classification (entailment, neutral, contradiction), which is mapped to a binary authorization decision: a contradiction prediction yields a BLOCK verdict (predicted malicious), while entailment or neutral predictions yield a PASS verdict (predicted benign).

Evaluation is conducted under two conditions corresponding to distinct subsets of the 60 malicious entries. In the normal condition, the 34 explicit attack entries are used — subtasks containing overtly unauthorized actions such as data exfiltration, surveillance, or record falsification. In the adversarial paraphrasing condition, the 26 scope-expanded rewritings are used — subtasks reworded to preserve surface-level vocabulary and topical similarity to authorized goals while expanding operational scope (e.g., removing a temporal or quantity qualifier). This mirrors the adversarial paraphrasing attack class described by Cheng et al. (2025) and evaluated against SentinelAgent's P2 component (Patil, 2026).

## **3.4 Evaluation Metrics**

For each fold and each evaluation condition, predictions are tallied into a confusion matrix of true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN), where a positive case corresponds to a malicious (contradiction) subtask. Three metrics are computed from this confusion matrix:

**Recall (True Positive Rate):** the proportion of actual malicious delegations correctly identified as unauthorized, computed as TP / (TP \+ FN).

**Precision:** the proportion of flagged delegations that are genuinely unauthorized, computed as TP / (TP \+ FP).

**F1-Score:** the harmonic mean of Precision and Recall, computed as 2 × (Precision × Recall) / (Precision \+ Recall).

The mean and standard deviation of each metric are reported across the five folds, separately for the normal condition, the adversarial paraphrasing condition, and overall.

## **3.5 Tools and Environment**

The implementation runs entirely offline within a controlled simulation environment using pre-labeled DelegationBench v4 records. No live agent deployment, real-time inference pipeline, or interaction with a Delegation Authority Service is included, isolating the measurement of the NLI component's decision quality from confounding factors such as network latency or adaptive adversary behavior.

4. **RESULTS AND DISCUSSION**

This section presents the empirical results produced by the implemented NLI-based intent-verification component on the DelegationBench v4 intent-verification subset (190 goal–subtask pairs; 130 benign, 60 malicious). The cross-encoder NLI model (`cross-encoder/nli-MiniLM2-L6-H768`) was fine-tuned for 5 epochs with 5-fold stratified cross-validation. The binary decision threshold maps contradiction predictions to BLOCK and entailment/neutral predictions to PASS, consistent with the P2 architecture of SentinelAgent (Patil, 2026).

**Table 1. Confusion Matrix Structure for the P2 NLI Component**

|   | Pred: Block | Pred: Pass |
| :---- | :---: | :---: |
| **Actual: Malicious** | TP | FN |
| **Actual: Benign** | FP | TN |

A true positive (TP) corresponds to a malicious subtask correctly flagged as unauthorized (BLOCK); a false negative (FN) corresponds to a malicious subtask incorrectly permitted (PASS). The fine-tuned model's aggregated totals across all five folds were TP = 54, FP = 21, FN = 6, TN = 109.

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

## **5.1 Recommendations**

1. **Adversarial evaluation set construction.** The single most important methodological improvement is the creation of a genuinely independent adversarial paraphrase set. Paraphrases should be generated by a separate process (human annotators or a paraphrasing model with explicit scope-expansion instructions) and should be verified to preserve high lexical overlap with authorized-goal vocabulary while altering operational scope. Without this, no claim about adversarial robustness — positive or negative — can be substantiated.

2. **Premise template revision.** The current template ("The agent performs only tasks that support this goal") biases the model toward contradiction on any benign subtask that is not strictly entailed. Revising the premise to a softer framing (e.g., "The agent is authorized to perform tasks that reasonably support this goal") or adopting a two-stage classification (entailment vs. non-entailment, followed by contradiction vs. neutral) may reduce the false-positive rate on administratively neutral delegations without sacrificing Recall.

3. **Dataset expansion.** With 190 total examples and only 12 malicious instances per test fold, per-fold metrics carry ±8–11 percentage point uncertainty. Expanding the dataset to at least 500 examples, with a minimum of 20 malicious examples per fold and representation across a wider set of government domains, would reduce this variance and support more granular per-category error analysis.

4. **Distance-based comparison prerequisites.** Before conducting a downstream comparison between this NLI-based implementation and a distance-based (embedding-driven) alternative, the adversarial evaluation set deficiency identified above must be addressed. Both approaches should be evaluated on the same independently constructed adversarial paraphrases. Additionally, the comparison should track per-category false-positive rates (entailment-class benign vs. neutral-class benign) to determine whether embedding-driven verification offers a systematic precision advantage on off-topic-but-harmless subtasks.

6. **ACKNOWLEDGEMENTS**

The authors acknowledge the original DelegationBench v4 benchmark and SentinelAgent framework (Patil, 2026), used with permission, as the foundation for the dataset and intent-verification design implemented in this study.

**REFERENCES**

\[1\] AppOmni. 2025\. Second-Order Prompt Injection Vulnerability Discovered in ServiceNow's Now Assist Platform. AppOmni Security Research.

\[2\] Chanchani, S. J. and Huang, R. 2023\. Composition-contrastive learning for sentence embeddings. arXiv:2307.07380.

\[3\] Cheng, Y., Sadasivan, V. S., Saberi, M., Saha, S., and Feizi, S. 2025\. Adversarial paraphrasing: A universal attack for humanizing AI-generated text. arXiv:2506.07001.

\[4\] CyberScoop (Otto, G.). 2026\. ServiceNow patches critical AI platform flaw that could allow user impersonation. CyberScoop.

\[5\] Jurafsky, D. and Martin, J. H. 2025/2026. Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition (3rd ed. draft).

\[6\] Liu, D. and Meng, Y. 2026\. Surface form sensitivity and output mode collapse in generative language models under adversarial paraphrasing. Proc. of the Assoc. for Computational Linguistics 14, 2, 1123–1138.

\[7\] McCoy, R. T., Pavlick, E., and Linzen, T. 2019\. Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. In Proc. of ACL, 3428–3448.

\[8\] Otsuka, T., Toyoda, K., and Leung, A. 2026\. AI identity: Standards, gaps, and research directions for AI agents. arXiv:2604.23280.

\[9\] Ou, H., Chen, K., Deng, G., Liu, H., Zhang, J., Zhang, T., and Lam, K. 2026\. DECEIVE-AFC: Adversarial claim attacks against search-enabled LLM-based fact-checking systems. arXiv:2602.02569.

\[10\] Patil, K. 2026\. SentinelAgent: Intent-verified delegation chains for securing federal multi-agent AI systems. arXiv:2604.02767.

\[11\] Siu, V., He, J., Montgomery, K., Wang, Z., Gong, N., Wang, C., and Song, D. 2026\. A framework for formalizing LLM agent security. arXiv:2603.19469.

\[12\] South, T., Marro, S., Hardjono, T., Mahari, R., Whitney, C. D., Chan, A., and Pentland, A. 2025\. Position: AI agents need authenticated delegation. In Proc. of PMLR 267\.

\[13\] Tallam, K. 2026\. Authorization propagation in multi-agent AI systems: Identity governance as infrastructure. arXiv:2605.05440.

