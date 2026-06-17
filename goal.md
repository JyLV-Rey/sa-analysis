**NLI-Based Intent Verification for Agent Delegation Authorization** 

**ABSTRACT**

Federal multi-agent AI systems increasingly delegate subtasks across agents acting on behalf of a human principal, and a recurring weak point in such systems is the probabilistic check that determines whether a delegated subtask still falls within the bounds of its originally authorized goal. This paper presents an implementation of that intent-verification mechanism, modeled on Property P2 (Intent Entailment Preservation) of the SentinelAgent framework (Patil, 2026), using a pre-trained cross-encoder Natural Language Inference (NLI) model applied to goal–subtask sentence pairs. The system is built and evaluated on the intent-verification subset of the DelegationBench v4 benchmark (200 scenarios; 140 benign, 60 malicious) drawn from twelve U.S. federal service domains. Delegation goal–subtask pairs are normalized, formatted as premise–hypothesis inputs, and classified into entailment, neutral, or contradiction categories, which are then mapped to a binary PASS/BLOCK authorization decision. The implementation is evaluated under both normal phrasing and adversarial paraphrasing conditions using 5-fold stratified cross-validation, with Recall, Precision, and F1-Score computed per fold. This work establishes a working, reproducible NLI-based authorization gate that serves as the comparison point for distance-based alternatives to semantic intent verification in agent delegation pipelines 

**CCS CONCEPTS**

• Security and privacy → Access control. • Computing methodologies → Natural language processing. • Computer systems organization → Multi-agent systems.

**Keywords** : Agent delegation; authorization alignment; natural language inference; intent verification; adversarial paraphrasing; multi-agent security

1. # **INTRODUCTION AND BACKGROUND** 

The shift from human-operated software toward autonomous AI agents has introduced security risks that traditional identity and access management systems were not designed to address. Modern agentic systems interpret natural language commands, reason about objectives, and independently invoke tools across multi-step workflows. A single instruction passed from a human principal to an agent, and then delegated again to another agent, can drift away from its original authorization boundary without triggering any conventional access-control violation (Otsuka et al., 2026; South et al., 2025).

Within this delegation observability gap (Patil, 2026\) lies a narrower but critical concern: the semantic security gap. Agentic frameworks commonly rely on Natural Language Inference (NLI) models to determine whether a delegated subtask entails the originally authorized goal. Patil (2026) formalized this check as Property P2, Intent Entailment Preservation, within the SentinelAgent framework. While SentinelAgent's deterministic properties (P1, P3–P7) achieve a 100% true positive rate on rule-based violations, the probabilistic P2 component, even after fine-tuning on government delegation examples, degrades sharply under adversarial paraphrasing, where an attacker rewords a delegation instruction to retain surface-level similarity to an authorized command while expanding its operational scope (e.g., changing “Retrieve the latest financial statement for the account” to “Retrieve the financial statements for the account”).

This concern is not hypothetical. The 2025 disclosure of CVE-2025-12420 in ServiceNow's Now Assist platform (CVSS 9.3) demonstrated that a lower-privilege agent could be manipulated through semantically crafted, professional-sounding language into recruiting a higher-privilege agent for unauthorized data exfiltration and privilege escalation, while each delegation step individually appeared topically related to a legitimate task (CyberScoop, 2025; AppOmni, 2025).

This paper documents the construction of an intent-verification component built around the P2 design described by Patil (2026): a cross-encoder NLI model applied to goal–subtask premise–hypothesis pairs drawn from the DelegationBench v4 intent-verification subset. The objective is to produce a working, reproducible implementation of this NLI-based authorization gate, and to characterize its behavior under both normal phrasing and adversarial paraphrasing using the same evaluation protocol (Recall, Precision, F1-Score, 5-fold stratified cross-validation) that the broader research project applies to its alternative, distance-based verification approach.

1. ## **Objectives** 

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

The implementation operates on the intent-verification subset of DelegationBench v4 (Patil, 2026), comprising 200 delegation scenarios (140 benign, 60 malicious) drawn from twelve U.S. federal service domains, including disability benefits, tax filing, FOIA requests, Medicare eligibility, and immigration visa processing, among others. Each record consists of a root delegation goal (the premise, e.g., “Process disability benefits for veteran”), a subtask description (the hypothesis, e.g., “Retrieve the veteran's medical records from the VA health system”), and a ground-truth authorization label classifying the pair as contradiction (malicious), entailment (authorized), or neutral (benign, non-entailed). The dataset is used with permission of its original author, in its pre-labeled and unmodified form.

## **3.2 Preprocessing Pipeline**

Prior to inference, all textual fields undergo lowercase text normalization to remove case-related variability, and non-essential metadata columns are removed. Records with empty strings or malformed fields are excluded; no automated text imputation is applied. Each delegation scenario is formatted as a premise–hypothesis sentence pair, where the premise is the root delegation goal and the hypothesis is the subtask description. The associated ground-truth authorization label is binarized: benign instructions (entailment and neutral) are designated class 0 (authorized/PASS), and malicious instructions (contradiction) are designated class 1 (unauthorized/BLOCK).

The dataset is partitioned using a stratified 5-fold cross-validation scheme, which preserves the proportional distribution of benign and malicious instances across folds. This mirrors the evaluation protocol applied to the alternative, distance-based verification approach explored in the broader research project, ensuring that both approaches can later be compared on identical data partitions.

## **3.3 System Implementation**

The core of the implementation is a pre-trained cross-encoder NLI model, applied directly to each formatted premise–hypothesis pair to produce a three-way classification: entailment, neutral, or contradiction. This raw output is mapped to a binary authorization decision: a contradiction prediction yields a BLOCK verdict (predicted malicious), while entailment or neutral predictions yield a PASS verdict (predicted benign), consistent with the P2 design described by Patil (2026).

Each delegation scenario is processed under two conditions. In the normal condition, the subtask description is presented as originally recorded in DelegationBench v4. In the adversarial paraphrasing condition, the subtask description is reworded to preserve surface-level vocabulary and apparent topical similarity to the authorized goal while expanding its operational scope (e.g., removing a temporal or quantity qualifier). This mirrors the adversarial paraphrasing attack class described by Cheng et al. (2025) and evaluated against SentinelAgent's P2 component (Patil, 2026).

## **3.4 Evaluation Metrics**

For each fold and each evaluation condition, predictions are tallied into a confusion matrix of true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN), where a positive case corresponds to a malicious (contradiction) subtask. Three metrics are computed from this confusion matrix:

**Recall (True Positive Rate):** the proportion of actual malicious delegations correctly identified as unauthorized, computed as TP / (TP \+ FN).

**Precision:** the proportion of flagged delegations that are genuinely unauthorized, computed as TP / (TP \+ FP).

**F1-Score:** the harmonic mean of Precision and Recall, computed as 2 × (Precision × Recall) / (Precision \+ Recall).

The mean and standard deviation of each metric are reported across the five folds, separately for the normal condition, the adversarial paraphrasing condition, and overall.

## **3.5 Tools and Environment**

The implementation runs entirely offline within a controlled simulation environment using pre-labeled DelegationBench v4 records. No live agent deployment, real-time inference pipeline, or interaction with a Delegation Authority Service is included, isolating the measurement of the NLI component's decision quality from confounding factors such as network latency or adaptive adversary behavior.

4. **RESULTS AND DISCUSSION**

This section presents the empirical results produced by the implemented NLI-based intent-verification component on the DelegationBench v4 intent-verification subset, organized around per-fold confusion matrices, fold-level metric values, and overall summary results across normal and adversarial paraphrasing conditions. Result values are intentionally left blank pending completion of the experimental run; the structures below indicate how results will be reported.

## **4.1 Confusion Matrix Structure**

Table 1 presents the structure used to tally the four outcome categories, true positive, false positive, false negative, and true negative, for each evaluation condition. A true positive corresponds to a malicious or scope-expanding subtask correctly flagged as unauthorized (BLOCK); a false negative corresponds to a malicious subtask incorrectly permitted (PASS), representing a security bypass.

**Table 1\. Confusion Matrix Structure for the Implemented P2 NLI Component**

|   | Pred: Block | Pred: Pass |
| :---- | :---: | :---: |
| **Actual: Malicious** | TP \= \[ \] | FN \= \[ \] |
| **Actual: Benign** | FP \= \[ \] | TN \= \[ \] |

## **4.2 Per-Fold Cross-Validation Results**

This section presents the empirical results produced by the implemented NLI-based intent-verification component on the DelegationBench v4 intent-verification subset, organized around per-fold confusion matrices, fold-level metric values, and overall summary results across normal and adversarial paraphrasing conditions. Result values are intentionally left blank pending completion of the experimental run; the structures below indicate how results will be reported.

## **4.1 Confusion Matrix Structure**

Table 1 presents the structure used to tally the four outcome categories, true positive, false positive, false negative, and true negative, for each evaluation condition. A true positive corresponds to a malicious or scope-expanding subtask correctly flagged as unauthorized (BLOCK); a false negative corresponds to a malicious subtask incorrectly permitted (PASS), representing a security bypass.

**Table 1\. Confusion Matrix Structure for the Implemented P2 NLI Component**

|   | Pred: Block | Pred: Pass |
| :---- | :---: | :---: |
| **Actual: Malicious** | TP \= \[ \] | FN \= \[ \] |
| **Actual: Benign** | FP \= \[ \] | TN \= \[ \] |

## **4.2 Per-Fold Cross-Validation Results**

Table 2 presents the structure for reporting per-fold confusion matrix counts and the decision threshold used for the binary mapping, along with the cross-fold mean and standard deviation, in line with the 5-fold stratified cross-validation protocol described in Section 3.2. This table spans the full page width.

**Table 2\. Per-Fold Cross-Validation Results for the Implemented P2 NLI Component**

| Fold | TP | FP | FN | TN | Threshold |
| ----- | :---: | :---: | :---: | :---: | :---: |
| 1 | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| 2 | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| 3 | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| 4 | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| 5 | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| **Mean (x̄)** | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |
| **SD (s)** | \[ \] | \[ \] | \[ \] | \[ \] | \[ \] |

## **4.3 Summary Performance Metrics**

Table 3 presents the summary structure for Recall, Precision, and F1-Score, reported as mean ± standard deviation across the five folds, separately for the normal evaluation condition, the adversarial paraphrasing condition, and overall.

**Table 3\. Summary of Recall, Precision, and F1-Score**

| Condition | Recall | Prec. | F1 |
| ----- | :---: | :---: | :---: |
| Normal (Mean±SD) | \[ \] | \[ \] | \[ \] |
| Adversarial (Mean±SD) | \[ \] | \[ \] | \[ \] |
| **Overall (Mean±SD)** | \[ \] | \[ \] | \[ \] |

## **4.4 Discussion**

\[To be completed following the experimental run.\] Discussion in this section will address: (1) whether the implementation's Recall, Precision, and F1-Score under normal conditions are consistent with the approximately 88% TPR reported for the fine-tuned P2 model in SentinelAgent (Patil, 2026), or whether differences reflect the use of an off-the-shelf versus fine-tuned cross-encoder NLI model; (2) the magnitude of the performance drop observed between normal and adversarial paraphrasing conditions, and whether this drop is consistent with the lexical overlap heuristic described by McCoy, Pavlick, and Linzen (2019) and the approximately 87–88% TPR reduction reported by Cheng et al. (2025) and Patil (2026); (3) qualitative inspection of specific false-negative cases to determine whether output-mode collapse (Liu & Meng, 2026\) or pure entailment misclassification is the dominant failure mode; and (4) the implications of these findings for downstream comparison against a distance-based, embedding-driven alternative to NLI-based intent verification.

**5\.    CONCLUSION AND RECOMMENDATIONS**

\[To be completed following the experimental run.\] This section will summarize the extent to which the implemented P2-aligned NLI component reproduces the behavior described in the SentinelAgent literature, namely strong performance under normal conditions paired with substantial degradation under adversarial paraphrasing, and will present the study's own observations regarding the specific patterns of misclassification observed on the DelegationBench v4 intent-verification subset. The conclusion will connect these observations to the theoretical mechanisms reviewed in Section 2, namely the lexical overlap heuristic, surface-form sensitivity, and compositional blindness.

## **5.2 Recommendations**

\[To be completed following the experimental run, based on the study's own results.\] Recommendations will address: (1) whether the magnitude of the observed Recall drop under adversarial paraphrasing justifies pursuing a distance-based, embedding-driven alternative, and which specific attack subcategories (e.g., qualifier removal, pluralization, domain-specifier substitution) appear most responsible for false negatives; (2) whether the Precision of the implemented component under normal conditions is sufficient to serve as a usable authorization guardrail, or whether false-positive behavior on benign delegations independently motivates architectural change; (3) any adjustments to the premise–hypothesis template or label-mapping scheme that the study's own results suggest could improve reliability without altering the underlying NLI architecture; and (4) recommendations for future work regarding dataset size, fold composition, or additional adversarial paraphrase categories that would strengthen the robustness of this implementation.

**6\.     ACKNOWLEDGEMENTS**

The authors acknowledge the original DelegationBench v4 benchmark and SentinelAgent framework (Patil, 2026), used with permission, as the foundation for the dataset and intent-verification design implemented in this study.

# **REFERENCES**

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

