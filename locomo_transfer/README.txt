LoCoMo transfer test: text-free paired-score package
====================================================

This folder releases the per-question paired indicators, aggregates and contrasts of a frozen transfer test that carried six evidence-serving procedures, selected on LongMemEval development data, to the LoCoMo conversational benchmark. It is a text-free release of pseudonymized paired indicators with no direct source mapping. It contains no question text, reference answers, conversation turns, image captions, filled prompts or generated answers.

Design
------
Development (selection only). Exactly 112 development questions from LongMemEval-S (cleaned release), all previously exposed in the paper's earlier LongMemEval V1 experiments: the 72 answerable knowledge-update questions used there and eight questions from each of the five other question types, chosen by a fixed hash without reference to outcomes. Because these questions were already exposed and share filler sessions, development selects configurations and is not treated as 112 independent units. Only aggregate development counts are released (development/selector_summary.json).

Test. All 1,540 answerable LoCoMo questions (categories 1-4) from the ten conversations of the official LoCoMo release (commit 3eb6f2c). Category 5 (adversarial/abstention questions) lies outside this answerable-question design: it is excluded by scope, not missing. Thirteen questions have absent or unresolvable evidence references; they remain in every answer score and are excluded only from support-coverage denominators (eligible_complete_gold = false, coverage indicators empty).

Benchmark origin. LoCoMo conversations were generated with LLM-based agents and then edited and annotated through the benchmark authors' machine-human pipeline; LongMemEval histories are likewise constructed benchmark material. Neither consists of independent natural conversations, and none were collected for this paper. LoCoMo images enter only through the benchmark's supplied text captions: each caption is a separate text chunk, and no model received an image.

Procedures. Every question is answered under six procedures that share one candidate list (64 BM25 chunks re-ranked by nomic-embed-text, top 8 kept): LB4-S, LB4-A, LB8-S and LB8-A judge each of the top 4 or 8 candidates as SAME or DIFFERENT and serve the latest accepted chunk (S) or all accepted chunks (A), falling back to the top candidate when no candidate is accepted or a verdict is invalid; RAG4 and RAG8 serve the top 4 or 8 candidates without judgment. Two reader models were used: q7 (Qwen2.5-7B-Instruct, local) and gpt (GPT-6.2-astra, remote). 2 models x 6 procedures x 1,540 questions = 18,480 rows.

Frozen development selection. For each model, a diagnostic selector (annotated-support rule) and a QA-only selector (development semantic score) were computed on development data only and frozen before any test request: Q7 diagnostic LB8-A, QA-only LB8-S; GPT diagnostic LB8-A, QA-only LB8-A (identical selectors). No tuning followed selection.

Scoring is automated. The primary score (semantic) is a model judgment: GPT-6.2-astra compares each reader answer with the benchmark reference and returns YES or NO. Official-compatible token F1 (LoCoMo evaluation code) and normalized exact match are secondary, deterministic string metrics. No answer was relabelled by a person; nothing in this package is human gold, and semantic scores must not be read as human-verified correctness.

Inference. The unit is the conversation (ten clusters): scores average questions within each conversation and weight the ten conversations equally. The four primary semantic contrasts (diagnostic selection minus LB4-S and minus the QA-only selection, per model) use exact two-sided sign-flip tests over all 1,024 sign assignments, with Holm adjustment across those four only. Intervals are percentile intervals from 10,000 paired conversation-level bootstrap samples (seed 20261204). F1 contrasts and fixed-procedure comparisons (versus LB8-A, RAG4, RAG8) are descriptive, with intervals and no p values. The identical GPT selectors are kept as a zero contrast. A degenerate interval does not establish equivalence.

Primary semantic contrasts (as recomputed by scripts/reproduce_statistics.py):
  Q7: diagnostic selection (LB8-A) minus LB4-S: +0.072 [+0.055, +0.086], sign-flip p = 0.0020, Holm p = 0.0078
  Q7: diagnostic selection (LB8-A) minus QA-only selection (LB8-S): +0.060 [+0.044, +0.074], sign-flip p = 0.0020, Holm p = 0.0078
  GPT: diagnostic selection (LB8-A) minus LB4-S: +0.167 [+0.142, +0.192], sign-flip p = 0.0020, Holm p = 0.0078
  GPT: diagnostic selection (LB8-A) minus QA-only selection (LB8-A): +0.000 [+0.000, +0.000], sign-flip p = 1.0000, Holm p = 1.0000

Post hoc cross-family rescoring (not preregistered). After the audited test outcomes were known, two local judges from model families other than either reader, gemma2:9b and llama3.1:latest (Ollama), rescored every test response of LB4-S, LB8-S, LB8-A and RAG8 for Q7 and of LB4-S, LB8-A and RAG8 for GPT with the unchanged semantic-scorer instruction and payload (temperature 0, seed 20261206, at most 16 output tokens). RAG8 was added to this scope before any local judgment was run but after the test outcomes were known. The same estimator gives, for each judge, the four primary contrasts and the two equal-budget comparisons with RAG8; every interval that excludes zero under the primary scorer excludes it in the same direction under both local judges. scripts/reproduce_statistics.py recomputes and verifies these contrasts and the agreement of each judge with the primary scorer from data/posthoc_cross_family_scores.csv.

Files
-----
README.txt                                  this description
protocol/public_protocol.json               explicit public protocol: sources, prompts, models, caps, retrieval, procedures, fallbacks, scoring, statistics
data/paired_scores.csv                      18,480 paired rows (1,540 questions x 2 models x 6 procedures), whitelisted columns only, invalid rows retained
data/summary.csv                            12 overall model x procedure cells
data/by_category.csv                        48 model x procedure x category cells
data/by_conversation.csv                    120 model x procedure x conversation cells
statistics/semantic_four_contrasts.json     four primary semantic contrasts with sign-flip and Holm p values
statistics/official_f1_four_contrasts.json  the same four contrasts in official-compatible F1 (descriptive)
statistics/semantic_secondary_contrasts.json   six fixed-procedure semantic comparisons (descriptive)
statistics/official_f1_secondary_contrasts.json six fixed-procedure F1 comparisons (descriptive)
statistics/semantic_ambiguity_bounds.json   logical invalid-scorer bounds for all ten comparisons
data/posthoc_cross_family_scores.csv        21,560 post hoc verdicts of two local judges from other model families (not preregistered)
statistics/posthoc_cross_family_contrasts.json   post hoc primary and equal-budget contrasts and agreement with the primary scorer, per local judge
development/selector_summary.json           sanitized development selection: candidates, counts, stage gains, thresholds, tie rule
execution/execution_counts.json             sanitized logical-job counts, stage stops and recoveries, token-limit checks
scripts/reproduce_statistics.py             offline recomputation and verification of every released aggregate and contrast
scripts/locomo_f1_adapter.py                official-compatible LoCoMo F1 adapter (CC BY-NC 4.0, see THIRD_PARTY_NOTICES.txt)
scripts/test_locomo_f1_adapter.py           synthetic tests for normalization, comma-list scoring and open-domain reference splitting
scripts/requirements.txt                    pinned package versions
LICENSES/, THIRD_PARTY_NOTICES.txt, FILE_LICENSES.json   license texts, attribution and per-file license scope
SHA256SUMS, RELEASE.json                    checksums of every file; release inventory and public verification summary

Columns of data/paired_scores.csv
---------------------------------
public_question_id, public_conversation_id   fresh random public codes (Q + 6 characters, C + 4 characters); one question code is shared by both models and all six procedures
model                                        q7 or gpt
arm                                          lb4_single, lb4_all, lb8_single, lb8_all, rag4, rag8
category                                     LoCoMo category code 1-4
semantic                                     primary automated score: 1 if the reader output is valid and the scorer verdict is YES, else 0
semantic_upper                               the same, but treating an invalid scorer output on a valid answer as YES (logical bound)
reader_valid, scorer_valid, scorer_verdict   validity flags (true/false) and the scorer verdict YES, NO or INVALID
official_f1, normalized_exact                secondary string metrics; 0 for invalid reader outputs
fallback                                     empty, invalid_verdict or empty_accepted_set (LB procedures)
served_count, accepted_count                 chunks served to the reader; SAME verdicts among the k judged candidates (also computed for RAG rows, where it is unused)
input_tokens_cl100k                          cl100k_base tokens of the reader request
retrieval_complete, served_complete, served_content_complete, served_any_gold_chunk   annotated-support coverage among the k candidates / served chunks; empty when not eligible
eligible_complete_gold, annotated_turns      evidence eligibility and number of annotated support turns
reader_/scorer_wall_seconds, reader_/scorer_reported_input_tokens, reader_/scorer_reported_output_tokens   per-request duration and runtime- or provider-reported token counts
Booleans are true/false; an empty field means missing (never zero).

Columns of data/posthoc_cross_family_scores.csv
-----------------------------------------------
public_question_id, public_conversation_id, model, arm, category   as in data/paired_scores.csv
judge                                        gemma2:9b or llama3.1:latest
verdict                                      local judge verdict YES, NO or INVALID
semantic                                     1 if the reader output is valid and the verdict is YES, else 0

Reproducing
-----------
From this folder, offline and without credentials:

    python -I scripts/reproduce_statistics.py

The script validates every row of data/paired_scores.csv (whitelisted columns, enums, ranges, nullability, internal consistency and the complete question x model x procedure inventory), recomputes all 12 overall, 48 category and 120 conversation cells, all primary and secondary contrasts in semantic correctness and F1, the sign-flip and Holm p values, the logical bounds, the development selection decisions from the published counts and the token-limit checks, and compares them with the released files. It exits non-zero on any discrepancy. Tested with Python 3.13.12 and numpy 2.4.6 (scripts/requirements.txt). All 12 overall, 48 category and 120 conversation cells, every semantic contrast, all p values and all logical bounds reproduce bit for bit. In the F1 contrast files, 119 of 610 values differ only in the last binary digit (largest absolute deviation 1.1e-16), because per-conversation F1 means are accumulated over questions in public-code order rather than the original order; the script accepts relative differences up to 1e-9.

    python -I scripts/test_locomo_f1_adapter.py

runs synthetic tests of the F1 adapter (requires regex and nltk). The adapter is not needed to recompute statistics: F1 values are already in the paired rows.

Pseudonymization
----------------
Question and conversation codes are fresh random codes assigned after the final audit. The mapping to source identifiers and its generation seed are kept private; they are not needed to recompute any statistic. Rows are ordered by public question code, then model (q7, gpt) and procedure (LB4-S, LB4-A, LB8-S, LB8-A, RAG4, RAG8), not by source order. No record, turn, sample, QA-index or source-question identifiers, source hashes, candidate rankings, timestamps or answer-support linkage are included.

The codes are pseudonyms, not a guarantee of anonymity. Per-conversation question and category counts can be matched against the public benchmark structure, so conversations in particular may be re-identifiable by anyone holding LoCoMo. The package is not designed for outsiders to reconstruct source rows exactly, and it does not claim cryptographic unlinkability or impossible re-identification.

Bootstrap cluster order. The bootstrap draws cluster indices over a fixed order of the ten conversations. To reproduce the frozen intervals exactly, each statistics/*_contrasts.json file lists that order as bootstrap_cluster_order. Position i in the list is the conversation labelled C01-C10 (i = 1-10) in the manuscript supplement. Any other fixed order gives intervals that differ only by bootstrap Monte Carlo variation.

Caveats
-------
- Coverage indicators describe complete annotated support, not semantic gold for slot identity; missing annotations do not prove that a served record is wrong.
- semantic_upper and statistics/semantic_ambiguity_bounds.json vary only invalid scorer outputs. They are logical completion bounds, not confidence intervals or human-truth bounds. This run had no invalid reader or scorer outputs, so they equal the primary estimates. Invalid rows, had there been any, would remain in every denominator with score zero.
- Wall seconds and reported tokens describe individual reader and scorer requests run concurrently; they are not end-to-end method latency or API charges. Reported output tokens can exceed the requested cap (execution/execution_counts.json).
- execution/execution_counts.json counts logical jobs and stage stops; issued request attempts and retries are not included.

Licenses
--------
See FILE_LICENSES.json, LICENSES/ and THIRD_PARTY_NOTICES.txt. Freshly written code is MIT. Numeric data, the protocol description and documentation are CC BY 4.0 (LATEBIND contributors). scripts/locomo_f1_adapter.py adapts LoCoMo evaluation code and is CC BY-NC 4.0, not MIT. The numeric release does not relicense LoCoMo or LongMemEval; retrieving or reconstructing benchmark material remains subject to the upstream licenses and restrictions.
