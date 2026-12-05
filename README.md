# Auditing Slot Binding in Agent Memory: result summaries and audit artifacts

This repository accompanies **Auditing Slot Binding in Agent Memory: Value Overlap, Measurement Choices, and Transfer** (earlier title: LATEBIND: Auditing Slot Binding in Agent Memory). It provides the reported result summaries, executed prompt wording, and scripts that regenerate audit tables and the threshold figure without calling language models.

The deposit supports checking the reported numerical summaries and their aggregation. Raw third-party input records and model responses are excluded. The newer replication packages include executable construction and evaluation code; the historical summaries remain distinct from these newly executed runs. The expanded study retains the author-supplied 66-cell table. A subsequent offline audit recovered numerical accuracies and bootstrap bounds for 43 cells; 23 expected raw result files remain unavailable. Missing measurements and interval endpoints are not imputed. Derived calibration controls and a disjoint sensitivity analysis are deposited separately from the original results.

## Reproduce the included artifacts

Run from the repository root with Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python analysis/verify.py
python analysis/build_tables.py
python analysis/build_review_tables.py
```

`verify.py` uses the Python standard library. It checks CSV/JSON agreement, inventories, model-arm coverage, expanded-table interval flags, deployed-operation count consistency, derived calibration summaries, and aggregate statistics, then writes `generated/validation.json` and `generated/main_comparisons.csv`. `build_tables.py` requires Matplotlib and writes nine original audit tables and `generated/fig_theta.pdf`. `build_review_tables.py` uses only the standard library and generates `generated/tab_calibration_objectives.tex` (six balanced-64 fitting/evaluation combinations), `generated/tab_expanded_numeric_bounds.tex` (43 recovered cells), and a validation report. The scripts use repository-relative paths and make no network or model calls. A LaTeX installation is not needed to regenerate these files; compiling their fragments separately requires the appropriate table and longtable packages.

These commands reproduce tables and the figure **from stored summaries**. They do not rerun model experiments, generate source benchmarks, or rebootstrap unavailable expanded-study outcomes. Last-digit differences can arise when aggregating already-rounded cell summaries. In particular, the 55-cell mean computed from the two-decimal expanded table is not a recovery of unrounded per-query accuracy. The original table exporter does not generate the derived six-row calibration table; use the separate command above for that table.

The optional `analysis/audit_calibration.py` recomputes the calibration sensitivity analysis from an external, licensed experiment archive and its cached embeddings:

```sh
python -m pip install -r requirements-offline.txt
python analysis/audit_calibration.py --archive PATH_TO_EXPERIMENT_ARCHIVE --out PATH_TO_LOCAL_AUDIT_OUTPUT
```

It requires the three pair JSONL files, `results/embed_cache_pairs.npz`, and the original learned-transfer scripts/results named in the deposited audit's input hashes. Those external files are not distributed here. The script fails if a required text lacks a cached embedding; it does not request new embeddings or model outputs. Its local outputs include source-item identifiers and sampled row indices for auditing. The public JSON is a sanitized summary that omits those identifiers and indices. The recorded dependency versions and SHA256 inputs identify the executed offline audit; broad installation ranges do not imply byte-identical numerical results across every dependency version.

`SHA256SUMS.json` records the exact bytes of the deposited files, excluding the checksum manifest itself. `.gitattributes` disables Git line-ending conversion so that a checkout preserves those bytes across operating systems. Regenerated plots may have different file hashes because PDF metadata and rendering dependencies can vary; the stored release artifacts and their checksums remain the reference copies.

## Files and schemas

| File | Contents |
|---|---|
| `data/evidence_results.json` | Consolidated numerical source used by the audit rendering script; section descriptions below. |
| `data/main_33_cells_all_arms.csv` | 297 rows, nine arms in each of 33 reader-unit cells. `unit`, `judge`, `reader`, `arm`, `n_streams`, and `K` describe the run; `acc` is answer accuracy; `fm`/`fs` are false-merge/false-split rates; `arr`, `vsens`, `stale`, `evict`, `prec`, `rec` are archived diagnostics. Empty fields mean unavailable or inapplicable, not zero; `evict_note` preserves structural-zero annotations. `file` is an archived result basename. |
| `data/learned_matrix_18_cells.csv` | 18 rows: feature family, source, target, AUROC, sample counts, and `fm`/`fs`. Diagonal entries are training fits, not held-out validation. |
| `data/calibration_repeats.csv` | 108 configuration summaries, including sample mode/size, feasibility, number of draws, seed, class-degenerate draws, and marginal medians/Q1/Q3 for `fm` and `fs`. These are quartiles over repeated draws, not confidence intervals. |
| `data/calibration_objective_summary.csv` | New offline summaries for unweighted, prior-corrected, and importance-weighted intercept adaptation, including the source-item and target-item/text-disjoint sensitivity. Metrics include separate structural rates, balanced error, population error, and logistic loss. |
| `data/calibration_objective_audit.json` | Sanitized audit metadata, source hashes, exact historical reproduction checks, overlap counts, split counts, and scenario results. Source-item identifiers and sampled pair indices are not included. |
| `data/weighted_threshold_sensitivity.csv` | 15 minimizing threshold settings, including ties; unit, false-merge weight `lambda`, threshold, structural rates, accuracy, and accuracy gap to the grid best. |
| `data/expanded_two_arm_66_cells.csv` | Long-form expanded superseding-query table: reader label/full name, unit, lb-pivot-minus-RAG mean accuracy difference, 95% CI direction, precision and provenance. Blank `ci_lower`/`ci_upper` are intentional. |
| `data/expanded_66_cells_evidence.csv` | Separate recovery audit: all 66 reported cells, with absolute arm accuracies, paired differences, numerical 95% bounds, model identifiers, and source basenames for the 43 recovered cells. The other 23 retain their reported point estimates and interval directions; unrecovered numerical fields stay empty. |
| `data/expanded_missing_raw_cells.csv` | Recovery inventory of 23 expected expanded-run files not found; model names use archived naming. It does not invalidate or replace the author-supplied table. |
| `data/pair_diagnostics_table1.csv` | The 20 reported construction/backend diagnostic rows, with A/B/C2/D/E AUROC and task-A best-F1 structural rates. Rounded transcription of the manuscript table, not raw scoring outputs; KU task D is undefined because no N2 pairs exist. |
| `data/deployed_operation_counts.csv` | All 18 deployed-run operation counts, evaluated denominators, wrong-target counts, rates, counting methods, and original source hashes. |
| `data/deployed_schema.json` | Column definitions and mapping to the consolidated JSON. |
| `data/provenance.json` | Counts, scope, hashes of supplied source files, and confirmation that the expanded CSV agrees with the manuscript superseding-query table. |
| `protocol/prompts.md` | Prompt wording extracted from the supplied experiment appendix, with display-only line wrapping. |
| `protocol/experimental_scope.md` | Construction, decoding, pairing, calibration, and uncertainty scope needed to interpret these summaries. |
| `protocol/derived_analyses.md` | Objectives, priors, independence audit, RAG-7 input distinction, and recovery scope for the added offline analyses. |

JSON sections `main`, `learned`, `calibration`, and `weighted` match the four corresponding CSVs. `expanded_two_arm` stores the rounded 66-cell table and author interval flags. `thresholds` stores 15 threshold-grid rows; `threshold_pivot` stores the paired query-pivot baselines. `restricted_view` stores six rows ordered as unit, reader, full, k=4, k=2, k=1, and RAG. `rank` contains nine paired contrasts and stored interval endpoints, resampling scope, seed, and resample count. `subject` contains the 830-pair controlled-subset summary. `deployed` contains 18 separately executed operation-count summaries, matching `deployed_operation_counts.csv`. Each entry retains ADD/UPDATE/DELETE counts, `operations_evaluated` (= UPDATE + DELETE), `mis_targeted`, and `rate`; a zero denominator gives JSON `null` and a blank CSV rate, rendered N/A. Mem0 also retains the archived NONE count.

## Interpretation

The main run is an **unbalanced 33-cell inventory with ten readers**, not a 3-by-11 design. The expanded two-arm run has six units and eleven readers (66 cells); its non-generated summary uses five units and eleven readers (55 cells). Their pooled estimates must not be mixed. In the main archive, arm `latebind` corresponds to the paper's pairwise read-time comparator; `lb-pivot` is the query-conditioned reference procedure, LateBind, which the matched analyses write as Pivot.

Expanded CI labels `above_zero`, `below_zero`, and `includes_zero` preserve the table's bold, underlined, and plain entries. The 43 recovered numerical intervals agree with those directions and the displayed rounded differences. They were reproduced offline with 10,000 paired stream resamples per cell and seed 20260808; arrival permutations were not treated as independent observations. The recovery does not supply bounds for the missing 23 cells or an interval for the complete 55-cell mean. “Includes zero” is not evidence of equivalence. Main-run sign tests are descriptive because readers share streams. Rank intervals are from a different probe with joint stream resampling and fixed displayed cutoffs.

Balanced intercept fitting uses an equal-class logistic objective. It changes the effective class prior as well as class coverage. Prior-corrected and importance-weighted fits target a different population objective. The historical controls use the known labeled-pool prior 74/10292; the item-disjoint controls use only the calibration-side prior 38/2626. These are retrospective prior diagnostics, not estimates of an unknown deployment prevalence from 64 labels. The disjoint analysis excludes LongMemEval-derived source pairs and shares neither item identifiers nor text between calibration and evaluation. Its ten-draw quartiles condition on one fixed partition.

In the restricted-view run, RAG-7 presents all seven available records in decreasing query-similarity order. A binding arm with k=1 serves one nearest record regardless of the judge verdict, so its input is not the same as RAG-7. Full-context presents all available records in recorded-time order; neither baseline adds explicit timestamp fields. Thus the candidate-restriction comparison changes the judge's candidate set, while comparison with RAG-7 also changes the reader's evidence volume and presentation.

LangMem operation counts come from changes between adjacent stored states; INSERT is displayed as Adds. Mem0 counts come from returned write-event records. Neither is a count of internal API calls. All 18 original deployed-run traces were available for checking these counts; the 23 missing raw files above belong to the expanded two-arm study. All observed DELETE counts are zero, including the custom LangMem runs that enable deletion. Wrong counts observed mis-targeted UPDATE/DELETE events. Mem0 has Wrong = 0 and Rate = N/A because it has no UPDATE/DELETE events; N/A is not a measured zero error rate. The deposit includes these aggregates and original source hashes, not the raw conversational traces.

## Resource access and licensing

Third-party benchmark records, model weights, credentials, and private conversational data are not included. Acquire external resources from their original providers under their applicable licenses and access conditions. This repository does not claim to replace the complete primary experiment archive.

Analysis code is licensed under MIT; result data, protocols, rendered outputs, and research documentation are licensed under CC BY 4.0. See `LICENSING.md`, `CODE_LICENSE`, and `DATA_LICENSE` for scope and attribution. The attribution name is LATEBIND contributors during anonymous review.


## Fresh paired replication

The `replication/` directory deposits a separate two-reader validation with preserved local response logs. It does not recover missing original responses or replace the 33-cell and expanded studies. The frozen sample uses 12 streams in each of p264, p36, synth and lme, seed 20261203, one shared ingestion permutation, Qwen2.5-1.5B-Instruct and Gemma2-2B, 8-token judgments and 16/64-token reader limits. All 10,748 chat calls completed; 3,668 principal answer rows are distinguished from 524 gold-evidence diagnostic slots. Model digests, quantization, source hashes and runtime information are in `replication_provenance.json`.

Seven principal arms include timestamp-aware RAG and full context with explicit recorded-time fields and a shared interpretation instruction. Strict exact match uses NFKC, case folding and whitespace collapse, retaining punctuation and extra explanation. The old parser scores the same raw responses. All-query, superseding and non-superseding strata are reported separately. LME includes historical questions; latest-record diagnostics therefore do not apply there. The paired intervals resample whole streams within a reader/unit/limit/stratum, not individual questions. The CSV files retain every tested arm and both reader limits, including negative results.

The results show reader-dependent behavior. At 16 tokens, Gemma's p264 superseding accuracy is 0.4167 versus 0.0417 for timestamp-aware RAG, while Qwen scores 0.1250 versus 0.3333. On synth, both readers accept newer off-slot records that displace an accepted latest correct record in 12 of 24 superseding questions. These observations support operation-level diagnosis; they do not establish universal superiority over temporally informed retrieval. Increasing the output limit does not generally restore accuracy. The blinded response and semantic-pair audits still require independent human annotation; no completed human validation is claimed.

To reproduce the paired run with a locally served Ollama instance and the external licensed experiment archive:

```sh
cd replication
python -m pip install numpy
python run_paired_revalidation.py --archive PATH_TO_EXPERIMENT_ARCHIVE --out LOCAL_RUN --models qwen2.5:1.5b-instruct gemma2:2b --per-unit 12
python summarize_paired_revalidation.py --run-dir LOCAL_RUN --archive PATH_TO_EXPERIMENT_ARCHIVE
```

The server must already contain the named readers and `nomic-embed-text`. Model tags can change; the recorded digests identify this execution. The embedder digest was not captured and is not inferred from a later installation. The runner records full requests, responses and checkpointed selections locally. Do not publish these local logs without reviewing third-party source-data terms. The deposit contains derived metrics and hash metadata, not benchmark text, raw answers or annotation keys.

`paired_metrics.csv` and `paired_deltas.csv` describe all-query aggregates; `stratified_metrics.csv`, `stratified_paired_effects.csv` and `stratified_trace_metrics.csv` contain the stratified results. `final_control_effects.csv` adds paired cap and timestamp contrasts. `paired_summary.json` records inventory, exclusion, cache and aggregation rules. The three `fresh_*.csv` files are exact copies of the corresponding stratified summaries used by `build_fresh_tables.py`:

```sh
python build_fresh_tables.py
```

Runtime costs distinguish input, cached input, uncached input, output, loading and wall time. All 10,748 requests have valid provider cache counts; 942,133 of 1,946,735 input tokens are reported cached. These run-wide totals include diagnostics. Assigned per-arm judge costs may share actual calls and must not be summed as unique execution costs. Runtime prefix caching remains active; observed latency is not an isolated cold-run estimate.


## Controlled history extension

A separate four-base-stream probe extends histories from 7 to 28 and 112 records with opposite-relation distractors. Each base has five conditions and one primary superseding question: 20 evaluated instances, all superseding, and 100 answers across five arms. The 60-query input inventory is not the evaluated population. Low/high varies repeated archived-slot records, not independently validated semantic update density. Base texts and query gold are preserved; appended records exclude base subjects and relations. These are controlled extensions, not naturally long human conversations or hard same-relation distractors.

The 1,248 chat calls include 1,148 pivot judgments and 100 readers, all with Qwen2.5-1.5B and a 64-token reader limit. Pivot scores 0.50 under the original parser and 0.25 under strict exact match in every condition. Timestamp-aware RAG matches 0.25 strict accuracy at 28 and 112 records. At 112 records, pivot makes 113 calls per query and takes 7.45–7.58 seconds, versus one call and 0.131–0.180 seconds for direct controls. No accuracy-cost advantage over timestamp-aware RAG is established by this sample. Provider prefix caching occurs in 1,246 of 1,248 calls; these are observed runtime costs, not cold-run latency. Shared embedding preprocessing is separately recorded.

`long_by_condition_arm.csv` contains all 25 condition/arm rows, original and strict scores, event counts, reader/judge token usage and timing. `long_public_metadata.json` preserves hashes and accounting. `long_descriptive_aggregate.json` pools repeated conditions descriptively; it must not be used as 20 independent base queries or for an independence-based confidence interval.

```sh
cd replication
python prepare_long_cases.py --archive PATH_TO_EXPERIMENT_ARCHIVE --out LOCAL_CASES
python run_long_revalidation.py --cases LOCAL_CASES/long_cases.json --out LOCAL_LONG_RUN
python summarize_long_revalidation.py --run LOCAL_LONG_RUN
python build_long_tables.py --csv long_by_condition_arm.csv --out TABLE_OUTPUT
```

The final command regenerates the two history-extension tables using only public aggregates. The preceding commands require licensed source records and the locally served models; their raw outputs stay local. `long_cases_protocol.txt` describes construction safety, repetition and query scope. The local model files are not changed or distributed by this deposit.


## Completed matched evaluation

The `matched_replication/` package adds a separately executed six-procedure evaluation. The core contains 134 streams, three readers, 7,236 saved answers and 15,678 unique chat calls. Its paired CounterFact intervals resample 22 and 42 source-overlap blocks; the synthetic grid is descriptive. All six procedures, both automated scoring rules, question strata and reader interactions are retained.

The 16-base extension contains 80 history variants, 480 answers and 5,072 unique calls. These variants share bases and distractor sources. The separate six-case cost measurement contains 42 calls and 18 reader outputs, with target-model absence verified and zero reported prompt-cache tokens for every call. Its timing includes model reload and shared-resource conditions. These three designs must not be pooled into one accuracy estimate. `matched_replication/README.txt` explains the deliberately empty inapplicable CSV outputs; `RECONSTRUCTION.txt` supplies the licensed-source reconstruction route. `matched_replication/posthoc_scoring/` adds a post hoc rescoring of the 7,236 core answers with two further deterministic scorers, using the same estimator and source-block bootstrap.

## Blinded model-based checks

The `model_audits/` package separates three samples: 212 semantic pairs assessed in both orders by GPT-6.2-astra and Gemma2-9B; 224 historical pilot answers assessed by those two judges; and 648 responses from a prespecified 18-stream sample of the new matched core assessed by GPT. Response-blind reference inference precedes candidate assessment. Experimental-arm names, generator identities, original labels and automated correctness scores are hidden from judges.

Controlled anchors and reverse-order checks characterize each judge separately. Agreement between models is not human annotation or independent semantic truth. Task membership and retained coverage can change after relabeling; some value-controlled comparisons contain very few eligible pairs. The 200 label-sensitivity estimates preserve both text orders and both eligibility rules using fixed TF-IDF and nomic score vectors. The historical 224-answer sample does not validate the original expanded headline or the newer full-core effect. The 648-answer results describe the selected streams and keep every procedure comparison, including unclear judgments.

The public package contains anonymous score/label rows, aggregate results, frozen prompt text, and an offline reproduction script. Raw questions, histories, candidate answers, inferred references and source-linkage keys remain local. To reproduce all 200 label-sensitivity estimates, run:

```sh
cd model_audits
python reproduce_label_sensitivity.py --out reproduced.json
```

`data/execution_notes.json` distinguishes completed logical jobs from journaled request attempts and records infrastructure recovery without treating an unrecorded response as an evaluated item. The original reported results, the 43 recovered expanded cells, and the 23 historical cells without original raw files remain unchanged. New execution does not recover those missing historical observations.

## Additional controlled validation

The `gap_validation` component adds a completed 640-call factorial diagnosis of the eight previously inspected P36 bases and a separately frozen validation on 48 new source groups. Headquarters and employer each contribute 24 groups, tested with 7 and 112 records, two model configurations, and six evidence-serving procedures. The 1,920 validation calls comprise 768 candidate judgments and 1,152 reader outputs. The original P36 zero results and all earlier artifacts remain available.

The package publishes anonymized outcome and selection indicators, every prespecified aggregate and contrast, generic prompts, a local input constructor, and an independent offline statistics verifier. Its eight primary comparisons use all 24 paired source groups per relation, with paired bootstrap intervals and Holm-adjusted exact tests. These are controlled hypothetical histories with repeated donor observations, not natural conversations or human-validated labels. See [the component documentation](gap_validation/README.txt) for the protocol, execution accounting, reconstruction instructions, and evidence scope.

```sh
python gap_validation/scripts/reproduce_statistics.py --data gap_validation/data --out LOCAL_RECOMPUTED_RESULTS
```

`gap_validation/posthoc_offslot/` adds a descriptive post hoc split of the 48 validation bases by whether a newer off-slot record is among the top four candidates; the primary analysis is unchanged.


## Value-content control

The `value_control/` package contains a post hoc control whose protocol was fixed before its calls. Qwen2.5-7B, with the digest recorded in `protocol.public.json`, judges whether a record states the queried slot under six conditions: the stated value is the real value, a counterfactual, another real city, or an invented city, or the subject itself is invented and the record states either the old or the new value. `summary.json` gives the SAME counts out of 64 per condition and per instruction. Job texts contain CounterFact strings and stay local, as do the raw responses; their hashes are recorded.

## MultiWOZ replication

The `multiwoz_replication/` package tests the pair diagnostic on the existing human dialogue-state annotations of MultiWOZ 2.2. The protocol, code, record file and Ollama model digests were hashed in `FROZEN.json` before any score was computed. `pair_scores.csv` lists all 11,221 analyzed pairs by dialogue file and turn index, with the annotated domain-slot of each record, the same-slot and same-value labels, and the TF-IDF, nomic, MiniLM and BGE-M3 scores. Utterances and value strings are not redistributed; `build_records.py` regenerates them from the pinned MultiWOZ commit. `analysis.json` is the frozen analysis. `posthoc_attribute_breakdown.json` is a descriptive split added afterwards. The identifiers and slot names derive from MultiWOZ, which is distributed under the MIT license reproduced in `multiwoz_replication/MULTIWOZ_LICENSE.txt`.

## Mem0 audit

The `mem0_audit/` package audits Mem0 1.0.11 and 2.2.1 on the 134 matched streams. `FROZEN_PROTOCOL.json` hashes the protocol and code before the matched run. `analysis/summary.json` is the frozen analysis. The `descriptive_*` files are derived after it, and `exploratory_timestamp_inversion.json` is exploratory. The write-time robustness runs are post hoc and follow `ROBUSTNESS_PROTOCOL.txt`. Mem0 stores, stream texts and raw reader responses are withheld.

## LoCoMo transfer

The `locomo_transfer/` package releases the frozen transfer test that carries six evidence-serving procedures, selected on LongMemEval development data, to all 1,540 answerable questions of the ten LoCoMo conversations. It contains pseudonymized per-question paired indicators for both readers, the aggregates by category and conversation, every primary and secondary contrast under the semantic scorer and the official-compatible token F1, logical bounds for invalid scorer outputs, the frozen public protocol and the development selection summary. The conversation is the inference unit: the four primary contrasts use exact sign-flip tests over all 1,024 sign assignments with Holm adjustment, and intervals use a conversation bootstrap. `data/posthoc_cross_family_scores.csv` and `statistics/posthoc_cross_family_contrasts.json` add a post hoc rescoring, not preregistered, by two local judges from other model families (Gemma2-9B and Llama 3.1 8B). Question text, reference answers, conversation turns and reader responses are not redistributed. `locomo_transfer/README.txt` documents the design, columns and pseudonymization; the following command recomputes and verifies every released aggregate and contrast offline:

```sh
cd locomo_transfer
python -I scripts/reproduce_statistics.py
```
