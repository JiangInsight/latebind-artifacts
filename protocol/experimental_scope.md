# Experimental scope

The pair diagnostics, the main downstream run, the expanded two-arm run, and the additional probes are separate experiments. Compare methods within their matched run.

## Main downstream run

There are 33 reader-unit cells and nine arms per cell (297 summary rows). The units lme, p264, and synth each use ten readers; p36 uses three API readers. Within a cell, all arms use the same streams and backbone for judgments and answers. The `latebind` archived arm is the pairwise read-time comparator; the proposed query-pivot arm is `lb-pivot`.

All main-run models use temperature 0, judge output limit 8 tokens, and reader output limit 16 tokens. Nomic embedding inputs are raw record/query text and vectors are L2-normalized. Canonical pair judgments are reused across arms and four ingestion permutations. Answer scoring uses the common parser followed by case-insensitive gold-substring matching. The supplied prompt file records the wording. The full executable model runner and all input records are not included.

The downstream lme unit has 72 usable LongMemEval knowledge-update items, three to six records, and one or two benchmark questions. CounterFact-based p264 and p36 use seven-record streams and three questions. Synth has 28 generated streams, seven records, and three questions. Each supersession-bearing unit has two superseding queries per three questions; lme has no labeled superseding query.

## Expanded two-arm study

Six units (P463, P407, P138, P264, P36, synth) cross eleven readers. Cells report lb-pivot minus dense retrieval accuracy on superseding queries. Reported means are rounded to two decimals. CI status comes from the supplied table's typography: bold = above zero, underlined = below zero, plain = includes zero. The original table export deliberately retains blank interval endpoints. A separate evidence CSV now supplies recovered numerical intervals and absolute accuracies for 43 cells; endpoints remain unavailable for the other 23. The non-generated summary uses 55 equally weighted cells. This is distinct from the 33-cell main run.

The recovery inventory identifies 23 expected expanded-run raw files that were not recovered. The missing-cell inventory is provided separately. The 43 available cells were checked against paired stream summaries and numerical bootstrap results. Their incomplete subset must not be pooled as if it were the complete reported 66-cell run. The added calibration and interval analyses are documented in `derived_analyses.md`.

## Additional analyses

The fixed-subject synthetic control has 830 pairs: 59 P1, 523 P2a/P2b, 121 N1, and 127 N2. Selection follows city/job/car and related semantic templates rather than score selection; it is not a subject-control result for all five pair constructions.

Learned transfer fits logistic regression with C=1 and max_iter=2000, using cosine similarity or concatenated absolute-difference and elementwise-product features. Diagonal entries are training fits. Target calibration freezes source weights and refits the intercept, excluding sampled pairs from target evaluation. It uses ten draws, seed 20260821, sizes 16/64/256, and uniform or balanced sampling. Quartiles are not confidence intervals.

The rank analysis reports nine reader contrasts using 20000 joint stream resamples, seed 20261126, conditional on displayed cutoffs. Restricted-view and deployed-layer probes use their own paired runs. Structural zero, missing, and inapplicable values must not be conflated.


## Deployed-operation accounting

LangMem events are changes between successive stored states: a new ID is INSERT (Adds), a changed text under an existing ID is UPDATE, and a removed ID is DELETE. Mem0 events are returned write-event records. These counts do not measure internal API calls. The target slot is inherited from the statement that created the ID; an UPDATE or DELETE is wrong when that slot differs from the current statement slot. Rate is Wrong divided by UPDATE plus DELETE. All 18 deployed-run traces were checked against summary and per-stream totals. All observed DELETE counts are zero. Mem0 has Wrong = 0 and an inapplicable rate because its denominator is zero.
