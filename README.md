# LATEBIND: result summaries and audit artifacts

This repository accompanies **LATEBIND: Auditing Slot Binding in Agent Memory**. It provides the reported result summaries, executed prompt wording, and scripts that regenerate audit tables and the threshold figure without calling language models.

The deposit supports checking the reported numerical summaries and their aggregation. It is **not a complete archive of raw input records, model responses, or end-to-end model execution code**. The expanded study retains the author-supplied 66-cell table; 23 expected raw result files were not recovered. No missing measurements or confidence interval endpoints have been reconstructed.

## Reproduce the included artifacts

Run from the repository root with Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python analysis/verify.py
python analysis/build_tables.py
```

`verify.py` uses the Python standard library. It checks CSV/JSON agreement, inventories, model-arm coverage, expanded-table interval flags, deployed-operation count consistency, and aggregate statistics, then writes `generated/validation.json` and `generated/main_comparisons.csv`. `build_tables.py` requires Matplotlib and writes nine LaTeX audit tables and `generated/fig_theta.pdf`. The scripts use repository-relative paths and make no network or model calls. A LaTeX installation is not needed to regenerate these files; compiling their fragments separately requires the appropriate table and longtable packages.

These commands reproduce tables and the figure **from stored summaries**. They do not rerun model experiments, generate the source benchmarks, or rebootstrap unavailable expanded-study outcomes. Last-digit differences can arise when aggregating already-rounded cell summaries. In particular, the 55-cell mean computed from the two-decimal expanded table is not a recovery of unrounded per-query accuracy.

`SHA256SUMS.json` records the exact bytes of the deposited files, excluding the checksum manifest itself. `.gitattributes` disables Git line-ending conversion so that a checkout preserves those bytes across operating systems. Regenerated plots may have different file hashes because PDF metadata and rendering dependencies can vary; the stored release artifacts and their checksums remain the reference copies.

## Files and schemas

| File | Contents |
|---|---|
| `data/evidence_results.json` | Consolidated numerical source used by the audit rendering script; section descriptions below. |
| `data/main_33_cells_all_arms.csv` | 297 rows, nine arms in each of 33 reader-unit cells. `unit`, `judge`, `reader`, `arm`, `n_streams`, and `K` describe the run; `acc` is answer accuracy; `fm`/`fs` are false-merge/false-split rates; `arr`, `vsens`, `stale`, `evict`, `prec`, `rec` are archived diagnostics. Empty fields mean unavailable or inapplicable, not zero; `evict_note` preserves structural-zero annotations. `file` is an archived result basename. |
| `data/learned_matrix_18_cells.csv` | 18 rows: feature family, source, target, AUROC, sample counts, and `fm`/`fs`. Diagonal entries are training fits, not held-out validation. |
| `data/calibration_repeats.csv` | 108 configuration summaries, including sample mode/size, feasibility, number of draws, seed, class-degenerate draws, and marginal medians/Q1/Q3 for `fm` and `fs`. These are quartiles over repeated draws, not confidence intervals. |
| `data/weighted_threshold_sensitivity.csv` | 15 minimizing threshold settings, including ties; unit, false-merge weight `lambda`, threshold, structural rates, accuracy, and accuracy gap to the grid best. |
| `data/expanded_two_arm_66_cells.csv` | Long-form expanded superseding-query table: reader label/full name, unit, lb-pivot-minus-RAG mean accuracy difference, 95% CI direction, precision and provenance. Blank `ci_lower`/`ci_upper` are intentional. |
| `data/expanded_missing_raw_cells.csv` | Recovery inventory of 23 expected expanded-run files not found; model names use archived naming. It does not invalidate or replace the author-supplied table. |
| `data/pair_diagnostics_table1.csv` | The 20 reported construction/backend diagnostic rows, with A/B/C2/D/E AUROC and task-A best-F1 structural rates. Rounded transcription of the manuscript table, not raw scoring outputs; KU task D is undefined because no N2 pairs exist. |
| `data/deployed_operation_counts.csv` | All 18 deployed-run operation counts, evaluated denominators, wrong-target counts, rates, counting methods, and original source hashes. |
| `data/deployed_schema.json` | Column definitions and mapping to the consolidated JSON. |
| `data/provenance.json` | Counts, scope, hashes of supplied source files, and confirmation that the expanded CSV agrees with the manuscript superseding-query table. |
| `protocol/prompts.md` | Prompt wording extracted from the supplied experiment appendix, with display-only line wrapping. |
| `protocol/experimental_scope.md` | Construction, decoding, pairing, calibration, and uncertainty scope needed to interpret these summaries. |

JSON sections `main`, `learned`, `calibration`, and `weighted` match the four corresponding CSVs. `expanded_two_arm` stores the rounded 66-cell table and author interval flags. `thresholds` stores 15 threshold-grid rows; `threshold_pivot` stores the paired query-pivot baselines. `restricted_view` stores six rows ordered as unit, reader, full, k=4, k=2, k=1, and RAG. `rank` contains nine paired contrasts and stored interval endpoints, resampling scope, seed, and resample count. `subject` contains the 830-pair controlled-subset summary. `deployed` contains 18 separately executed operation-count summaries, matching `deployed_operation_counts.csv`. Each entry retains ADD/UPDATE/DELETE counts, `operations_evaluated` (= UPDATE + DELETE), `mis_targeted`, and `rate`; a zero denominator gives JSON `null` and a blank CSV rate, rendered N/A. Mem0 also retains the archived NONE count.

## Interpretation

The main run is an **unbalanced 33-cell inventory with ten readers**, not a 3-by-11 design. The expanded two-arm run has six units and eleven readers (66 cells); its non-generated summary uses five units and eleven readers (55 cells). Their pooled estimates must not be mixed. In the main archive, arm `latebind` corresponds to the paper's pairwise read-time comparator; `lb-pivot` is the proposed query-conditioned arm.

Expanded CI labels `above_zero`, `below_zero`, and `includes_zero` preserve the table's bold, underlined, and plain entries. “Includes zero” is not evidence of equivalence. Main-run sign tests are descriptive because readers share streams. Rank intervals are from a different probe with joint stream resampling and fixed displayed cutoffs.

LangMem operation counts come from changes between adjacent stored states; INSERT is displayed as Adds. Mem0 counts come from returned write-event records. Neither is a count of internal API calls. All 18 original deployed-run traces were available for checking these counts; the 23 missing raw files above belong to the expanded two-arm study. All observed DELETE counts are zero, including the custom LangMem runs that enable deletion. Wrong counts observed mis-targeted UPDATE/DELETE events. Mem0 has Wrong = 0 and Rate = N/A because it has no UPDATE/DELETE events; N/A is not a measured zero error rate. The deposit includes these aggregates and original source hashes, not the raw conversational traces.

## Resource access and licensing

Third-party benchmark records, model weights, credentials, and private conversational data are not included. Acquire external resources from their original providers under their applicable licenses and access conditions. This repository does not claim to replace the complete primary experiment archive.

Analysis code is licensed under MIT; result data, protocols, rendered outputs, and research documentation are licensed under CC BY 4.0. See `LICENSING.md`, `CODE_LICENSE`, and `DATA_LICENSE` for scope and attribution. The attribution name is LATEBIND contributors during anonymous review.
