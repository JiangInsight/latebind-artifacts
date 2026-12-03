Completed model-based diagnostic and label-sensitivity artifacts

These files contain anonymous derived scores, labels and aggregates only. No raw histories, questions, candidate responses, inferred reference answers, source identity mapping, credentials, account billing or local file paths are included. Model labels are not human annotation or semantic ground truth.

The semantic sample contains212 stratified pairs. Report corpora, judges, directions and eligibility coverage separately. No independent-pair confidence intervals are claimed. The224-response old audit and optional648-response new paired audit are different samples and must not be pooled. Controlled-anchor checks do not validate natural-data truth.

Run python reproduce_label_sensitivity.py --out reproduced.json to recompute the label-sensitivity estimates from the anonymous derived data using only the Python standard library. Judge prompt text is in data/judge_prompts.json; it does not contain a provider endpoint or authentication information.

Existing repository data/code licenses govern this addition. No references or original experimental results are replaced by these sensitivity analyses.

Execution accounting is recorded separately in data/execution_notes.json. Planned logical jobs and saved responses must not be confused with request attempts. An interrupted attempt without a saved outcome can be repeated on resume; its earlier provider outcome is unknown, and its token/timing use is unavailable. All saved jobs, including invalid outputs, remain terminal and are not reevaluated. The execution notes contain counts only, without request text, identifiers, account information or host paths.

Relabeling and eligibility filtering can change task membership; the resulting AUROCs do not necessarily describe the same pairs as the original proxy analysis. Some C2 subsets contain very few eligible pairs, so report positive/negative counts and retained-weight coverage together with the score. The old 224-answer sample contains two responses in each of 112 model/unit/arm/reader-cap strata. It is not a validation sample for the historical headline experiment or the new matched core, and its descriptive agreement rates must not be generalized to those experiments.
