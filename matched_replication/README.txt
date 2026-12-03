Completed matched experiments

This package contains three separately validated runs: the 134-stream matched core, the 16-base controlled history extension, and the six-case uncached-prompt/model-reload cost measurement. Their separate completion inventories are in execution_inventory.json. Inventory totals must not be interpreted as a pooled accuracy estimate or independent sample size.

Read PUBLIC_PROTOCOL.txt for design and scoring, and RECONSTRUCTION.txt for input construction from externally obtained licensed resources. The raw third-party records, raw model answers, credentials and local model files are excluded. The deposited query indicators, call usage and model/configuration hashes support numerical verification. Use the recorded checkpoint digests when repeating execution; a model tag alone does not identify the executed version.

Install the analysis dependency with:
python -m pip install -r requirements.txt

After the local uncached-prompt run has completed, regenerate its summaries with:
python summarize_uncached_cost.py --run LOCAL_UNCACHED_RUN

The core/ and long/ directories preserve the same output schema. Two long/ CSV files contain no result rows by design: matched_reader_interactions.csv is inapplicable because the extension uses one reader, and matched_synth_family_metrics.csv is inapplicable because it contains only CounterFact units. They are not missing executions. Empty confidence-interval fields mark descriptive-only estimates under the documented dependence structure.

ROUND3_PROTOCOL_REVIEW.txt records the methodological interpretation of these runs. Its human-validation statement concerns the absence of human annotation. Separate model-based semantic and answer-scoring audits are deposited in their own package; those judgments remain model-derived and do not fill human annotation forms or recover the missing historical raw files.

The repository's MIT code license and CC BY 4.0 data/documentation license apply. Third-party resource terms remain applicable.
