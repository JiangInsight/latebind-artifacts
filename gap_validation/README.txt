Controlled source-disjoint validation: release component for version 1.2.0

PACKAGE STATUS
This directory initially stages code and protocol documentation. It is a complete results package only when RELEASE.json states COMPLETE_VERIFIED and SHA256SUMS.json covers the data directory. Staged documentation alone does not report experiment completion. No raw third-party records, memory histories, questions instantiated with actual subjects, generated answers, gold values, original source IDs, or source-to-component mapping are distributed here.

WHAT IS INCLUDED
The completed package supplies 1,152 anonymous reader outcome rows, 48 model/relation/length/arm summaries, 144 timing summaries, eight primary paired contrasts, 216 secondary descriptive contrasts, and aggregate-only diagnostic results. Model outputs remain private. Published binary scores and selection indicators permit independent arithmetic verification; they do not permit independent semantic rescoring of the private answers. The constructor can recreate controlled input histories locally from separately obtained source resources. This package does not provide an API execution runner or claim that model outputs can be regenerated bit for bit.

TWO DISTINCT EXPERIMENTS
The diagnostic aggregate describes eight previously inspected P36 bases under a factorial diagnostic protocol. These cases are descriptive diagnosis, not new held-out validation. Completion-style versus direct questions, original versus explicit hypothetical-scenario reading instructions, and original versus truth-irrelevant judgment instructions are separate conditions. Counterfactual value swaps preserve templates. Archived neighbor labels and source-derived target labels are constructed labels, not human-validated semantic gold. Every diagnostic cell remains reported, including zeros; no diagnostic cases are exchanged for easier ones.

The new validation uses P159 headquarters and P108 employer as focal relations, 24 source components per relation. Both relation families appeared as secondary relations in older inputs; they are not entirely unseen relation families. The primary and eleven donor source cases and normalized subjects in each new component are disjoint from those of the other 47 components and from the conservative old exposure inventory. The inventory covers both complete historical P264/P36 pools and old long-history donors, not only the earlier selected test streams. Normalized names do not resolve every possible alias and do not address language-model pretraining exposure.

Each component has N7 and N112 versions of one primary question. Seven semantic records contain three target-slot observations, two same-subject archive-tag observations, and two different-subject same-relation shared-value distractors. N112 adds 105 records by cycling over eleven exclusive donor subjects and alternating old/new values through three fixed templates. These are repeated observations, not 105 independent people or entities. Across lengths the seven semantic records and early/middle/late bucket are retained; absolute timestamps and some relative ordering differ. Each relation has eight components in each bucket. The two lengths repeat the same bases and must not be counted as 48 independent bases per relation.

These histories are controlled hypothetical scenarios, not natural conversations. Their single-current-value assumption applies within the constructed memory task. Three relation templates, shared values, and relation semantics limit population-level generalization despite source disjointness.

METHODS AND PRESENTATION
The six arms are latebind-k4, timestamp-rag-k4, latest-in-top4, nearest1, timestamp-full-context, and oracle-latest. Nomic cosine retrieval uses the full natural question and raw statement text, without source IDs, slots, roles or gold metadata. All restricted-candidate arms share the same top four. LATEBIND accepts exact normal-stop SAME judgments and projects to the latest accepted timestamp. Any invalid top-four verdict triggers the prespecified nearest-record fallback; a valid but empty accepted set has a separately recorded nearest fallback. These failures and all answers remain in the results.

The timestamp-RAG arm reads four candidates in cosine order. Latest-in-top4 reads the latest candidate without slot filtering. Nearest1 reads the highest-cosine record. Full context reads all records in chronological order. The oracle receives the constructed latest target record and is explicitly a diagnostic control, not a deployable method or an inclusion filter. This study tests restricted-candidate binding; it does not include full binding over all 112 records.

All six arms use the same hypothetical-memory reader instructions and [t=integer] record presentation. The new direct relational question and explicit scenario instruction differ from the older completion-style protocol. The original P36 zero results are retained; this is a separate controlled test, not a retroactive correction of them. The complete generic prompts, relation templates and question templates are in protocol/construction_protocol.json. No actual subjects or values appear there.

The requested configurations are qwen2.5:7b-instruct with judge16/reader64 tokens and gpt-6.2-astra with judge128/reader128 tokens, each at temperature zero. These are different requested budgets, not an architecture-only or cost-matched comparison. Requested token caps do not prove provider enforcement. Aggregate finish and reported token information is included in execution_counts.json after completion. No human annotation or independent human validation is claimed.

FROZEN SCORING AND INFERENCE
Strict correctness compares the full raw answer with the single frozen target value after NFKC normalization, case folding and whitespace collapse. Punctuation and explanations remain significant. Invalid or non-stop reader responses count incorrect. A valid fallback answer is scored by the same rule and remains in unconditional accuracy.

Separate sensitivity scores delete Unicode punctuation after NFKC/case folding and use the historical parser, respectively. The historical parser removes think blocks, searches old then new vocabulary strings, and otherwise truncates the lowercased answer to 24 characters before testing the target substring. It is not interchangeable with strict matching. Public scores were computed from the same raw responses; the public verifier does not recompute these text-dependent labels.

The primary family is N112 strict LATEBIND-minus-timestamp-RAG and LATEBIND-minus-latest-in-top4 for two models and two relations: eight contrasts, each using all 24 paired components. Python random.Random(20261208) generates 10,000 draws of 24 indices, with the same index matrix reused within a relation and the generator reset identically across relations. Components are ordered as in the anonymous B-code sequence, which preserves the frozen within-relation ordering. Intervals use linear-interpolated 2.5th/97.5th percentiles of paired mean differences. Exact two-sided McNemar p-values receive one Holm correction across all eight primary contrasts. Intervals are per contrast, not simultaneous eight-contrast regions.

N7, timing strata, alternative scores, full context, nearest1 and oracle comparisons are descriptive. All deployment arms are compared descriptively with the oracle. No cases are removed for oracle failure or invalid judgments. Selection recall, acceptance, projection, fallback and conditional reading appear alongside unconditional accuracy. Shared top-four diagnostics repeat across arm rows and must not be summed across arms. Zero conditional denominators are blank CSV cells, not zero accuracy. Source-block inference is conditional on the fixed sample, templates and constructed semantics; it is not a population guarantee for arbitrary agent memory.

OFFLINE RESULTS VERIFICATION
From the repository root, after this component is installed as gap_validation:
python gap_validation/scripts/reproduce_statistics.py --data gap_validation/data --out LOCAL_RECOMPUTED_RESULTS

The script requires only Python's standard library, makes no network or model requests, refuses existing output directories, verifies the row schema and pairing, and compares every published aggregate and contrast with its deterministic reconstruction. It writes independently recomputed tables and verification.json. SHA256SUMS.json binds the released files; its own hash should be verified against the parent release manifest. Verification confirms arithmetic and internal consistency of released scores, not private response correctness.

LOCAL INPUT RECONSTRUCTION
Obtain CounterFact separately under the source resource's terms. Its verified raw SHA256 is d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f. See matched_replication/RECONSTRUCTION.txt and its source links in the parent repository.

First reconstruct the full old pools:
python matched_replication/reconstruct_core_streams.py --counterfact PATH_TO_COUNTERFACT_JSON --out LOCAL_OLD_ARCHIVE

Then reconstruct the new validation histories:
python gap_validation/scripts/reconstruct_validation.py --counterfact PATH_TO_COUNTERFACT_JSON --old-archive LOCAL_OLD_ARCHIVE --out LOCAL_NEW_VALIDATION

The constructor uses the public sibling matched_replication/portable_prepare_long_cases.py and reconstruction_expected.json to recover old long-history exposure. If installed elsewhere, pass --reconstruction-tools PATH_TO_MATCHED_REPLICATION. The old core selection is rebuilt with its historical seed; old long inputs must match their frozen hash. New normalized-subject groups, exclusion, seed20261208 allocation, eleven-donor blocks, templates and timing follow the frozen recipe. The output cases' semantic JSON SHA256 must equal 8996f7940ffea54b9bcb772841bd1941be7a7eb961a1149c2e38ceefb4c5798c. The portable script has its own provenance hash and does not claim to be the byte-identical private executable.

Generated cases, queries, gold values and source linkage stay in LOCAL_NEW_VALIDATION and must not be uploaded automatically. The constructor makes no model calls. Reproducing its source-derived inputs does not reproduce the private model-response journals or semantic gold validation.

RELEASE MAINTENANCE
complete_package.py is a local packaging gate, not a model runner. Completing this stage requires separately approved SHA256 values for the frozen stage manifest and an independent source-rederivation audit receipt. The latter binds all complete analysis files, the diagnostic aggregate, the six source journals and the frozen validation protocol. It must be produced by an independent check of completed source records; a self-declared COMPLETE flag or a re-signed aggregate manifest is insufficient. Neither the private journals nor the audit's source linkage are copied into the release. The script accepts only the fixed staged file inventory, rejects links and extra files, prepares the entire completed package separately, and rolls back replacement if installation verification fails.

For synthetic offline arithmetic and schema checks:
python gap_validation/scripts/test_offline.py

LICENSING
Code is MIT; released derived data and documentation are CC BY 4.0. See LICENSING.txt and LICENSE-MIT.txt. Third-party source resources retain their original terms and are not redistributed in this component.
