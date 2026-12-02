# Derived offline analyses

The original result tables remain intact. The added files distinguish numerical recovery from new offline fitting and do not contain third-party source text, individual query outcomes, or annotation samples.

## Calibration objectives

The original cosine Extr-to-Hum fits and their random draw sequence reproduce exactly at the archived precision. The prior-corrected and importance-weighted fits are new offline sensitivity analyses using those same balanced samples and cached embeddings. With a frozen score z and intercept b, predictions use z+b>0. A balanced unweighted logistic fit estimates an equal-class loss; importance weights pi/pi_s and (1-pi)/(1-pi_s) instead estimate population logistic loss. Log-odds correction adds logit(pi)-logit(pi_s). Its usual class-prior interpretation assumes calibrated log odds and stable class-conditional scores; a frozen misspecified slope can make it differ from weighted fitting.

For the historical comparison, pi_s=1/2 and pi=74/10292 is the known labeled target-pool prevalence. Calibration pairs are removed from evaluation, so balanced sampling also changes the prevalence of the remaining test pairs. Population-error metrics across different sampling modes therefore do not evaluate an identical test population. FM and FS remain separately reported. The historical implementation rounds each draw's FM/FS before aggregating quartiles; the derived CSV preserves unrounded arithmetic, which can produce a last-digit difference. The audit JSON verifies the original rounding procedure independently.

For source independence, all 1498 LongMemEval-derived Extr pairs are removed, leaving 5277 source training pairs. The 72 Hum item identifiers form 70 components after joining items with a shared case-folded, whitespace-normalized turn. Seed 20260821 partitions the components 35/35, corresponding to 36 items on each side. Retaining within-partition pairs gives a calibration pool of 2626 pairs with 38 positives and a fixed evaluation set of 2483 pairs with 36 positives; 5183 cross-partition pairs are excluded. Neither item identifiers nor text overlap across partitions. The fitting prior is 38/2626 from the complete calibration pool, without using test labels. Ten draws condition on this one fixed partition, so their quartiles are not confidence intervals over new items or split choices.

The original unweighted balanced fit attains low false-split rates under the equal-class objective. Population correction or weighting shifts the operating point toward avoiding false merges at the rare-positive prevalence. This contrast also occurs in the item-disjoint sensitivity analysis. It supports cost-sensitive boundary adaptation, not an explanation based only on class coverage or a claim that an intercept changes ranking. The labels remain their documented provenance proxies. Only cosine Extr-to-Hum transfer was rerun under these exclusions; the full 18-cell learned-feature matrix was not replaced.

The public audit JSON omits item identifiers and selected pair indices. Its source hashes and portable script allow an authorized holder of the external archive to reproduce the local detailed audit. Local detailed outputs are not part of this public deposit.

## Expanded numerical evidence

The 66-cell evidence CSV retains every author-reported point estimate and interval direction. For 43 cells, the recovered archive supports absolute superseding-query accuracies, paired mean differences, and numerical 95% bootstrap bounds. Offline recomputation used 10,000 paired stream resamples, seed 20260808, and the archived cell order. It reproduced all recovered superseding and non-superseding bootstrap summaries. The stream is the resampling unit; four ingestion permutations are grouped within it.

All 43 recovered numerical signs and two-decimal point estimates agree with the supplied table. The other 23 cells remain explicitly summary-only. No confidence bounds or absolute accuracies are inferred for them. The equal-cell mean of the full reported 55-cell subset is a different estimand from any pooled stream-weighted estimate or interval computed on recovered cells alone. Recovered intervals do not quantify uncertainty for the complete 55-cell mean.

## Candidate and reader inputs

In the seven-record restricted-view probe, RAG-7 concatenates all seven records in descending query-similarity order. Full-context uses recorded-time order. Both pass raw text without added timestamp fields. Query-pivot binding instead serves one record after candidate filtering and latest-record selection. At k=1, the positive verdict and empty-set fallback both serve the sole nearest candidate. Consequently k=1 and RAG-7 are not two implementations of the same single-record reader input.

Uncached full-view and k=4 binding require seven and four query-record judgments respectively. Counts 1.75 and 1.00 amortize reuse over four experimental ingestion permutations; they are not token or latency measurements. A direct multi-record reader uses no separate binary judging calls. The result summaries do not retain every raw response or request payload, so they cannot establish bytewise identity of all historical requests or support a new strict-answer scoring audit.
