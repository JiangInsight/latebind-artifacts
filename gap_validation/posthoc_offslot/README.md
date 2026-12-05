# Post hoc off-slot stratification

Splits the 48 validation bases by whether a newer off-slot record is among the top four candidates, identified by latest-in-four not selecting the latest target, and counts strict correct answers per arm. Run `python posthoc_offslot_strata.py --scores ../data/anonymous_scores.csv`. Descriptive; the primary length-112 analysis is unchanged.
