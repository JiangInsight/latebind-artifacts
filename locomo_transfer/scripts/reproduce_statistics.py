import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent.parent
MODELS = ("q7", "gpt")
ARMS = ("lb4_single", "lb4_all", "lb8_single", "lb8_all", "rag4", "rag8")
ARM_K = {"lb4_single": 4, "lb4_all": 4, "lb8_single": 8, "lb8_all": 8, "rag4": 4, "rag8": 8}
QA_TIE_ORDER = ("lb4_single", "lb4_all", "lb8_single", "lb8_all")
SEED = 20261204
REPLICATES = 10000
SIGNFLIP_TOLERANCE = 1e-12
QUESTIONS = 1540
CLUSTERS = 10
ROWS = QUESTIONS * len(MODELS) * len(ARMS)
DEV_QUESTIONS = 112
REL_TOL = 1e-9
ABS_TOL = 1e-12
OUTPUT_CAPS = {"reader": 256, "scorer": 128}
PROMPT_GUARD = 6000
ALPHABET = "23456789ABCDEFGHJKMNPQRSTVWXYZ"
QID = re.compile("^Q[" + ALPHABET + "]{6}$")
POSTHOC_DATA = "data/posthoc_cross_family_scores.csv"
POSTHOC_STATS = "statistics/posthoc_cross_family_contrasts.json"
POSTHOC_JUDGES = ("gemma2:9b", "llama3.1:latest")
POSTHOC_ARMS = {"q7": ("lb4_single", "lb8_single", "lb8_all", "rag8"), "gpt": ("lb4_single", "lb8_all", "rag8")}
POSTHOC_COLUMNS = ("public_question_id", "public_conversation_id", "model", "arm", "category", "judge", "verdict", "semantic")
POSTHOC_FILE_KEYS = {"schema_version", "metric", "analysis_role", "scope", "verdict_rule", "input", "estimand", "bootstrap", "bootstrap_cluster_order", "signflip_patterns", "primary_family_size", "arm_resolution", "judges"}
CID = re.compile("^C[" + ALPHABET + "]{4}$")
INT = re.compile(r"^(0|[1-9][0-9]*)$")
FLOAT = re.compile(r"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?$")
DATA = "data/paired_scores.csv"
COLUMNS = (
    ("public_question_id", "qid"),
    ("public_conversation_id", "cid"),
    ("model", "model"),
    ("arm", "arm"),
    ("category", "category"),
    ("semantic", "bit"),
    ("semantic_upper", "bit"),
    ("reader_valid", "bool"),
    ("scorer_valid", "bool"),
    ("scorer_verdict", "verdict"),
    ("official_f1", "unit"),
    ("normalized_exact", "bit"),
    ("fallback", "fallback"),
    ("served_count", "count"),
    ("accepted_count", "count"),
    ("input_tokens_cl100k", "count"),
    ("retrieval_complete", "nbool"),
    ("served_complete", "nbool"),
    ("served_content_complete", "nbool"),
    ("served_any_gold_chunk", "nbool"),
    ("eligible_complete_gold", "bool"),
    ("annotated_turns", "count"),
    ("reader_wall_seconds", "nseconds"),
    ("reader_reported_input_tokens", "ncount"),
    ("reader_reported_output_tokens", "ncount"),
    ("scorer_wall_seconds", "nseconds"),
    ("scorer_reported_input_tokens", "ncount"),
    ("scorer_reported_output_tokens", "ncount"),
)
COVERAGE = ("retrieval_complete", "served_complete", "served_content_complete", "served_any_gold_chunk")
NUMERIC_FIELDS = ("served_count", "accepted_count", "input_tokens_cl100k", "reader_wall_seconds", "scorer_wall_seconds", "reader_reported_input_tokens", "reader_reported_output_tokens", "scorer_reported_input_tokens", "scorer_reported_output_tokens")
METRICS = (("semantic", "semantic"), ("semantic_upper", "semantic_upper"), ("official_f1", "f1"), ("normalized_exact", "normalized_exact"))
COUNT_FIELDS = ("reader_invalid", "scorer_invalid", "eligible_evidence", "ineligible_evidence", "retrieval_complete", "served_complete", "served_content_complete", "served_partial_annotated_support", "served_no_annotated_support", "semantic_correct_with_complete_annotated_support", "semantic_correct_without_complete_annotated_support", "semantic_incorrect_with_complete_annotated_support", "semantic_incorrect_without_complete_annotated_support", "fallback_count")
AGGREGATE_VALUES = ("questions", "conversations") + tuple(label + suffix for _, label in METRICS for suffix in ("_micro", "_macro")) + COUNT_FIELDS + tuple(field + suffix for field in NUMERIC_FIELDS for suffix in ("_reported_count", "_sum", "_mean"))
AGGREGATES = (("summary", ("model", "arm"), 12), ("by_category", ("model", "arm", "category"), 48), ("by_conversation", ("model", "arm", "public_conversation_id"), 120))
PRIMARY = tuple({"name": m + "_diagnostic_vs_" + c, "left": m + "_diagnostic", "right": m + "_" + r} for m in MODELS for c, r in (("base", "lb4_single"), ("qa", "qa")))
SECONDARY = tuple({"name": m + "_diagnostic_vs_" + a, "left": m + "_diagnostic", "right": m + "_" + a} for m in MODELS for a in ("lb8_all", "rag4", "rag8"))
STAT_FILES = (("semantic_four_contrasts", "semantic", PRIMARY, True), ("official_f1_four_contrasts", "official_f1", PRIMARY, False), ("semantic_secondary_contrasts", "semantic", SECONDARY, False), ("official_f1_secondary_contrasts", "official_f1", SECONDARY, False))
CONTRAST_FILE_KEYS = {"schema_version", "metric", "analysis_role", "input", "contrast_spec_sha256", "estimand", "bootstrap", "bootstrap_cluster_order", "bootstrap_cluster_order_note", "signflip_patterns", "primary_family_size", "arm_resolution", "inference_scope", "contrasts"}
BOUNDS_FILE_KEYS = {"schema_version", "status", "scope", "input", "arm_resolution", "contrasts"}
BOOTSTRAP = {"replicates": REPLICATES, "seed": SEED, "generator": "numpy.default_rng.PCG64", "quantile_method": "linear", "unit": "conversation", "shared_resample_indices_across_contrasts": True}
ESTIMAND = "equal_weight_mean_of_ten_conversation_paired_differences"
SIGNS = np.asarray(list(itertools.product((-1, 1), repeat=CLUSTERS)), dtype=float)


class Failure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def reject_constant(value):
    raise Failure("non-finite JSON constant " + value)


def load_json(relative):
    path = PACKAGE / relative
    require(path.is_file(), "missing " + relative)
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def parse_value(kind, text, where):
    if kind == "qid":
        require(QID.match(text) is not None, where)
        return text
    if kind == "cid":
        require(CID.match(text) is not None, where)
        return text
    if kind == "model":
        require(text in MODELS, where)
        return text
    if kind == "arm":
        require(text in ARMS, where)
        return text
    if kind == "category":
        require(text in ("1", "2", "3", "4"), where)
        return int(text)
    if kind == "bit":
        require(text in ("0", "1"), where)
        return int(text)
    if kind == "bool":
        require(text in ("true", "false"), where)
        return text == "true"
    if kind == "nbool":
        require(text in ("true", "false", ""), where)
        return None if text == "" else text == "true"
    if kind == "verdict":
        require(text in ("YES", "NO", "INVALID"), where)
        return text
    if kind == "fallback":
        require(text in ("", "invalid_verdict", "empty_accepted_set"), where)
        return text or None
    if kind in ("count", "ncount"):
        if kind == "ncount" and text == "":
            return None
        require(INT.match(text) is not None, where)
        return int(text)
    if kind in ("unit", "nseconds"):
        if kind == "nseconds" and text == "":
            return None
        require(FLOAT.match(text) is not None, where)
        value = float(text)
        require(math.isfinite(value), where)
        require(0.0 <= value <= 1.0 if kind == "unit" else value >= 0.0, where)
        return value
    raise Failure("unknown field kind " + kind)


def check_row(row, where):
    k = ARM_K[row["arm"]]
    reader, scorer, verdict = row["reader_valid"], row["scorer_valid"], row["scorer_verdict"]
    require(scorer == (verdict != "INVALID"), where + ": scorer validity and verdict disagree")
    require(row["semantic"] == int(reader and scorer and verdict == "YES"), where + ": semantic is inconsistent")
    require(row["semantic_upper"] == int(reader and (not scorer or verdict == "YES")), where + ": semantic_upper is inconsistent")
    if not reader:
        require(row["official_f1"] == 0.0 and row["normalized_exact"] == 0, where + ": invalid reader rows must score zero")
    coverage = [row[field] for field in COVERAGE]
    if row["eligible_complete_gold"]:
        require(all(isinstance(value, bool) for value in coverage), where + ": eligible rows need coverage indicators")
        require(not row["served_content_complete"] or row["served_complete"], where + ": content coverage implies raw coverage")
        require(not row["served_complete"] or (row["served_any_gold_chunk"] and row["retrieval_complete"]), where + ": served coverage implies candidate coverage")
    else:
        require(all(value is None for value in coverage), where + ": ineligible rows keep missing coverage indicators")
    require(row["accepted_count"] <= k and row["input_tokens_cl100k"] > 0, where + ": count out of range")
    if row["arm"].startswith("rag"):
        require(row["fallback"] is None and row["served_count"] == k, where + ": RAG rows serve all k candidates")
    elif row["fallback"] is not None:
        require(row["served_count"] == 1, where + ": fallback serves one candidate")
        require(row["fallback"] != "empty_accepted_set" or row["accepted_count"] == 0, where + ": empty accepted set")
    elif row["arm"].endswith("_all"):
        require(1 <= row["served_count"] == row["accepted_count"], where + ": A serves every accepted chunk")
    else:
        require(row["served_count"] == 1 and row["accepted_count"] >= 1, where + ": S serves one accepted chunk")


def read_rows():
    path = PACKAGE / DATA
    require(path.is_file(), "missing " + DATA)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        require(tuple(header) == tuple(name for name, _ in COLUMNS), "paired_scores.csv columns differ from the whitelist")
        rows = []
        for number, record in enumerate(reader, start=2):
            require(len(record) == len(COLUMNS), "line %d: wrong field count" % number)
            row = {name: parse_value(kind, value, "line %d %s" % (number, name)) for (name, kind), value in zip(COLUMNS, record)}
            check_row(row, "line %d" % number)
            rows.append(row)
    return rows


def check_inventory(rows):
    require(len(rows) == ROWS, "expected %d rows, found %d" % (ROWS, len(rows)))
    keys = [(r["public_question_id"], MODELS.index(r["model"]), ARMS.index(r["arm"])) for r in rows]
    require(all(a < b for a, b in zip(keys, keys[1:])), "rows must be unique and ordered by public question code, model order and procedure order")
    by_question = {}
    for row in rows:
        by_question.setdefault(row["public_question_id"], []).append(row)
    require(len(by_question) == QUESTIONS, "expected %d questions" % QUESTIONS)
    full = {(m, a) for m in MODELS for a in ARMS}
    for qid, members in by_question.items():
        require({(r["model"], r["arm"]) for r in members} == full and len(members) == len(full), qid + ": both models and all six procedures are required")
        for field in ("public_conversation_id", "category", "eligible_complete_gold", "annotated_turns"):
            require(len({r[field] for r in members}) == 1, qid + ": " + field + " differs across rows")
    clusters = sorted({r["public_conversation_id"] for r in rows})
    require(len(clusters) == CLUSTERS, "expected ten conversation clusters")
    return clusters


def summarize(rows, group, order):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[field] for field in group), []).append(row)
    cells = {}
    for key, members in groups.items():
        by_cluster = {}
        for row in members:
            by_cluster.setdefault(row["public_conversation_id"], []).append(row)
        clusters = [by_cluster[c] for c in order if c in by_cluster]
        eligible = [r for r in members if r["eligible_complete_gold"]]
        cell = dict(zip(group, key))
        cell["questions"] = len(members)
        cell["conversations"] = len(clusters)
        for metric, label in METRICS:
            cell[label + "_micro"] = sum(r[metric] for r in members) / len(members)
            cell[label + "_macro"] = sum(sum(r[metric] for r in rs) / len(rs) for rs in clusters) / len(clusters)
        cell["reader_invalid"] = sum(not r["reader_valid"] for r in members)
        cell["scorer_invalid"] = sum(not r["scorer_valid"] for r in members)
        cell["eligible_evidence"] = len(eligible)
        cell["ineligible_evidence"] = len(members) - len(eligible)
        cell["retrieval_complete"] = sum(bool(r["retrieval_complete"]) for r in eligible)
        cell["served_complete"] = sum(bool(r["served_complete"]) for r in eligible)
        cell["served_content_complete"] = sum(bool(r["served_content_complete"]) for r in eligible)
        cell["served_partial_annotated_support"] = sum(bool(r["served_any_gold_chunk"]) and not r["served_complete"] for r in eligible)
        cell["served_no_annotated_support"] = sum(not r["served_any_gold_chunk"] for r in eligible)
        cell["semantic_correct_with_complete_annotated_support"] = sum(r["semantic"] == 1 and r["served_complete"] for r in eligible)
        cell["semantic_correct_without_complete_annotated_support"] = sum(r["semantic"] == 1 and not r["served_complete"] for r in eligible)
        cell["semantic_incorrect_with_complete_annotated_support"] = sum(r["semantic"] == 0 and r["served_complete"] for r in eligible)
        cell["semantic_incorrect_without_complete_annotated_support"] = sum(r["semantic"] == 0 and not r["served_complete"] for r in eligible)
        cell["fallback_count"] = sum(r["fallback"] is not None for r in members)
        for field in NUMERIC_FIELDS:
            values = [r[field] for r in members if r[field] is not None]
            cell[field + "_reported_count"] = len(values)
            cell[field + "_sum"] = sum(values) if values else None
            cell[field + "_mean"] = sum(values) / len(values) if values else None
        cells[key] = cell
    return cells


def cell_order(group):
    def key(item):
        k = item[0]
        return (MODELS.index(k[0]), ARMS.index(k[1])) + tuple(k[2:])
    return key


def parse_number(text, where):
    if text == "":
        return None
    if INT.match(text):
        return int(text)
    require(FLOAT.match(text) is not None, where + ": not a number")
    value = float(text)
    require(math.isfinite(value), where + ": non-finite")
    return value


def read_aggregate(name, group, expected):
    path = PACKAGE / "data" / (name + ".csv")
    require(path.is_file(), "missing data/" + name + ".csv")
    kinds = {"model": "model", "arm": "arm", "category": "category", "public_conversation_id": "cid"}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        require(tuple(header) == group + AGGREGATE_VALUES, name + ".csv columns differ")
        cells = {}
        order = []
        for number, record in enumerate(reader, start=2):
            where = "%s.csv line %d" % (name, number)
            require(len(record) == len(header), where + ": wrong field count")
            values = dict(zip(header, record))
            key = tuple(parse_value(kinds[field], values[field], where) for field in group)
            require(key not in cells, where + ": duplicate cell")
            cell = dict(zip(group, key))
            for field in AGGREGATE_VALUES:
                cell[field] = parse_number(values[field], where + " " + field)
            cells[key] = cell
            order.append((MODELS.index(key[0]), ARMS.index(key[1])) + key[2:])
    require(len(cells) == expected, name + ".csv must have %d cells" % expected)
    require(order == sorted(order), name + ".csv rows must follow model, procedure and key order")
    return cells


class Tracker:
    def __init__(self):
        self.labels = {}

    def check(self, label, expected, actual, where):
        if isinstance(expected, (str, bool)) or expected is None or isinstance(actual, (str, bool)) or actual is None:
            require(expected == actual and type(expected) is type(actual), "%s: released %r, recomputed %r" % (where, expected, actual))
            deviation = 0.0
        else:
            require(math.isfinite(expected) and math.isfinite(actual), where + ": non-finite")
            require(math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL), "%s: released %r, recomputed %r" % (where, expected, actual))
            if isinstance(expected, int) and isinstance(actual, int):
                require(expected == actual, where)
            deviation = abs(float(expected) - float(actual))
        entry = self.labels.setdefault(label, {"values_compared": 0, "bitwise_identical": 0, "max_abs_deviation": 0.0})
        entry["values_compared"] += 1
        entry["bitwise_identical"] += int(expected == actual)
        entry["max_abs_deviation"] = max(entry["max_abs_deviation"], deviation)


def wide_scores(rows, metric, resolution):
    table = {}
    for row in rows:
        entry = table.setdefault(row["public_question_id"], {"cluster": row["public_conversation_id"], "scores": {}})
        entry["scores"][row["model"] + "_" + row["arm"]] = row[metric]
    for entry in table.values():
        for model in MODELS:
            for role in ("diagnostic", "qa"):
                entry["scores"][model + "_" + role] = entry["scores"][model + "_" + resolution[model + "_" + role]]
    return table


def signflip(effects):
    observed = abs(float(effects.mean()))
    null = np.abs((SIGNS * effects).mean(axis=1))
    return float(np.mean(null >= observed - SIGNFLIP_TOLERANCE * max(1.0, observed)))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def contrast_family(table, specs, order, indices, primary):
    members = {c: [table[q] for q in sorted(table) if table[q]["cluster"] == c] for c in order}
    results = []
    for spec in specs:
        per = []
        differences = []
        for cluster in order:
            left = np.asarray([e["scores"][spec["left"]] for e in members[cluster]], dtype=float)
            right = np.asarray([e["scores"][spec["right"]] for e in members[cluster]], dtype=float)
            delta = left - right
            differences.extend(delta.tolist())
            per.append({"public_conversation_id": cluster, "questions": len(delta), "left_mean": float(left.mean()), "right_mean": float(right.mean()), "difference": float(delta.mean())})
        effects = np.asarray([p["difference"] for p in per])
        samples = effects[indices].mean(axis=1)
        lower, upper = np.quantile(samples, [0.025, 0.975], method="linear")
        result = {"name": spec["name"], "left": spec["left"], "right": spec["right"], "n_conversations": CLUSTERS, "n_questions": len(differences), "left_conversation_mean": float(np.mean([p["left_mean"] for p in per])), "right_conversation_mean": float(np.mean([p["right_mean"] for p in per])), "difference": float(effects.mean()), "ci_lower": float(lower), "ci_upper": float(upper)}
        if primary:
            result["p_signflip_two_sided"] = signflip(effects)
        result["question_micro_difference_descriptive"] = float(np.mean(differences))
        result["per_conversation"] = per
        results.append(result)
    if primary:
        for result, adjusted in zip(results, holm([r["p_signflip_two_sided"] for r in results])):
            result["p_holm_four"] = adjusted
    return {"contrast_spec_sha256": digest([dict(s) for s in specs]), "contrasts": results}


def resolve(value, resolution):
    model, arm = value.split("_", 1)
    if arm in ("diagnostic", "qa"):
        arm = resolution[model + "_" + arm]
    return model, arm


def ambiguity_bounds(rows, specs, order, resolution):
    lookup = {(r["model"], r["public_question_id"], r["arm"]): r for r in rows}
    questions = sorted({(r["public_conversation_id"], r["public_question_id"]) for r in rows})
    output = []
    for spec in specs:
        left_model, left_arm = resolve(spec["left"], resolution)
        right_model, right_arm = resolve(spec["right"], resolution)
        same = (left_model, left_arm) == (right_model, right_arm)
        per = []
        all_lower = []
        all_upper = []
        for cluster in order:
            lower = []
            upper = []
            for cid, qid in questions:
                if cid != cluster:
                    continue
                left = lookup[(left_model, qid, left_arm)]
                right = lookup[(right_model, qid, right_arm)]
                lower.append(0 if same else left["semantic"] - right["semantic_upper"])
                upper.append(0 if same else left["semantic_upper"] - right["semantic"])
            per.append({"public_conversation_id": cluster, "questions": len(lower), "lower": sum(lower) / len(lower), "upper": sum(upper) / len(upper)})
            all_lower.extend(lower)
            all_upper.extend(upper)
        output.append({"name": spec["name"], "left": spec["left"], "right": spec["right"], "identical_underlying_arm": same, "questions": len(all_lower), "conversations": CLUSTERS, "macro_lower": sum(x["lower"] for x in per) / CLUSTERS, "macro_upper": sum(x["upper"] for x in per) / CLUSTERS, "micro_lower_descriptive": sum(all_lower) / len(all_lower), "micro_upper_descriptive": sum(all_upper) / len(all_upper), "per_conversation": per})
    return {"contrasts": output}


def compare_contrasts(tracker, label, released, recomputed, keys_per):
    require(len(released) == len(recomputed), label + ": contrast count differs")
    for shipped, computed in zip(released, recomputed):
        require(set(shipped) == set(computed), label + ": unexpected or missing fields in " + str(shipped.get("name")))
        for key, value in computed.items():
            if key == "per_conversation":
                entries = shipped["per_conversation"]
                ids = [e.get("public_conversation_id") for e in entries]
                require(ids == sorted(ids) and len(set(ids)) == CLUSTERS, label + ": per-conversation entries must list each code once in code order")
                lookup = {e["public_conversation_id"]: e for e in entries}
                for item in value:
                    entry = lookup[item["public_conversation_id"]]
                    require(set(entry) == set(keys_per), label + ": unexpected per-conversation fields")
                    for field in keys_per:
                        tracker.check(label, entry[field], item[field], "%s %s %s %s" % (label, computed["name"], item["public_conversation_id"], field))
            else:
                tracker.check(label, shipped[key], value, "%s %s %s" % (label, computed["name"], key))


def check_selector(selector):
    require(set(selector) == {"schema_version", "status", "split", "dataset", "development_questions", "rules", "public_protocol_sha256", "models", "not_published"}, "selector summary fields differ")
    require(selector["development_questions"] == DEV_QUESTIONS and selector["status"] == "FROZEN_BEFORE_TEST_GENERATION", "selector scope differs")
    protocol = PACKAGE / "protocol" / "public_protocol.json"
    require(selector["public_protocol_sha256"] == sha256_file(protocol), "selector summary does not bind the public protocol")
    rules = selector["rules"]
    require(set(rules) == {"stage_rule", "stage_sequence", "threshold_numerator", "threshold_denominator", "minimum_improved_questions", "qa_rule", "qa_tie_order", "invalid_outcomes_scored_as"}, "selector rules fields differ")
    require(rules["qa_tie_order"] == list(QA_TIE_ORDER), "tie order differs")
    numerator, denominator, minimum = rules["threshold_numerator"], rules["threshold_denominator"], rules["minimum_improved_questions"]
    require(set(selector["models"]) == set(MODELS), "selector models differ")
    stage_keys = {"left_field", "right_field", "denominator", "net_gain_count", "improved_questions", "worsened_questions", "gain_fraction", "threshold_numerator", "threshold_denominator", "minimum_improved_questions", "triggered"}
    resolution = {}
    decisions = {}
    for model in MODELS:
        entry = selector["models"][model]
        require(set(entry) == {"diagnostic_selected_arm", "qa_selected_arm", "selectors_equal", "diagnostic_eligible_denominator", "qa_denominator", "qa_candidates", "support_counts", "stages"}, model + ": selector fields differ")
        eligible = entry["diagnostic_eligible_denominator"]
        require(0 < eligible <= DEV_QUESTIONS and entry["qa_denominator"] == DEV_QUESTIONS, model + ": denominators differ")

        def evaluate(stage, left, right):
            require(set(stage) == stage_keys, model + ": stage fields differ")
            require(stage["left_field"] == left and stage["right_field"] == right, model + ": stage fields name the wrong comparison")
            require(stage["denominator"] == eligible, model + ": stage denominator differs")
            require(stage["net_gain_count"] == stage["improved_questions"] - stage["worsened_questions"], model + ": net gain differs")
            require(stage["gain_fraction"] == stage["net_gain_count"] / eligible, model + ": gain fraction differs")
            require((stage["threshold_numerator"], stage["threshold_denominator"], stage["minimum_improved_questions"]) == (numerator, denominator, minimum), model + ": thresholds differ")
            triggered = denominator * stage["net_gain_count"] >= numerator * eligible and stage["improved_questions"] >= minimum
            require(stage["triggered"] == triggered, model + ": trigger does not follow the rule")
            return triggered

        stages = entry["stages"]
        require(set(stages) == {"retrieval", "projection"}, model + ": stages differ")
        k = 8 if evaluate(stages["retrieval"], "recall8complete", "recall4complete") else 4
        projection = evaluate(stages["projection"], "served%dallcomplete" % k, "served%dsinglecomplete" % k)
        diagnostic = "lb%d_%s" % (k, "all" if projection else "single")
        require(entry["diagnostic_selected_arm"] == diagnostic, model + ": diagnostic selection does not follow the rule")
        candidates = entry["qa_candidates"]
        require(list(candidates) == list(QA_TIE_ORDER), model + ": QA candidates differ")
        for arm in QA_TIE_ORDER:
            c = candidates[arm]
            require(set(c) == {"correct_sum", "denominator", "invalid_count", "mean"}, model + ": QA candidate fields differ")
            require(c["denominator"] == DEV_QUESTIONS and 0 <= c["correct_sum"] <= DEV_QUESTIONS and 0 <= c["invalid_count"] <= DEV_QUESTIONS and c["mean"] == c["correct_sum"] / DEV_QUESTIONS, model + ": QA candidate values differ")
        qa = max(QA_TIE_ORDER, key=lambda arm: candidates[arm]["correct_sum"])
        require(entry["qa_selected_arm"] == qa and entry["selectors_equal"] == (qa == diagnostic), model + ": QA selection does not follow the rule")
        support = entry["support_counts"]
        require(set(support) == {"selected_k", "candidate_complete_k4", "candidate_complete_k8", "served_single_complete_at_selected_k", "served_all_complete_at_selected_k"} and support["selected_k"] == k, model + ": support counts differ")
        require(support["candidate_complete_k8"] - support["candidate_complete_k4"] == stages["retrieval"]["net_gain_count"], model + ": candidate support counts disagree with the stage gain")
        require(support["served_all_complete_at_selected_k"] - support["served_single_complete_at_selected_k"] == stages["projection"]["net_gain_count"], model + ": served support counts disagree with the stage gain")
        resolution[model + "_diagnostic"] = diagnostic
        resolution[model + "_qa"] = qa
        decisions[model] = {"diagnostic": diagnostic, "qa_only": qa}
    return resolution, decisions


def token_checks(rows):
    result = {}
    for model in MODELS:
        members = [r for r in rows if r["model"] == model]
        entry = {"rows": len(members), "reader_invalid": sum(not r["reader_valid"] for r in members), "scorer_invalid": sum(not r["scorer_valid"] for r in members)}
        for stage in ("reader", "scorer"):
            values = [(r[stage + "_reported_output_tokens"], r) for r in members if r[stage + "_reported_output_tokens"] is not None]
            above = [r for value, r in values if value > OUTPUT_CAPS[stage]]
            entry[stage + "_output_tokens"] = {"requested_cap": OUTPUT_CAPS[stage], "reported_rows": len(values), "max_reported": max(value for value, _ in values) if values else None, "rows_reported_above_requested_cap": len(above), "above_cap_rows_with_valid_output": sum(r[stage + "_valid"] for r in above)}
        prompts = [r["input_tokens_cl100k"] for r in members]
        entry["reader_prompt_cl100k"] = {"guard_exclusive_upper": PROMPT_GUARD, "max": max(prompts), "rows_at_or_above_guard": sum(value >= PROMPT_GUARD for value in prompts)}
        result[model] = entry
    return result


def verify_sha256sums():
    path = PACKAGE / "SHA256SUMS"
    if not path.exists():
        return {"status": "absent"}
    listed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        require(match is not None, "malformed SHA256SUMS line")
        listed[match.group(2)] = match.group(1)
    for relative, expected in listed.items():
        target = PACKAGE / relative
        require(target.is_file() and sha256_file(target) == expected, "checksum mismatch for " + relative)
    present = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*") if p.is_file()}
    return {"status": "verified", "files": len(listed), "unlisted_files_present": sorted(present - set(listed) - {"SHA256SUMS"})}


def read_posthoc(rows):
    base = {(r["public_question_id"], r["model"], r["arm"]): r for r in rows}
    out, seen = [], set()
    with open(PACKAGE / POSTHOC_DATA, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        require(tuple(next(reader)) == POSTHOC_COLUMNS, "posthoc header differs")
        for number, record in enumerate(reader, start=2):
            where = POSTHOC_DATA + " line %d" % number
            require(len(record) == len(POSTHOC_COLUMNS), where + ": field count")
            v = dict(zip(POSTHOC_COLUMNS, record))
            require(QID.match(v["public_question_id"]) is not None and CID.match(v["public_conversation_id"]) is not None, where + ": codes")
            require(v["model"] in POSTHOC_ARMS and v["arm"] in POSTHOC_ARMS[v["model"]] and v["judge"] in POSTHOC_JUDGES, where + ": enums")
            require(v["verdict"] in ("YES", "NO", "INVALID") and v["semantic"] in ("0", "1"), where + ": values")
            key = (v["judge"], v["public_question_id"], v["model"], v["arm"])
            require(key not in seen, where + ": duplicate")
            seen.add(key)
            b = base.get((v["public_question_id"], v["model"], v["arm"]))
            require(b is not None and b["public_conversation_id"] == v["public_conversation_id"] and str(b["category"]) == v["category"], where + ": does not match " + DATA)
            require(int(v["semantic"]) == int(v["verdict"] == "YES" and bool(b["reader_valid"])), where + ": semantic does not follow the verdict rule")
            out.append({"public_question_id": v["public_question_id"], "public_conversation_id": v["public_conversation_id"], "model": v["model"], "arm": v["arm"], "judge": v["judge"], "semantic": int(v["semantic"])})
    require(len(out) == len(POSTHOC_JUDGES) * QUESTIONS * sum(len(a) for a in POSTHOC_ARMS.values()), "posthoc inventory incomplete")
    return out


def posthoc_check(tracker, rows, order, indices, resolution):
    released = load_json(POSTHOC_STATS)
    require(set(released) == POSTHOC_FILE_KEYS, "posthoc statistics fields differ")
    require(released["schema_version"] == 1 and released["metric"] == "semantic" and released["estimand"] == ESTIMAND and released["bootstrap"] == BOOTSTRAP and released["signflip_patterns"] == 2 ** CLUSTERS and released["primary_family_size"] == 4, "posthoc static fields differ")
    require(released["input"] == {"file": POSTHOC_DATA, "sha256": sha256_file(PACKAGE / POSTHOC_DATA)}, "posthoc input binding differs")
    require(released["bootstrap_cluster_order"] == order and released["arm_resolution"] == resolution, "posthoc cluster order or arm resolution differs")
    require(list(released["judges"]) == list(POSTHOC_JUDGES), "posthoc judge list differs")
    scored = read_posthoc(rows)
    primary_scores = {(r["public_question_id"], r["model"], r["arm"]): r["semantic"] for r in rows}
    equal_specs = tuple({"name": m + "_diagnostic_vs_rag8", "left": m + "_diagnostic", "right": m + "_rag8"} for m in MODELS)
    per_keys = ("public_conversation_id", "questions", "left_mean", "right_mean", "difference")
    label = "posthoc_cross_family_contrasts"
    out = {}
    for judge in POSTHOC_JUDGES:
        shipped = released["judges"][judge]
        require(set(shipped) == {"primary_contrasts", "equal_budget_contrasts", "agreement_with_primary_scorer"}, judge + ": posthoc fields differ")
        members = [r for r in scored if r["judge"] == judge]
        table = wide_scores(members, "semantic", resolution)
        result = {}
        for field, specs, primary in (("primary_contrasts", PRIMARY, True), ("equal_budget_contrasts", equal_specs, False)):
            family = contrast_family(table, specs, order, indices, primary)
            require(shipped[field]["contrast_spec_sha256"] == family["contrast_spec_sha256"], judge + ": posthoc contrast specification digest differs")
            require([c.get("name") for c in shipped[field]["contrasts"]] == [x["name"] for x in specs], judge + ": posthoc contrast list differs")
            compare_contrasts(tracker, label, shipped[field]["contrasts"], family["contrasts"], per_keys)
            result[field] = family
        agreement = {}
        for model in MODELS:
            pairs = [(primary_scores[(r["public_question_id"], model, r["arm"])], r["semantic"]) for r in members if r["model"] == model]
            n = len(pairs)
            observed = sum(a == b for a, b in pairs) / n
            pa = sum(a for a, _ in pairs) / n
            pb = sum(b for _, b in pairs) / n
            expected = pa * pb + (1 - pa) * (1 - pb)
            computed = {"n": n, "agreement": observed, "kappa": (observed - expected) / (1 - expected), "primary_yes_rate": pa, "judge_yes_rate": pb}
            require(set(shipped["agreement_with_primary_scorer"][model]) == set(computed), judge + ": agreement fields differ")
            for key, value in computed.items():
                tracker.check(label, shipped["agreement_with_primary_scorer"][model][key], value, "%s %s %s agreement %s" % (label, judge, model, key))
            agreement[model] = computed
        result["agreement_with_primary_scorer"] = agreement
        out[judge] = result
    return out


def interval(contrast):
    return "%+.3f [%+.3f, %+.3f]" % (contrast["difference"], contrast["ci_lower"], contrast["ci_upper"])


def run():
    tracker = Tracker()
    data_sha = sha256_file(PACKAGE / DATA)
    rows = read_rows()
    clusters = check_inventory(rows)
    selector = load_json("development/selector_summary.json")
    resolution, decisions = check_selector(selector)
    stats = {name: load_json("statistics/" + name + ".json") for name, _, _, _ in STAT_FILES}
    order = stats["semantic_four_contrasts"].get("bootstrap_cluster_order")
    require(isinstance(order, list) and len(order) == CLUSTERS and sorted(order) == clusters, "bootstrap_cluster_order must list the ten conversation codes once")
    recomputed = {}
    for name, group, expected in AGGREGATES:
        cells = summarize(rows, group, order)
        released = read_aggregate(name, group, expected)
        require(set(cells) == set(released), name + ": cell keys differ")
        for key in sorted(cells, key=lambda k: (MODELS.index(k[0]), ARMS.index(k[1])) + tuple(k[2:])):
            for field in AGGREGATE_VALUES:
                tracker.check(name, released[key][field], cells[key][field], "%s %s %s" % (name, key, field))
        recomputed[name] = [cells[key] for key in sorted(cells, key=lambda k: (MODELS.index(k[0]), ARMS.index(k[1])) + tuple(k[2:]))]
    indices = np.random.default_rng(SEED).integers(0, CLUSTERS, size=(REPLICATES, CLUSTERS))
    per_keys = ("public_conversation_id", "questions", "left_mean", "right_mean", "difference")
    tables = {}
    for name, metric, specs, primary in STAT_FILES:
        released = stats[name]
        require(set(released) == CONTRAST_FILE_KEYS, name + ": unexpected or missing top-level fields")
        require(released["schema_version"] == 1 and released["metric"] == metric and released["estimand"] == ESTIMAND and released["bootstrap"] == BOOTSTRAP and released["signflip_patterns"] == 2 ** CLUSTERS, name + ": static fields differ")
        require(released["primary_family_size"] == (4 if primary else None), name + ": family size differs")
        require(released["input"] == {"file": DATA, "sha256": data_sha}, name + ": input binding differs")
        require(released["bootstrap_cluster_order"] == order and released["arm_resolution"] == resolution, name + ": cluster order or arm resolution differs")
        if metric not in tables:
            tables[metric] = wide_scores(rows, metric, resolution)
        family = contrast_family(tables[metric], specs, order, indices, primary)
        require(released["contrast_spec_sha256"] == family["contrast_spec_sha256"], name + ": contrast specification digest differs")
        require([c.get("name") for c in released["contrasts"]] == [s["name"] for s in specs], name + ": contrast list differs")
        compare_contrasts(tracker, name, released["contrasts"], family["contrasts"], per_keys)
        recomputed[name] = family
    released = load_json("statistics/semantic_ambiguity_bounds.json")
    require(set(released) == BOUNDS_FILE_KEYS and released["input"] == {"file": DATA, "sha256": data_sha} and released["arm_resolution"] == resolution, "bounds file fields differ")
    bounds = ambiguity_bounds(rows, PRIMARY + SECONDARY, order, resolution)
    require([c.get("name") for c in released["contrasts"]] == [s["name"] for s in PRIMARY + SECONDARY], "bounds contrast list differs")
    compare_contrasts(tracker, "semantic_ambiguity_bounds", released["contrasts"], bounds["contrasts"], ("public_conversation_id", "questions", "lower", "upper"))
    recomputed["semantic_ambiguity_bounds"] = bounds
    recomputed["posthoc_cross_family_contrasts"] = posthoc_check(tracker, rows, order, indices, resolution)
    execution = load_json("execution/execution_counts.json")
    tokens = token_checks(rows)
    require(execution.get("requested_vs_reported_from_paired_rows") == tokens, "token-limit checks differ from the paired rows")
    for model in MODELS:
        require(execution["logical_jobs"]["test"][model] == {"judges": QUESTIONS * 8, "readers": QUESTIONS * 6, "scores": QUESTIONS * 6}, model + ": test logical jobs differ")
    recomputed["requested_vs_reported_from_paired_rows"] = tokens
    sem4 = {c["name"]: c for c in recomputed["semantic_four_contrasts"]["contrasts"]}
    sem2 = {c["name"]: c for c in recomputed["semantic_secondary_contrasts"]["contrasts"]}
    f12 = {c["name"]: c for c in recomputed["official_f1_secondary_contrasts"]["contrasts"]}
    spots = {}
    for name, contrast in sem4.items():
        spots["semantic " + name] = "%s, sign-flip p %.4f, Holm p %.4f" % (interval(contrast), contrast["p_signflip_two_sided"], contrast["p_holm_four"])
    for model in MODELS:
        spots["semantic %s_diagnostic_vs_rag8" % model] = interval(sem2[model + "_diagnostic_vs_rag8"])
        spots["official_f1 %s_diagnostic_vs_rag8" % model] = interval(f12[model + "_diagnostic_vs_rag8"])
    labels = tracker.labels
    report = {
        "status": "PASS",
        "rows": len(rows),
        "questions": QUESTIONS,
        "conversation_clusters": len(clusters),
        "cells_recomputed": {"overall": 12, "category": 48, "conversation": 120},
        "contrasts_recomputed": {"semantic_primary": 4, "official_f1_primary": 4, "semantic_secondary": 6, "official_f1_secondary": 6, "logical_bounds": 10, "posthoc_cross_family": 12},
        "development_decisions_rederived": decisions,
        "values_compared": sum(v["values_compared"] for v in labels.values()),
        "bitwise_identical": sum(v["bitwise_identical"] for v in labels.values()),
        "max_abs_deviation": max(v["max_abs_deviation"] for v in labels.values()),
        "by_file": labels,
        "tolerance": {"relative": REL_TOL, "absolute": ABS_TOL, "integers": "exact"},
        "spot_values": spots,
        "sha256sums": verify_sha256sums(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    return report, recomputed


def main():
    parser = argparse.ArgumentParser(description="Recompute and verify every released aggregate and contrast from data/paired_scores.csv and data/posthoc_cross_family_scores.csv.")
    parser.add_argument("--emit", action="store_true", help="also print the recomputed objects")
    args = parser.parse_args()
    try:
        report, recomputed = run()
    except Failure as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}, indent=2))
        return 1
    if args.emit:
        report["recomputed"] = recomputed
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
