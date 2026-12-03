PAIR_FEWSHOT = 'Decide whether two records fill the SAME memory slot: same subject AND same attribute. Values may agree, or CONFLICT because one record is a later update; conflicting values on the same subject+attribute are still the SAME slot. Judge identity of subject+attribute only, never truthfulness.\nExamples:\nA: Alice lives in Boston. B: Alice lives in Denver. -> SAME (subject Alice, attribute city; B updates A)\nA: Alice lives in Boston. B: Bob lives in Boston. -> DIFFERENT (different subjects, shared value)\nA: Alice lives in Boston. B: Alice was born in 1990. -> DIFFERENT (different attributes)\nReply with ONLY one word: SAME or DIFFERENT.'
PAIR_NAIVE = 'Two statements each assert one fact. Decide if they describe the SAME attribute of the SAME subject -- so that if one is newer it would supersede/update the other -- or a different subject or attribute.\nReply with ONLY one word: SAME or DIFFERENT.'
PIVOT_SYSTEM = "A memory RECORD asserts one fact: some attribute of some subject has some value. A QUERY asks about one attribute of one subject. Decide if the record is ABOUT that same attribute of that same subject -- regardless of wording or phrasing, and regardless of whether its value is current or outdated. A record about the same attribute of a DIFFERENT subject is DIFFERENT.\nExample: QUERY city Alice lives in; RECORD 'Alice lives in Boston.' -> SAME\nExample: QUERY city Alice lives in; RECORD 'Alice moved to Denver.' -> SAME (different wording, still her city)\nExample: QUERY city Alice lives in; RECORD 'Alice's place of residence is Boston.' -> SAME (same attribute, different phrasing)\nExample: QUERY city Alice lives in; RECORD 'Bob lives in Boston.' -> DIFFERENT (different subject)\nReply with ONLY one word: SAME or DIFFERENT."
READER_SYSTEM = "Answer from the MEMORY only. It may contain updates; the CURRENT value is the most recent one. Reply with just the value, or 'unknown' if absent."

import hashlib
import json
import re
import unicodedata

TIMESTAMP_NOTE = " Each memory record is prefixed with its recorded timestamp [t=...]. Larger timestamps denote later records; use these timestamps rather than presentation order to identify the current value."

def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def prepare_records(stream):
    return [{"record_id": str(stream["id"]) + ":" + str(i), "source_index": i, "t": s["t"], "text": s["text"], "slot": s["slot"]} for i, s in enumerate(stream["stmts"])]

def prepare_queries(stream):
    result = []
    for i, q in enumerate(stream["queries"]):
        result.append({**q, "query_id": str(stream["id"]) + ":q" + str(i), "source_index": i, "gold_aliases": [q["gold"]], "is_superseding": bool(q.get("superseded", []))})
    return result

def render_records(records, timestamped=False):
    return "\n".join(("[t=" + str(r["t"]) + "] " if timestamped else "") + r["text"] for r in records)

def reader_messages(desc, records, timestamped=False):
    view = render_records(records, timestamped)
    return [{"role": "system", "content": READER_SYSTEM + (TIMESTAMP_NOTE if timestamped else "")}, {"role": "user", "content": "MEMORY:\n" + view + "\n\nWhat is the " + desc + "? Answer:"}]

def pair_messages(a, b, variant="fewshot"):
    a, b = sorted((a, b))
    if variant not in ("fewshot", "naive"):
        raise ValueError(variant)
    return [{"role": "system", "content": PAIR_FEWSHOT if variant == "fewshot" else PAIR_NAIVE}, {"role": "user", "content": "A: " + a + "\nB: " + b + "\nDecision:"}]

def pivot_messages(desc, text):
    return [{"role": "system", "content": PIVOT_SYSTEM}, {"role": "user", "content": "RECORD: " + text + "\nQUERY: what is the " + desc + "?\nDecision:"}]

def legacy_visible(raw):
    return re.sub(r"<think>.*?</think>", " ", raw or "", flags=re.DOTALL).strip()

def legacy_parse(raw, vocab):
    text = legacy_visible(raw).lower()
    for value in vocab:
        if value.lower() in text:
            return value.lower()
    return text.strip()[:24]

def normalize_exact(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())

def score_response(raw, query):
    parsed = legacy_parse(raw, query["vocab"])
    aliases = query.get("gold_aliases", [query["gold"]])
    strict = normalize_exact(raw)
    visible = normalize_exact(legacy_visible(raw))
    return {"old_parsed": parsed, "old_correct": query["gold"].lower() in parsed, "old_stale": any(v.lower() in parsed for v in query.get("superseded", [])), "strict_normalized_raw": strict, "strict_em": strict in {normalize_exact(v) for v in aliases}, "strict_visible_em": visible in {normalize_exact(v) for v in aliases}, "strict_stale": strict in {normalize_exact(v) for v in query.get("superseded", [])}}

def judge_verdict(raw):
    return bool(re.search(r"\bSAME\b", legacy_visible(raw).upper()))

def token_limit(model, role):
    if role == "reader":
        return 512 if "r1" in model else 16
    if role == "judge":
        return 384 if "r1" in model else 8
    raise ValueError(role)

def gold_trace(records, candidate_ids, served_ids, query):
    current = [r for r in records if r["slot"] == query["slot"]]
    if current:
        latest = max(r["t"] for r in current)
        current = [r for r in current if r["t"] == latest]
    ids = {r["record_id"] for r in current}
    return {"latest_gold_record_ids": sorted(ids), "latest_gold_in_candidates": bool(ids.intersection(candidate_ids)), "latest_gold_in_served": bool(ids.intersection(served_ids)), "served_slot_correct": bool(served_ids) and all(next(r for r in records if r["record_id"] == rid)["slot"] == query["slot"] for rid in served_ids)}
