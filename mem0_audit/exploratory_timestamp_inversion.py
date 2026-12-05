"""EXPLORATORY (post hoc, not in the frozen protocol): do superseded values carry later write timestamps than the current value?

For each superseding query and each Mem0 view, a served memory is 'gold-only' if its text contains the gold value
and no superseded value, and 'stale-only' if it contains a superseded value and not the gold value. For CounterFact units both
memory types must also mention the queried subject, so that memories of other subjects sharing the old value are
excluded; synth subjects are implicit and synth is not analyzed. Inversion: the latest stale-only write time is later
than the latest gold-only write time (both present). Views are read from
the frozen reader journal; the reader is irrelevant, so one reader's rows are used per view.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import paired_prompt_records as ppr  # noqa: E402


def has(text, value):
    return ppr.normalize_exact(value) in ppr.normalize_exact(text)


rows = [json.loads(l) for l in (ROOT / 'runs' / 'readers' / 'answers.jsonl').open(encoding='utf8')]
out = collections.defaultdict(collections.Counter)
for r in rows:
    if r['model'] != 'qwen2.5:7b-instruct' or not r['query'].get('superseded') or r['unit'] == 'synth':
        continue
    q = r['query']
    subject = q['slot'].split('|')[0]
    served = [s for s in r['served'] if has(s['text'], subject)]
    gold = [s['t'] for s in served if has(s['text'], q['gold']) and not any(has(s['text'], v) for v in q['superseded'])]
    stale = [s['t'] for s in served if any(has(s['text'], v) for v in q['superseded']) and not has(s['text'], q['gold'])]
    key = (r['mem0_version'], r['unit'], r['budget'])
    out[key]['queries'] += 1
    out[key]['same_subject_stale_present'] += bool(stale)
    out[key]['same_subject_gold_present'] += bool(gold)
    out[key]['both_present'] += bool(gold and stale)
    out[key]['inversion'] += bool(gold and stale and max(stale) > max(gold))
    out[key]['tie'] += bool(gold and stale and max(stale) == max(gold))
result = {'|'.join(k): dict(v) for k, v in sorted(out.items())}
(ROOT / 'analysis' / 'exploratory_timestamp_inversion.json').write_text(json.dumps(dict(role='exploratory_post_hoc', result=result), indent=1), encoding='utf8')
for k, v in result.items():
    print(k, v)
