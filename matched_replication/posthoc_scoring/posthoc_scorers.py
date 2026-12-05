"""Post hoc scorer sensitivity on the completed matched core (prompted by a simulated TOIS review, 2026-12-05).

    python -I posthoc_scorers.py

Re-scores the 7236 saved reader responses without any model call and reuses the frozen summarizer's stream-mean
estimator and source-block bootstrap (10000 draws, plan seed) for every prespecified contrast. Scorers:
  strict   frozen primary: NFKC, casefold, whitespace collapse, exact match (punctuation and explanation retained)
  parser   frozen secondary: archived vocabulary-first parser
  punct    post hoc: strict after removing <think> blocks, Unicode punctuation and one leading article
  value    post hoc: the response contains a gold alias as a whole phrase and no other vocabulary value
  words    response length in words after the punct normalization (descriptive)
Outputs aggregate numbers only (posthoc_scorers.json); raw responses stay local.
"""
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / 'public_matched_runs'
RUN = HERE.parent / 'final_core_audit' / 'snapshot'
sys.path.insert(0, str(PUBLIC))
import summarize_matched_revalidation as S  # noqa: E402
from paired_prompt_records import score_response  # noqa: E402

SCORERS = ['strict', 'parser', 'punct', 'value', 'value_stale', 'words']
S.METRICS = SCORERS


def norm(text):
    text = re.sub(r'<think>.*?</think>', ' ', text or '', flags=re.DOTALL)
    text = unicodedata.normalize('NFKC', text).casefold()
    text = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in text)
    words = text.split()
    if words and words[0] in ('the', 'a', 'an'):
        words = words[1:]
    return ' '.join(words)


def value_scores(raw, query):
    response = ' ' + norm(raw) + ' '
    golds = {norm(v) for v in query.get('gold_aliases', [query['gold']])} - {''}
    gold_hit = any(' ' + g + ' ' in response for g in golds)
    rest = response
    for g in sorted(golds, key=len, reverse=True):
        rest = rest.replace(' ' + g + ' ', ' | ')
    others = {norm(v) for v in query['vocab']} - golds - {''}
    other_hit = any(' ' + o + ' ' in rest for o in others)
    stale = {norm(v) for v in query.get('superseded', [])} - golds - {''}
    stale_hit = any(' ' + s + ' ' in rest for s in stale)
    return int(gold_hit and not other_hit), int(stale_hit and not gold_hit)


def main():
    plan = json.loads((RUN / 'plan.json').read_text(encoding='utf8'))
    calls = {c['call_id']: c for c in S.read_rows(RUN / 'calls.jsonl')}
    answers = S.read_rows(RUN / 'answers.jsonl')
    assert len(answers) == plan['expected_reader_calls'] == 7236
    audit = json.loads((PUBLIC / 'source_independence_audit.json').read_text(encoding='utf8'))
    mapping = {(r['unit'], r['stream_id']): r['source_overlap_cluster'] for r in audit['mapping']}
    for r in answers:
        raw = calls[r['call_id']]['response']['message']['content']
        assert r['scoring'] == score_response(raw, r['query'])
        golds = {norm(v) for v in r['query'].get('gold_aliases', [r['query']['gold']])}
        value, stale = value_scores(raw, r['query'])
        r['metrics'] = {'strict': int(r['scoring']['strict_em']), 'parser': int(r['scoring']['old_correct']),
                        'punct': int(norm(raw) in golds), 'value': value, 'value_stale': stale, 'words': len(norm(raw).split())}
        assert r['metrics']['punct'] >= r['metrics']['strict']
    grouped = collections.defaultdict(list)
    for r in answers:
        if r['query']['superseded']:
            grouped[(r['model'], r['unit'], r['arm'])].append(r)
    out = {'role': 'post_hoc_scorer_sensitivity', 'stratum': 'superseding', 'seed': plan['seed'], 'draws': 10000, 'absolute': [], 'contrasts': []}
    for (model, unit, arm), rows in sorted(grouped.items()):
        values = S.means_by_stream(rows)
        clusters = {sid: mapping[(unit, sid)] for sid in values}
        est = S.estimate(values, clusters, False, plan['seed'])
        out['absolute'].append({'model': model, 'unit': unit, 'arm': arm, 'n': len(rows), **{k: est[k]['mean'] for k in SCORERS}})
    for model, unit in sorted({(k[0], k[1]) for k in grouped}):
        for left, right in S.CONTRASTS:
            a = {(r['stream_id'], r['query_id']): r for r in grouped[(model, unit, left)]}
            b = {(r['stream_id'], r['query_id']): r for r in grouped[(model, unit, right)]}
            rows = [{**a[k], 'metrics': {m: a[k]['metrics'][m] - b[k]['metrics'][m] for m in SCORERS}} for k in sorted(a.keys() & b.keys())]
            values = S.means_by_stream(rows)
            clusters = {sid: mapping[(unit, sid)] for sid in values}
            est = S.estimate(values, clusters, unit != 'synth', plan['seed'])
            out['contrasts'].append({'model': model, 'unit': unit, 'contrast': left + ' - ' + right, 'pairs': len(rows),
                                     **{m: [est[m]['mean'], est[m]['ci_low'], est[m]['ci_high']] for m in SCORERS}})
    (HERE / 'posthoc_scorers.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf8', newline='\n')
    print('rows', len(answers), 'cells', len(out['absolute']), 'contrasts', len(out['contrasts']))


if __name__ == '__main__':
    main()
