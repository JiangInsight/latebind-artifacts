"""DESCRIPTIVE (derived from the frozen reader journal): superseding-query answers that give a superseded value.

Pooled counts per version, unit, view and reader; strict_stale is exact normalized equality with a superseded value,
parser_stale is the archived parser's stale flag. Also records whole-store completeness of the limit-100 searches.
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = collections.defaultdict(collections.Counter)
for line in (ROOT / 'runs' / 'readers' / 'answers.jsonl').open(encoding='utf8'):
    r = json.loads(line)
    if not r['query'].get('superseded'):
        continue
    key = '|'.join([r['mem0_version'], r['unit'], r['budget'], r['model']])
    out[key]['n'] += 1
    out[key]['strict_correct'] += bool(r['scoring']['strict_em'])
    out[key]['strict_stale'] += bool(r['scoring']['strict_stale'])
    out[key]['parser_correct'] += bool(r['scoring']['old_correct'])
    out[key]['parser_stale'] += bool(r['scoring']['old_stale'])
complete = collections.Counter()
for version in ['1.0.11', '2.2.1']:
    for path in (ROOT / 'runs' / f'mem0_{version}' / 'streams').glob('*.json'):
        receipt = json.loads(path.read_text(encoding='utf8'))
        snap = receipt['snapshot'].get('results', receipt['snapshot']) if isinstance(receipt['snapshot'], dict) else receipt['snapshot']
        complete[version + '|max_store'] = max(complete[version + '|max_store'], len(snap))
        for q in receipt['queries']:
            res = q['results']['all']['response']
            res = res.get('results', res) if isinstance(res, dict) else res
            complete[version + '|limit100_searches'] += 1
            complete[version + '|limit100_whole_store'] += len(res) == len(snap)
result = dict(role='descriptive_derived', stale_answers={k: dict(v) for k, v in sorted(out.items())}, search_completeness=dict(complete))
(ROOT / 'analysis' / 'descriptive_stale_answers.json').write_text(json.dumps(result, indent=1), encoding='utf8')
for k, v in result['stale_answers'].items():
    if '|k4|' in k:
        print(k, v)
print(result['search_completeness'])
