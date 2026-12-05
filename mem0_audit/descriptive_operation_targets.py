"""DESCRIPTIVE (derived from the frozen receipts, not a prespecified test): targets of Mem0 1.0.11 UPDATE and DELETE operations.

Each UPDATE or DELETE event issued while adding record r is classified by the slot of the record that last wrote its
target memory: same slot as r, different slot, or unknown (target never attributed to a write).
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = collections.defaultdict(collections.Counter)
for path in sorted((ROOT / 'runs' / 'mem0_1.0.11' / 'streams').glob('*.json')):
    receipt = json.loads(path.read_text(encoding='utf8'))
    records = {r['record_id']: r for r in receipt['records']}
    alive = {}
    for step in receipt['ingestion']:
        result = step['result']
        events = [e for e in (result.get('results', []) if isinstance(result, dict) else result) if isinstance(e, dict)]
        slot = records[step['record_id']]['slot']
        for e in events:
            kind, mid = str(e.get('event')), e.get('id')
            if kind in ('UPDATE', 'DELETE'):
                writer = alive.get(mid)
                label = 'unknown' if writer is None else ('same_slot' if records[writer]['slot'] == slot else 'different_slot')
                out[receipt['unit']][kind + '_' + label] += 1
                out[receipt['unit']]['ops_' + label] += 1
        for e in events:
            kind, mid = str(e.get('event')), e.get('id')
            if kind in ('ADD', 'UPDATE') and mid is not None:
                alive[mid] = step['record_id']
            elif kind == 'DELETE':
                alive.pop(mid, None)
result = {u: dict(c) for u, c in sorted(out.items())}
(ROOT / 'analysis' / 'descriptive_operation_targets.json').write_text(json.dumps(dict(role='descriptive_derived', result=result), indent=1), encoding='utf8')
for u, c in result.items():
    total = sum(v for k, v in c.items() if k.startswith('ops_'))
    print(u, c, 'different share', round(c.get('ops_different_slot', 0) / total, 4), 'of', total)
