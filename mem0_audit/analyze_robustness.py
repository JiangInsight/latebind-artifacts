"""Write-time robustness of the Mem0 1.0.11 audit across internal models and repeated runs (post hoc, prompted by review).

    python -I analyze_robustness.py --runs runs/mem0_1.0.11 runs_robust/<tag> ... --out analysis/robustness.json
For every run: the frozen write-time analyses (A, A2, B and extraction counts, via analyze_mem0_audit.write_audit),
the share of UPDATE/DELETE operations whose target was last written for a different slot, split by operation type,
and a text-based check for CounterFact units: whether the target memory's own text names the incoming record's
subject. Read-time analyses are not repeated.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import analyze_mem0_audit as audit  # noqa: E402
import paired_prompt_records as ppr  # noqa: E402


def operation_targets(receipts):
    out = collections.defaultdict(collections.Counter)
    for receipt in receipts:
        unit = receipt['unit']
        records = {r['record_id']: r for r in receipt['records']}
        alive, text = {}, {}
        for step in receipt['ingestion']:
            incoming = records[step['record_id']]
            subject = incoming['slot'].split('|')[0]
            events = audit.mr.events(step)
            for e in events:
                kind, mid = str(e.get('event')), e.get('id')
                if kind not in ('UPDATE', 'DELETE'):
                    continue
                writer = alive.get(mid)
                label = 'unknown' if writer is None else ('same' if records[writer]['slot'] == incoming['slot'] else 'different')
                out[unit][f'{kind}_{label}'] += 1
                out[unit][f'ops_{label}'] += 1
                if label == 'different' and unit in ('p264', 'p36'):
                    target_text = text.get(mid, '')
                    names_incoming = ppr.normalize_exact(subject) in ppr.normalize_exact(target_text)
                    names_writer = ppr.normalize_exact(records[writer]['slot'].split('|')[0]) in ppr.normalize_exact(target_text)
                    out[unit]['different_target_names_incoming_subject'] += names_incoming
                    out[unit]['different_target_names_writer_subject_only'] += names_writer and not names_incoming
                    out[unit]['different_target_names_neither'] += not names_writer and not names_incoming
            for e in events:
                kind, mid = str(e.get('event')), e.get('id')
                if kind in ('ADD', 'UPDATE') and mid is not None:
                    alive[mid] = step['record_id']
                    text[mid] = e.get('memory') or ''
                elif kind == 'DELETE':
                    alive.pop(mid, None)
    for unit, c in out.items():
        total = c['ops_same'] + c['ops_different'] + c['ops_unknown']
        c['different_share_permille'] = round(1000 * c['ops_different'] / total) if total else None
    return {u: dict(c) for u, c in sorted(out.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    blocks = audit.load_blocks()
    result = dict(role='post_hoc_robustness', runs={})
    for run in args.runs:
        assert (run / 'completion.json').exists(), run
        meta = json.loads((run / 'run_meta.json').read_text(encoding='utf8'))
        assert meta['mem0_version'] == '1.0.11' and meta['mode'] in ('main', 'robust')
        receipts = [json.loads(p.read_text(encoding='utf8')) for p in sorted((run / 'streams').glob('*.json'))]
        assert len(receipts) == 134
        write = audit.write_audit(receipts, blocks)
        result['runs'][str(run)] = dict(internal_model=meta['mem0_llm'], digest=list(meta['ollama_digests'].values())[0], write=write, operation_targets=operation_targets(receipts))
    args.out.write_text(json.dumps(result, indent=1), encoding='utf8')
    for name, r in result['runs'].items():
        ops = {u: (c.get('ops_different', 0), c.get('ops_same', 0) + c.get('ops_different', 0) + c.get('ops_unknown', 0)) for u, c in r['operation_targets'].items()}
        lost = {x['unit']: (x['numerator'], x['denominator']) for x in r['write']['lost_updates']}
        print(name, r['internal_model'], 'different-slot ops', ops, 'lost', lost)


if __name__ == '__main__':
    main()
