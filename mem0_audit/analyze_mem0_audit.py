"""Phase 3 of the Mem0 slot-binding audit: prespecified analyses A-E of PROTOCOL.txt.

    python -I analyze_mem0_audit.py --runs runs/mem0_1.0.11 runs/mem0_2.2.1 --readers runs/readers --out analysis
Estimators follow the matched evaluation: stream-equal weights within a reader-unit cell for
answer-level outcomes, pooled ratios within source blocks for pair-level write outcomes, and
10000 multinomial source-block bootstrap draws (seed 20261205) when a cell has at least ten
blocks. The synth unit is one overlap component and is reported without intervals.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import paired_prompt_records as ppr  # noqa: E402
import mem0_readers as mr  # noqa: E402

SOURCE = ROOT.parent / 'ipm_rewrite' / 'review_round3'
SEED = 20261205
DRAWS = 10000
COMPARATORS = {'k4': ['timestamp-RAGk4', 'pivotk4'], 'all': ['timestamp-RAGfull', 'pivotfull']}


def load_blocks():
    blocks = {}
    with (SOURCE / 'source_cluster_map.csv').open(encoding='utf8') as handle:
        for row in csv.DictReader(handle):
            blocks[(row['unit'], row['stream_id'])] = row['source_overlap_cluster']
    return blocks


def record_values(receipt):
    """record_id -> single normalized vocabulary value, or None when zero or several items occur."""
    vocab = sorted({v for q in receipt['queries'] for v in q['query']['vocab']}, key=len, reverse=True)
    values = {}
    for record in receipt['records']:
        text = ppr.normalize_exact(record['text'])
        hits = [v for v in vocab if ppr.normalize_exact(v) in text]
        hits = [h for h in hits if not any(h != o and ppr.normalize_exact(h) in ppr.normalize_exact(o) for o in hits)]
        values[record['record_id']] = ppr.normalize_exact(hits[0]) if len(set(map(ppr.normalize_exact, hits))) == 1 else None
    return values


def ratio_estimate(cells, allow_ci):
    """cells: block -> (numerator, denominator). Pooled ratio with block bootstrap."""
    keys = sorted(cells)
    num = np.array([cells[k][0] for k in keys], dtype=float)
    den = np.array([cells[k][1] for k in keys], dtype=float)
    point = float(num.sum() / den.sum()) if den.sum() > 0 else None
    out = dict(estimate=point, numerator=int(num.sum()), denominator=int(den.sum()), blocks=len(keys), ci_low=None, ci_high=None)
    if allow_ci and len(keys) >= 10 and den.sum() > 0:
        weights = np.random.default_rng(SEED).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=DRAWS)
        boot = np.divide(weights @ num, weights @ den, out=np.full(DRAWS, np.nan), where=(weights @ den) > 0)
        out.update(ci_low=float(np.nanquantile(boot, .025)), ci_high=float(np.nanquantile(boot, .975)))
    return out


def ratio_difference(cells_a, cells_b, allow_ci):
    keys = sorted(set(cells_a) | set(cells_b))
    na = np.array([cells_a.get(k, (0, 0))[0] for k in keys], float)
    da = np.array([cells_a.get(k, (0, 0))[1] for k in keys], float)
    nb = np.array([cells_b.get(k, (0, 0))[0] for k in keys], float)
    db = np.array([cells_b.get(k, (0, 0))[1] for k in keys], float)
    point = float(na.sum() / da.sum() - nb.sum() / db.sum()) if da.sum() > 0 and db.sum() > 0 else None
    out = dict(difference=point, blocks=len(keys), ci_low=None, ci_high=None)
    if allow_ci and len(keys) >= 10 and point is not None:
        w = np.random.default_rng(SEED).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=DRAWS)
        with np.errstate(invalid='ignore', divide='ignore'):
            boot = (w @ na) / (w @ da) - (w @ nb) / (w @ db)
        out.update(ci_low=float(np.nanquantile(boot, .025)), ci_high=float(np.nanquantile(boot, .975)))
    return out


def stream_mean_estimate(stream_values, blocks_by_stream, allow_ci):
    """stream_values: stream -> list of values; equal stream weights; block bootstrap over stream means."""
    ids = sorted(s for s, v in stream_values.items() if v)
    if not ids:
        return dict(estimate=None, streams=0, blocks=0, ci_low=None, ci_high=None)
    means = {s: float(np.mean(stream_values[s])) for s in ids}
    keys = sorted({blocks_by_stream[s] for s in ids})
    sums = np.array([sum(means[s] for s in ids if blocks_by_stream[s] == k) for k in keys])
    counts = np.array([sum(blocks_by_stream[s] == k for s in ids) for k in keys], float)
    out = dict(estimate=float(sums.sum() / counts.sum()), streams=len(ids), blocks=len(keys), ci_low=None, ci_high=None)
    if allow_ci and len(keys) >= 10:
        w = np.random.default_rng(SEED).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=DRAWS)
        boot = (w @ sums) / (w @ counts)
        out.update(ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)))
    return out


def write_audit(receipts, blocks):
    """Analyses A, A2, B and E for each version."""
    pair_cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    open_cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    lost_cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    counts = collections.defaultdict(collections.Counter)
    for receipt in receipts:
        version, unit = receipt['mem0_version'], receipt['unit']
        block = blocks.get((unit, str(receipt['stream_id'])), 'synth' if unit == 'synth' else None)
        assert block is not None, receipt['stream_key']
        records = {r['record_id']: r for r in receipt['records']}
        values = record_values(receipt)
        alive = {}
        seen = []
        for step in receipt['ingestion']:
            rid = step['record_id']
            record = records[rid]
            evs = mr.events(step)
            kinds = [str(e.get('event')) for e in evs]
            counts[(version, unit)]['records'] += 1
            counts[(version, unit)]['write_exceptions'] += step.get('write_exception') is not None
            counts[(version, unit)]['logged_action_errors'] += sum('Error processing memory action' in m['message'] for m in step.get('mem0_log', []))
            vocab_values = {v for v in values.values() if v is not None}
            for e in evs:
                if str(e.get('event')) in ('ADD', 'UPDATE') and values[rid] is not None:
                    text = ppr.normalize_exact(e.get('memory') or '')
                    if values[rid] not in text and any(v in text for v in vocab_values):
                        counts[(version, unit)]['written_text_without_writer_value'] += 1
            if values[rid] is not None and not any(records[w]['slot'] == record['slot'] for w in alive.values()):
                exposed = any(records[w]['slot'] != record['slot'] and values[w] == values[rid] for w in alive.values())
                cell = open_cells[(version, unit, 'shared' if exposed else 'nonshared')][block]
                cell[0] += 'ADD' not in kinds
                cell[1] += 1
            counts[(version, unit)]['steps_without_add_or_update'] += not any(k in ('ADD', 'UPDATE') for k in kinds)
            for k in kinds:
                counts[(version, unit)]['event_' + k] += 1
            targets = {e.get('id') for e in evs if str(e.get('event')) in ('UPDATE', 'DELETE')}
            for mid, writer in alive.items():
                if records[writer]['slot'] == record['slot']:
                    if mid in targets:
                        counts[(version, unit)]['same_slot_update_or_delete'] += 1
                    continue
                a, b = values[rid], values[writer]
                if a is None or b is None:
                    counts[(version, unit)]['cross_slot_pairs_value_undetermined'] += 1
                    continue
                cell = pair_cells[(version, unit, 'shared' if a == b else 'nonshared')][block]
                cell[0] += mid in targets
                cell[1] += 1
            earlier = [records[p] for p in seen if records[p]['slot'] == record['slot']]
            if earlier and values[rid] is not None and all(values[p['record_id']] is not None for p in earlier):
                if any(values[p['record_id']] != values[rid] for p in earlier):
                    cell = lost_cells[(version, unit)][block]
                    cell[0] += not any(k in ('ADD', 'UPDATE') for k in kinds)
                    cell[1] += 1
            for e in evs:
                kind, mid = str(e.get('event')), e.get('id')
                if kind in ('ADD', 'UPDATE') and mid is not None:
                    alive[mid] = rid
                elif kind == 'DELETE':
                    alive.pop(mid, None)
            seen.append(rid)
        if unit in ('p264', 'p36'):
            snapshot = receipt['snapshot'].get('results', []) if isinstance(receipt['snapshot'], dict) else receipt['snapshot']
            writers, _ = mr.lineage(receipt)
            for item in snapshot:
                chain = writers.get(item['id'])
                if not chain:
                    counts[(version, unit)]['stored_unattributed'] += 1
                    continue
                subject = records[chain[-1]]['slot'].split('|')[0]
                counts[(version, unit)]['stored_memories'] += 1
                counts[(version, unit)]['subject_erased'] += ppr.normalize_exact(subject) not in ppr.normalize_exact(item['memory'])
    results = dict(value_overlap=[], slot_opening_not_added=[], lost_updates=[], counts={f'{v}|{u}': dict(c) for (v, u), c in sorted(counts.items())})
    for version, unit in sorted({(v, u) for v, u, _ in pair_cells}):
        ci = unit != 'synth'
        shared = {k: tuple(x) for k, x in pair_cells[(version, unit, 'shared')].items()}
        other = {k: tuple(x) for k, x in pair_cells[(version, unit, 'nonshared')].items()}
        results['value_overlap'].append(dict(version=version, unit=unit, shared=ratio_estimate(shared, ci), nonshared=ratio_estimate(other, ci),
                                             shared_minus_nonshared=ratio_difference(shared, other, ci)))
    for version, unit in sorted({(v, u) for v, u, _ in open_cells}):
        ci = unit != 'synth'
        shared = {k: tuple(x) for k, x in open_cells[(version, unit, 'shared')].items()}
        other = {k: tuple(x) for k, x in open_cells[(version, unit, 'nonshared')].items()}
        results['slot_opening_not_added'].append(dict(version=version, unit=unit, shared=ratio_estimate(shared, ci), nonshared=ratio_estimate(other, ci),
                                                      shared_minus_nonshared=ratio_difference(shared, other, ci)))
    for (version, unit), cells in sorted(lost_cells.items()):
        results['lost_updates'].append(dict(version=version, unit=unit, **ratio_estimate({k: tuple(x) for k, x in cells.items()}, unit != 'synth')))
    return results


def read_audit(receipts, answers, blocks):
    """Analysis C: stage traces and strict accuracy for superseding queries."""
    rows = []
    traces = collections.defaultdict(lambda: collections.defaultdict(list))
    for receipt in receipts:
        unit = receipt['unit']
        sid = str(receipt['stream_id'])
        for q in receipt['queries']:
            if not q['query'].get('superseded'):
                continue
            for budget in ('k4', 'all'):
                t = mr.trace(receipt, q['query'], mr.view(receipt, q, budget))
                for key in ('target_served', 'stale_value_in_served', 'empty_view', 'target_retained', 'gold_value_in_served'):
                    traces[(receipt['mem0_version'], unit, budget, key)][sid].append(float(t[key]))
                traces[(receipt['mem0_version'], unit, budget, 'any_offslot_served')][sid].append(float(t['offslot_served'] > 0))
                traces[(receipt['mem0_version'], unit, budget, 'gold_without_stale_served')][sid].append(float(t['gold_value_in_served'] and not t['stale_value_in_served']))
    for (version, unit, budget, key), values in sorted(traces.items()):
        bmap = {s: blocks.get((unit, s), 'synth') for s in values}
        rows.append(dict(version=version, unit=unit, budget=budget, measure=key, **stream_mean_estimate(values, bmap, unit != 'synth')))
    accuracy, joint = [], collections.Counter()
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in answers:
        if not a['query'].get('superseded'):
            continue
        grouped[(a['mem0_version'], a['unit'], a['budget'], a['model'])][str(a['stream_id'])].append(float(a['scoring']['strict_em']))
        joint[(a['mem0_version'], a['unit'], a['budget'], a['model'], bool(a['trace']['target_served']), bool(a['scoring']['strict_em']))] += 1
    for (version, unit, budget, model), values in sorted(grouped.items()):
        bmap = {s: blocks.get((unit, s), 'synth') for s in values}
        accuracy.append(dict(version=version, unit=unit, budget=budget, model=model, **stream_mean_estimate(values, bmap, unit != 'synth')))
    joint_rows = [dict(version=k[0], unit=k[1], budget=k[2], model=k[3], target_served=k[4], strict_correct=k[5], n=n) for k, n in sorted(joint.items())]
    return dict(traces=rows, strict_accuracy=accuracy, joint=joint_rows)


def matched_comparison(answers, blocks):
    """Analysis D: paired strict differences against the matched evaluation on identical cases."""
    reference = {}
    with (SOURCE / 'matched_core' / 'answers.jsonl').open(encoding='utf8') as handle:
        for line in handle:
            a = json.loads(line)
            reference[(a['model'], a['unit'], str(a['stream_id']), a['query_id'], a['arm'])] = a
    rows = []
    for stratum in ('superseding', 'all'):
        diffs = collections.defaultdict(lambda: collections.defaultdict(list))
        missing = collections.Counter()
        for a in answers:
            if stratum == 'superseding' and not a['query'].get('superseded'):
                continue
            for arm in COMPARATORS[a['budget']]:
                ref = reference.get((a['model'], a['unit'], str(a['stream_id']), a['query_id'], arm))
                if ref is None:
                    missing[(a['mem0_version'], a['budget'], arm)] += 1
                    continue
                for metric, field in (('strict', 'strict_em'), ('parser', 'old_correct')):
                    diffs[(a['mem0_version'], a['unit'], a['budget'], a['model'], arm, metric)][str(a['stream_id'])].append(float(a['scoring'][field]) - float(ref['scoring'][field]))
        for (version, unit, budget, model, arm, metric), values in sorted(diffs.items()):
            bmap = {s: blocks.get((unit, s), 'synth') for s in values}
            rows.append(dict(stratum=stratum, version=version, unit=unit, budget=budget, model=model, contrast=f'mem0_{budget} minus {arm}', metric=metric,
                             **stream_mean_estimate(values, bmap, unit != 'synth')))
        rows.extend(dict(stratum=stratum, version=k[0], budget=k[1], arm=k[2], unmatched=n) for k, n in missing.items())
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--readers', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-pilot', action='store_true')
    args = parser.parse_args()
    if not args.allow_pilot:
        frozen = json.loads((ROOT / 'FROZEN_PROTOCOL.json').read_text(encoding='utf8'))
        assert frozen['files_sha256']['analyze_mem0_audit.py'] == mr.sha256_file(__file__), 'Analysis differs from frozen protocol'
    blocks = load_blocks()
    receipts = []
    for run in args.runs:
        assert (run / 'completion.json').exists()
        meta = json.loads((run / 'run_meta.json').read_text(encoding='utf8'))
        assert meta['mode'] == 'main' or args.allow_pilot
        receipts.extend(json.loads(p.read_text(encoding='utf8')) for p in sorted((run / 'streams').glob('*.json')))
    assert (args.readers / 'completion.json').exists()
    answers = mr.read_rows(args.readers / 'answers.jsonl')
    if args.allow_pilot:
        blocks.update({(r['unit'], str(r['stream_id'])): 'pilot' for r in receipts if (r['unit'], str(r['stream_id'])) not in blocks})
    result = dict(status='complete', analysis_sha256=mr.sha256_file(__file__), receipts=len(receipts), answers=len(answers),
                  write=write_audit(receipts, blocks), read=read_audit(receipts, answers, blocks), matched=matched_comparison(answers, blocks))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(dict(status='complete', receipts=len(receipts), answers=len(answers)), ensure_ascii=False))


if __name__ == '__main__':
    main()
