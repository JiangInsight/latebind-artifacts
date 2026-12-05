"""Phase 2 of the Mem0 slot-binding audit: matched readers over saved Mem0 retrieval views.

Runs in the base environment, after mem0_ingest_search.py has completed for a version:
    python -I mem0_readers.py --runs runs/mem0_1.0.11 runs/mem0_2.2.1 --out runs/readers
Each served memory is rendered exactly like the timestamp-aware retrieval control of the
matched evaluation: the shared reader instruction, the shared timestamp note, and
[t=...] prefixes. A memory's timestamp is the timestamp of the record whose add() call
last wrote it (ADD or UPDATE), reconstructed from the journaled add() events.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import paired_prompt_records as ppr  # noqa: E402

HOST = 'http://127.0.0.1:11434'
READERS = ['qwen2.5:1.5b-instruct', 'gemma2:2b', 'qwen2.5:7b-instruct']
SEED = 20261204  # identical to the matched evaluation reader options
CAP = 64
BUDGETS = ['k4', 'all']


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, row):
    with Path(path).open('a', encoding='utf8', newline='\n') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def post(path, payload):
    request = urllib.request.Request(HOST + path, data=json.dumps(payload).encode('utf8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def events(step):
    result = step['result']
    items = result.get('results', []) if isinstance(result, dict) else result
    return [e for e in items if isinstance(e, dict)]


def lineage(receipt):
    """memory id -> ordered writer record ids; deleted ids -> deleting record id."""
    writers, deleted = {}, {}
    for step in receipt['ingestion']:
        for event in events(step):
            kind, mid = str(event.get('event')), event.get('id')
            if mid is None:
                continue
            if kind == 'ADD':
                writers.setdefault(mid, []).append(step['record_id'])
            elif kind == 'UPDATE':
                writers.setdefault(mid, []).append(step['record_id'])
            elif kind == 'DELETE':
                deleted[mid] = step['record_id']
    return writers, deleted


def contains(text, value):
    return ppr.normalize_exact(value) in ppr.normalize_exact(text)


def view(receipt, query_row, budget):
    records = {r['record_id']: r for r in receipt['records']}
    writers, _ = lineage(receipt)
    response = query_row['results'][budget]['response']
    items = response.get('results', []) if isinstance(response, dict) else response
    served = []
    for item in items:
        chain = writers.get(item['id'], [])
        last = records[chain[-1]] if chain else None
        t = last['t'] if last else (item.get('metadata') or {}).get('t')
        served.append(dict(memory_id=item['id'], text=item['memory'], t=t, writers=chain, last_writer=last['record_id'] if last else None,
                           last_writer_slot=last['slot'] if last else None, score=item.get('score')))
    return served


def trace(receipt, query, served):
    records = receipt['records']
    writers, deleted = lineage(receipt)
    same = [r for r in records if r['slot'] == query['slot']]
    latest_t = max(r['t'] for r in same)
    latest = {r['record_id'] for r in same if r['t'] == latest_t}
    snapshot = receipt['snapshot'].get('results', []) if isinstance(receipt['snapshot'], dict) else receipt['snapshot']
    store_last = {item['id']: (writers.get(item['id']) or [None])[-1] for item in snapshot}
    return dict(
        latest_gold_record_ids=sorted(latest),
        empty_view=not served,
        target_served=any(s['last_writer'] in latest for s in served),
        target_in_any_writer_served=any(latest.intersection(s['writers']) for s in served),
        gold_value_in_served=any(contains(s['text'], query['gold']) for s in served),
        stale_value_in_served=any(contains(s['text'], v) for s in served for v in query.get('superseded', [])),
        offslot_served=sum(s['last_writer_slot'] is not None and s['last_writer_slot'] != query['slot'] for s in served),
        unattributed_served=sum(s['last_writer'] is None for s in served),
        target_retained=any(w in latest for w in store_last.values()),
        gold_value_in_store=any(contains(item['memory'], query['gold']) for item in snapshot),
        store_size=len(snapshot),
        deleted_memories=len(deleted),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--readers', nargs='+', default=READERS)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tags = {m['name']: m['digest'] for m in json.load(urllib.request.urlopen(HOST + '/api/tags', timeout=30))['models']}
    meta = dict(reader_script_sha256=sha256_file(__file__), adapter_sha256=sha256_file(ROOT / 'paired_prompt_records.py'), readers=args.readers,
                reader_digests={m: tags[m] for m in args.readers}, seed=SEED, cap=CAP, budgets=BUDGETS,
                runs={str(r): json.loads((r / 'run_meta.json').read_text(encoding='utf8')) for r in args.runs})
    meta_path = out / 'reader_meta.json'
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding='utf8'))
        assert old['reader_script_sha256'] == meta['reader_script_sha256'] and old['reader_digests'] == meta['reader_digests'], 'Reader configuration changed'
    else:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf8')
    for run in args.runs:
        assert (run / 'completion.json').exists(), f'Phase 1 incomplete: {run}'
    if any(run_meta['mode'] == 'main' for run_meta in meta['runs'].values()):
        frozen = json.loads((ROOT / 'FROZEN_PROTOCOL.json').read_text(encoding='utf8'))
        assert frozen['files_sha256']['mem0_readers.py'] == meta['reader_script_sha256'], 'Reader script differs from frozen protocol'
        assert all(run_meta['mode'] == 'main' for run_meta in meta['runs'].values()), 'Pilot and main runs cannot be mixed'
    done = {row['answer_key'] for row in read_rows(out / 'answers.jsonl')}
    receipts = []
    for run in args.runs:
        for path in sorted((run / 'streams').glob('*.json')):
            receipts.append(json.loads(path.read_text(encoding='utf8')))
    for model in args.readers:
        for receipt in receipts:
            for query_row in receipt['queries']:
                query = query_row['query']
                for budget in BUDGETS:
                    key = ppr.digest([receipt['mem0_version'], receipt['stream_key'], query['query_id'], budget, model])
                    if key in done:
                        continue
                    served = view(receipt, query_row, budget)
                    messages = ppr.reader_messages(query['desc'], [dict(t=s['t'], text=s['text']) for s in served], True)
                    request = dict(model=model, stream=False, keep_alive='5m', options=dict(temperature=0, seed=SEED, num_predict=CAP, num_ctx=8192), messages=messages)
                    began = time.perf_counter()
                    response = post('/api/chat', request)
                    assert response['done'] and isinstance(response['message']['content'], str)
                    raw = response['message']['content']
                    row = dict(answer_key=key, mem0_version=receipt['mem0_version'], unit=receipt['unit'], stream_id=receipt['stream_id'],
                               stream_key=receipt['stream_key'], query_id=query['query_id'], query=query, budget=budget, model=model,
                               request=request, request_sha256=ppr.digest(request), response=response, finish_reason=response.get('done_reason'),
                               wall_seconds=time.perf_counter() - began, served=served, trace=trace(receipt, query, served),
                               scoring=ppr.score_response(raw, query))
                    append(out / 'answers.jsonl', row)
                    done.add(key)
            print(json.dumps(dict(model=model, stream=receipt['stream_key'], version=receipt['mem0_version'], answers=len(done))), flush=True)
        post('/api/generate', {'model': model, 'keep_alive': 0})
    expected = sum(len(r['queries']) for r in receipts) * len(BUDGETS) * len(args.readers)
    assert len(done) == expected, (len(done), expected)
    (out / 'completion.json').write_text(json.dumps(dict(status='complete', answers=len(done), expected=expected), indent=1), encoding='utf8')
    print('COMPLETE', len(done), flush=True)


if __name__ == '__main__':
    main()
