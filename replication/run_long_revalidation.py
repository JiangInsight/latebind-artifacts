import argparse
import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
from paired_prompt_records import prepare_records, prepare_queries, reader_messages, pivot_messages, score_response, judge_verdict, gold_trace, digest

parser = argparse.ArgumentParser()
parser.add_argument('--cases', required=True, type=Path)
parser.add_argument('--out', required=True, type=Path)
parser.add_argument('--model', default='qwen2.5:1.5b-instruct')
parser.add_argument('--seed', type=int, default=20261203)
parser.add_argument('--reader-cap', type=int, default=64)
parser.add_argument('--plan-only', action='store_true')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
HOST = 'http://127.0.0.1:11434'
ARMS = ['lb-pivot', 'rag', 'full-context', 'rag-time', 'full-context-time']

def post(path, payload):
    request = urllib.request.Request(HOST+path, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)

def get(path):
    with urllib.request.urlopen(HOST+path, timeout=15) as response:
        return json.load(response)

def append(path, row):
    with path.open('a', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush()

def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')
    temporary.replace(path)

input_data = json.loads(args.cases.read_text(encoding='utf8'))
cases = input_data['cases']
assert len(cases) == 20 and len({s['id'] for s in cases}) == 20
assert {s['unit'] for s in cases} == {'p264','p36'}
assert {s['history_length'] for s in cases} == {7,28,112}
for stream in cases:
    assert len(stream['stmts']) == stream['history_length']
    query = prepare_queries(stream)[0]
    assert query['source_index'] == 0 and query['is_superseding']
    target = [r for r in stream['stmts'] if r['slot'] == query['slot']]
    assert len(target) == 3 and all(r['role']=='base' for r in target)
    latest = max(target, key=lambda r:r['t'])
    assert query['gold'].casefold() in latest['text'].casefold()
    assert not stream['full_history_partition_gold_available']
plan = dict(status='Prespecified controlled longer-history pilot', seed=args.seed, model=args.model,
            embed_model='nomic-embed-text',reader_cap=args.reader_cap,judge_cap=8,context_tokens=8192,
            temperature=0,arms=ARMS,cases=[s['id'] for s in cases],query_selection='source_index 0, verified superseding primary query only',
            input_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            source_hashes=input_data['source_hashes'],runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            adapter_sha256=hashlib.sha256((Path(__file__).parent/'paired_prompt_records.py').read_bytes()).hexdigest(),
            expected_judge_calls=sum(len(s['stmts']) for s in cases),expected_reader_calls=len(cases)*len(ARMS),
            candidates='All records; similarity rank with deterministic record-ID tie-break; seeded ingestion shuffle; chronological direct-reading controls',
            judge_reuse='No cross-case caching. Saved per-call responses reused only on checkpoint recovery.',
            timestamp_ties='Maximum (timestamp,record_id) for pivot; (timestamp,record_id) sorting for chronology',
            gold_scope='Only original primary query slot; no full-history FM/FS because donor alias partitions are not independently validated.',
            analysis_scope='Four base streams, repeated across five input conditions. New controlled distractor-load pilot, not human long-history evaluation.',
            cost_scope='Measured requested calls, returned token usage, API durations and wall time. Runtime prefix caching and model residency may remain; not a fully cold cost claim.',
            strict_scoring='NFKC, casefold and whitespace collapse; unchanged archived gold string as sole alias')
plan_hash = digest(plan)
plan_path = args.out/'plan.json'
if plan_path.exists():
    assert json.loads(plan_path.read_text(encoding='utf8')) == plan, 'Configuration changed; use a new output directory'
else:
    atomic_json(plan_path,plan)
(args.out/'plan.sha256').write_text(plan_hash+'\n',encoding='utf8')
if args.plan_only:
    print(json.dumps({'status':'plan_only','plan_sha256':plan_hash,'judge_calls':plan['expected_judge_calls'],'reader_calls':plan['expected_reader_calls']}))
    raise SystemExit(0)

tags = get('/api/tags')
available = {m['name']:m for m in tags['models']}
assert args.model in available
assert 'nomic-embed-text:latest' in available or 'nomic-embed-text' in available
embed_tag = 'nomic-embed-text:latest' if 'nomic-embed-text:latest' in available else 'nomic-embed-text'
environment_path = args.out/'environment.json'
if environment_path.exists():
    environment = json.loads(environment_path.read_text(encoding='utf8'))
    assert environment['model']['digest'] == available[args.model]['digest']
    assert environment['embedder']['digest'] == available[embed_tag]['digest']
else:
    atomic_json(environment_path,dict(model=available[args.model],embedder=available[embed_tag],
                                     ollama=get('/api/version'),model_configuration=post('/api/show',{'model':args.model})))

calls_path = args.out/'calls.jsonl'
answers_path = args.out/'answers.jsonl'
saved_calls = [json.loads(x) for x in calls_path.read_text(encoding='utf8').splitlines()] if calls_path.exists() else []
by_key = {x['call_key']:x for x in saved_calls}
assert len(by_key) == len(saved_calls)
assert all(x['plan_sha256']==plan_hash for x in saved_calls)
call_id = max([x['call_id'] for x in saved_calls],default=0)
done = {json.loads(x)['case_key'] for x in answers_path.read_text(encoding='utf8').splitlines()} if answers_path.exists() else set()

def chat(messages, cap, metadata):
    global call_id
    request = dict(model=args.model,stream=False,keep_alive='5m',options=dict(temperature=0,seed=args.seed,num_predict=cap,num_ctx=8192),messages=messages)
    key = digest([plan_hash,metadata['case_id'],metadata['role'],metadata.get('record_id'),metadata.get('arm')])
    if key in by_key:
        row = by_key[key]
        assert row['request_sha256'] == digest(request)
        return row
    start = time.perf_counter()
    try:
        response = post('/api/chat',request)
    except Exception as exc:
        append(args.out/'errors.jsonl',dict(metadata=metadata,error_type=type(exc).__name__,time=time.time(),call_key=key))
        raise
    elapsed = time.perf_counter()-start
    call_id += 1
    row = dict(call_id=call_id,call_key=key,plan_sha256=plan_hash,**metadata,request=request,
               request_sha256=digest(request),response=response,wall_seconds=elapsed,
               usage={k:response.get(k) for k in ('prompt_eval_count','eval_count','total_duration','load_duration','prompt_eval_duration','eval_duration')})
    append(calls_path,row)
    by_key[key] = row
    return row

texts = sorted({r['text'] for s in cases for r in s['stmts']}|{s['queries'][0]['desc'] for s in cases})
embedding_path = args.out/'embeddings.json'
embedding_log = args.out/'embedding_calls.jsonl'
embeddings = json.loads(embedding_path.read_text(encoding='utf8')) if embedding_path.exists() else {}
if embedding_log.exists():
    for line in embedding_log.read_text(encoding='utf8').splitlines():
        call = json.loads(line)
        assert call['plan_sha256'] == plan_hash
        embeddings.update(dict(zip(call['request']['input'],call['response']['embeddings'])))
missing = [t for t in texts if t not in embeddings]
for start in range(0,len(missing),32):
    batch = missing[start:start+32]
    request = dict(model='nomic-embed-text',input=batch,truncate=False,keep_alive='1m')
    began = time.perf_counter()
    response = post('/api/embed',request)
    assert len(response['embeddings']) == len(batch)
    append(embedding_log,dict(plan_sha256=plan_hash,request=request,response=response,wall_seconds=time.perf_counter()-began))
    embeddings.update(dict(zip(batch,response['embeddings'])))
    atomic_json(embedding_path,embeddings)
assert all(t in embeddings for t in texts)

for stream in cases:
    case = stream['id']
    records = prepare_records(stream)
    random.Random(args.seed+int(digest(case)[:8],16)).shuffle(records)
    query = prepare_queries(stream)[0]
    expected = {digest([plan_hash,case,arm]) for arm in ARMS}
    if expected <= done:
        continue
    matrix = np.asarray([embeddings[r['text']] for r in records],dtype=float)
    norms = np.linalg.norm(matrix,axis=1,keepdims=True)
    assert np.all(norms>0)
    matrix /= norms
    qv = np.asarray(embeddings[query['desc']],dtype=float)
    assert np.linalg.norm(qv)>0
    similarities = matrix@(qv/np.linalg.norm(qv))
    rank = sorted(range(len(records)),key=lambda i:(-float(similarities[i]),records[i]['record_id']))
    chronology = sorted(range(len(records)),key=lambda i:(records[i]['t'],records[i]['record_id']))
    metadata = dict(model=args.model,case_id=case,unit=stream['unit'],base_stream_id=stream['base_stream_id'],
                    history_length=stream['history_length'],distractor_mode=stream['distractor_mode'],
                    repeated_archived_slot_record_fraction=stream['repeated_archived_slot_record_fraction'],query=query)
    checkpoint = args.out/'selections'/(case+'.json')
    checkpoint.parent.mkdir(exist_ok=True)
    if checkpoint.exists():
        selection = json.loads(checkpoint.read_text(encoding='utf8'))
        assert selection['plan_sha256']==plan_hash and selection['records']==records and selection['rank']==rank
        accepted,chosen,pivot_ids = selection['accepted'],selection['chosen'],selection['pivot_call_ids']
    else:
        accepted,pivot_ids = [],[]
        for i,record in enumerate(records):
            call = chat(pivot_messages(query['desc'],record['text']),8,{**metadata,'role':'pivot-judge','record_id':record['record_id']})
            pivot_ids.append(call['call_id'])
            if judge_verdict(call['response']['message']['content']):
                accepted.append(i)
        chosen = max(accepted,key=lambda i:(records[i]['t'],records[i]['record_id'])) if accepted else rank[0]
        selection = dict(plan_sha256=plan_hash,records=records,query=query,rank=rank,
                         similarities=[float(x) for x in similarities],accepted=accepted,chosen=chosen,
                         fallback=not accepted,pivot_call_ids=pivot_ids)
        atomic_json(checkpoint,selection)
    latest = max((i for i,r in enumerate(records) if r['slot']==query['slot']),key=lambda i:(records[i]['t'],records[i]['record_id']))
    views = {'lb-pivot':[chosen],'rag':rank,'rag-time':rank,'full-context':chronology,'full-context-time':chronology}
    order = ARMS.copy()
    random.Random(args.seed+int(digest([case,'arms'])[:8],16)).shuffle(order)
    for arm in order:
        key = digest([plan_hash,case,arm])
        if key in done:
            continue
        served = [records[i] for i in views[arm]]
        call = chat(reader_messages(query['desc'],served,arm.endswith('-time')),args.reader_cap,{**metadata,'role':'reader','arm':arm})
        trace = gold_trace(records,[r['record_id'] for r in records],[r['record_id'] for r in served],query)
        trace.update(gold_scope='Primary target slot only; no global partition FM/FS',
                     accepted_record_ids=[records[i]['record_id'] for i in accepted] if arm=='lb-pivot' else None,
                     latest_accepted=latest in accepted if arm=='lb-pivot' else None,
                     fallback=not accepted if arm=='lb-pivot' else None,
                     correct_single_projection=chosen==latest if arm=='lb-pivot' else None,
                     newer_offslot_displacement=(latest in accepted and records[chosen]['slot']!=query['slot'] and records[chosen]['t']>records[latest]['t']) if arm=='lb-pivot' else None)
        append(answers_path,dict(**metadata,case_key=key,plan_sha256=plan_hash,arm=arm,reader_cap=args.reader_cap,
                                call_id=call['call_id'],judge_call_ids=pivot_ids if arm=='lb-pivot' else [],
                                records=records,served_record_ids=[r['record_id'] for r in served],
                                candidate_order=[records[i]['record_id'] for i in rank],trace=trace,
                                scoring=score_response(call['response']['message']['content'],query),
                                finish_reason=call['response'].get('done_reason'),wall_seconds=call['wall_seconds'],
                                usage=call['usage'],memory_bytes=len(json.dumps(records,ensure_ascii=False).encode()),
                                served_bytes=sum(len(r['text'].encode()) for r in served),selection_checkpoint=checkpoint.relative_to(args.out).as_posix()))
        done.add(key)
    print(json.dumps(dict(case=case,answers=len(done),calls=call_id)),flush=True)
assert len(done)==plan['expected_reader_calls']
post('/api/generate',{'model':args.model,'keep_alive':0})
atomic_json(args.out/'completion.json',dict(status='complete',plan_sha256=plan_hash,answers=len(done),calls=call_id))
print('COMPLETE',len(done),call_id,flush=True)
