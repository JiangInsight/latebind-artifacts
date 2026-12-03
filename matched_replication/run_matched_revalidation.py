import argparse
import hashlib
import json
import os
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
from paired_prompt_records import prepare_records, prepare_queries, reader_messages, pivot_messages, score_response, judge_verdict, gold_trace, digest

ARMS=['pivotfull','pivotk4','timestamp-RAGfull','timestamp-contextfull','timestamp-RAGk4','nearest1']
MODELS=['qwen2.5:1.5b-instruct','gemma2:2b','qwen2.5:7b-instruct']
FILES={'p264':'cf_stratum_P264.json','p36':'cf_stratum_P36.json','synth':'synth_streams.json'}
HOST='http://127.0.0.1:11434'

def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)

def append(path,row):
    with path.open('a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
        f.flush()
        os.fsync(f.fileno())

def read_rows(path):
    if not path.exists():
        return []
    raw=path.read_bytes()
    lines=raw.splitlines(keepends=True)
    rows=[]
    offset=0
    for index,line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError,UnicodeDecodeError):
            assert index==len(lines)-1 and not line.endswith(b'\n'), 'Invalid interior journal row'
            backup=path.with_name(path.name+'.incomplete_'+hashlib.sha256(line).hexdigest()[:12])
            backup.write_bytes(line)
            with path.open('r+b') as f:
                f.truncate(offset)
                f.flush()
                os.fsync(f.fileno())
            return rows
        offset+=len(line)
    if raw and not raw.endswith(b'\n'):
        with path.open('ab') as f:
            f.write(b'\n')
            f.flush()
            os.fsync(f.fileno())
    return rows

def post(path,payload):
    request=urllib.request.Request(HOST+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=600) as response:
        return json.load(response)

def get(path):
    with urllib.request.urlopen(HOST+path,timeout=30) as response:
        return json.load(response)

def make_plan(archive,models,per_unit,seed,cases_file=None):
    selected=[]
    sources={}
    sizes={}
    for unit,name in (FILES.items() if cases_file is None else []):
        path=archive/'data'/name
        streams=sorted(json.loads(path.read_text(encoding='utf8')),key=lambda s:str(s['id']))
        assert len({s['id'] for s in streams})==len(streams)
        picks=random.Random(seed).sample(streams,min(per_unit,len(streams)))
        for s in picks:
            assert len(s['stmts'])==7 and len(s['queries'])==3
            assert len({r['t'] for r in s['stmts']})==7
            assert sum(q['is_superseding'] for q in prepare_queries(s))==2
            for q in prepare_queries(s):
                assert any(r['slot']==q['slot'] for r in s['stmts'])
        selected.extend((unit,s) for s in picks)
        sources['data/'+name]=hashlib.sha256(path.read_bytes()).hexdigest()
        sizes[unit]=len(streams)
    if cases_file is not None:
        inventory=json.loads(cases_file.read_text(encoding='utf8'))
        selected=[(s['unit'],s) for s in inventory['cases']]
        assert len({(u,s['id']) for u,s in selected})==len(selected)
        for unit,s in selected:
            assert len(s['stmts'])==s['history_length'] and len(s['queries'])==1
            assert prepare_queries(s)[0]['is_superseding']
            assert len({r['t'] for r in s['stmts']})==len(s['stmts'])
            assert any(r['slot']==s['queries'][0]['slot'] for r in s['stmts'])
        sources={'cases_input.json':hashlib.sha256(cases_file.read_bytes()).hexdigest(),**inventory.get('source_hashes',{})}
        sizes={u:sum(v==u for v,_ in selected) for u in sorted({u for u,_ in selected})}
    nqueries=sum(len(s['queries']) for _,s in selected)*len(models)
    njudges=sum(len(s['stmts'])*len(s['queries']) for _,s in selected)*len(models)
    nassigned=sum((len(s['stmts'])+min(4,len(s['stmts'])))*len(s['queries']) for _,s in selected)*len(models)
    plan=dict(status='Prespecified matched candidate-restriction replication',seed=seed,models=models,
              per_unit_requested=per_unit if cases_file is None else None,source_sizes=sizes,units={u:[s['id'] for v,s in selected if v==u] for u in sizes},
              source_sha256=sources,selected_stream_sha256={u+':'+str(s['id']):digest(s) for u,s in selected},
              arms=ARMS,reader_cap=64,judge_cap=8,context_tokens=8192,temperature=0,embed_model='nomic-embed-text',
              query_selection='All three original queries unchanged, two superseding and one non-superseding per stream',
              sampling='Uniform without-replacement streams per unit, sorted source IDs then independent Random(seed) per unit; identical streams for all models',
              candidate_control='One shared query-record verdict per full-history record. Pivot k4 restricts the identical decisions to the similarity top four. Same timestamp-max selection, nearest fallback and single-record untimestamped reader presentation in both pivot arms.',
              timestamp_controls='Original reader system plus unchanged round2 timestamp instruction; timestamped records for three timestamp arms. Nearest1 and pivot retain original one-record untimestamped presentation.',
              ordering='Seeded ingestion shuffle; cosine descending with record-ID tie break; timestamp ascending for context; unique timestamps asserted',
              candidate_k=4,expected_query_model_instances=nqueries,expected_unique_judge_calls=njudges,
              expected_reader_calls=nqueries*6,expected_unique_chat_calls=njudges+nqueries*6,expected_assigned_judge_calls=nassigned,
              cost_scope='Actual unique call totals separate from arm-assigned costs. Full/k4 pivot reuse semantic judgments; assigned seven/four judge calls respectively. Runtime cached-input tokens measured separately; no cold latency claim. Embedding preprocessing shared and separate.',
              scoring='NFKC, casefold, whitespace collapse; original gold string only; preserve legacy scorer as secondary. No new alias adjudication in runner.',
              statistical_units='Preserve stream IDs, metadata and synth template family for clustered downstream analysis; repeated query/model/arm cells are not independent.',
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              adapter_sha256=hashlib.sha256(Path(__file__).with_name('paired_prompt_records.py').read_bytes()).hexdigest())
    if cases_file is not None:
        plan.update(status='Prespecified controlled longer-history matched candidate restriction',input_mode='constructed_histories',
                    query_selection='Only provided original primary superseding query per history; repeated base queries across conditions',
                    sampling='All cases in prespecified construction input; no additional sampling',
                    candidate_control='One shared verdict per history query-record pair; full and top-four pivot share decisions with identical selection and reader presentation',
                    cost_scope='Actual unique calls separate from assigned costs. Full/k4 share judgments; assigned history-length/four calls respectively. Measured prefix cache and load effects, not cold latency. Shared embedding preprocessing separate.',
                    statistical_units='Repeated base streams across length/repetition conditions; archived-slot repetition is not semantic update density; no global partition gold',
                    construction_metadata={k:v for k,v in inventory.items() if k!='cases'})
    else:
        plan['input_mode']='original_archive'
    return plan,selected

def usage(response):
    total=response.get('prompt_eval_count')
    cached=response.get('prompt_eval_cached_count')
    assert isinstance(total,int) and total>=0
    if cached is not None:
        assert isinstance(cached,int) and 0<=cached<=total
    result={k:response.get(k) for k in ['prompt_eval_count','prompt_eval_cached_count','eval_count','total_duration','load_duration','prompt_eval_duration','eval_duration']}
    result['uncached_prompt_eval_count']=None if cached is None else total-cached
    result['cached_count_reported']=cached is not None
    return result

class Runner:
    def __init__(self,out,plan,selected,post_call=post,get_call=get):
        self.out=out
        self.plan=plan
        self.selected=selected
        self.post=post_call
        self.get=get_call
        self.ph=digest(plan)
        self.out.mkdir(parents=True,exist_ok=True)
        pp=self.out/'plan.json'
        if pp.exists():
            assert json.loads(pp.read_text(encoding='utf8'))==plan,'Configuration changed; use another output directory'
        else:
            atomic_json(pp,plan)
        (self.out/'plan.sha256').write_text(self.ph+'\n',encoding='utf8')
        self.calls=read_rows(self.out/'calls.jsonl')
        self.bykey={c['call_key']:c for c in self.calls}
        assert len(self.bykey)==len(self.calls)
        assert len({c['call_id'] for c in self.calls})==len(self.calls)
        for c in self.calls:
            assert c['plan_sha256']==self.ph and c['request_sha256']==digest(c['request']) and c['response']['done']
            assert c['usage']==usage(c['response'])
        self.call_id=max([c['call_id'] for c in self.calls],default=0)
        self.answers=read_rows(self.out/'answers.jsonl')
        self.done={a['case_key'] for a in self.answers}
        assert len(self.done)==len(self.answers)
        assert all(a['plan_sha256']==self.ph for a in self.answers)

    def chat(self,model,messages,cap,meta):
        request=dict(model=model,stream=False,keep_alive='5m',options=dict(temperature=0,seed=self.plan['seed'],num_predict=cap,num_ctx=8192),messages=messages)
        key=digest([self.ph,model,meta['unit'],meta['stream_id'],meta['query_id'],meta['role'],meta.get('record_id'),meta.get('arm')])
        if key in self.bykey:
            row=self.bykey[key]
            assert row['request_sha256']==digest(request)
            return row
        began=time.perf_counter()
        try:
            response=self.post('/api/chat',request)
            elapsed=time.perf_counter()-began
            assert response['done']
            assert isinstance(response['message']['content'],str)
            metrics=usage(response)
        except Exception as exc:
            append(self.out/'errors.jsonl',dict(call_key=key,metadata=meta,error_type=type(exc).__name__,time=time.time(),request=request,response=locals().get('response')))
            raise
        self.call_id+=1
        row=dict(call_id=self.call_id,call_key=key,plan_sha256=self.ph,**meta,request=request,request_sha256=digest(request),response=response,usage=metrics,wall_seconds=elapsed)
        append(self.out/'calls.jsonl',row)
        self.calls.append(row)
        self.bykey[key]=row
        return row

    def environment(self):
        available={m['name']:m for m in self.get('/api/tags')['models']}
        assert all(m in available for m in self.plan['models'])
        et='nomic-embed-text:latest' if 'nomic-embed-text:latest' in available else 'nomic-embed-text'
        assert et in available
        current=dict(models={m:available[m] for m in self.plan['models']},embedder=available[et],ollama=self.get('/api/version'))
        path=self.out/'environment.json'
        if path.exists():
            old=json.loads(path.read_text(encoding='utf8'))
            assert old['ollama']==current['ollama']
            assert old['embedder']['digest']==current['embedder']['digest']
            assert all(old['models'][m]['digest']==current['models'][m]['digest'] for m in self.plan['models'])
        else:
            current['model_configurations']={m:self.post('/api/show',{'model':m}) for m in self.plan['models']}
            current['embedder_configuration']=self.post('/api/show',{'model':et})
            atomic_json(path,current)

    def embeddings(self):
        texts=sorted({r['text'] for _,s in self.selected for r in s['stmts']}|{q['desc'] for _,s in self.selected for q in s['queries']})
        path=self.out/'embeddings.json'
        emb={}
        for row in read_rows(self.out/'embedding_calls.jsonl'):
            assert row['plan_sha256']==self.ph and row['request_sha256']==digest(row['request'])
            assert len(row['request']['input'])==len(row['response']['embeddings'])
            emb.update(zip(row['request']['input'],row['response']['embeddings']))
        missing=[s for s in texts if s not in emb]
        for i in range(0,len(missing),32):
            batch=missing[i:i+32]
            request=dict(model='nomic-embed-text',input=batch,truncate=False,keep_alive='1m')
            began=time.perf_counter()
            response=self.post('/api/embed',request)
            assert len(response['embeddings'])==len(batch)
            append(self.out/'embedding_calls.jsonl',dict(plan_sha256=self.ph,request=request,request_sha256=digest(request),response=response,wall_seconds=time.perf_counter()-began))
            emb.update(zip(batch,response['embeddings']))
            atomic_json(path,emb)
        assert all(t in emb for t in texts)
        return emb

    def run(self):
        self.environment()
        emb=self.embeddings()
        for model in self.plan['models']:
            for unit,stream in self.selected:
                records=prepare_records(stream)
                random.Random(self.plan['seed']+int(digest([unit,stream['id']])[:8],16)).shuffle(records)
                matrix=np.asarray([emb[r['text']] for r in records],dtype=float)
                norms=np.linalg.norm(matrix,axis=1,keepdims=True)
                assert np.all(norms>0) and np.isfinite(matrix).all()
                matrix/=norms
                chronology=sorted(range(len(records)),key=lambda i:(records[i]['t'],records[i]['record_id']))
                for query in prepare_queries(stream):
                    case=digest([model,unit,stream['id'],query['query_id']])
                    expected={digest([self.ph,case,arm]) for arm in ARMS}
                    if expected<=self.done:
                        continue
                    qv=np.asarray(emb[query['desc']],dtype=float)
                    assert np.linalg.norm(qv)>0 and np.isfinite(qv).all()
                    sims=matrix@(qv/np.linalg.norm(qv))
                    rank=sorted(range(len(records)),key=lambda i:(-float(sims[i]),records[i]['record_id']))
                    top=rank[:4]
                    meta=dict(model=model,case_id=case,unit=unit,stream_id=stream['id'],query_id=query['query_id'],query=query,
                              history_length=len(records),source_meta=stream.get('meta',{}),
                              template_family=str(stream['id']).rsplit('-r',1)[0] if unit=='synth' else None,
                              base_stream_id=stream.get('base_stream_id',stream['id']),distractor_mode=stream.get('distractor_mode'),
                              repeated_archived_slot_record_fraction=stream.get('repeated_archived_slot_record_fraction'))
                    cp=self.out/'selections'/(case+'.json')
                    cp.parent.mkdir(exist_ok=True)
                    if cp.exists():
                        selection=json.loads(cp.read_text(encoding='utf8'))
                        assert selection['plan_sha256']==self.ph and selection['records']==records and selection['query']==query and selection['rank']==rank
                        assert np.array_equal(selection['similarities'],sims)
                        accepted=selection['accepted']
                        judge_ids=selection['judge_call_ids_by_record_index']
                    else:
                        accepted=[]
                        judge_ids=[]
                        for i,r in enumerate(records):
                            c=self.chat(model,pivot_messages(query['desc'],r['text']),8,{**meta,'role':'pivot-judge','record_id':r['record_id']})
                            judge_ids.append(c['call_id'])
                            if judge_verdict(c['response']['message']['content']):
                                accepted.append(i)
                        atomic_json(cp,dict(plan_sha256=self.ph,records=records,query=query,rank=rank,similarities=[float(x) for x in sims],accepted=accepted,judge_call_ids_by_record_index=judge_ids))
                    candidates={'pivotfull':rank,'pivotk4':top,'timestamp-RAGfull':rank,'timestamp-contextfull':chronology,'timestamp-RAGk4':top,'nearest1':rank[:1]}
                    filtered={arm:[i for i in accepted if i in candidates[arm]] for arm in ('pivotfull','pivotk4')}
                    chosen={arm:max(ii,key=lambda i:(records[i]['t'],records[i]['record_id'])) if ii else rank[0] for arm,ii in filtered.items()}
                    views={arm:[chosen[arm]] if arm in chosen else candidates[arm] for arm in ARMS}
                    latest=max((i for i,r in enumerate(records) if r['slot']==query['slot']),key=lambda i:(records[i]['t'],records[i]['record_id']))
                    order=ARMS.copy()
                    random.Random(self.plan['seed']+int(digest([case,'arms'])[:8],16)).shuffle(order)
                    for arm in order:
                        key=digest([self.ph,case,arm])
                        if key in self.done:
                            continue
                        served=[records[i] for i in views[arm]]
                        c=self.chat(model,reader_messages(query['desc'],served,arm.startswith('timestamp-')),64,{**meta,'role':'reader','arm':arm})
                        trace=gold_trace(records,[records[i]['record_id'] for i in candidates[arm]],[r['record_id'] for r in served],query)
                        pivot=arm in chosen
                        trace.update(accepted_record_ids=[records[i]['record_id'] for i in filtered[arm]] if pivot else None,
                                     latest_accepted=latest in filtered[arm] if pivot else None,fallback=not filtered[arm] if pivot else None,
                                     correct_single_projection=chosen[arm]==latest if pivot else None,
                                     newer_offslot_displacement=(latest in filtered[arm] and records[chosen[arm]]['slot']!=query['slot'] and records[chosen[arm]]['t']>records[latest]['t']) if pivot else None)
                        row=dict(**meta,case_key=key,plan_sha256=self.ph,arm=arm,reader_cap=64,call_id=c['call_id'],
                                 judge_call_ids=[judge_ids[i] for i in candidates[arm]] if pivot else [],
                                 all_query_judge_call_ids=judge_ids,records=records,served_record_ids=[r['record_id'] for r in served],
                                 candidate_order=[records[i]['record_id'] for i in candidates[arm]],full_candidate_order=[records[i]['record_id'] for i in rank],
                                 trace=trace,scoring=score_response(c['response']['message']['content'],query),finish_reason=c['response'].get('done_reason'),
                                 wall_seconds=c['wall_seconds'],usage=c['usage'],memory_bytes=len(json.dumps(records,ensure_ascii=False).encode()),
                                 served_bytes=sum(len(r['text'].encode()) for r in served),selection_checkpoint=cp.relative_to(self.out).as_posix())
                        append(self.out/'answers.jsonl',row)
                        self.answers.append(row)
                        self.done.add(key)
                print(json.dumps(dict(model=model,unit=unit,stream=stream['id'],answers=len(self.done),unique_calls=self.call_id)),flush=True)
            self.post('/api/generate',{'model':model,'keep_alive':0})
        assert len(self.done)==self.plan['expected_reader_calls']
        assert len(self.calls)==self.plan['expected_unique_chat_calls']
        assert sum(len(a['judge_call_ids']) for a in self.answers)==self.plan['expected_assigned_judge_calls']
        atomic_json(self.out/'completion.json',dict(status='complete',plan_sha256=self.ph,answers=len(self.done),unique_calls=len(self.calls),
                    unique_judge_calls=sum(c['role']=='pivot-judge' for c in self.calls),assigned_judge_calls=sum(len(a['judge_call_ids']) for a in self.answers)))
        print('COMPLETE',len(self.done),len(self.calls),flush=True)

def main():
    parser=argparse.ArgumentParser()
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--archive',type=Path)
    inputs.add_argument('--cases',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--models',nargs='+',default=MODELS)
    parser.add_argument('--per-unit',type=int,default=53)
    parser.add_argument('--seed',type=int,default=20261204)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    assert args.per_unit>0 and len(args.models)==len(set(args.models))
    plan,selected=make_plan(args.archive,args.models,args.per_unit,args.seed,args.cases)
    runner=Runner(args.out,plan,selected)
    if args.plan_only:
        print(json.dumps(dict(status='plan_only',plan_sha256=runner.ph,units={u:len(v) for u,v in plan['units'].items()},unique_calls=plan['expected_unique_chat_calls'],answers=plan['expected_reader_calls'])))
    else:
        runner.run()

if __name__=='__main__':
    main()
