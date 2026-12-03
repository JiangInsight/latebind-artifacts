import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from paired_prompt_records import prepare_records,prepare_queries,reader_messages,pivot_messages,score_response,judge_verdict,digest,gold_trace
from run_matched_revalidation import atomic_json,append,read_rows,usage

HOST='http://127.0.0.1:11434'
ARMS=['pivot-k4','trag-k4','tcontext-full']

def get(path):
    with urllib.request.urlopen(HOST+path,timeout=30) as f:
        return json.load(f)

def post(path,payload):
    request=urllib.request.Request(HOST+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=600) as f:
        return json.load(f)

def make_plan(cases_path,model):
    data=json.loads(cases_path.read_text(encoding='utf8'))
    chosen={u:min(c['base_stream_id'] for c in data['cases'] if c['unit']==u) for u in ['p264','p36']}
    cases=[c for c in data['cases'] if c['base_stream_id']==chosen[c['unit']] and c['distractor_mode'] in ['baseline','low']]
    assert len(cases)==6 and len({c['id'] for c in cases})==6
    for unit in chosen:
        assert sorted((c['history_length'],c['distractor_mode']) for c in cases if c['unit']==unit)==[(7,'baseline'),(28,'low'),(112,'low')]
    for c in cases:
        assert len(c['queries'])==1 and prepare_queries(c)[0]['is_superseding']
        assert len(c['stmts'])==c['history_length'] and len({r['t'] for r in c['stmts']})==len(c['stmts'])
    plan=dict(seed=20261204,model=model,cases=[c['id'] for c in cases],base_selection=chosen,
              source_sha256=hashlib.sha256(cases_path.read_bytes()).hexdigest(),source_archive_hashes=data.get('source_hashes',{}),
              selected_case_sha256={c['id']:digest(c) for c in cases},arms=ARMS,judges_per_query=4,
              reader_cap=64,judge_cap=8,context_tokens=8192,temperature=0,embed_model='nomic-embed-text',
              scope='Intentional uncached-prompt/model-reload microbenchmark. Explicitly unload the target model and verify absence before every chat request, then require returned prompt_eval_cached_count == 0. OS file caches are not controlled. Request wall includes model reload; report load and unload wait separately. This is not normal warm-serving or fully cold-system latency.',
              sampling='Lexicographically first base ID within each unit in the prespecified extension input; baseline and low-repetition 28/112 histories only. Two base queries repeated at three lengths, descriptive cost audit.',
              prompt_protocol='Original pivot and reader prompts; unchanged timestamp instruction for T-RAG-k4 and timestamp context. The 8192-token context configuration is retained.',
              cost_scope='Four individual pivot judgments plus its reader, versus one reader each direct arm. All 42 chat calls must have zero returned cached input. Shared embedding preprocessing and unload control calls reported separately.',
              expected_chat_calls=42,expected_readers=18,expected_judges=24,
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              adapter_sha256=hashlib.sha256(Path(__file__).with_name('paired_prompt_records.py').read_bytes()).hexdigest(),
              journal_helper_sha256=hashlib.sha256(Path(__file__).with_name('run_matched_revalidation.py').read_bytes()).hexdigest())
    return plan,cases

def validate_row(row,plan_hash):
    assert row['plan_sha256']==plan_hash and row['request_sha256']==digest(row['request'])
    response=row['response']
    assert response['done'] and isinstance(response['message']['content'],str)
    assert response.get('prompt_eval_cached_count')==0,'Uncached condition failed; saved response cannot be silently reused'
    assert row['usage']==usage(response) and row['usage']['cached_count_reported']
    assert row['model_absent_before_request'] and row['resident_target_count_before_request']==0
    assert row['residency_snapshots'] and all(m.get('name')!=row['request']['model'] and m.get('model')!=row['request']['model'] and m.get('digest')!=row['target_model_digest'] for m in row['residency_snapshots'][-1]['models'])
    assert row['wall_seconds']>=0 and row['unload_wait_seconds']>=0

class Audit:
    def __init__(self,out,plan,cases,post_call=post,get_call=get):
        self.out=out
        self.plan=plan
        self.cases=cases
        self.post=post_call
        self.get=get_call
        self.ph=digest(plan)
        out.mkdir(parents=True,exist_ok=True)
        path=out/'plan.json'
        if path.exists():
            assert json.loads(path.read_text(encoding='utf8'))==plan,'Configuration changed; use another output directory'
        else:
            atomic_json(path,plan)
        (out/'plan.sha256').write_text(self.ph+'\n',encoding='utf8')
        calls=read_rows(out/'calls.jsonl')
        self.prior={r['key']:r for r in calls}
        assert len(self.prior)==len(calls)
        for row in calls:
            validate_row(row,self.ph)
        self.answers=read_rows(out/'answers.jsonl')
        self.done={r['key'] for r in self.answers}
        assert len(self.done)==len(self.answers)
        for row in self.answers:
            assert row['plan_sha256']==self.ph and row['reader_call_key'] in self.prior
            response=self.prior[row['reader_call_key']]['response']
            assert row['scoring']==score_response(response['message']['content'],row['query'])
            assert all(key in self.prior for key in row['judge_call_keys'])

    def environment(self):
        available={m['name']:m for m in self.get('/api/tags')['models']}
        model=self.plan['model']
        et='nomic-embed-text:latest' if 'nomic-embed-text:latest' in available else 'nomic-embed-text'
        assert model in available and et in available
        env=dict(model=available[model],embedder=available[et],ollama=self.get('/api/version'))
        path=self.out/'environment.json'
        if path.exists():
            old=json.loads(path.read_text(encoding='utf8'))
            assert old['model']['digest']==env['model']['digest'] and old['embedder']['digest']==env['embedder']['digest'] and old['ollama']==env['ollama']
        else:
            env['model_configuration']=self.post('/api/show',{'model':model})
            env['embedder_configuration']=self.post('/api/show',{'model':et})
            atomic_json(path,env)
        self.model_digest=env['model']['digest']
        assert all(r['target_model_digest']==self.model_digest for r in self.prior.values())

    def embeddings(self):
        texts=sorted({r['text'] for c in self.cases for r in c['stmts']}|{q['desc'] for c in self.cases for q in c['queries']})
        emb={}
        for row in read_rows(self.out/'embedding_calls.jsonl'):
            assert row['plan_sha256']==self.ph and row['request_sha256']==digest(row['request'])
            assert len(row['request']['input'])==len(row['response']['embeddings'])
            emb.update(zip(row['request']['input'],row['response']['embeddings']))
        missing=[t for t in texts if t not in emb]
        for i in range(0,len(missing),32):
            batch=missing[i:i+32]
            request=dict(model='nomic-embed-text',input=batch,truncate=False,keep_alive='1m')
            start=time.perf_counter()
            response=self.post('/api/embed',request)
            assert len(response['embeddings'])==len(batch)
            append(self.out/'embedding_calls.jsonl',dict(plan_sha256=self.ph,request=request,request_sha256=digest(request),response=response,wall_seconds=time.perf_counter()-start))
            emb.update(zip(batch,response['embeddings']))
            atomic_json(self.out/'embeddings.json',emb)
        assert all(t in emb for t in texts)
        return emb

    def call(self,messages,cap,key,meta):
        request=dict(model=self.plan['model'],messages=messages,stream=False,keep_alive=0,
                     options=dict(temperature=0,seed=20261204,num_predict=cap,num_ctx=8192))
        if key in self.prior:
            row=self.prior[key]
            validate_row(row,self.ph)
            assert row['request']==request
            return row
        start=time.perf_counter()
        unload_request=dict(model=self.plan['model'],keep_alive=0)
        unload_response=self.post('/api/generate',unload_request)
        snapshots=[]
        while True:
            ps=self.get('/api/ps')
            snapshots.append(ps)
            resident=[m for m in ps['models'] if m.get('name')==self.plan['model'] or m.get('model')==self.plan['model'] or m.get('digest')==self.model_digest]
            if not resident:
                break
            if time.perf_counter()-start>60:
                raise RuntimeError('Target model did not unload')
            time.sleep(.2)
        unload_seconds=time.perf_counter()-start
        start=time.perf_counter()
        try:
            response=self.post('/api/chat',request)
        except Exception as exc:
            append(self.out/'errors.jsonl',dict(plan_sha256=self.ph,key=key,metadata=meta,request=request,error_type=type(exc).__name__,wall_seconds=time.perf_counter()-start))
            raise
        wall=time.perf_counter()-start
        row=dict(key=key,plan_sha256=self.ph,**meta,request=request,request_sha256=digest(request),response=response,
                 usage=usage(response),wall_seconds=wall,unload_wait_seconds=unload_seconds,
                 unload_request=unload_request,unload_response=unload_response,residency_snapshots=snapshots,
                 model_absent_before_request=True,resident_target_count_before_request=0,target_model_digest=self.model_digest)
        append(self.out/'calls.jsonl',row)
        validate_row(row,self.ph)
        self.prior[key]=row
        return row

    def run(self):
        self.environment()
        emb=self.embeddings()
        for c in self.cases:
            records=prepare_records(c)
            q=prepare_queries(c)[0]
            matrix=np.asarray([emb[r['text']] for r in records],dtype=float)
            norms=np.linalg.norm(matrix,axis=1,keepdims=True)
            qv=np.asarray(emb[q['desc']],dtype=float)
            assert np.isfinite(matrix).all() and np.isfinite(qv).all() and np.all(norms>0) and np.linalg.norm(qv)>0
            matrix/=norms
            qv/=np.linalg.norm(qv)
            sims=matrix@qv
            rank=sorted(range(len(records)),key=lambda i:(-float(sims[i]),records[i]['record_id']))
            top=rank[:4]
            accepted=[]
            judges=[]
            meta=dict(case_id=c['id'],unit=c['unit'],base_stream_id=c['base_stream_id'],history_length=c['history_length'],query=q)
            for i in top:
                key=digest([self.ph,c['id'],'judge',records[i]['record_id']])
                judges.append(key)
                row=self.call(pivot_messages(q['desc'],records[i]['text']),8,key,{**meta,'role':'judge','record_id':records[i]['record_id']})
                if judge_verdict(row['response']['message']['content']):
                    accepted.append(i)
            selected=max(accepted,key=lambda i:(records[i]['t'],records[i]['record_id'])) if accepted else rank[0]
            chronology=sorted(range(len(records)),key=lambda i:(records[i]['t'],records[i]['record_id']))
            views={'pivot-k4':[selected],'trag-k4':top,'tcontext-full':chronology}
            for arm,ids in views.items():
                key=digest([self.ph,c['id'],arm])
                if key in self.done:
                    continue
                served=[records[i] for i in ids]
                row=self.call(reader_messages(q['desc'],served,arm!='pivot-k4'),64,key,{**meta,'role':'reader','arm':arm})
                candidates=top if arm!='tcontext-full' else chronology
                trace=gold_trace(records,[records[i]['record_id'] for i in candidates],[r['record_id'] for r in served],q)
                answer=dict(key=key,plan_sha256=self.ph,**meta,arm=arm,reader_call_key=key,judge_call_keys=judges if arm=='pivot-k4' else [],
                            scoring=score_response(row['response']['message']['content'],q),latest_in_candidates=trace['latest_gold_in_candidates'],
                            records=records,candidate_record_ids=[records[i]['record_id'] for i in candidates],full_candidate_order=[records[i]['record_id'] for i in rank],
                            served_record_ids=[r['record_id'] for r in served],trace=trace,finish_reason=row['response'].get('done_reason'))
                append(self.out/'answers.jsonl',answer)
                self.answers.append(answer)
                self.done.add(key)
            print(json.dumps(dict(case=c['id'],calls=len(self.prior),answers=len(self.done))),flush=True)
        assert len(self.prior)==42 and len(self.done)==18
        assert sum(r['role']=='judge' for r in self.prior.values())==24
        assert sum(len(a['judge_call_keys']) for a in self.answers)==24
        used=[k for a in self.answers for k in [a['reader_call_key']]+a['judge_call_keys']]
        assert set(used)==set(self.prior) and len(used)==42
        atomic_json(self.out/'completion.json',dict(status='complete',plan_sha256=self.ph,calls=42,readers=18,judges=24,
                    all_cached_prompt_counts_zero=True,total_input_tokens=sum(r['usage']['prompt_eval_count'] for r in self.prior.values()),
                    total_output_tokens=sum(r['usage']['eval_count'] for r in self.prior.values()),
                    request_wall_seconds=sum(r['wall_seconds'] for r in self.prior.values()),
                    unload_wait_seconds=sum(r['unload_wait_seconds'] for r in self.prior.values()),
                    load_seconds=sum(r['usage']['load_duration']/1e9 for r in self.prior.values()),
                    scope='Intentional uncached-prompt/model-reload microbenchmark; not normal serving latency'))
        print('COMPLETE 42 chat calls, 18 readers, zero cached prompt tokens',flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',default='qwen2.5:7b-instruct')
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    plan,cases=make_plan(args.cases,args.model)
    audit=Audit(args.out,plan,cases)
    if args.plan_only:
        print(json.dumps(dict(status='plan_only',plan_sha256=audit.ph,cases=plan['cases'],chat_calls=42,readers=18),indent=2))
    else:
        audit.run()

if __name__=='__main__':
    main()
