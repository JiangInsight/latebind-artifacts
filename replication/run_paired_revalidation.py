import argparse
import collections
import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
from paired_prompt_records import prepare_records, prepare_queries, reader_messages, pair_messages, pivot_messages, score_response, judge_verdict, gold_trace, digest

P=argparse.ArgumentParser()
P.add_argument('--archive',type=Path,required=True)
P.add_argument('--out',type=Path,required=True)
P.add_argument('--models',nargs='+',default=['qwen2.5:1.5b-instruct','gemma2:2b'])
P.add_argument('--per-unit',type=int,default=3)
P.add_argument('--seed',type=int,default=20261203)
P.add_argument('--caps',nargs='+',type=int,default=[16,64])
args=P.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
HOST='http://127.0.0.1:11434'
ARMS=['lb-pivot','write-log','lb-pair','rag','full-context','rag-time','full-context-time','gold-evidence']

def post(path,payload):
    req=urllib.request.Request(HOST+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:
        return json.load(response)

def get(path):
    with urllib.request.urlopen(HOST+path,timeout=10) as response:
        return json.load(response)

tags=get('/api/tags')
available={m['name']:m for m in tags['models']}
assert all(m in available for m in args.models)
files={'p264':'cf_stratum_P264.json','p36':'cf_stratum_P36.json','synth':'synth_streams.json','lme':'lme_streams.json'}
selected=[];sources={}
for unit,name in files.items():
    path=args.archive/'data'/name
    streams=json.loads(path.read_text(encoding='utf-8'))
    streams=sorted(streams,key=lambda x:str(x['id']))
    picks=random.Random(args.seed).sample(streams,min(args.per_unit,len(streams)))
    selected += [(unit,s) for s in picks]
    sources[name]=hashlib.sha256(path.read_bytes()).hexdigest()
plan={'status':'prespecified local paired replication','seed':args.seed,'models':[available[m] for m in args.models],'ollama':get('/api/version'),'units':{u:[s['id'] for v,s in selected if v==u] for u in files},'source_sha256':sources,'arms':ARMS,'reader_caps':args.caps,'judge_cap':8,'temperature':0,'context_tokens':8192,'ingestion_permutations':1,'strict_normalization':'Unicode NFKC, casefold, whitespace collapse; no punctuation stripping or inferred aliases','cost_scope':'No response/verdict memoization across queries. Pair verdicts reused within one query for matched pair/write controls; cost assigned to each arm by trace. Runtime prompt-prefix caching may remain; do not label measurements fully cold/uncached.','sampling':'Uniform stream sample per unit fixed before outputs; pilot, not replacement for original population estimates.'}
plan.update({'selection_checkpoint_version':1,'diagnostic_arm':'gold-evidence is heuristic gold-assisted and excluded from method comparisons; lme requires exactly one same-slot record containing the gold string. Current/latest diagnostics are not applicable to lme.','runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'prompt_adapter_sha256':hashlib.sha256((Path(__file__).parent/'paired_prompt_records.py').read_bytes()).hexdigest()})
planpath=args.out/'plan.json'
if planpath.exists():
    prior=json.loads(planpath.read_text())
    assert prior==plan,'Configuration changed; use a new output directory'
else:
    planpath.write_text(json.dumps(plan,indent=2),encoding='utf-8')

calls_path=args.out/'calls.jsonl';answers_path=args.out/'answers.jsonl'
done=set()
if answers_path.exists():
    done={json.loads(line)['case_key'] for line in answers_path.read_text(encoding='utf-8').splitlines()}
call_id=sum(1 for _ in calls_path.open(encoding='utf-8')) if calls_path.exists() else 0

def append(path,row):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()

def chat(model,messages,cap,meta):
    global call_id
    request={'model':model,'stream':False,'keep_alive':'5m','options':{'temperature':0,'seed':args.seed,'num_predict':cap,'num_ctx':8192},'messages':messages}
    start=time.perf_counter()
    try:
        response=post('/api/chat',request)
    except Exception as e:
        append(args.out/'errors.jsonl',{'meta':meta,'exception':type(e).__name__,'time':time.time()})
        raise
    elapsed=time.perf_counter()-start
    call_id+=1
    row={'call_id':call_id,**meta,'request':request,'request_sha256':digest(request),'response':response,'wall_seconds':elapsed}
    append(calls_path,row)
    return row

texts=sorted({r['text'] for _,s in selected for r in s['stmts']}|{q['desc'] for _,s in selected for q in s['queries']})
embpath=args.out/'embeddings.json'
if embpath.exists():
    emb=json.loads(embpath.read_text())
else:
    emb={}
    for i in range(0,len(texts),32):
        result=post('/api/embed',{'model':'nomic-embed-text','input':texts[i:i+32],'truncate':False,'keep_alive':'1m'})
        emb.update(dict(zip(texts[i:i+32],result['embeddings'])))
    embpath.write_text(json.dumps(emb),encoding='utf-8')
for model in args.models:
    modelmeta=post('/api/show',{'model':model})
    (args.out/(model.replace(':','_').replace('/','_')+'_model.json')).write_text(json.dumps(modelmeta,indent=2),encoding='utf-8')
    for unit,stream in selected:
        records=prepare_records(stream)
        random.Random(args.seed+int(digest(stream['id'])[:8],16)).shuffle(records)
        E=np.array([emb[r['text']] for r in records]);E/=np.linalg.norm(E,axis=1,keepdims=True)
        for query in prepare_queries(stream):
            case=digest([model,unit,stream['id'],query['query_id']])
            expected={digest([case,arm,cap]) for arm in ARMS for cap in args.caps}
            if expected<=done:
                continue
            meta={'model':model,'unit':unit,'stream_id':stream['id'],'query_id':query['query_id'],'query':query}
            qv=np.array(emb[query['desc']]);qv/=np.linalg.norm(qv)
            sims=E@qv;rank=sorted(range(len(records)),key=lambda i:(-float(sims[i]),records[i]['record_id']))
            checkpoint=args.out/'selections'/(case+'.json')
            checkpoint.parent.mkdir(exist_ok=True)
            if checkpoint.exists():
                selection=json.loads(checkpoint.read_text(encoding='utf-8'))
                assert selection['case']==case and selection['plan_sha256']==digest(plan)
                assert selection['records']==records and selection['query']==query
                assert selection['rank']==rank and np.allclose(selection['similarities'],sims,rtol=0,atol=0)
                accepted=selection['accepted'];chosen=selection['chosen'];fallback=selection['fallback']
                latest=selection['latest'];gold_matches=selection['gold_matches'];gold_evidence=selection['gold_evidence']
                views=selection['views'];costs=selection['costs']
            else:
                assert not (expected & done), 'Partial reader rows without a saved selection checkpoint'
                accepted=[];pivot_calls=[]
                for i,r in enumerate(records):
                    call=chat(model,pivot_messages(query['desc'],r['text']),8,{**meta,'role':'pivot-judge','record_id':r['record_id']})
                    pivot_calls.append(call['call_id'])
                    if judge_verdict(call['response']['message']['content']):accepted.append(i)
                fallback=not accepted
                chosen=max(accepted,key=lambda i:records[i]['t']) if accepted else rank[0]
                parent=list(range(len(records)));pair_calls={};pair_verdict={}
                def find(i):
                    while parent[i]!=i:i=parent[i]
                    return i
                for i in range(len(records)):
                    for j in range(i):
                        call=chat(model,pair_messages(records[i]['text'],records[j]['text']),8,{**meta,'role':'pair-judge','record_ids':[records[i]['record_id'],records[j]['record_id']]})
                        key=(j,i);pair_calls[key]=call['call_id'];pair_verdict[key]=judge_verdict(call['response']['message']['content'])
                        if pair_verdict[key]:parent[find(i)]=find(j)
                comp=[i for i in range(len(records)) if find(i)==find(rank[0])]
                pair_chosen=max(comp,key=lambda i:records[i]['t'])
                groups=[];wl_calls=[]
                for i in range(len(records)):
                    for group in groups:
                        key=tuple(sorted((i,group[-1])));wl_calls.append(pair_calls[key])
                        if pair_verdict[key]:group.append(i);break
                    else:groups.append([i])
                reps=[max(g,key=lambda i:records[i]['t']) for g in groups]
                wl=max(reps,key=lambda i:sims[i])
                gold=[i for i,r in enumerate(records) if r['slot']==query['slot']]
                assert gold
                latest=max(gold,key=lambda i:records[i]['t'])
                gold_matches=[i for i in gold if query['gold'].casefold() in records[i]['text'].casefold()]
                if unit=='lme':
                    gold_evidence=gold_matches if len(gold_matches)==1 else []
                else:
                    assert latest in gold_matches, 'Latest same-slot record does not contain gold'
                    gold_evidence=[latest]
                views={'lb-pivot':[chosen],'write-log':[wl],'lb-pair':[pair_chosen],'rag':rank,'full-context':sorted(range(len(records)),key=lambda i:records[i]['t']),'rag-time':rank,'full-context-time':sorted(range(len(records)),key=lambda i:records[i]['t']),'gold-evidence':gold_evidence}
                costs={'lb-pivot':pivot_calls,'write-log':wl_calls,'lb-pair':list(pair_calls.values())}
                selection={'case':case,'plan_sha256':digest(plan),'records':records,'query':query,'similarities':[float(x) for x in sims],'rank':rank,'accepted':accepted,'chosen':chosen,'fallback':fallback,'component':comp,'groups':groups,'representatives':reps,'wl':wl,'latest':latest,'gold_matches':gold_matches,'gold_evidence':gold_evidence,'views':views,'costs':costs,'pair_decisions':[{'indices':list(k),'call_id':pair_calls[k],'verdict':v} for k,v in pair_verdict.items()],'pivot_call_ids':pivot_calls}
                temporary=checkpoint.with_suffix('.tmp')
                temporary.write_text(json.dumps(selection,ensure_ascii=False),encoding='utf-8')
                temporary.replace(checkpoint)
            order=[(arm,cap) for arm in ARMS for cap in args.caps]
            random.Random(args.seed+int(case[:8],16)).shuffle(order)
            for arm,cap in order:
                key=digest([case,arm,cap])
                if key in done:continue
                chosen_records=[records[i] for i in views[arm]]
                if arm=='gold-evidence' and not chosen_records:
                    append(answers_path,{**meta,'case_key':key,'arm':arm,'reader_cap':cap,'diagnostic_only':True,'gold_assisted':True,'status':'not_applicable_nonunique_gold_evidence','call_id':None,'scoring':None,'selection_checkpoint':str(checkpoint.relative_to(args.out)),'gold_matching_record_ids':[records[i]['record_id'] for i in gold_matches]})
                    done.add(key)
                    continue
                call=chat(model,reader_messages(query['desc'],chosen_records,arm.endswith('-time')),cap,{**meta,'role':'reader','arm':arm,'reader_cap':cap})
                raw=call['response']['message']['content']
                trace=gold_trace(records,[r['record_id'] for r in records],[r['record_id'] for r in chosen_records],query)
                trace.update({'accepted_record_ids':[records[i]['record_id'] for i in accepted] if arm=='lb-pivot' else None,'latest_accepted':latest in accepted if arm=='lb-pivot' else None,'fallback':fallback if arm=='lb-pivot' else None,'newer_offslot_displacement':(latest in accepted and records[chosen]['slot']!=query['slot'] and records[chosen]['t']>records[latest]['t']) if arm=='lb-pivot' else None,'correct_single_projection':views[arm]==[latest] if len(views[arm])==1 else None})
                if unit=='lme':
                    for field in ['latest_gold_record_ids','latest_gold_in_candidates','latest_gold_in_served','latest_accepted','newer_offslot_displacement','correct_single_projection']:
                        trace[field]=None
                    trace['current_latest_diagnostics']='not_applicable_lme_query_semantics'
                else:
                    trace['current_latest_diagnostics']='applicable_verified_latest_record_contains_gold'
                trace['gold_matching_record_ids']=[records[i]['record_id'] for i in gold_matches]
                trace['unique_gold_evidence_in_served']=(bool(set(gold_evidence)&set(views[arm])) if len(gold_matches)==1 else None)
                append(answers_path,{**meta,'case_key':key,'arm':arm,'reader_cap':cap,'diagnostic_only':arm=='gold-evidence','gold_assisted':arm=='gold-evidence','status':'complete','selection_checkpoint':str(checkpoint.relative_to(args.out)),'call_id':call['call_id'],'judge_call_ids':costs.get(arm,[]),'records':records,'served_record_ids':[r['record_id'] for r in chosen_records],'candidate_order':[records[i]['record_id'] for i in rank],'trace':trace,'scoring':score_response(raw,query),'finish_reason':call['response'].get('done_reason'),'wall_seconds':call['wall_seconds'],'memory_bytes':len(json.dumps(records,ensure_ascii=False).encode()),'served_bytes':sum(len(r['text'].encode()) for r in chosen_records)})
                done.add(key)
            print(json.dumps({'model':model,'unit':unit,'stream':stream['id'],'query':query['source_index'],'calls':call_id,'answers':len(done)}),flush=True)
    post('/api/generate',{'model':model,'keep_alive':0})
print('COMPLETE',len(done),call_id,flush=True)
