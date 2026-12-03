import argparse
import collections
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from paired_prompt_records import digest, gold_trace, judge_verdict, reader_messages, score_response

parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--out', type=Path)
args = parser.parse_args()
out = args.out or args.run/'summary'
out.mkdir(parents=True,exist_ok=True)

def read(name):
    p=args.run/name
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()] if p.exists() else []

def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf8',newline='\n')

def csvsave(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

plan=json.loads((args.run/'plan.json').read_text(encoding='utf8'))
calls,answers,embeds=read('calls.jsonl'),read('answers.jsonl'),read('embedding_calls.jsonl')
assert len(calls)==1248 and len(answers)==100
assert len({r['call_id'] for r in calls})==1248 and len({r['case_key'] for r in answers})==100
byid={r['call_id']:r for r in calls}
assert sum(r['role']=='pivot-judge' for r in calls)==1148
assert sum(r['role']=='reader' for r in calls)==100
ph=digest(plan)
for c in calls:
    assert c['plan_sha256']==ph and c['request_sha256']==digest(c['request'])
    response=c['response']
    assert response['done']
    assert 'prompt_eval_cached_count' in response
    assert 0<=response['prompt_eval_cached_count']<=response['prompt_eval_count']

conditions=[(7,'baseline'),(28,'low'),(28,'high'),(112,'low'),(112,'high')]
arms=['lb-pivot','rag','full-context','rag-time','full-context-time']
groups=collections.defaultdict(list)
referenced=[]
for a in answers:
    assert a['plan_sha256']==ph and a['query']['source_index']==0 and a['query']['is_superseding']
    assert a['reader_cap']==64
    c=byid[a['call_id']]
    assert c['role']=='reader' and c['arm']==a['arm'] and c['case_id']==a['case_id']
    assert score_response(c['response']['message']['content'],a['query'])==a['scoring']
    lookup={r['record_id']:r for r in a['records']}
    served=[lookup[rid] for rid in a['served_record_ids']]
    assert c['request']['messages']==reader_messages(a['query']['desc'],served,a['arm'].endswith('-time'))
    assert len(served)==(1 if a['arm']=='lb-pivot' else a['history_length'])
    assert len(a['judge_call_ids'])==(a['history_length'] if a['arm']=='lb-pivot' else 0)
    trace=gold_trace(a['records'],a['candidate_order'],a['served_record_ids'],a['query'])
    assert all(a['trace'][k]==v for k,v in trace.items())
    if a['arm']=='lb-pivot':
        judgecalls=[byid[i] for i in a['judge_call_ids']]
        assert all(x['case_id']==a['case_id'] and x['role']=='pivot-judge' for x in judgecalls)
        accepted=[x['record_id'] for x in judgecalls if judge_verdict(x['response']['message']['content'])]
        assert accepted==a['trace']['accepted_record_ids']
        assert a['trace']['fallback']==(not accepted)
        chosen=max(accepted,key=lambda rid:(lookup[rid]['t'],rid)) if accepted else a['candidate_order'][0]
        assert a['served_record_ids']==[chosen]
        latest=max((r for r in a['records'] if r['slot']==a['query']['slot']),key=lambda r:(r['t'],r['record_id']))['record_id']
        assert a['trace']['latest_accepted']==(latest in accepted)
        assert a['trace']['correct_single_projection']==(chosen==latest)
        assert a['trace']['newer_offslot_displacement']==(latest in accepted and lookup[chosen]['slot']!=a['query']['slot'] and lookup[chosen]['t']>lookup[latest]['t'])
    referenced.extend([a['call_id']]+a['judge_call_ids'])
    groups[(a['history_length'],a['distractor_mode'],a['arm'])].append(a)
assert set(referenced)==set(byid) and len(referenced)==len(calls)
assert len(groups)==25

def totals(cs):
    p=sum(c['response']['prompt_eval_count'] for c in cs)
    cached=sum(c['response']['prompt_eval_cached_count'] for c in cs)
    return dict(calls=len(cs),input_tokens=p,cached_input_tokens=cached,uncached_input_tokens=p-cached,
                output_tokens=sum(c['response']['eval_count'] for c in cs),
                wall_seconds=sum(c['wall_seconds'] for c in cs),
                load_seconds=sum(c['response'].get('load_duration',0)/1e9 for c in cs),
                server_seconds=sum(c['response'].get('total_duration',0)/1e9 for c in cs),
                prompt_eval_seconds=sum(c['response'].get('prompt_eval_duration',0)/1e9 for c in cs),
                generation_seconds=sum(c['response'].get('eval_duration',0)/1e9 for c in cs))

rows=[]
for length,mode in conditions:
    for arm in arms:
        aa=groups[(length,mode,arm)]
        assert len(aa)==4 and len({(a['unit'],a['base_stream_id']) for a in aa})==4
        assert collections.Counter(a['unit'] for a in aa)=={'p264':2,'p36':2}
        cs=[byid[i] for a in aa for i in [a['call_id']]+a['judge_call_ids']]
        row=dict(length=length,repetition=mode,arm=arm,n_queries=4,n_base_streams=4,
                 archived_repetition_fraction=aa[0]['repeated_archived_slot_record_fraction'],
                 legacy_accuracy=sum(a['scoring']['old_correct'] for a in aa)/4,
                 strict_accuracy=sum(a['scoring']['strict_em'] for a in aa)/4,
                 strict_visible_accuracy=sum(a['scoring']['strict_visible_em'] for a in aa)/4,
                 score_disagreements=sum(a['scoring']['old_correct']!=a['scoring']['strict_em'] for a in aa),
                 length_finish_count=sum(a['finish_reason']=='length' for a in aa),
                 latest_gold_in_served=sum(a['trace']['latest_gold_in_served'] for a in aa)/4)
        if arm=='lb-pivot':
            correct=[a for a in aa if a['trace']['correct_single_projection']]
            row.update(fallback_count=sum(a['trace']['fallback'] for a in aa),
                       correct_projection_count=len(correct),latest_accepted_count=sum(a['trace']['latest_accepted'] for a in aa),
                       newer_offslot_displacement_count=sum(a['trace']['newer_offslot_displacement'] for a in aa),
                       strict_accuracy_given_correct_projection=sum(a['scoring']['strict_em'] for a in correct)/len(correct) if correct else None)
        else:
            row.update(fallback_count=None,correct_projection_count=None,latest_accepted_count=None,
                       newer_offslot_displacement_count=None,strict_accuracy_given_correct_projection=None)
        for k,v in totals(cs).items():
            row['assigned_'+k]=v
            row['per_query_'+k]=v/4
        for prefix,cc in [('reader',[byid[a['call_id']] for a in aa]),('judge',[byid[i] for a in aa for i in a['judge_call_ids']])]:
            row.update({prefix+'_'+k:v for k,v in totals(cc).items()})
        rows.append(row)
csvsave('long_by_condition_arm.csv',rows)

embedded=dict(calls=len(embeds),input_texts=sum(len(e['request']['input']) for e in embeds),
              input_tokens=sum(e['response'].get('prompt_eval_count',0) for e in embeds),
              wall_seconds=sum(e['wall_seconds'] for e in embeds),
              load_seconds=sum(e['response'].get('load_duration',0)/1e9 for e in embeds),
              server_seconds=sum(e['response'].get('total_duration',0)/1e9 for e in embeds),
              allocation='Shared preprocessing: reported separately; not silently allocated to each arm.',
              cached_input_tokens='not_reported_by_embedding_endpoint')
cost=totals(calls)
assert sum(r['assigned_calls'] for r in rows)==cost['calls']
assert sum(r['assigned_input_tokens'] for r in rows)==cost['input_tokens']
metadata=dict(status='PASS',model=plan['model'],seed=plan['seed'],context_tokens=8192,reader_cap=64,judge_cap=8,
              actual_query_instances=20,distinct_base_queries=4,distinct_base_streams=4,
              actual_superseding_query_fraction=1.,input_inventory_query_instances=60,
              input_inventory_superseding_query_fraction=2/3,answers=100,calls=1248,pivot_judge_calls=1148,
              conditions=5,arms=arms,source_inputs_sha256=plan['input_sha256'],plan_sha256=ph,source_archive_hashes=plan['source_hashes'],
              runner_sha256=plan['runner_sha256'],adapter_sha256=plan['adapter_sha256'],
              summarizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              call_cache_counts_validated=True,chat_cost=cost,embedding_preprocessing=embedded,
              positive_cache_calls=sum(c['response']['prompt_eval_cached_count']>0 for c in calls),
              caveats=['Descriptive four-base-stream pilot; no confidence intervals or population claims.',
                       'Low/high is repeated archived-slot record fraction, not semantic update density.',
                       'Prefix caching is measured; wall time includes model load/residency effects and is not fully cold latency.',
                       'Cases use appended relation-disjoint archival distractors; this is not human-authored long dialogue.'],
              source_sha256={n:hashlib.sha256((args.run/n).read_bytes()).hexdigest() for n in ['plan.json','calls.jsonl','answers.jsonl','embedding_calls.jsonl']})
save('long_public_metadata.json',metadata)

summary=[]
for arm in arms:
    aa=[a for a in answers if a['arm']==arm]
    summary.append(dict(arm=arm,legacy_accuracy=sum(a['scoring']['old_correct'] for a in aa)/20,
                        strict_accuracy=sum(a['scoring']['strict_em'] for a in aa)/20,
                        n=20,score_disagreements=sum(a['scoring']['old_correct']!=a['scoring']['strict_em'] for a in aa)))
save('long_descriptive_aggregate.json',summary)
subprocess.run([sys.executable,str(Path(__file__).with_name('build_long_tables.py')),'--csv',str(out/'long_by_condition_arm.csv'),'--out',str(out)],check=True)
print(json.dumps(dict(validation='PASS',aggregate=summary,chat_cost=cost,embedding=embedded),indent=2))
