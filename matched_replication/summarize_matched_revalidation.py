import argparse
import collections
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from paired_prompt_records import digest, score_response

ARMS=['pivotfull','pivotk4','timestamp-RAGfull','timestamp-contextfull','timestamp-RAGk4','nearest1']
CONTRASTS=[('pivotfull','timestamp-RAGfull'),('pivotfull','timestamp-contextfull'),('pivotk4','timestamp-RAGk4'),('pivotk4','timestamp-RAGfull'),('pivotk4','timestamp-contextfull'),('pivotk4','pivotfull'),('pivotk4','nearest1'),('pivotfull','nearest1'),('timestamp-RAGk4','timestamp-RAGfull'),('timestamp-contextfull','timestamp-RAGfull')]
COSTS=['calls','input_tokens','cached_input_tokens','uncached_input_tokens','output_tokens','wall_seconds','load_seconds','prompt_seconds','generation_seconds','server_seconds']
METRICS=['strict_accuracy','legacy_accuracy','strict_visible_accuracy','length_finish','candidate_recall_latest','served_latest_coverage','candidate_records','served_records','latest_accepted','fallback','correct_projection','newer_offslot_displacement','strict_given_correct_projection','strict_given_fallback']+[p+'_'+k for p in ['reader','judge_assigned','total_assigned'] for k in COSTS]


def read_rows(path):
    if not path.exists():return []
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def known_sum(values):
    return sum(values) if all(x is not None for x in values) else None


def call_cost(call):
    r=call['response'];total=r.get('prompt_eval_count');cached=r.get('prompt_eval_cached_count')
    assert cached is None or total is not None and 0<=cached<=total
    cost={'calls':1,'input_tokens':total,'cached_input_tokens':cached,'uncached_input_tokens':total-cached if total is not None and cached is not None else None,'output_tokens':r.get('eval_count'),'wall_seconds':call.get('wall_seconds')}
    for target,source in [('load_seconds','load_duration'),('prompt_seconds','prompt_eval_duration'),('generation_seconds','eval_duration'),('server_seconds','total_duration')]:cost[target]=r[source]/1e9 if r.get(source) is not None else None
    return cost


def row_metrics(row,call_by_id):
    reader=call_cost(call_by_id[row['call_id']]);judge=[call_cost(call_by_id[i]) for i in row['judge_call_ids']]
    tr=row['trace'];score=row['scoring'];reason=call_by_id[row['call_id']]['response'].get('done_reason')
    metric={'strict_accuracy':int(score['strict_em']),'legacy_accuracy':int(score['old_correct']),'strict_visible_accuracy':int(score['strict_visible_em']),'length_finish':None if reason is None else int(reason=='length'),'candidate_recall_latest':tr['latest_gold_in_candidates'],'served_latest_coverage':tr['latest_gold_in_served'],'candidate_records':len(row['candidate_order']),'served_records':len(row['served_record_ids']),'latest_accepted':tr.get('latest_accepted'),'fallback':tr.get('fallback'),'correct_projection':tr.get('correct_single_projection'),'newer_offslot_displacement':tr.get('newer_offslot_displacement'),'strict_given_correct_projection':score['strict_em'] if tr.get('correct_single_projection') is True else None,'strict_given_fallback':score['strict_em'] if tr.get('fallback') is True else None}
    for field in COSTS:
        metric['reader_'+field]=reader[field]
        metric['judge_assigned_'+field]=known_sum([j[field] for j in judge])
        metric['total_assigned_'+field]=known_sum([reader[field],metric['judge_assigned_'+field]])
    return metric


def in_stratum(row,stratum):
    return stratum=='all' or bool(row['query']['superseded'])==(stratum=='superseding')


def means_by_stream(rows):
    grouped=collections.defaultdict(list)
    for r in rows:grouped[r['stream_id']].append(r)
    result={}
    for sid,rr in grouped.items():
        result[sid]=np.array([np.mean([float(r['metrics'][k]) for r in rr if r['metrics'][k] is not None]) if any(r['metrics'][k] is not None for r in rr) else np.nan for k in METRICS])
    return result


def estimate(stream_values,cluster_by_stream,allow_ci,seed=20261204,draws=10000):
    if not stream_values:return {k:{'mean':None,'ci_low':None,'ci_high':None,'streams_observed':0,'blocks_observed':0} for k in METRICS}
    ids=sorted(stream_values);matrix=np.array([stream_values[k] for k in ids]);clusters=sorted({cluster_by_stream[sid] for sid in ids})
    sums=[];counts=[]
    for cluster in clusters:
        a=matrix[[cluster_by_stream[sid]==cluster for sid in ids]]
        sums.append(np.nansum(a,axis=0));counts.append(np.sum(np.isfinite(a),axis=0))
    sums=np.array(sums);counts=np.array(counts);denom=counts.sum(axis=0)
    point=np.divide(sums.sum(axis=0),denom,out=np.full(len(METRICS),np.nan),where=denom>0)
    boot=None
    if allow_ci and len(clusters)>=10:
        weights=np.random.default_rng(seed).multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=draws)
        denominator=weights@counts;numerator=weights@sums
        boot=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
    result={}
    for i,key in enumerate(METRICS):
        blocks=int(np.sum(counts[:,i]>0));valid_ci=boot is not None and blocks>=10
        result[key]={'mean':float(point[i]) if np.isfinite(point[i]) else None,'ci_low':float(np.nanquantile(boot[:,i],.025)) if valid_ci else None,'ci_high':float(np.nanquantile(boot[:,i],.975)) if valid_ci else None,'streams_observed':int(denom[i]),'blocks_observed':blocks}
    return result


def flatten(header,est):
    return {**header,**{key+'_'+field:value for key,values in est.items() for field,value in values.items()}}


def summarize(run,out,cluster_audit,allow_partial=False):
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'));ph=digest(plan)
    calls=read_rows(run/'calls.jsonl');answers=read_rows(run/'answers.jsonl')
    by_id={c['call_id']:c for c in calls};assert len(by_id)==len(calls)
    assert len({r['case_key'] for r in answers})==len(answers)
    complete=len(answers)==plan['expected_reader_calls'] and len(calls)==plan['expected_unique_chat_calls']
    assert complete or allow_partial,'Run incomplete; use --allow-partial only for an explicitly marked interim summary'
    for c in calls:
        assert c['plan_sha256']==ph and c['request_sha256']==digest(c['request'])
        assert c['response']['done'];call_cost(c)
    mode=plan.get('input_mode','original_archive')
    mapping={};audit=None
    if mode=='original_archive':
        audit=json.loads(cluster_audit.read_text(encoding='utf-8'))
        assert audit['seed']==plan['seed'] and audit['per_unit_limit']==plan['per_unit_requested']
        for unit,ids in plan['units'].items():assert set(ids)==set(audit['units'][unit]['selected_stream_ids'])
        mapping={(r['unit'],r['stream_id']):r for r in audit['mapping']}
    for r in answers:
        assert r['plan_sha256']==ph and r['reader_cap']==64
        c=by_id[r['call_id']]
        assert c['role']=='reader' and c['arm']==r['arm'] and c['model']==r['model']
        assert r['scoring']==score_response(c['response']['message']['content'],r['query'])
        assert all(by_id[i]['role']=='pivot-judge' for i in r['judge_call_ids'])
        expected=len(r['records']) if r['arm']=='pivotfull' else min(4,len(r['records'])) if r['arm']=='pivotk4' else 0
        assert len(r['judge_call_ids'])==expected
        assert r['served_record_ids'] and set(r['served_record_ids'])<=set(r['candidate_order'])
        r['metrics']=row_metrics(r,by_id)
    grouped=collections.defaultdict(list)
    for r in answers:
        condition=(r.get('history_length',len(r['records'])),r.get('distractor_mode') or 'original')
        grouped[(r['model'],r['unit'],*condition,r['arm'])].append(r)
    absolute=[];paired=[];families=[];stream_rows=[];interaction_inputs={}
    def cluster_policy(unit,rr):
        if mode=='constructed_histories':return {r['stream_id']:r.get('base_stream_id',r['stream_id']) for r in rr},False,'descriptive_fixed_shared_donor_pool; base-stream blocks are not established independent'
        return {r['stream_id']:mapping[(unit,r['stream_id'])]['source_overlap_cluster'] for r in rr},unit!='synth' and complete,'source-case/normalized-slot/normalized-record overlap blocks; conditional on fixed relation and construction' if unit!='synth' else 'descriptive_complete_template_grid; six primary families share secondary-family material'
    for group,rr in sorted(grouped.items()):
        model,unit,length,repetition,arm=group
        for stratum in ['all','superseding','non_superseding']:
            subset=[r for r in rr if in_stratum(r,stratum)];values=means_by_stream(subset);clusters,ci,policy=cluster_policy(unit,subset)
            header={'model':model,'unit':unit,'history_length':length,'repetition':repetition,'arm':arm,'stratum':stratum,'n_query_instances':len(subset),'n_streams':len(values),'n_source_overlap_blocks':len(set(clusters.values())) if mode=='original_archive' else None,'n_base_streams':len({r.get('base_stream_id',r['stream_id']) for r in subset}),'independence_scope':policy,'ci_enabled':ci and len(set(clusters.values()))>=10,'bootstrap_draws':10000 if ci and len(set(clusters.values()))>=10 else 0,'bootstrap_seed':plan['seed']}
            absolute.append(flatten(header,estimate(values,clusters,ci,plan['seed'])))
            for sid,v in values.items():stream_rows.append({**{k:header[k] for k in ['model','unit','history_length','repetition','arm','stratum']},'stream_id':sid,'cluster_id':clusters[sid],**{k:float(x) if np.isfinite(x) else None for k,x in zip(METRICS,v)}})
            if unit=='synth':
                for family in sorted({mapping[(unit,r['stream_id'])]['primary_template_family'] for r in subset}):
                    family_rows=[r for r in subset if mapping[(unit,r['stream_id'])]['primary_template_family']==family]
                    fv=means_by_stream(family_rows);fc={sid:family for sid in fv}
                    families.append(flatten({**header,'primary_template_family':family,'n_streams':len(fv),'n_query_instances':len(family_rows)},estimate(fv,fc,False)))
    conditions=sorted({k[:4] for k in grouped})
    for model,unit,length,repetition in conditions:
        for stratum in ['all','superseding','non_superseding']:
            for left,right in CONTRASTS:
                a=[r for r in grouped.get((model,unit,length,repetition,left),[]) if in_stratum(r,stratum)]
                b=[r for r in grouped.get((model,unit,length,repetition,right),[]) if in_stratum(r,stratum)]
                ai={(r['stream_id'],r['query_id']):r for r in a};bi={(r['stream_id'],r['query_id']):r for r in b}
                matched=sorted(ai.keys()&bi.keys());delta_rows=[]
                for key in matched:
                    metrics={k:float(ai[key]['metrics'][k])-float(bi[key]['metrics'][k]) if ai[key]['metrics'][k] is not None and bi[key]['metrics'][k] is not None else None for k in METRICS}
                    delta_rows.append({**ai[key],'metrics':metrics})
                values=means_by_stream(delta_rows);clusters,ci,policy=cluster_policy(unit,delta_rows)
                header={'model':model,'unit':unit,'history_length':length,'repetition':repetition,'stratum':stratum,'contrast':left+' minus '+right,'n_query_pairs':len(matched),'unmatched_left':len(ai.keys()-bi.keys()),'unmatched_right':len(bi.keys()-ai.keys()),'n_streams':len(values),'n_source_overlap_blocks':len(set(clusters.values())) if mode=='original_archive' else None,'n_base_streams':len({r.get('base_stream_id',r['stream_id']) for r in delta_rows}),'independence_scope':policy,'bootstrap_draws':10000 if ci and len(set(clusters.values()))>=10 else 0,'bootstrap_seed':plan['seed']}
                paired.append(flatten(header,estimate(values,clusters,ci,plan['seed'])))
                interaction_inputs[(model,unit,length,repetition,stratum,left,right)]=(values,clusters,ci)
    interactions=[]
    model_names=plan['models']
    for ma,mb in itertools.combinations(model_names,2):
        for key,(a,clusters,ci) in interaction_inputs.items():
            if key[0]!=ma:continue
            counterpart=(mb,*key[1:])
            if counterpart not in interaction_inputs:continue
            b,_,bci=interaction_inputs[counterpart];matched=sorted(a.keys()&b.keys())
            if not matched:continue
            values={sid:a[sid]-b[sid] for sid in matched};unit,length,repetition,stratum,left,right=key[1:]
            header={'model_difference':ma+' minus '+mb,'unit':unit,'history_length':length,'repetition':repetition,'stratum':stratum,'method_contrast':left+' minus '+right,'n_streams':len(values),'n_source_overlap_blocks':len({clusters[k] for k in matched}),'interpretation':'Difference of paired method effects across named model versions; no random sample of reader populations'}
            interactions.append(flatten(header,estimate(values,clusters,ci and bci,plan['seed'])))
    cost_totals={k:known_sum([call_cost(c)[k] for c in calls]) for k in COSTS}
    embeddings=read_rows(run/'embedding_calls.jsonl')
    embedding_wall=known_sum([x.get('wall_seconds') for x in embeddings]) if embeddings else None
    report={'status':'complete' if complete else 'INTERIM_INCOMPLETE','plan_sha256':ph,'input_mode':mode,'answer_rows':len(answers),'expected_answer_rows':plan['expected_reader_calls'],'actual_unique_calls':len(calls),'expected_actual_unique_calls':plan['expected_unique_chat_calls'],'actual_unique_judge_calls':sum(c['role']=='pivot-judge' for c in calls),'arm_assigned_judge_calls':sum(len(r['judge_call_ids']) for r in answers),'actual_unique_chat_cost':cost_totals,'embedding_preprocessing':{'calls':len(embeddings),'wall_seconds':embedding_wall,'allocation':'Shared preprocessing, not allocated repeatedly to each arm'},'bootstrap':'10000 cluster draws with replacement; each sampled source block carries all streams. Point and replicate statistics are sums of stream means divided by number of observed streams, retaining stream-macro estimand despite unequal block sizes. Models/arms use identical draws within a unit.','scope':'CF source-overlap blocks condition on the fixed relation/construction, not independent task distributions. Synth complete grid and shared-donor history extensions are descriptive without CI. No p-values or query-level IID intervals.','cost_scope':'Arm-assigned judges include reused full/k4 decisions and cannot be summed as actual cost. Cached/uncached input tokens and observed timing remain distinct; no hypothetical cold-run latency is inferred.','human_validation':'No independent human annotations were supplied to this summary. Strict and legacy scoring are automated.','comparisons_prespecified':CONTRASTS,'tables':{'absolute':'matched_absolute_metrics.csv','paired':'matched_paired_effects.csv','reader_interactions':'matched_reader_interactions.csv','family':'matched_synth_family_metrics.csv','streams':'matched_stream_metrics.csv'},'source_cluster_counts':{u:audit['units'][u]['source_slot_record_overlap_components'] for u in audit['units']} if audit else None}
    out.mkdir(parents=True,exist_ok=True)
    cluster_members=collections.defaultdict(list)
    for key,value in mapping.items():cluster_members[(key[0],value['source_overlap_cluster'])].append(key[1])
    public_queries=[]
    for r in answers:
        if mode=='original_archive':
            block=mapping[(r['unit'],r['stream_id'])]['source_overlap_cluster']
            block_hash=digest([r['unit'],sorted(cluster_members[(r['unit'],block)])])
            block_scope='observed_source_case_slot_record_overlap_component'
        else:
            block_hash=digest([r['unit'],sorted(plan['units'][r['unit']])])
            block_scope='fixed_shared_donor_pool_descriptive_group_not_verified_independent'
        tr=r['trace']
        public_queries.append({'model':r['model'],'unit':r['unit'],'stream_id':r['stream_id'],'base_stream_id':r.get('base_stream_id',r['stream_id']),'query_id':r['query_id'],'source_query_index':r['query'].get('source_index'),'is_superseding':bool(r['query']['superseded']),'history_length':len(r['records']),'repetition':r.get('distractor_mode') or 'original','arm':r['arm'],'reader_cap':64,'case_key':r['case_key'],'call_id':r['call_id'],'source_cluster_sha256':block_hash,'source_cluster_scope':block_scope,'candidate_record_ids':json.dumps(r['candidate_order']),'served_record_ids':json.dumps(r['served_record_ids']),'gold_latest_record_ids':json.dumps(tr['latest_gold_record_ids']),'accepted_record_ids':json.dumps(tr.get('accepted_record_ids')),'judge_assigned_call_ids':json.dumps(r['judge_call_ids']),'legacy_correct':r['scoring']['old_correct'],'strict_correct':r['scoring']['strict_em'],'strict_visible_correct':r['scoring']['strict_visible_em'],'legacy_stale':r['scoring'].get('old_stale'),'strict_stale':r['scoring'].get('strict_stale'),'finish_reason':by_id[r['call_id']]['response'].get('done_reason'),'candidate_recall_latest':tr['latest_gold_in_candidates'],'served_latest_coverage':tr['latest_gold_in_served'],'latest_accepted':tr.get('latest_accepted'),'fallback':tr.get('fallback'),'correct_projection':tr.get('correct_single_projection'),'newer_offslot_displacement':tr.get('newer_offslot_displacement')})
    public_calls=[]
    for c in calls:
        public_calls.append({'call_id':c['call_id'],'model':c['model'],'unit':c.get('unit'),'stream_id':c.get('stream_id'),'query_id':c.get('query_id'),'record_id':c.get('record_id'),'arm':c.get('arm'),'role':c['role'],'output_token_cap':c['request'].get('options',{}).get('num_predict'),'finish_reason':c['response'].get('done_reason'),'request_sha256':c['request_sha256'],'response_sha256':digest(c['response']),**call_cost(c)})
    environment_path=run/'environment.json'
    environment=json.loads(environment_path.read_text(encoding='utf-8')) if environment_path.exists() else {}
    def model_identity(m):
        return {k:m.get(k) for k in ['name','model','digest']}|{'parameter_size':m.get('details',{}).get('parameter_size'),'quantization_level':m.get('details',{}).get('quantization_level'),'format':m.get('details',{}).get('format')}
    public_provenance={'plan_sha256':ph,'runner_sha256':plan.get('runner_sha256'),'adapter_sha256':plan.get('adapter_sha256'),'source_sha256':plan.get('source_sha256'),'selected_stream_sha256':plan.get('selected_stream_sha256'),'models':{k:model_identity(v) for k,v in environment.get('models',{}).items()},'embedder':model_identity(environment.get('embedder',{})),'ollama':environment.get('ollama'),'seed':plan['seed'],'reader_cap':64,'judge_cap':8,'context_tokens':8192,'temperature':0,'input_mode':mode,'source_cluster_audit_sha256':digest(audit) if audit else None,'bootstrap_protocol':report['bootstrap'],'independence_scope':report['scope'],'public_export_scope':'Per-query score booleans, record identifiers, source-cluster hashes and per-call usage only. No source statement/question text, gold answer strings, raw responses, annotation labels, credentials or absolute host paths.','legacy_interval_status':'Round2 pilot stream-level intervals were historical naive-stream sensitivity estimates; these Round3 source-block intervals replace them as the main matched-evaluation uncertainty. No inference upgrades to previous results are implied.'}
    write_csv(out/'public_query_audit.csv',public_queries)
    write_csv(out/'public_call_usage.csv',public_calls)
    (out/'matched_public_provenance.json').write_text(json.dumps(public_provenance,indent=2),encoding='utf-8')
    report['public_audit_exports']=['public_query_audit.csv','public_call_usage.csv','matched_public_provenance.json']
    for name,data in [('matched_absolute_metrics.csv',absolute),('matched_paired_effects.csv',paired),('matched_reader_interactions.csv',interactions),('matched_synth_family_metrics.csv',families),('matched_stream_metrics.csv',stream_rows)]:write_csv(out/name,data)
    (out/'matched_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    text=['Matched evaluation summary: '+report['status'],report['bootstrap'],report['scope'],report['cost_scope'],report['human_validation'],json.dumps({k:report[k] for k in ['answer_rows','actual_unique_calls','actual_unique_judge_calls','arm_assigned_judge_calls','source_cluster_counts']},indent=2)]
    for row in absolute:
        if row['stratum']!='superseding':continue
        text.append(f"{row['model']} | {row['unit']} | {row['history_length']}/{row['repetition']} | {row['arm']}: strict={row['strict_accuracy_mean']}, CI=[{row['strict_accuracy_ci_low']},{row['strict_accuracy_ci_high']}], streams={row['n_streams']}, blocks={row['n_source_overlap_blocks']}, candidate recall={row['candidate_recall_latest_mean']}, assigned uncached input={row['total_assigned_uncached_input_tokens_mean']}, assigned wall seconds={row['total_assigned_wall_seconds_mean']}.")
    (out/'matched_report.txt').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--cluster-audit',type=Path,default=Path(__file__).with_name('source_independence_audit.json'));p.add_argument('--allow-partial',action='store_true');a=p.parse_args();r=summarize(a.run,a.out or a.run/'summary',a.cluster_audit,a.allow_partial);print(json.dumps({k:r[k] for k in ['status','answer_rows','actual_unique_calls','source_cluster_counts']},indent=2))
