import argparse
import collections
import csv
import hashlib
import json
import random
import statistics
import re
import unicodedata
from pathlib import Path

import numpy as np


METRICS=('old_correct','strict_em','strict_visible_em','length_finish','reader_input_tokens','reader_output_tokens','reader_wall_seconds','judge_assigned_calls','judge_assigned_input_tokens','judge_assigned_output_tokens','judge_assigned_wall_seconds','assigned_total_input_tokens','assigned_total_output_tokens','assigned_total_wall_seconds')
COST_FIELDS=('input_tokens','output_tokens','wall_seconds','cached_input_tokens','uncached_input_tokens','model_load_seconds','prompt_eval_seconds','generation_seconds','provider_total_seconds')
METRICS+=tuple(prefix+'_'+field for prefix in ('reader','judge_assigned','assigned_total') for field in COST_FIELDS[3:])


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def mean(values):
    present=[x for x in values if x is not None]
    return statistics.mean(present) if present else None


def sum_known(values):
    return sum(values) if all(x is not None for x in values) else None


def write_csv(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def call_stats(call):
    response=call['response']
    usage=response.get('usage') or {}
    finish=response.get('done_reason')
    if finish is None and response.get('choices'):
        finish=response['choices'][0].get('finish_reason')
    inputs=response.get('prompt_eval_count',usage.get('prompt_tokens'))
    cached=response.get('prompt_eval_cached_count',(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
    valid_cache=None if cached is None or inputs is None else 0<=cached<=inputs
    result={'input_tokens':inputs,'cached_input_tokens':cached,'uncached_input_tokens':inputs-cached if valid_cache else None,'cache_count_consistent':valid_cache,'output_tokens':response.get('eval_count',usage.get('completion_tokens')),'wall_seconds':call.get('wall_seconds'),'length_finish':None if finish is None else int(finish in ('length','max_tokens','max_output_tokens')),'finish_reason':finish}
    for target,source in (('model_load_seconds','load_duration'),('prompt_eval_seconds','prompt_eval_duration'),('generation_seconds','eval_duration'),('provider_total_seconds','total_duration')):
        result[target]=response[source]/1e9 if response.get(source) is not None else None
    return result


def row_id(row):
    return (row['stream_id'],row['query_id'],row.get('permutation_id',0),row.get('reader_repeat',0))


def verify_saved_score(row,call):
    response=call['response']
    raw=response.get('message',{}).get('content')
    if raw is None and response.get('choices'):raw=response['choices'][0]['message'].get('content')
    raw=raw or ''
    visible=re.sub(r'<think>.*?</think>',' ',raw,flags=re.DOTALL).strip()
    text=visible.lower()
    parsed=next((v.lower() for v in row['query']['vocab'] if v.lower() in text),text.strip()[:24])
    norm=lambda x:' '.join(unicodedata.normalize('NFKC',x).casefold().split())
    aliases={norm(x) for x in row['query'].get('gold_aliases',[row['query']['gold']])}
    checks={'old_parsed':parsed,'old_correct':row['query']['gold'].lower() in parsed,'strict_em':norm(raw) in aliases,'strict_visible_em':norm(visible) in aliases}
    assert all(row['scoring'][key]==value for key,value in checks.items()),'Saved score differs from independent raw-response recomputation'


STRATA=('all','superseding','non_superseding')
TRACE_FIELDS=('latest_gold_in_candidates','latest_gold_in_served','latest_accepted','newer_offslot_displacement','fallback','correct_single_projection')


def in_stratum(row,stratum):
    superseding=bool(row['query'].get('superseded',[]))
    return stratum=='all' or superseding==(stratum=='superseding')


def trace_values(row):
    trace=row.get('trace') or {}
    values={k:trace.get(k) for k in TRACE_FIELDS}
    if row['unit']=='lme':
        for k in TRACE_FIELDS:
            if k!='fallback':values[k]=None
    values['current_trace_available']=None if row['unit']=='lme' else bool(trace and trace.get('latest_gold_in_candidates') is not None)
    values['strict_given_correct_projection']=row['scoring']['strict_em'] if values['correct_single_projection'] is True else None
    values['strict_given_fallback']=row['scoring']['strict_em'] if values['fallback'] is True else None
    values['old_given_fallback']=row['scoring']['old_correct'] if values['fallback'] is True else None
    return values


def stratified_outputs(rows,principal,seed):
    grouped=collections.defaultdict(list)
    for r in rows:grouped[(r['model'],r['unit'],r['arm'],r['reader_cap'])].append(r)
    metrics=[];traces=[];effects=[];stream_effects=[]
    for key,rr in sorted(grouped.items()):
        for stratum in STRATA:
            subset=[r for r in rr if in_stratum(r,stratum)]
            bystream=collections.defaultdict(list)
            for r in subset:bystream[r['stream_id']].append(r)
            header=dict(zip(('model','unit','arm','reader_cap'),key))
            header.update({'stratum':stratum,'n_streams':len(bystream),'n_responses':len(subset)})
            m=dict(header);t=dict(header)
            for field in METRICS:
                m[field+'_stream_macro_mean']=mean([mean([r['metrics'][field] for r in sr]) for sr in bystream.values()])
                m[field+'_observed_n']=sum(r['metrics'][field] is not None for r in subset)
            for field in (*TRACE_FIELDS,'current_trace_available','strict_given_correct_projection','strict_given_fallback','old_given_fallback'):
                vals=[trace_values(r)[field] for r in subset]
                t[field+'_observed_n']=sum(v is not None for v in vals)
                t[field+'_true_n']=sum(bool(v) for v in vals if v is not None)
                t[field+'_stream_macro_mean']=mean([mean([trace_values(r)[field] for r in sr]) for sr in bystream.values()])
            t['current_trace_applicability']='not_applicable_historical_or_noncurrent_lme_queries' if key[1]=='lme' else 'constructed_current_value_queries'
            metrics.append(m);traces.append(t)
    for model,unit,cap in sorted({(r['model'],r['unit'],r['reader_cap']) for r in rows}):
        for stratum in STRATA:
            armrows={a:{row_id(r):r for r in grouped.get((model,unit,a,cap),[]) if in_stratum(r,stratum)} for a in principal}
            for comparator in principal:
                if comparator=='lb-pivot':continue
                left=armrows.get('lb-pivot',{});right=armrows[comparator]
                matched=sorted(set(left)&set(right))
                perstream=collections.defaultdict(list)
                for k in matched:
                    old=left[k]['scoring']['old_correct']-right[k]['scoring']['old_correct']
                    strict=left[k]['scoring']['strict_em']-right[k]['scoring']['strict_em']
                    visible=left[k]['scoring']['strict_visible_em']-right[k]['scoring']['strict_visible_em']
                    perstream[k[0]].append([old,strict,visible,strict-old])
                names=('old_correct','strict_em','strict_visible_em','strict_minus_old_effect')
                ids=sorted(perstream)
                matrix=np.asarray([np.mean(perstream[sid],axis=0) for sid in ids],dtype=float).reshape((-1,4))
                header={'model':model,'unit':unit,'reader_cap':cap,'stratum':stratum,'contrast':'lb-pivot minus '+comparator,'n_streams':len(ids),'n_paired_responses':len(matched),'n_unmatched_pivot':len(set(left)-set(right)),'n_unmatched_comparator':len(set(right)-set(left))}
                for sid,values in zip(ids,matrix):
                    stream_effects.append({**header,'stream_id':sid,'n_paired_queries_in_stream':len(perstream[sid]),**dict(zip(names,map(float,values)))})
                eligible=len(ids)>=10
                header.update({'bootstrap_draws':10000 if eligible else 0,'bootstrap_seed':seed,'interval_status':'paired_stream_percentile_95' if eligible else 'not_computed_fewer_than_10_paired_streams'})
                samples=None
                if eligible:
                    indices=np.random.default_rng(seed).integers(0,len(ids),size=(10000,len(ids)))
                    samples=matrix[indices].mean(axis=1)
                for i,name in enumerate(names):
                    header[name+'_stream_macro_delta']=float(matrix[:,i].mean()) if len(ids) else None
                    header[name+'_ci_low']=float(np.quantile(samples[:,i],.025)) if eligible else None
                    header[name+'_ci_high']=float(np.quantile(samples[:,i],.975)) if eligible else None
                effects.append(header)
    return metrics,traces,effects,stream_effects


def summarize(run_dir,out_dir,audit_size=224,seed=20261203,archive=None):
    plan=json.loads((run_dir/'plan.json').read_text(encoding='utf-8'))
    calls=read_jsonl(run_dir/'calls.jsonl')
    answers=read_jsonl(run_dir/'answers.jsonl')
    by_call={c['call_id']:c for c in calls}
    if len(by_call)!=len(calls):
        raise ValueError('Duplicate call IDs')
    if len({r['case_key'] for r in answers})!=len(answers):
        raise ValueError('Duplicate answer case keys')
    out_dir.mkdir(parents=True,exist_ok=True)
    principal=[a for a in plan['arms'] if a not in ('gold-evidence','oracle-record')]
    excluded=collections.Counter()
    rows=[]
    for r in answers:
        if r.get('diagnostic_only') or r['arm'] not in principal:
            excluded['diagnostic_only']+=1
            continue
        if not r.get('scoring') or r.get('status','complete')!='complete':
            excluded['not_applicable_or_missing']+=1
            continue
        if r['call_id'] not in by_call or any(i not in by_call for i in r.get('judge_call_ids',[])):
            raise ValueError('Answer references an absent call')
        verify_saved_score(r,by_call[r['call_id']])
        reader=call_stats(by_call[r['call_id']])
        judges=[call_stats(by_call[i]) for i in r.get('judge_call_ids',[])]
        metrics={k:int(r['scoring'][k]) for k in ('old_correct','strict_em','strict_visible_em')}
        metrics['length_finish']=reader['length_finish']
        metrics['judge_assigned_calls']=len(judges)
        for k in COST_FIELDS:
            metrics['reader_'+k]=reader[k]
            metrics['judge_assigned_'+k]=sum_known([j[k] for j in judges])
            metrics['assigned_total_'+k]=sum_known([metrics['reader_'+k],metrics['judge_assigned_'+k]])
        rows.append({**r,'metrics':metrics,'observed_finish_reason':reader['finish_reason']})
    grouped=collections.defaultdict(list)
    for r in rows:
        grouped[(r['model'],r['unit'],r['arm'],r['reader_cap'])].append(r)
    summary=[]
    for key,rr in sorted(grouped.items()):
        streams=collections.defaultdict(list)
        for r in rr:streams[r['stream_id']].append(r)
        row=dict(zip(('model','unit','arm','reader_cap'),key))
        row.update({'n_streams':len(streams),'n_responses':len(rr),'n_queries':len({r['query_id'] for r in rr})})
        for k in METRICS:
            row[k+'_stream_macro_mean']=mean([mean([r['metrics'][k] for r in sr]) for sr in streams.values()])
            row[k+'_observed_n']=sum(r['metrics'][k] is not None for r in rr)
        row['finish_reason_counts']=json.dumps(dict(collections.Counter(r['observed_finish_reason'] or 'missing' for r in rr)),sort_keys=True)
        summary.append(row)
    paired=[]
    for model,unit,cap in sorted({(r['model'],r['unit'],r['reader_cap']) for r in rows}):
        armrows={a:{row_id(r):r for r in grouped.get((model,unit,a,cap),[])} for a in principal}
        for other in principal:
            if other=='lb-pivot':continue
            left=armrows.get('lb-pivot',{});right=armrows[other]
            matched=sorted(set(left)&set(right))
            if not matched:continue
            row={'model':model,'unit':unit,'reader_cap':cap,'contrast':'lb-pivot minus '+other,'n_paired_responses':len(matched),'n_unmatched_pivot':len(set(left)-set(right)),'n_unmatched_comparator':len(set(right)-set(left)),'n_streams':len({k[0] for k in matched})}
            for metric in METRICS:
                perstream=collections.defaultdict(list)
                for key in matched:
                    a=left[key]['metrics'][metric];b=right[key]['metrics'][metric]
                    if a is not None and b is not None:perstream[key[0]].append(a-b)
                row[metric+'_stream_macro_delta']=mean([mean(v) for v in perstream.values()])
                row[metric+'_paired_observed_n']=sum(len(v) for v in perstream.values())
            paired.append(row)
    stratified_metrics,trace_metrics,stratified_effects,stream_effects=stratified_outputs(rows,principal,seed)
    expected=set()
    source_query_verified=0
    completeness='Only observed query completeness checked; full source query inventory was not supplied.'
    if archive is not None:
        files={'p264':'cf_stratum_P264.json','p36':'cf_stratum_P36.json','synth':'synth_streams.json','lme':'lme_streams.json'}
        models=[m['name'] if isinstance(m,dict) else m for m in plan['models']]
        for unit,ids in plan['units'].items():
            path=archive/'data'/files[unit]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['source_sha256'][files[unit]],'Source hash mismatch'
            streams={s['id']:s for s in json.loads(path.read_text(encoding='utf-8'))}
            for r in rows:
                if r['unit']!=unit:continue
                source=streams[r['stream_id']]
                qi=int(r['query_id'].rsplit(':q',1)[1])
                assert all(r['query'][field]==source['queries'][qi][field] for field in ('slot','desc','gold','superseded','vocab')),'Saved query differs from source'
                source_records={str(source['id'])+':'+str(i):record for i,record in enumerate(source['stmts'])}
                if r.get('records'):
                    assert len(r['records'])==len(source_records)
                    assert all(all(record[field]==source_records[record['record_id']][field] for field in ('t','text','slot')) for record in r['records']),'Saved record differs from source'
                source_query_verified+=1
            for sid in ids:
                for qi in range(len(streams[sid]['queries'])):
                    for model in models:
                        for arm in principal:
                            for cap in plan['reader_caps']:expected.add((model,unit,sid,str(sid)+':q'+str(qi),arm,cap))
        completeness='Exact planned principal-arm inventory checked against hash-verified source data.'
    else:
        for r in rows:
            for arm in principal:
                for cap in plan['reader_caps']:expected.add((r['model'],r['unit'],r['stream_id'],r['query_id'],arm,cap))
    observed={(r['model'],r['unit'],r['stream_id'],r['query_id'],r['arm'],r['reader_cap']) for r in rows}
    missing=sorted(expected-observed)
    pool=collections.defaultdict(list)
    for r in rows:pool[(r['model'],r['unit'],r['arm'],r['reader_cap'])].append(r)
    rng=random.Random(seed)
    groups=list(sorted(pool))
    rng.shuffle(groups)
    for group in groups:rng.shuffle(pool[group])
    picked=[]
    while len(picked)<audit_size and any(pool.values()):
        for group in groups:
            if pool[group] and len(picked)<audit_size:picked.append(pool[group].pop())
    rng.shuffle(picked)
    blind=[];auditkey=[]
    for i,r in enumerate(picked,1):
        aid=f'A{i:04d}'
        response=by_call[r['call_id']]['response']
        raw=response.get('message',{}).get('content')
        if raw is None and response.get('choices'):raw=response['choices'][0]['message'].get('content')
        blind.append({'audit_id':aid,'query':r['query']['desc'],'raw_response':raw,'gold':r['query']['gold'],'gold_aliases':json.dumps(r['query'].get('gold_aliases',[r['query']['gold']]),ensure_ascii=False),'candidate_vocab':json.dumps(r['query']['vocab'],ensure_ascii=False),'human_semantic_correct':'','human_multiple_values':'','human_explicit_abstention':'','human_notes':''})
        auditkey.append({'audit_id':aid,'case_key':r['case_key'],'call_id':r['call_id'],'model':r['model'],'unit':r['unit'],'stream_id':r['stream_id'],'query_id':r['query_id'],'arm':r['arm'],'reader_cap':r['reader_cap'],'old_parsed':r['scoring']['old_parsed'],'old_correct':r['scoring']['old_correct'],'strict_em':r['scoring']['strict_em'],'strict_visible_em':r['scoring']['strict_visible_em']})
    actual={k:sum_known([call_stats(c)[k] for c in calls]) for k in COST_FIELDS}
    planned_stream_counts={unit:len(ids) for unit,ids in plan.get('units',{}).items()}
    limitation='Selected-local replication on the planned stream samples and model versions; it does not by itself validate the headline claim or replace the original population experiments. Paired stream bootstrap intervals use 10000 draws, seed '+str(seed)+', only with at least 10 matched streams in the model/unit/cap/stratum group. No independent per-query intervals or p-values.'
    payload={'report_title':'Selected-local replication report','planned_stream_counts':planned_stream_counts,'pilot_limitation':limitation,'replication_limitation':limitation,'aggregation':'Mean within stream, then equal-weight streams within each model/unit/arm/cap/stratum; units and caps are never pooled. Paired deltas first average matched query instances within stream.','bootstrap_note':'Each draw resamples whole paired streams and carries all query/permutation observations jointly. Identical indices are used for old, strict, strict-visible and strict-minus-old effects. Percentile intervals are exploratory, conditional on selected streams/model settings, and not multiplicity-adjusted.','trace_note':'Current/latest diagnostics are null with zero observed denominator for LME, whose queries can ask for historical values. Conditional reader accuracy uses only correctly projected records; fallback accuracy uses only actual fallback instances. These are descriptive conditions, not causal estimates.','source_query_rows_verified':source_query_verified,'cost_interpretation':'Assigned judge costs reuse the same calls across arms and caps; do not sum them as actual billed/runtime totals. Includes uncached logical comparisons per query, not optimized write-once amortization. Wall time includes model loading and provider prompt-prefix cache effects; not isolated cold latency.','completeness_statement':completeness,'expected_principal_rows':len(expected),'observed_principal_rows':len(rows),'missing_principal_rows':missing,'excluded_rows':dict(excluded),'actual_saved_unique_calls':len(calls),'actual_saved_call_totals':actual,'errors_logged':len(read_jsonl(run_dir/'errors.jsonl')),'summaries':summary,'paired_deltas':paired,'stratified_metrics':stratified_metrics,'trace_metrics':trace_metrics,'stratified_paired_effects':stratified_effects,'audit_sample_n':len(blind),'audit_note':'Blinded to model, arm, cap and automated scores; raw answer, query, gold and vocabulary shown. Human fields are blank. Stratified sample is descriptive; no prevalence estimate or completed human validation is implied.'}
    payload['cache_audit']={'definition_source':'https://github.com/ollama/ollama/blob/main/docs/api/usage.mdx','definition':'prompt_eval_count is total prompt input; prompt_eval_cached_count is the cached subset; prompt_eval_duration covers uncached prompt evaluation. Duration fields are nanoseconds and are converted to seconds.','calls_with_valid_cache_counts':sum(call_stats(c)['cache_count_consistent'] is True for c in calls),'calls_with_inconsistent_cache_counts':sum(call_stats(c)['cache_count_consistent'] is False for c in calls),'calls_without_comparable_cache_counts':sum(call_stats(c)['cache_count_consistent'] is None for c in calls),'subtraction_rule':'uncached_input_tokens = total input minus cached input only when both fields exist and 0 <= cached <= input. Missing or inconsistent fields produce null, not zero.','interpretation':'Provider-reported prefix-cache usage is observed. It is distinct from application verdict reuse. Provider durations and observed wall time retain residency/cache effects; subtracting load time alone does not produce a cold-run estimate.'}
    write_csv(out_dir/'paired_metrics.csv',summary)
    write_csv(out_dir/'paired_deltas.csv',paired)
    write_csv(out_dir/'stratified_metrics.csv',stratified_metrics)
    write_csv(out_dir/'stratified_trace_metrics.csv',trace_metrics)
    write_csv(out_dir/'stratified_paired_effects.csv',stratified_effects)
    write_csv(out_dir/'paired_stream_effects.csv',stream_effects)
    write_csv(out_dir/'response_audit_blind.csv',blind,['audit_id','query','raw_response','gold','gold_aliases','candidate_vocab','human_semantic_correct','human_multiple_values','human_explicit_abstention','human_notes'])
    write_csv(out_dir/'response_audit_key.csv',auditkey,['audit_id','case_key','call_id','model','unit','stream_id','query_id','arm','reader_cap','old_parsed','old_correct','strict_em','strict_visible_em'])
    (out_dir/'paired_summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    report=[payload['report_title'],str(planned_stream_counts),payload['replication_limitation'],payload['aggregation'],payload['bootstrap_note'],payload['trace_note'],payload['cost_interpretation'],completeness,f"Observed principal rows: {len(rows)}; expected inventory rows: {len(expected)}; missing: {len(missing)}.",f"Excluded rows: {dict(excluded)}. Unique logged provider calls: {len(calls)}; errors: {payload['errors_logged']}.",payload['audit_note'],'Metrics CSV contains stream-macro means and explicit observed denominators; null metadata are not treated as zero. Strict EM retains punctuation and additional explanation. Length endings use provider finish reasons; they are not proof that every answer was semantically truncated. Paired deltas are lb-pivot minus each comparator at the same model, unit and cap.']
    report.append('Cache accounting: '+json.dumps(payload['cache_audit'],ensure_ascii=False))
    for row in summary:
        report.append(f"{row['model']} / {row['unit']} / {row['arm']} / cap {row['reader_cap']}: streams={row['n_streams']}, responses={row['n_responses']}, old={row['old_correct_stream_macro_mean']:.4f}, strict={row['strict_em_stream_macro_mean']:.4f}, strict-visible={row['strict_visible_em_stream_macro_mean']:.4f}, length-finish={row['length_finish_stream_macro_mean']}.")
    (out_dir/'paired_report.txt').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=Path(__file__).parent/'local_pilot')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--audit-size',type=int,default=224)
    parser.add_argument('--seed',type=int,default=20261203)
    args=parser.parse_args()
    result=summarize(args.run_dir,args.out or args.run_dir/'summary',args.audit_size,args.seed,args.archive)
    print(json.dumps({k:result[k] for k in ('observed_principal_rows','expected_principal_rows','audit_sample_n')},indent=2))
