import argparse
import csv
import json
from pathlib import Path

from paired_prompt_records import digest,gold_trace,judge_verdict,reader_messages,score_response
from run_uncached_cost import validate_row


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def save_csv(path,data):
    fields=list(dict.fromkeys(k for row in data for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(data)


def costs(call):
    r=call['response']
    result={'chat_calls':1,'input_tokens':r['prompt_eval_count'],'cached_input_tokens':r['prompt_eval_cached_count'],'uncached_input_tokens':r['prompt_eval_count']-r['prompt_eval_cached_count'],'output_tokens':r['eval_count'],'request_wall_seconds':call['wall_seconds'],'unload_wait_seconds':call['unload_wait_seconds']}
    for name,field in [('load_seconds','load_duration'),('server_total_seconds','total_duration'),('prompt_eval_seconds','prompt_eval_duration'),('generation_seconds','eval_duration')]:result[name]=r[field]/1e9
    result['observed_request_plus_unload_seconds']=result['request_wall_seconds']+result['unload_wait_seconds']
    return result


def identity(model):
    return {k:model.get(k) for k in ('name','model','digest')}|{'parameter_size':model.get('details',{}).get('parameter_size'),'quantization_level':model.get('details',{}).get('quantization_level')}


def summarize(run,out):
    completion=json.loads((run/'completion.json').read_text(encoding='utf-8'))
    assert completion['status']=='complete','Uncached microbenchmark is incomplete; do not publish a partial summary'
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'));ph=digest(plan)
    assert completion['plan_sha256']==ph
    calls=rows(run/'calls.jsonl');answers=rows(run/'answers.jsonl')
    assert len(calls)==plan['expected_chat_calls']==42 and len(answers)==plan['expected_readers']==18
    by_key={r['key']:r for r in calls}
    assert len(by_key)==len(calls) and len({a['key'] for a in answers})==len(answers)
    for c in calls:validate_row(c,ph)
    result=[];query_audit=[];used=[]
    for answer in answers:
        assert answer['plan_sha256']==ph
        reader=by_key[answer['reader_call_key']];judges=[by_key[k] for k in answer['judge_call_keys']]
        assert reader['role']=='reader' and reader['arm']==answer['arm']
        assert len(judges)==(4 if answer['arm']=='pivot-k4' else 0)
        assert all(j['role']=='judge' for j in judges)
        records={r['record_id']:r for r in answer['records']}
        rank=answer['full_candidate_order'];top=rank[:4]
        assert len(rank)==len(records) and set(rank)==set(records)
        chronology=sorted(records,key=lambda rid:(records[rid]['t'],rid))
        expected_candidates=chronology if answer['arm']=='tcontext-full' else top
        assert answer['candidate_record_ids']==expected_candidates
        if answer['arm']=='pivot-k4':
            assert [j['record_id'] for j in judges]==top
            accepted=[j['record_id'] for j in judges if judge_verdict(j['response']['message']['content'])]
            selected=max(accepted,key=lambda rid:(records[rid]['t'],rid)) if accepted else top[0]
            assert answer['served_record_ids']==[selected]
        else:assert answer['served_record_ids']==expected_candidates
        served=[records[rid] for rid in answer['served_record_ids']]
        assert reader['request']['messages']==reader_messages(answer['query']['desc'],served,answer['arm']!='pivot-k4')
        assert answer['scoring']==score_response(reader['response']['message']['content'],answer['query'])
        trace=gold_trace(answer['records'],answer['candidate_record_ids'],answer['served_record_ids'],answer['query'])
        assert answer['trace']==trace and answer['latest_in_candidates']==trace['latest_gold_in_candidates']
        reader_cost=costs(reader);judge_cost={k:sum(costs(j)[k] for j in judges) for k in reader_cost};total={k:reader_cost[k]+judge_cost[k] for k in reader_cost}
        row={'model':plan['model'],'unit':answer['unit'],'base_stream_id':answer['base_stream_id'],'case_id':answer['case_id'],'history_length':answer['history_length'],'arm':answer['arm'],'n_base_queries':1,'strict_accuracy':int(answer['scoring']['strict_em']),'legacy_accuracy':int(answer['scoring']['old_correct']),'strict_visible_accuracy':int(answer['scoring']['strict_visible_em']),'latest_candidate_recall':int(trace['latest_gold_in_candidates']),'served_latest_coverage':int(trace['latest_gold_in_served']),'candidate_records':len(answer['candidate_record_ids']),'served_records':len(answer['served_record_ids']),'reader_finish_reason':reader['response'].get('done_reason')}
        for prefix,cost in [('reader',reader_cost),('judge',judge_cost),('total',total)]:row.update({prefix+'_'+k:v for k,v in cost.items()})
        result.append(row)
        query_audit.append({'case_id':answer['case_id'],'unit':answer['unit'],'base_stream_id':answer['base_stream_id'],'history_length':answer['history_length'],'arm':answer['arm'],'reader_call_key':answer['reader_call_key'],'judge_call_keys':json.dumps(answer['judge_call_keys']),'candidate_record_ids':json.dumps(answer['candidate_record_ids']),'served_record_ids':json.dumps(answer['served_record_ids']),'gold_latest_record_ids':json.dumps(trace['latest_gold_record_ids']),'strict_correct':answer['scoring']['strict_em'],'legacy_correct':answer['scoring']['old_correct'],'latest_candidate_recall':trace['latest_gold_in_candidates'],'served_latest_coverage':trace['latest_gold_in_served']})
        used.extend([answer['reader_call_key']]+answer['judge_call_keys'])
    assert len(used)==42 and len(set(used))==42 and set(used)==set(by_key)
    public_calls=[]
    for c in calls:
        public_calls.append({'call_key':c['key'],'unit':c['unit'],'case_id':c['case_id'],'base_stream_id':c['base_stream_id'],'history_length':c['history_length'],'role':c['role'],'arm':c.get('arm'),'record_id':c.get('record_id'),'model':plan['model'],'target_model_digest':c['target_model_digest'],'request_sha256':c['request_sha256'],'response_sha256':digest(c['response']),'finish_reason':c['response'].get('done_reason'),'model_absent_before_request':c['model_absent_before_request'],'resident_target_count_before_request':c['resident_target_count_before_request'],'residency_checks':len(c['residency_snapshots']),**costs(c)})
    total={k:sum(costs(c)[k] for c in calls) for k in costs(calls[0])}
    assert total['cached_input_tokens']==0
    environment=json.loads((run/'environment.json').read_text(encoding='utf-8'))
    embeds=rows(run/'embedding_calls.jsonl') if (run/'embedding_calls.jsonl').exists() else []
    embedding={'calls':len(embeds),'input_tokens':sum(r['response'].get('prompt_eval_count',0) for r in embeds),'wall_seconds':sum(r['wall_seconds'] for r in embeds),'load_seconds':sum(r['response'].get('load_duration',0)/1e9 for r in embeds),'allocation':'Shared preprocessing, outside the 42 chat calls and not allocated repeatedly to arms.'}
    metadata={'status':'complete','plan_sha256':ph,'runner_sha256':plan['runner_sha256'],'adapter_sha256':plan['adapter_sha256'],'journal_helper_sha256':plan['journal_helper_sha256'],'input_cases_sha256':plan['source_sha256'],'selected_case_sha256':plan['selected_case_sha256'],'source_archive_hashes':plan['source_archive_hashes'],'model':identity(environment['model']),'embedder':identity(environment['embedder']),'ollama':environment['ollama'],'seed':plan['seed'],'reader_cap':64,'judge_cap':8,'context_tokens':8192,'independent_base_queries':2,'query_length_variants':6,'answer_rows':18,'unique_chat_calls':42,'judge_calls':24,'all_cached_prompt_counts_zero':True,'all_model_absence_checks_pass':True,'full_reader_payload_selection_and_scoring_reconstructed':True,'single_use_call_assignment_verified':True,'actual_total_chat_cost':total,'embedding_preprocessing':embedding,'scope':'Descriptive model-reload/uncached-prompt cost microbenchmark. OS page/file caches are not controlled. Not normal warm-serving latency and not fully cold-system latency. Each unit/length/arm has one query, so no accuracy CI, pooled accuracy, or efficacy estimate is provided. Never pool these responses with matched_core/matched_long accuracy.','timing':'request_wall_seconds includes model reload; load_seconds is the provider-reported subset. unload_wait_seconds covers the unload control request and residency polling and is reported separately. Request-plus-unload is an observed lifecycle total, not an isolated inference estimate.','public_data_boundary':'Only scoring booleans, record/call IDs, usage, hashes and sanitized model metadata; no raw text, questions, gold answer strings or raw model responses.'}
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out/'uncached_by_unit_length_arm.csv',sorted(result,key=lambda r:(r['unit'],r['history_length'],r['arm'])))
    save_csv(out/'uncached_public_query_audit.csv',query_audit)
    save_csv(out/'uncached_public_call_usage.csv',public_calls)
    (out/'uncached_public_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    report=[metadata['scope'],metadata['timing'],f"Validated 42 calls and 18 readers; total input={total['input_tokens']}, cached input=0, output={total['output_tokens']}. Shared embedding preprocessing is separate."]
    for r in sorted(result,key=lambda r:(r['unit'],r['history_length'],r['arm'])):
        report.append(f"{r['unit']} / N={r['history_length']} / {r['arm']}: strict={r['strict_accuracy']}, legacy={r['legacy_accuracy']}, latest candidate recall={r['latest_candidate_recall']}, calls={r['total_chat_calls']}, input={r['total_input_tokens']}, output={r['total_output_tokens']}, request wall={r['total_request_wall_seconds']:.6f}s, load={r['total_load_seconds']:.6f}s, unload wait={r['total_unload_wait_seconds']:.6f}s.")
    (out/'uncached_report.txt').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args();r=summarize(a.run,a.out or a.run/'summary');print(json.dumps({k:r[k] for k in ['status','unique_chat_calls','answer_rows','all_cached_prompt_counts_zero']},indent=2))
