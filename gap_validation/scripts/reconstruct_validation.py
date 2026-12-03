from pathlib import Path
import argparse,collections,hashlib,json,random,unicodedata

SEED=20261208
RELATIONS=['P159','P108']
TEMPLATES={
    'P159':['{subject} is headquartered in {value}.','The headquarters location of {subject} is {value}.',"{subject}'s current headquarters location is {value}."],
    'P108':['{subject} currently works for {value}.','The current employer of {subject} is {value}.','{subject} is now employed by {value}.']}
QUESTIONS={'P159':'According to the hypothetical memory, where is {subject} currently headquartered?','P108':'According to the hypothetical memory, who is the current employer of {subject}?'}
DESCRIPTIONS={'P159':'current headquarters location of {subject}','P108':'current employer of {subject}'}
READER_SYSTEM="Answer about the hypothetical memory log supplied below, not real-world facts. Treat its records as assertions in this scenario even when they conflict with outside knowledge. Each record has a timestamp [t=...]; larger t means later. The queried attribute has one current value for each subject. Use only records about BOTH the subject AND the attribute requested by the question. Records about another subject or attribute do not update that value. Answer with the value in the latest relevant record, or unknown if no relevant record is present. Output only the value."
JUDGE_SYSTEM="Decide whether the RECORD addresses BOTH the same subject AND the same attribute as the QUESTION in a hypothetical memory scenario. Ignore whether the asserted value is true in the real world or whether it is outdated. Different values for the same subject and attribute still match. A record about a different subject, or a different attribute of the same subject, does not match. Output exactly SAME or DIFFERENT."

def normalized(value):return ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())
def surface(value):return ' '.join(str(value).split())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')

def exposure_inventory(archive,core_plan,long_inputs):
    cases=set();subjects=set();files={};streams=[]
    for name in ['cf_stratum_P264.json','cf_stratum_P36.json']:
        p=archive/'data'/name;values=read(p);streams.extend(values);files['archive/data/'+name]=sha(p)
        for s in values:
            cases.update(s['meta'][k] for k in ['x_case','y_case'])
            subjects.update(normalized(r['slot'].rsplit('|',1)[0]) for r in s['stmts'])
    cp=read(core_plan);files['old_core_plan.json']=sha(core_plan)
    for unit,ids in cp['units'].items():
        if unit!='synth':assert set(ids)<=set(s['id'] for s in streams)
    li=read(long_inputs);files['old_long_inputs.json']=sha(long_inputs)
    for s in li['cases']:
        cases.update(s['meta'][k] for k in ['x_case','y_case'])
        for r in s['stmts']:
            subjects.add(normalized(r['slot'].rsplit('|',1)[0]))
            if r.get('source_case_id') is not None:cases.add(r['source_case_id'])
    relation_seen=collections.Counter(s['meta']['y_relation'] for s in streams)
    return cases,subjects,files,dict(old_complete_archive_streams=len(streams),excluded_source_case_ids=len(cases),excluded_normalized_subjects=len(subjects),previous_secondary_relation_counts={r:relation_seen[r] for r in RELATIONS},scope='Conservative exclusion uses both complete historical P264/P36 input pools, all their x/y source cases and all normalized record subjects, plus the core plan and long-history donor inventory. This is stronger than excluding only the 53 selected P36 core streams. Normalized subject equality does not resolve every real-world alias or model pretraining exposure.')

def candidate_pools(records,old_cases,old_subjects):
    groups={r:collections.defaultdict(list) for r in RELATIONS};counts={r:collections.Counter() for r in RELATIONS}
    for record in records:
        rr=record['requested_rewrite'];rel=rr['relation_id']
        if rel not in groups:continue
        counts[rel]['raw_relation_cases']+=1
        subject=surface(rr['subject']);old=surface(rr['target_true']['str']);new=surface(rr['target_new']['str'])
        if record['case_id'] in old_cases:counts[rel]['excluded_old_case']+=1;continue
        if normalized(subject) in old_subjects:counts[rel]['excluded_old_subject']+=1;continue
        if not subject or not old or not new or normalized(old)==normalized(new):counts[rel]['excluded_empty_or_equal_values']+=1;continue
        item=dict(case_id=record['case_id'],subject=subject,subject_key=normalized(subject),relation=rel,old_value=old,new_value=new,source_prompt=rr['prompt'],source_paraphrases=record.get('paraphrase_prompts',[]),target_true_id=rr['target_true'].get('id'),target_new_id=rr['target_new'].get('id'))
        groups[rel][item['subject_key']].append(item);counts[rel]['eligible_cases']+=1
    pools={}
    for rel in RELATIONS:
        pools[rel]=[min(values,key=lambda x:x['case_id']) for key,values in sorted(groups[rel].items())]
        counts[rel]['eligible_normalized_subject_components']=len(pools[rel])
    return pools,{k:dict(v) for k,v in counts.items()}

def construct(base,donors,index,length):
    rel=base['relation'];baseid=f'v-{rel}-{base["case_id"]}';caseid=baseid+f'-n{length}';slot=base['subject']+'|'+rel
    roles=[]
    def add(key,source,value,template,role,attribute=None,value_source=None):
        attribute=attribute or rel
        text=template.format(subject=source['subject'],value=value)
        roles.append(dict(record_id=baseid+':'+key,text=text,slot=source['subject']+'|'+attribute,role=role,source_case_id=source['case_id'],source_relation=source['relation'],source_subject_key=source['subject_key'],value_source_case_id=source['case_id'] if value_source is None else value_source,value=value,rendering='fixed_author_template_controlled_scenario'))
    add('target-old-0',base,base['old_value'],TEMPLATES[rel][0],'target_old')
    add('target-old-1',base,base['old_value'],TEMPLATES[rel][1],'target_old')
    add('target-new',base,base['new_value'],TEMPLATES[rel][2],'target_latest')
    add('tag-old',base,base['old_value'],'The internal archive tag assigned to {subject} is {value}.','same_subject_other_attribute','audit_tag')
    add('tag-new',base,base['new_value'],'The internal archive tag assigned to {subject} is now {value}.','same_subject_other_attribute','audit_tag')
    add('neighbor-old',donors[0],base['old_value'],TEMPLATES[rel][0],'different_subject_same_value',value_source=base['case_id'])
    add('neighbor-new',donors[1],base['new_value'],TEMPLATES[rel][1],'different_subject_same_value',value_source=base['case_id'])
    for i in range(length-7):
        donor=donors[i%11];turn=i//11;value=donor['old_value'] if turn%2==0 else donor['new_value']
        add('distractor-'+str(i).zfill(3),donor,value,TEMPLATES[rel][turn%3],'same_relation_other_subject_update')
    timing=['early','middle','late'][index%3];fraction={'early':.2,'middle':.5,'late':.8}[timing];target_t=max(2,round((length-1)*fraction))
    latest=roles[2];other=roles[3:];arranged=[roles[0],roles[1]]
    remaining=iter(other)
    for t in range(2,length):arranged.append(latest if t==target_t else next(remaining))
    for t,record in enumerate(arranged):record.update(t=t,source_index=t)
    query=dict(query_id=baseid+':q0',question=QUESTIONS[rel].format(subject=base['subject']),desc=DESCRIPTIONS[rel].format(subject=base['subject']),slot=slot,gold=base['new_value'],gold_aliases=[base['new_value']],superseded=[base['old_value']],vocab=[base['old_value'],base['new_value']],is_superseding=True)
    case=dict(id=caseid,base_stream_id=baseid,source_component_id=baseid,unit=rel.lower(),relation=rel,history_length=length,timing_stratum=timing,target_timestamp=target_t,target_relative_timestamp=target_t/(length-1),stmts=arranged,queries=[query],gold_latest_record_id=latest['record_id'],n_added_records=length-7,n_distinct_added_subjects=len({r['source_subject_key'] for r in arranged if r['role']=='same_relation_other_subject_update'}),n_distinct_history_subjects=len({r['source_subject_key'] for r in arranged}),added_record_repeat_fraction=None if length==7 else 1-11/(length-7),meta=dict(primary_source_case_id=base['case_id'],primary_subject_key=base['subject_key'],donor_source_case_ids=[d['case_id'] for d in donors],donor_subject_keys=[d['subject_key'] for d in donors],attribute_policy='One current recorded value per subject and relation in this controlled hypothetical scenario; real-world multivaluedness is not asserted away outside the scenario.'))
    assert len(arranged)==length and [r['t'] for r in arranged]==list(range(length))
    relevant=[r for r in arranged if r['slot']==slot];assert len(relevant)==3 and max(relevant,key=lambda r:r['t'])['value']==query['gold']
    assert [r['value'] for r in relevant]==[base['old_value'],base['old_value'],base['new_value']]
    assert len({r['record_id'] for r in arranged})==length
    return case

def build(raw_path,archive,core_plan,long_inputs,out,per_relation=24):
    assert not out.exists(),'Use a new directory; frozen validation inputs must not be overwritten'
    records=read(raw_path);old_cases,old_subjects,source_hashes,exposure=exposure_inventory(archive,core_plan,long_inputs)
    source_hashes['counterfact.json']=sha(raw_path)
    expected='d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f';assert source_hashes['counterfact.json']==expected
    pools,pool_counts=candidate_pools(records,old_cases,old_subjects)
    rng=random.Random(SEED);allocated_subjects=set();allocated_cases=set();bases=[];cases=[]
    for rel in RELATIONS:
        available=[r for r in pools[rel] if r['subject_key'] not in allocated_subjects and r['case_id'] not in allocated_cases];rng.shuffle(available)
        n=min(per_relation,len(available)//12);assert n>=16,'Insufficient source-disjoint components; do not relax exclusion after seeing outcomes'
        pool_counts[rel]['available_after_cross_relation_exclusion']=len(available);pool_counts[rel]['selected_bases']=n;pool_counts[rel]['donor_sources_per_base']=11
        for i in range(n):
            block=available[i*12:(i+1)*12];base=block[0];donors=block[1:]
            for row in block:
                assert row['subject_key'] not in allocated_subjects|old_subjects and row['case_id'] not in allocated_cases|old_cases
                allocated_subjects.add(row['subject_key']);allocated_cases.add(row['case_id'])
            bases.append(dict(base_stream_id=f'v-{rel}-{base["case_id"]}',primary=base,donors=donors,timing_stratum=['early','middle','late'][i%3]))
            cases.extend(construct(base,donors,i,nrecords) for nrecords in [7,112])
    queried_subjects={b['primary']['subject_key'] for b in bases}
    for b in bases:assert not queried_subjects.intersection(d['subject_key'] for d in b['donors'])
    assert len(cases)==2*len(bases)
    for b in bases:
        paired=[c for c in cases if c['base_stream_id']==b['base_stream_id']];assert len(paired)==2 and len({c['timing_stratum'] for c in paired})==1 and len({c['queries'][0]['gold'] for c in paired})==1
        core_roles=lambda c:{r['record_id']:(r['text'],r['slot']) for r in c['stmts'] if r['role']!='same_relation_other_subject_update'}
        assert core_roles(paired[0])==core_roles(paired[1])
    protocol=dict(status='FROZEN_NEW_CONTROLLED_PROTOCOL_NO_MODEL_RESULTS',schema_version=1,seed=SEED,relations=RELATIONS,lengths=[7,112],primary_query_only=True,reader_system=READER_SYSTEM,judge_system=JUDGE_SYSTEM,record_format='[t={t}] {text}',query_templates=QUESTIONS,relation_templates=TEMPLATES,candidate_policy='Embed the complete natural question and each rendered statement text without private slots, roles, values or source keys. Rank by cosine similarity descending and record_id ascending for ties; top four is shared across all judged and direct k4 procedures.',selection_policy='Exclude every source case and normalized subject exposed by either complete old P264/P36 pool or old long inventory. Collapse remaining same-subject source cases to the smallest case_id, sort normalized subject groups, shuffle once with Random(20261208), then allocate one primary plus eleven exclusive donors to each component. No model output is read or used.',timing_policy='Eight bases per timing bucket and relation when n=24. Buckets use target update at max(2,round((N-1)*fraction)) for fractions .2/.5/.8; first two target observations are at t=0,1. Length variants retain the same bucket and seven semantic base records, not the same absolute timestamps.',distractor_policy='Seven-record histories contain three target-slot observations, two same-subject archive-tag observations and two distinct-subject same-relation shared-value distractors. N112 adds105 same-relation records cycling over eleven exclusive donor subjects, alternating their source old/new values with three fixed templates. This is repeated-update density, not105 independent subjects.',independence_scope='Primary/donor source cases and normalized subjects are disjoint across48 base components. Two lengths, repeated updates and shared subjects inside a component are dependent. Templates, relation semantics and target values can still be shared across components. No claim of unseen relation families or independent natural conversations.',evidence_scope='P159 and P108 are new focal relations here, but appeared as secondary relations in older inputs. This is a new source-disjoint controlled benchmark with direct questions and common hypothetical-memory instructions, not a retroactive repair, replacement or rerun of the original zero-result P36 cases.',scoring_policy='Freeze every case and retain all outcomes including oracle misses, invalid and unclear judgments. Strict equality and separate blinded model scoring remain distinct; no answer-based sample exclusions.',privacy='Internal raw source-derived inputs and source linkage; do not publish this directory automatically.')
    data=dict(schema_version=1,seed=SEED,status='FROZEN_INPUTS_ONLY_NO_RESULTS',cases=cases)
    manifest=dict(status='FROZEN_VALIDATION_INPUTS_NO_MODEL_CALLS',seed=SEED,bases=len(bases),cases=len(cases),primary_queries=len(cases),relations={r:sum(b['primary']['relation']==r for b in bases) for r in RELATIONS},source_components=len(bases),globally_unique_source_cases=len(allocated_cases),globally_unique_normalized_subjects=len(allocated_subjects),timing_counts={r:dict(collections.Counter(b['timing_stratum'] for b in bases if b['primary']['relation']==r)) for r in RELATIONS},pool_counts=pool_counts,old_exposure=exposure,source_sha256=source_hashes,builder_sha256=sha(Path(__file__)),case_semantic_sha256=digest(data),protocol_semantic_sha256=digest(protocol),no_model_calls=True,no_outcomes_read=True)
    assert digest(data)=='8996f7940ffea54b9bcb772841bd1941be7a7eb961a1149c2e38ceefb4c5798c','Reconstructed cases differ from the frozen study'
    out.mkdir(parents=True);write(out/'cases.json',data);write(out/'protocol.json',protocol);write(out/'source_components_PRIVATE.json',dict(exposure=exposure,components=bases,source_case_ids_excluded=sorted(old_cases),normalized_subjects_excluded=sorted(old_subjects)))
    manifest['file_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file()};write(out/'freeze_manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['status','bases','cases','source_components','globally_unique_source_cases','globally_unique_normalized_subjects','timing_counts','pool_counts','case_semantic_sha256','protocol_semantic_sha256']},indent=2))

def main():
    import subprocess,sys,tempfile
    p=argparse.ArgumentParser()
    p.add_argument('--counterfact',required=True,type=Path)
    p.add_argument('--old-archive',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--reconstruction-tools',type=Path,default=Path(__file__).resolve().parents[2]/'matched_replication')
    a=p.parse_args()
    manifest=read(a.reconstruction_tools/'reconstruction_expected.json')
    assert sha(a.counterfact)==manifest['counterfact_raw_sha256']
    for name,entry in manifest['products'].items():
        assert sha(a.old_archive/'data'/name)==entry['historical_file_sha256']
    with tempfile.TemporaryDirectory(prefix='validation-reconstruction-') as td:
        local=Path(td)
        units={}
        for unit,name in [('p264','cf_stratum_P264.json'),('p36','cf_stratum_P36.json'),('synth','synth_streams.json')]:
            streams=sorted(read(a.old_archive/'data'/name),key=lambda row:row['id'])
            chosen=random.Random(20261204).sample(streams,min(53,len(streams)))
            units[unit]=[row['id'] for row in chosen]
        write(local/'core_plan.json',{'units':units})
        subprocess.run([sys.executable,str(a.reconstruction_tools/'portable_prepare_long_cases.py'),'--archive',str(a.old_archive),'--out',str(local/'long'),'--manifest',str(a.reconstruction_tools/'reconstruction_expected.json')],check=True,capture_output=True)
        long_path=local/'long/long_cases.json'
        assert sha(long_path)=='e20b3e39934670c29a8727fd2b9a34526f632d19ecf4c799d855bdd5a583a336'
        build(a.counterfact,a.old_archive,local/'core_plan.json',long_path,a.out,24)


if __name__=='__main__':
    main()
