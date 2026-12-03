import argparse
import collections
import csv
import hashlib
import json
import unicodedata
from pathlib import Path
import random


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def components(streams,key_function):
    parent=list(range(len(streams)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    owners={}
    for i,stream in enumerate(streams):
        for key in key_function(stream):
            if key in owners:parent[find(i)]=find(owners[key])
            else:owners[key]=i
    groups=collections.defaultdict(list)
    for i,stream in enumerate(streams):groups[find(i)].append(stream['id'])
    return sorted((sorted(v) for v in groups.values()),key=lambda x:x[0])


def source_keys(stream):
    meta=stream.get('meta',{})
    return ['cfcase:'+str(meta[k]) for k in ('x_case','y_case') if k in meta]


def slot_keys(stream):
    return ['slot:'+normalize(r['slot']) for r in stream['stmts']]


def record_keys(stream):
    return ['record:'+digest(normalize(r['text'])) for r in stream['stmts']]


def audit(archive,out,seed=20261204,per_unit=53):
    files={'p264':'cf_stratum_P264.json','p36':'cf_stratum_P36.json','synth':'synth_streams.json'}
    reports={};mapping=[];selected_all=[]
    for unit,name in files.items():
        path=archive/'data'/name
        all_streams=json.loads(path.read_text(encoding='utf-8'))
        selected=random.Random(seed).sample(sorted(all_streams,key=lambda s:str(s['id'])),min(per_unit,len(all_streams)))
        selected_all.extend([{**s,'id':unit+'::'+s['id']} for s in selected])
        case_groups=components(selected,source_keys)
        overlap_groups=components(selected,lambda s:source_keys(s)+slot_keys(s)+record_keys(s))
        record_groups=components(selected,record_keys)
        families=collections.Counter(s['id'].split('-r')[0] for s in selected) if unit=='synth' else {}
        family_groups=components(selected,lambda s:['family:'+x['slot'].split('.')[0] for x in s['stmts']]) if unit=='synth' else []
        labels={sid:'cluster_'+str(i+1).zfill(3) for i,group in enumerate(overlap_groups) for sid in group}
        for s in selected:
            mapping.append({'unit':unit,'stream_id':s['id'],'source_overlap_cluster':labels[s['id']],'primary_template_family':s['id'].split('-r')[0] if unit=='synth' else s['meta']['relation'],'source_case_ids':source_keys(s)})
        repeated_items=collections.Counter(k for s in selected for k in set(source_keys(s)))
        repeated_slots=collections.Counter(k for s in selected for k in set(slot_keys(s)))
        repeated_texts=collections.Counter(k for s in selected for k in set(record_keys(s)))
        reports[unit]={'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'available_streams':len(all_streams),'selected_streams':len(selected),'selected_stream_ids':[s['id'] for s in selected],'queries':sum(len(s['queries']) for s in selected),'superseding_queries':sum(bool(q['superseded']) for s in selected for q in s['queries']),'source_case_components':len(case_groups),'source_case_component_sizes':sorted(map(len,case_groups),reverse=True),'record_overlap_components':len(record_groups),'source_slot_record_overlap_components':len(overlap_groups),'source_slot_record_component_sizes':sorted(map(len,overlap_groups),reverse=True),'distinct_source_cases':len(repeated_items),'source_cases_in_multiple_streams':sum(n>1 for n in repeated_items.values()),'canonical_slots_in_multiple_streams':sum(n>1 for n in repeated_slots.values()),'identical_normalized_records_in_multiple_streams':sum(n>1 for n in repeated_texts.values()),'primary_template_family_counts':dict(families),'all_template_family_overlap_components':len(family_groups) if unit=='synth' else None,'ci_policy':'No population bootstrap CI: complete fixed synthetic grid with six primary families and cross-family reuse.' if unit=='synth' else 'Use shared source-case/normalized-slot/exact-record connected components as resampling blocks; preserve stream-macro estimand and condition on this relation/construction.'}
    report={'seed':seed,'per_unit_limit':per_unit,'sampling':'Each unit separately initializes random.Random(seed), samples min(limit,n) from string-ID-sorted streams.','units':reports,'cross_unit_source_slot_record_components':len(components(selected_all,lambda s:source_keys(s)+slot_keys(s)+record_keys(s))),'cluster_rule':'Within unit, link streams sharing a CounterFact x/y source-case ID, NFKC/casefold/whitespace-normalized slot identity, or normalized exact record text; take connected components. No raw text or subject names are exported.','independence_limit':'Components remove observed item reuse; they do not establish independence across common templates, relations, model calls or unknown entity aliases. CF intervals condition on a fixed relation and construction. Synth primary-family groups themselves share secondary-family templates, so a six-family bootstrap would not fully remove dependence.','mapping':mapping}
    out.mkdir(parents=True,exist_ok=True)
    (out/'source_independence_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'source_cluster_map.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(mapping[0]));w.writeheader()
        w.writerows({**r,'source_case_ids':'|'.join(r['source_case_ids'])} for r in mapping)
    print(json.dumps({u:{k:v for k,v in r.items() if k not in ('selected_stream_ids','source_case_component_sizes','source_slot_record_component_sizes')} for u,r in reports.items()},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).parent);p.add_argument('--seed',type=int,default=20261204);p.add_argument('--per-unit',type=int,default=53);a=p.parse_args();audit(a.archive,a.out,a.seed,a.per_unit)
