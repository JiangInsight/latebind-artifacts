from pathlib import Path
import argparse,csv,json
from sensitivity_math import TASKS,ANALYSES,summarize

def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def recompute(data):
    scores=csvrows(data/'sample_scores.csv');labels=csvrows(data/'model_labels_anonymous.csv')
    thresholds=json.loads((data/'fixed_thresholds.json').read_text(encoding='utf8'))
    byid={r['sample_code']:r for r in scores}
    assert len(byid)==len(scores)==212
    assert {r['dataset'] for r in scores}=={'Extr','Hum'}
    families={(r['judge'],r['judge_family']) for r in labels if r['judge']!='original_proxy'}
    assert len(families)==2 and {f for j,f in families}=={'gpt','gemma'}
    expected_groups={('original_proxy','proxy','original',d) for d in ['Extr','Hum']}|{(j,f,o,d) for j,f in families for o in ['AB','BA'] for d in ['Extr','Hum']}
    groups={}
    for r in labels:
        group=(r['judge'],r['judge_family'],r['direction'],r['dataset'])
        key=r['sample_code'];assert key in byid and byid[key]['dataset']==r['dataset']
        assert r['valid'] in ['True','False','true','false']
        rows=groups.setdefault(group,{})
        assert key not in rows
        source=byid[key]
        rows[key]={**source,'sampling_weight':float(source['sampling_weight']),'tfidf':float(source['tfidf']),'nomic':float(source['nomic']),'valid':r['valid'].lower()=='true','labels':{k:r[k] for k in ['same_slot','same_value','ambiguous']}}
    assert set(groups)==expected_groups and len(labels)==1060
    estimates=[]
    for (judge,family,direction,dataset),group in sorted(groups.items()):
        assert len(group)==sum(r['dataset']==dataset for r in scores)
        for backend in ['tfidf','nomic']:
            for task in TASKS:
                for analysis in ANALYSES:
                    estimates.append(dict(judge=judge,judge_family=family,direction=direction,dataset=dataset,**summarize(list(group.values()),task,analysis,backend,thresholds[dataset][backend].get(task))))
    assert len(estimates)==200
    return estimates

def verify_estimates(actual,expected):
    key=lambda r:tuple(r[k] for k in ['judge','judge_family','direction','dataset','backend','task','analysis'])
    a={key(r):r for r in actual};b={key(r):r for r in expected}
    assert len(a)==len(actual)==len(b)==len(expected)==200,'All 200 estimate rows must be present and unique'
    assert a==b,'Recomputed estimates differ from reported derived estimates'

def reproduce(data,out):
    if out.exists():raise RuntimeError('Use a new output file')
    estimates=recompute(data)
    expected=json.loads((data/'label_sensitivity_summary.json').read_text(encoding='utf8'))['estimates']
    verify_estimates(estimates,expected)
    out.write_text(json.dumps(dict(status='RECOMPUTED_FROM_ANONYMOUS_DERIVED_LABELS',estimates=estimates),indent=2),encoding='utf8')
    print(json.dumps(dict(estimate_rows=len(estimates),sample_pairs=212)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data');p.add_argument('--out',type=Path,required=True);a=p.parse_args();reproduce(a.data,a.out)
