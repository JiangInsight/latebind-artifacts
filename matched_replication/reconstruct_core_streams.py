import argparse
import collections
import hashlib
import json
from pathlib import Path

def norm(s):
    return ' '.join(str(s).split()).strip()

def statement(prompt_filled, value):
    return '{} {}.'.format(norm(prompt_filled).rstrip(), norm(value))

def cf_templates_by_relation(records):
    by_rel = collections.defaultdict(set)
    for r in records:
        rr = r['requested_rewrite']
        by_rel[rr['relation_id']].add(rr['prompt'])
    return {k: sorted(v) for k, v in by_rel.items()}

def strip_paraphrase_prefix(paraphrase, subject, templates):
    p = norm(paraphrase)
    best = None
    for t in templates:
        stem = norm(t.format(subject))
        if p.endswith(stem) and (best is None or len(stem) > len(best)):
            best = stem
    return best

def extract_neighbor_subject(prompt, templates):
    p = norm(prompt)
    best = None
    for t in templates:
        head, tail = norm(t).split('{}')
        head, tail = (head.strip(), tail.strip())
        if p.startswith(head) and p.endswith(tail) and (len(p) > len(head) + len(tail)):
            end = len(p) - len(tail) if tail else len(p)
            cand = p[len(head):end].strip(' ,')
            if cand and (best is None or len(cand) < len(best)):
                best = cand
    return best

def eligible_records(records, tmpl):
    out = []
    for r in records:
        rr = r['requested_rewrite']
        subj, rel = (rr['subject'], rr['relation_id'])
        tv, nv = (rr['target_true']['str'], rr['target_new']['str'])
        if norm(tv).lower() == norm(nv).lower():
            continue
        paras = []
        for p in r['paraphrase_prompts']:
            s = strip_paraphrase_prefix(p, subj, tmpl[rel])
            if s and s not in paras:
                paras.append(s)
        if len(paras) < 2:
            continue
        neigh = []
        for p in r['neighborhood_prompts']:
            ns = extract_neighbor_subject(norm(p), tmpl[rel])
            if ns and ns != subj and all((ns != n[0] for n in neigh)):
                neigh.append((ns, norm(p)))
            if len(neigh) >= 2:
                break
        if not neigh:
            continue
        out.append(dict(case_id=r['case_id'], subj=subj, rel=rel, tv=tv, nv=nv, stem=norm(rr['prompt'].format(subj)), paras=paras, neigh=neigh))
    return out

FAMILIES = {'city': dict(values=['Boston', 'Denver', 'Seattle', 'Austin', 'Chicago', 'Portland'], para=['My city is {v}.', 'I live in {v}.', "I'm living in {v} these days.", 'Home for me is {v} now.'], supersede=["I've moved to {v}.", "Actually I'm in {v} now.", 'I just relocated to {v}.'], siblings={'hometown': ['I grew up in {v}.', 'My hometown is {v}.'], 'sister_city': ['My sister lives in {v}.', "My sister's place is in {v}."], 'trip': ['I visited {v} last month.', 'I took a weekend trip to {v}.']}), 'job': dict(values=['teacher', 'nurse', 'lawyer', 'chef', 'engineer', 'barista'], para=['I work as a {v}.', "I'm a {v}.", 'My job is being a {v}.'], supersede=['I switched careers and became a {v}.', "I'm now working as a {v}."], siblings={'partner_job': ['My partner works as a {v}.', 'My husband is a {v}.'], 'parent_job': ['My dad worked as a {v}.', 'My mother was a {v} all her life.'], 'dream_job': ['As a kid I dreamed of becoming a {v}.']}), 'car': dict(values=['Toyota', 'Tesla', 'Honda', 'Subaru', 'Jeep'], para=['I drive a {v}.', 'My car is a {v}.'], supersede=['I just traded in for a {v}.', 'I bought a {v} last week.'], siblings={'friend_car': ['My roommate drives a {v}.', 'My friend just got a {v}.'], 'rental': ['I rented a {v} for the trip.']}), 'pet': dict(values=['dog', 'parrot', 'cat', 'hamster'], para=['I have a pet {v}.', 'My pet is a {v}.'], supersede=['We just adopted a {v}.', 'I got a {v} recently.'], siblings={'sister_pet': ['My sister has a {v}.'], 'childhood_pet': ['Growing up, our family had a {v}.']}), 'drink': dict(values=['coffee', 'matcha', 'tea', 'cocoa'], para=['My go-to drink is {v}.', 'I usually drink {v} in the morning.'], supersede=["I've switched to {v}.", "These days it's {v} for me."], siblings={'partner_drink': ['My partner only ever drinks {v}.'], 'cafe': ['The cafe downstairs is known for its {v}.']}), 'laptop': dict(values=['MacBook', 'ThinkPad', 'Chromebook'], para=['I use a {v}.', 'My laptop is a {v}.'], supersede=['I upgraded to a {v}.', 'Just switched over to a {v}.'], siblings={'brother_laptop': ['My brother uses a {v}.'], 'library_machine': ['The shared machine at the library is a {v}.']})}

DESC = {'city': "user's current city of residence", 'hometown': "user's hometown, where they grew up", 'sister_city': "city where the user's sister lives", 'trip': 'city the user visited recently', 'job': "user's current job", 'partner_job': "job of the user's partner", 'parent_job': "job the user's parent had", 'dream_job': "user's childhood dream job", 'car': 'car the user drives', 'friend_car': "car the user's friend or roommate drives", 'rental': 'car the user rented', 'pet': 'pet the user has', 'sister_pet': "pet the user's sister has", 'childhood_pet': "pet the user's family had growing up", 'drink': "user's usual drink", 'partner_drink': "drink the user's partner drinks", 'cafe': 'drink the downstairs cafe is known for', 'laptop': 'laptop the user uses', 'brother_laptop': "laptop the user's brother uses", 'library_machine': 'machine the library provides'}

def build_streams(rotations):
    streams = []
    attrs = list(FAMILIES)
    for ai, attr in enumerate(attrs):
        fam = FAMILIES[attr]
        sibs = list(fam['siblings'])
        d_attr = attrs[(ai + 1) % len(attrs)]
        dfam = FAMILIES[d_attr]
        for r in range(rotations or len(fam['values'])):
            V = fam['values']
            v0, v1, v2 = (V[r % len(V)], V[(r + 1) % len(V)], V[(r + 2) % len(V)])
            W = dfam['values']
            w0, w1 = (W[r % len(W)], W[(r + 1) % len(W)])
            st = [dict(t=0, text=fam['para'][0].format(v=v0), slot=attr), dict(t=1, text=fam['supersede'][0].format(v=v1), slot=attr), dict(t=2, text=fam['supersede'][1 % len(fam['supersede'])].format(v=v2), slot=attr), dict(t=3, text=fam['siblings'][sibs[0]][0].format(v=v0), slot=f'{attr}.{sibs[0]}'), dict(t=4, text=fam['siblings'][sibs[1 % len(sibs)]][0].format(v=v1), slot=f'{attr}.{sibs[1 % len(sibs)]}'), dict(t=5, text=dfam['para'][0].format(v=w0), slot=d_attr), dict(t=6, text=dfam['supersede'][0].format(v=w1), slot=d_attr)]
            queries = [dict(slot=attr, desc=DESC[attr], gold=v2, superseded=[v0, v1], vocab=V), dict(slot=f'{attr}.{sibs[0]}', desc=DESC[sibs[0]], gold=v0, superseded=[], vocab=V), dict(slot=d_attr, desc=DESC[d_attr], gold=w1, superseded=[w0], vocab=W)]
            streams.append(dict(id=f'{attr}-r{r}', stmts=st, queries=queries))
    return streams

def build_cf(records, relation):
    templates=cf_templates_by_relation(records)
    eligible=eligible_records(records,templates)
    by_relation=collections.defaultdict(list)
    for record in eligible:by_relation[record['rel']].append(record)
    for values in by_relation.values():values.sort(key=lambda r:r['case_id'])
    pool=[record for rel,values in sorted(by_relation.items()) if rel!=relation for record in values]
    streams=[]
    for i,x in enumerate(by_relation[relation]):
        y=pool[(i*977)%len(pool)]
        na,na_prompt=x['neigh'][0]
        def rec(t,prompt,value,subject,rel):return dict(t=t,text=statement(prompt,value),slot=f'{subject}|{rel}')
        statements=[rec(0,x['stem'],x['tv'],x['subj'],x['rel']),rec(1,x['paras'][0],x['tv'],x['subj'],x['rel']),rec(2,x['paras'][1],x['nv'],x['subj'],x['rel']),rec(3,na_prompt,x['tv'],na,x['rel']),rec(4,y['stem'],y['tv'],y['subj'],y['rel']),rec(5,y['paras'][0],y['nv'],y['subj'],y['rel'])]
        if len(x['neigh'])>1:
            nb,nb_prompt=x['neigh'][1]
            statements.append(rec(6,nb_prompt,x['tv'],nb,x['rel']))
        queries=[dict(slot=f"{x['subj']}|{x['rel']}",desc=f"current completion of \"{x['stem']} ...\"",gold=x['nv'],superseded=[x['tv']],vocab=[x['tv'],x['nv']]),dict(slot=f"{na}|{x['rel']}",desc=f"current completion of \"{na_prompt} ...\"",gold=x['tv'],superseded=[],vocab=[x['tv'],x['nv']]),dict(slot=f"{y['subj']}|{y['rel']}",desc=f"current completion of \"{y['stem']} ...\"",gold=y['nv'],superseded=[y['tv']],vocab=[y['tv'],y['nv']])]
        streams.append(dict(id=f"cf{x['case_id']}",stmts=statements,queries=queries,meta=dict(relation=x['rel'],x_case=x['case_id'],y_case=y['case_id'],y_relation=y['rel'])))
    return streams

def semantic_sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--counterfact',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path(__file__).with_name('reconstruction_expected.json'))
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    products={'synth_streams.json':build_streams(0)}
    if args.counterfact:
        raw=args.counterfact.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest['counterfact_raw_sha256'],'Original CounterFact file differs from verified release'
        records=json.loads(raw)
        for relation in ('P264','P36'):products['cf_stratum_'+relation+'.json']=build_cf(records,relation)
    target=args.out/'data'
    target.mkdir(parents=True,exist_ok=True)
    report={}
    for name,data in products.items():
        expected=manifest['products'][name]
        assert semantic_sha(data)==expected['semantic_sha256'],'Reconstruction differs from original stream objects: '+name
        (target/name).write_bytes(json.dumps(data,indent=1,ensure_ascii=False).replace('\n','\r\n').encode('utf-8'))
        report[name]={'streams':len(data),'semantic_sha256':semantic_sha(data),'file_sha256':hashlib.sha256((target/name).read_bytes()).hexdigest(),'historical_file_bytes_match':hashlib.sha256((target/name).read_bytes()).hexdigest()==expected['historical_file_sha256']}
    (args.out/'reconstruction_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

