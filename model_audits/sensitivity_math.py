import math
from collections import Counter,defaultdict

TASKS=('A','B','C2','D','E')
ANALYSES=('all_explicit','unambiguous')

def validate_arrays(scores,labels,weights):
    if not (len(scores)==len(labels)==len(weights)):
        raise ValueError('Mismatched metric arrays')
    if any(x not in (0,1) for x in labels):
        raise ValueError('Nonbinary metric label')
    if any(not math.isfinite(float(s)) for s in scores):
        raise ValueError('Nonfinite score')
    if any(not math.isfinite(float(w)) or w<=0 for w in weights):
        raise ValueError('Invalid weight')

def weighted_auc(scores,labels,weights):
    validate_arrays(scores,labels,weights)
    positive=sum(w for y,w in zip(labels,weights) if y==1)
    negative=sum(w for y,w in zip(labels,weights) if y==0)
    if positive==0 or negative==0:
        return None
    groups=defaultdict(lambda:[0.0,0.0])
    for s,y,w in zip(scores,labels,weights):
        groups[float(s)][int(y)]+=float(w)
    cumulative=0.0
    numerator=0.0
    for score in sorted(groups):
        n,p=groups[score]
        numerator+=p*(cumulative+0.5*n)
        cumulative+=n
    return numerator/(positive*negative)

def fixed_errors(scores,labels,weights,threshold):
    validate_arrays(scores,labels,weights)
    if not math.isfinite(float(threshold)):
        raise ValueError('Invalid fixed threshold')
    p=sum(w for y,w in zip(labels,weights) if y==1)
    n=sum(w for y,w in zip(labels,weights) if y==0)
    fm=sum(w for s,y,w in zip(scores,labels,weights) if y==0 and s>=threshold)
    fs=sum(w for s,y,w in zip(scores,labels,weights) if y==1 and s<threshold)
    return {'false_merge_rate':fm/n if n else None,'false_split_rate':fs/p if p else None,'negative_weight':n,'positive_weight':p}

def task_label(task,slot,value):
    if task=='A':
        return int(slot=='yes')
    if task=='E':
        return int(value=='yes')
    if task=='B':
        return 1 if slot=='yes' and value=='no' else 0 if slot=='no' and value=='yes' else None
    if task=='C2':
        return int(slot=='yes') if value=='yes' else None
    if task=='D':
        return int(slot=='yes') if value=='no' else None
    raise ValueError('Unknown task')

def classify(task,analysis,valid,labels):
    if task not in TASKS or analysis not in ANALYSES:
        raise ValueError('Unknown task or eligibility analysis')
    if not valid:
        return 'invalid',None
    required=('same_slot',) if task=='A' else ('same_value',) if task=='E' else ('same_slot','same_value')
    if any(labels.get(f) not in ('yes','no') for f in required):
        return 'required_label_unclear',None
    if analysis=='unambiguous' and labels.get('ambiguous')!='no':
        return 'ambiguity_'+str(labels.get('ambiguous','missing')),None
    label=task_label(task,labels.get('same_slot'),labels.get('same_value'))
    return ('retained',label) if label is not None else ('outside_task',None)

def summarize(rows,task,analysis,backend,threshold=None):
    states=Counter()
    mass=Counter()
    strata=defaultdict(lambda:{'counts':Counter(),'weighted_mass':Counter()})
    ambiguous=Counter()
    kept=[]
    for r in rows:
        w=float(r['sampling_weight'])
        if not math.isfinite(w) or w<=0:
            raise ValueError('Invalid design weight')
        status,label=classify(task,analysis,r['valid'],r['labels'])
        states[status]+=1;mass[status]+=w
        strata[r['proxy_class']]['counts'][status]+=1
        strata[r['proxy_class']]['weighted_mass'][status]+=w
        ambiguous[r['labels'].get('ambiguous','missing') if r['valid'] else 'invalid']+=1
        if status=='retained':
            kept.append((float(r[backend]),label,w))
    scores,labels,weights=map(list,zip(*kept)) if kept else ([],[],[])
    validate_arrays(scores,labels,weights)
    p=sum(w for y,w in zip(labels,weights) if y==1)
    n=sum(w for y,w in zip(labels,weights) if y==0)
    total=sum(mass.values())
    result={'task':task,'analysis':analysis,'backend':backend,'sample_n':len(rows),'retained_n':len(kept),'positive_n':sum(labels),'negative_n':len(labels)-sum(labels),'positive_weight':p,'negative_weight':n,'weighted_auc':weighted_auc(scores,labels,weights),'auc_na_reason':None if p and n else 'no_retained_pairs' if not kept else 'missing_positive_or_negative_class','coverage':{'sample_counts':dict(states),'weighted_mass':dict(mass),'total_weight':total,'retained_weight_fraction':mass['retained']/total if total else None,'by_proxy_class':dict(strata),'ambiguity_sample_counts':dict(ambiguous)},'fixed_threshold':threshold}
    if threshold is not None:
        result.update(fixed_errors(scores,labels,weights,threshold))
    return result
