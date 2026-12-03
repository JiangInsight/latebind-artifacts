from pathlib import Path
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
import random
import re

ARMS = ['latebind-k4', 'timestamp-rag-k4', 'latest-in-top4', 'nearest1', 'timestamp-full-context', 'oracle-latest']
MODELS = {'qwen2.5:7b-instruct', 'gpt-6.2-astra'}
TEXT_FIELDS = ['component', 'relation', 'model', 'timing', 'arm']
NUMBER_FIELDS = ['history_length', 'valid_reader', 'strict', 'punctuation', 'legacy', 'candidate_latest_recall', 'accepted_latest', 'accepted_count', 'invalid_judge_count', 'binding_invalid', 'binding_fallback', 'fallback_invalid_judge', 'fallback_empty_accepted_set', 'arm_fallback', 'projection_eligible', 'projection_correct', 'selected_latest', 'read_correct_given_selected_latest_numerator']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8',newline='') as handle:
        return list(csv.DictReader(handle))


def load_scores(path):
    rows=read_csv(path)
    require(len(rows)==1152,'Expected1152 anonymous paired rows')
    for row in rows:
        require(set(row)==set(TEXT_FIELDS+NUMBER_FIELDS),'Unexpected anonymous fields')
        require(re.fullmatch(r'B[0-9]{4}',row['component']) is not None,'Invalid component code')
        require(row['relation'] in {'P159','P108'} and row['model'] in MODELS and row['timing'] in {'early','middle','late'} and row['arm'] in ARMS,'Unexpected categorical value')
        for key in NUMBER_FIELDS:
            require(re.fullmatch(r'[0-9]+',row[key]) is not None,'Noninteger anonymous measure')
            row[key]=int(row[key])
            require(row[key] in ({7,112} if key=='history_length' else set(range(5)) if key in {'accepted_count','invalid_judge_count'} else {0,1}),'Out-of-range measure')
        require(row['strict']<=row['valid_reader'] and row['punctuation']<=row['valid_reader'] and row['legacy']<=row['valid_reader'],'Invalid response scored correct')
        require(row['strict']<=row['punctuation'],'Strict/punctuation inconsistency')
        require(row['accepted_latest']<=row['candidate_latest_recall'] and row['accepted_latest']<=row['accepted_count'],'Acceptance inconsistency')
        require(row['binding_invalid']==int(row['invalid_judge_count']>0),'Invalid-judgment inconsistency')
        require(row['fallback_invalid_judge']==row['binding_invalid'],'Invalid fallback inconsistency')
        require(row['fallback_empty_accepted_set']==int(not row['binding_invalid'] and row['accepted_count']==0),'Empty fallback inconsistency')
        require(row['binding_fallback']==row['fallback_invalid_judge']+row['fallback_empty_accepted_set'],'Fallback inconsistency')
        require(row['arm_fallback']==int(row['arm']=='latebind-k4' and row['binding_fallback']),'Arm fallback inconsistency')
        require(row['projection_eligible']==int(not row['binding_fallback'] and row['accepted_latest']),'Projection eligibility inconsistency')
        require(row['projection_correct']<=row['projection_eligible'],'Projection numerator inconsistency')
        require(row['read_correct_given_selected_latest_numerator']==row['selected_latest']*row['strict'],'Conditional read numerator inconsistency')
        if row['arm'] in {'timestamp-full-context','oracle-latest'}:
            require(row['selected_latest']==1,'Full/oracle view must contain the latest record')
        if row['arm']=='timestamp-rag-k4':
            require(row['selected_latest']==row['candidate_latest_recall'],'Top-four inclusion inconsistency')
    require({r['component'] for r in rows}=={'B'+str(i).zfill(4) for i in range(1,49)},'Unexpected component inventory')
    require(len({(r['component'],r['model'],r['history_length'],r['arm']) for r in rows})==1152,'Duplicate or missing paired row')
    for component in {r['component'] for r in rows}:
        members=[r for r in rows if r['component']==component]
        require(len({(r['relation'],r['timing']) for r in members})==1,'Component strata changed across repeats')
    shared=['candidate_latest_recall','accepted_latest','accepted_count','invalid_judge_count','binding_invalid','binding_fallback','fallback_invalid_judge','fallback_empty_accepted_set','projection_eligible','projection_correct']
    groups=defaultdict(list)
    for row in rows:
        groups[(row['component'],row['model'],row['history_length'])].append(row)
    for members in groups.values():
        require(len(members)==6 and all(len({r[key] for r in members})==1 for key in shared),'Shared binding trace differs across arms')
    return rows


def quantile(values, q):
    position = (len(values) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)

def bootstrap_indices(n=24, draws=10000, seed=20261208):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(draws)]

def paired(left, right, indices=None):
    require(len(left) == len(right) and bool(left), 'Unpaired or empty observations')
    require(all(x in (0, 1) for x in left + right), 'Nonbinary observations')
    n = len(left)
    b = sum(a == 1 and z == 0 for a, z in zip(left, right))
    c = sum(a == 0 and z == 1 for a, z in zip(left, right))
    result = {'n': n, 'left_correct': sum(left), 'right_correct': sum(right), 'both_correct': sum(a == z == 1 for a, z in zip(left, right)), 'both_incorrect': sum(a == z == 0 for a, z in zip(left, right)), 'left_only': b, 'right_only': c, 'difference': (b - c) / n}
    if indices is not None:
        require(len(indices) == 10000 and all(len(row) == n and all(0 <= i < n for i in row) for row in indices), 'Bootstrap index matrix invalid')
        delta = [a - z for a, z in zip(left, right)]
        values = sorted(sum(delta[i] for i in draw) / n for draw in indices)
        discordant = b + c
        result.update({'ci95_low': quantile(values, .025), 'ci95_high': quantile(values, .975), 'mcnemar_p': min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(b, c) + 1)) / 2 ** discordant) if discordant else 1.0})
    return result

def holm(rows):
    require(len(rows) == 8, 'Primary family must contain exactly eight tests')
    ordered = sorted(rows, key=lambda r: (r['mcnemar_p'], r['model'], r['relation'], r['left'], r['right']))
    maximum = 0.0
    for i, row in enumerate(ordered):
        maximum = max(maximum, (8 - i) * row['mcnemar_p'])
        row['holm_p'] = min(1.0, maximum)
        row['holm_reject_005'] = int(row['holm_p'] <= .05)
    return rows

def aggregate(rows, timing=False):
    keys = ['relation', 'model', 'history_length', 'arm'] + (['timing'] if timing else [])
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    output = []
    numeric = [k for k in rows[0] if k not in {'component', 'relation', 'model', 'history_length', 'timing', 'arm'}]
    for group, members in sorted(grouped.items()):
        require(len(members) == (8 if timing else 24) and len({r['component'] for r in members}) == len(members), 'Incomplete analysis cell')
        sums = {k + '_sum': sum(r[k] for r in members) for k in numeric}
        n = len(members)
        output.append({**dict(zip(keys, group)), 'n': n, **sums, **{k + '_rate': sums[k + '_sum'] / n for k in ['strict', 'punctuation', 'legacy', 'valid_reader', 'candidate_latest_recall', 'accepted_latest', 'binding_invalid', 'binding_fallback', 'selected_latest']}, 'conditional_read_denominator': sums['selected_latest_sum'], 'conditional_read_strict_rate': sums['read_correct_given_selected_latest_numerator_sum'] / sums['selected_latest_sum'] if sums['selected_latest_sum'] else None, 'conditional_projection_denominator': sums['projection_eligible_sum'], 'conditional_projection_rate': sums['projection_correct_sum'] / sums['projection_eligible_sum'] if sums['projection_eligible_sum'] else None})
    return output

def contrasts(rows, protocol):
    lookup = {(r['relation'], r['model'], r['history_length'], r['arm'], r['component']): r for r in rows}
    components = {rel: sorted({r['component'] for r in rows if r['relation'] == rel}) for rel in ['P159', 'P108']}
    indices = {rel: bootstrap_indices() for rel in components}
    primary = []
    for declared in protocol['primary_contrast_family']:
        relation, model = declared['relation'], declared['model']
        left = [lookup[(relation, model, 112, declared['left'], c)]['strict'] for c in components[relation]]
        right = [lookup[(relation, model, 112, declared['right'], c)]['strict'] for c in components[relation]]
        primary.append({**declared, 'history_length': 112, 'metric': 'strict', **paired(left, right, indices[relation])})
    holm(primary)
    secondary = []
    for relation in components:
        for model in sorted({r['model'] for r in rows}):
            for length in [7, 112]:
                pairs = [('latebind-k4', arm) for arm in ARMS[1:]] + [(arm, 'oracle-latest') for arm in ARMS[1:-1]]
                for left_arm, right_arm in pairs:
                    for metric in ['strict', 'punctuation', 'legacy']:
                        left = [lookup[(relation, model, length, left_arm, c)][metric] for c in components[relation]]
                        right = [lookup[(relation, model, length, right_arm, c)][metric] for c in components[relation]]
                        secondary.append({'relation': relation, 'model': model, 'history_length': length, 'left': left_arm, 'right': right_arm, 'metric': metric, **paired(left, right)})
    return primary, secondary

def write_csv(path, rows):
    require(bool(rows), 'Empty output table')
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def compare_table(path, expected):
    actual=read_csv(path)
    require(len(actual)==len(expected),'Published table row count differs')
    for row,wanted in zip(actual,expected):
        require(set(row)==set(wanted),'Published table fields differ')
        for key,value in wanted.items():
            if value is None:
                require(row[key]=='','Zero-denominator rate must be blank')
            elif type(value) in {int,float}:
                observed=float(row[key])
                require(math.isfinite(observed) and math.isclose(observed,value,rel_tol=1e-12,abs_tol=1e-12),'Published numeric result differs')
            else:
                require(row[key]==value,'Published categorical result differs')


def reproduce(data,protocol,out):
    require(not out.exists(),'Refusing to overwrite output')
    rows=load_scores(data/'anonymous_scores.csv')
    stats=json.loads(protocol.read_text(encoding='utf-8'))
    require(hashlib.sha256(json.dumps(stats,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()=='bf702e54bd00c1be3082d3e0eeb971fe43a7b673ed678daebf31cffbc4e416ac','Statistical protocol changed')
    require(stats['seed']==20261208 and stats['bootstrap']['draws']==10000 and stats['primary_length']==112,'Frozen statistical settings changed')
    primary,secondary=contrasts(rows,stats)
    tables={'summary.csv':aggregate(rows),'timing.csv':aggregate(rows,True),'primary_contrasts.csv':primary,'secondary_descriptive_contrasts.csv':secondary}
    require([len(tables[n]) for n in tables]==[48,144,8,216],'Unexpected table dimensions')
    for name,table in tables.items():
        compare_table(data/name,table)
    out.mkdir(parents=True)
    for name,table in tables.items():
        write_csv(out/name,table)
    report={'status':'PASS_DERIVED_ARITHMETIC_REPRODUCED','anonymous_rows':1152,'cells':48,'timing_cells':144,'primary_contrasts':8,'secondary_contrasts':216,'input_sha256':hashlib.sha256((data/'anonymous_scores.csv').read_bytes()).hexdigest(),'scope':'Reproduces arithmetic from released binary outcomes and selection indicators. Does not rescore private raw answers or independently establish their semantic correctness. No model or network calls.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    p.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[1]/'protocol/validation_statistical_protocol.json')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(reproduce(a.data,a.protocol,a.out),sort_keys=True))


if __name__=='__main__':
    main()
