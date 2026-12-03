import argparse
import csv
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--csv',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
with args.csv.open(encoding='utf8',newline='') as f:
    rows=list(csv.DictReader(f))
arms=['lb-pivot','rag','full-context','rag-time','full-context-time']
conditions=[(7,'baseline'),(28,'low'),(28,'high'),(112,'low'),(112,'high')]
labels={'lb-pivot':'Pivot','rag':'RAG','full-context':'Context','rag-time':'RAG+t','full-context-time':'Context+t'}
lookup={(int(r['length']),r['repetition'],r['arm']):r for r in rows}
assert len(rows)==len(lookup)==25
assert set(lookup)=={(n,m,a) for n,m in conditions for a in arms}
assert all(int(r['n_queries'])==4 for r in rows)

def latex(headers,rr,caption,label,align):
    return '\\begin{table}[H]\n\\centering\\small\n\\caption{'+caption+'}\\label{'+label+'}\n\\begin{tabular}{@{}'+align+'@{}}\n\\toprule\n'+' & '.join(headers)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(r)+r' \\' for r in rr)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'

accuracy=[]
for length,mode in conditions:
    accuracy.append([str(length),mode]+[f"{float(lookup[(length,mode,a)]['legacy_accuracy']):.2f} / {float(lookup[(length,mode,a)]['strict_accuracy']):.2f}" for a in arms])
(args.out/'tab_long_accuracy.tex').write_text(latex(['Records','Repetition']+[labels[a] for a in arms],accuracy,
    'Longer controlled-history pilot: legacy / normalized exact-match accuracy. \\mbox{Each cell uses the} same four primary superseding queries. Low/high varies archived-slot repetition among appended distractors; all queries are superseding. No confidence intervals are estimated.',
    'tab:longaccuracy','rlrrrrr'),encoding='utf8',newline='\n')
rr=[]
for length,mode in conditions:
    for arm in arms:
        r=lookup[(length,mode,arm)]
        rr.append([str(length),mode,labels[arm],f"{float(r['per_query_calls']):.0f}"]+
                  [f"{float(r['per_query_'+k]):.1f}" for k in ['input_tokens','cached_input_tokens','uncached_input_tokens','output_tokens']]+
                  [f"{float(r['per_query_'+k]):.3f}" for k in ['wall_seconds','load_seconds']])
(args.out/'tab_long_cost.tex').write_text(latex(['N','Repeat','Arm','Calls','Input','Cached','Uncached','Output','Wall s','Load s'],rr,
    'Per-query assigned costs, including pivot judgments and the arm reader. \\mbox{Input includes cached tokens}; Uncached subtracts the returned cached count. Wall time includes runtime prefix caching and model-load effects. Shared embedding preprocessing is reported separately.',
    'tab:longcost','rllrrrrrrr'),encoding='utf8',newline='\n')
print('Validated 25 condition-arm rows; generated two tables from public aggregates only.')
