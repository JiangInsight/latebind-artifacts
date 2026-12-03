from pathlib import Path
import csv,json,collections

R=Path(__file__).resolve().parent
def read(name):
    return list(csv.DictReader((R/name).open(encoding='utf-8-sig')))

metrics=read('fresh_stratified_metrics.csv')
effects=read('fresh_stratified_paired_effects.csv')
traces=read('fresh_stratified_trace_metrics.csv')
models=['qwen2.5:1.5b-instruct','gemma2:2b']
labels={'qwen2.5:1.5b-instruct':'Q1.5','gemma2:2b':'G2'}
def metric(model,unit,cap,arm,stratum='superseding'):
    return next(r for r in metrics if (r['model'],r['unit'],r['reader_cap'],r['arm'],r['stratum'])==(model,unit,str(cap),arm,stratum))
def effect(model,unit,cap,arm,stratum='superseding'):
    return next(r for r in effects if (r['model'],r['unit'],r['reader_cap'],r['contrast'],r['stratum'])==(model,unit,str(cap),'lb-pivot minus '+arm,stratum))
def fmt(x):return f'{float(x):.4f}' if x!='' else 'N/A'
def table(name,caption,label,header,rows,align,main=False):
    text=(r'\begin{table}[pos=htbp]' if main else r'\begin{table}[H]')+'\n'+r'\centering\small'+'\n'+r'\setlength{\tabcolsep}{4pt}'+'\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\begin{tabular}{@{}'+align+r'@{}}'+'\n'+r'\toprule'+'\n'+' & '.join(header)+r' \\'+'\n'+r'\midrule'+'\n'+'\n'.join(' & '.join(r)+r' \\' for r in rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'+r'\end{table}'+'\n'
    (R/name).write_text(text,encoding='utf-8')

rows=[]
for m in models:
    for u in ['p264','p36','synth']:
        v=[metric(m,u,16,a)['strict_em_stream_macro_mean'] for a in ['lb-pivot','rag','rag-time','full-context-time']]
        e=effect(m,u,16,'rag-time')
        rows.append([u,labels[m]]+[fmt(x) for x in v]+[fmt(e['strict_em_stream_macro_delta'])+' ['+fmt(e['strict_em_ci_low'])+', '+fmt(e['strict_em_ci_high'])+']'])
table('tab_fresh_main.tex',r'Fresh paired replication: strict exact-match accuracy on superseding queries with a 16-token reader limit. \mbox{Each cell uses 12} streams and 24 queries. T-RAG and T-Context include explicit timestamps and their shared interpretation instruction. The final column is Pivot minus T-RAG with a 95\% paired stream-bootstrap interval; \mbox{these are new local-model results, separate from the archived experiments.}', 'tab:fresh',['Unit','Reader','Pivot','RAG','T-RAG','T-Context',r'Difference [95\% interval]'],rows,'llrrrrl',True)

rows=[]
for m in models:
    for u in ['p264','p36','synth','lme']:
        st='all' if u=='lme' else 'superseding'
        for cap in [16,64]:
            vals=[]
            for arm in ['lb-pivot','rag','rag-time','full-context-time']:
                v=metric(m,u,cap,arm,st)
                vals.append(fmt(v['old_correct_stream_macro_mean'])+'/'+fmt(v['strict_em_stream_macro_mean']))
            rows.append([labels[m],u,str(cap)]+vals)
table('tab_fresh_scoring.tex',r'Fresh replication under two reader limits. Each entry is original-parser accuracy / strict exact-match accuracy. Controlled units use superseding queries; lme uses all benchmark questions, including historical questions. Both limits reuse the same streams, \mbox{judgments, and served records in each model--unit cell.}','tab:freshscores',['Reader','Unit','Limit','Pivot','RAG','T-RAG','T-Context'],rows,'llrllll')

rows=[]
for m in models:
    for u in ['p264','p36','synth']:
        t=next(r for r in traces if (r['model'],r['unit'],r['reader_cap'],r['arm'],r['stratum'])==(m,u,'16','lb-pivot','superseding'))
        keys=['latest_accepted','newer_offslot_displacement','fallback','correct_single_projection','strict_given_correct_projection','strict_given_fallback']
        vals=[t[k+'_true_n']+'/'+t[k+'_observed_n'] if int(t[k+'_observed_n']) else 'N/A' for k in keys]
        rows.append([labels[m],u]+vals)
table('tab_fresh_trace.tex',r'Fresh query-pivot trace counts on superseding queries at the 16-token limit. \mbox{Accepted counts acceptance of} the latest gold record. Displaced counts its displacement by a newer accepted off-slot record despite accepting the gold record. \mbox{Projected counts correct single-record} projection; Reader|projected and Reader|fallback count strict matches conditional on the named event. \mbox{Entries are numerator/denominator; N/A} means no conditioning events occurred. \mbox{These event rates do not form a mutually exclusive partition.}','tab:freshtrace',['Reader','Unit','Accepted','Displaced','Fallback','Projected','Reader|projected','Reader|fallback'],rows,'llllllll')
print('Generated fresh accuracy, scoring-sensitivity and trace tables')
