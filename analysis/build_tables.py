from pathlib import Path
import json,collections,csv
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'generated'
R.mkdir(exist_ok=True)
D=json.loads((ROOT/'data/evidence_results.json').read_text(encoding='utf-8'))
def write(name,text): (R/name).write_text(text,encoding='utf-8')
def f(x): return f'{float(x):.4f}'
def table(headers,rows,caption,label,align=None):
    align=align or 'l'+'r'*(len(headers)-1)
    return ('\\begin{table}[H]\n\\centering\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n'
      '\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}'+align+'@{}}\n\\toprule\n'+
      ' & '.join(headers)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(x)+r' \\' for x in rows)+
      '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
short={'extracted':'Extr','lme':'Hum','parachain':'Gen'}
lr=[]
for x in D['learned']:
    lr.append(['Cosine' if x['features']=='sim' else 'Pair',short[x['source']]+r'$\to$'+short[x['target']],f(x['auroc']),f(x['fm']),f(x['fs'])])
write('tab_learned_ipm.tex',table(['Features','Source/target','AUROC',r'$f_m$',r'$f_s$'],lr,
    'Complete learned-rule audit. Diagonal entries are training fits; off-diagonal entries evaluate cross-construction transfer. Hum denotes the human-turn LongMemEval pair set, not the downstream lme unit. Pair features are $[|a-b|,a\\odot b]$.','tab:learned','llrrr'))
g=collections.defaultdict(list)
for x in D['weighted']:g[x['unit'],x['lambda']].append(x)
wr=[]
for (unit,weight),xs in g.items():
    x=xs[0];wr.append([unit,weight,', '.join(f"{float(y['theta']):.2f}" for y in xs),f(x['fm']),f(x['fs']),f(x['acc'])])
write('tab_weighted_ipm.tex',table(['Unit',r'$\lambda$',r'Minimizing $\theta$',r'$f_m$',r'$f_s$','Accuracy'],wr,
    'Weighted structural-loss sensitivity for DeepSeek-chat on the existing threshold grid. All tied minimizers are shown. At weights 5 and 10, a minimizing setting attains grid-best accuracy in each unit; this does not imply low error on both structural metrics.','tab:weighted','lrlrrr'))

view=D['restricted_view']
write('tab_view_ipm.tex',table(['Unit','Reader','Full',r'$k=4$',r'$k=2$',r'$k=1$','RAG'],view,
    'Restricted candidate-view probe: superseding-query accuracy. DS is DeepSeek-chat and Q-pl is Qwen-plus. This is a separate paired run. Full and four-candidate views require 7 and 4 uncached query-record judgments, or 1.75 and 1.00 calls amortized over four permutations.','tab:view','llrrrrr'))

def longtable(headers,rows,caption,label,align):
    h=' & '.join(headers)+r' \\'+'\n'
    return (r'\small'+'\n'+r'\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{longtable}{@{}'+align+r'@{}}'+'\n'+
    r'\caption{'+caption+r'}\label{'+label+r'}\\'+'\n'+r'\toprule'+'\n'+h+r'\midrule\endfirsthead'+'\n'+
    r'\toprule'+'\n'+h+r'\midrule\endhead'+'\n'+r'\bottomrule\endfoot'+'\n'+
    '\n'.join(' & '.join(x)+r' \\' for x in rows)+'\n'+r'\end{longtable}\normalsize'+'\n')
modelshort={'deepseek-chat':'DS','qwen-plus':'Q-pl','qwen-max':'Q-mx','gemma2:2b':'G2','llama3.2:3b':'L3.2','llama3:latest':'L3','qwen2.5:1.5b-instruct':'Q1.5','qwen2.5:3b-instruct':'Q3','qwen2.5:7b-instruct':'Q7','yi:6b':'Yi6'}
groups=collections.defaultdict(dict)
for x in D['main']:groups[x['unit'],x['reader']][x['arm']]=x
arms=['lb-pivot','latebind','lb-sim','lb-notau','lb-fullview','write-commit','write-log','rag','full-context']
ar=[]; sr=[]
for (unit,reader),v in groups.items():
    ar.append([unit,modelshort[reader]]+[f(v[a]['acc']) for a in arms])
    for arm,tag in [('write-commit','WC'),('write-log','WL')]:
        x=v[arm];sr.append([unit,modelshort[reader],tag]+[f(x[c]) for c in ['fm','fs','arr','vsens']]+[f(x['evict']) if x['evict'] else '0 (S)'])
write('tab_accuracy_supp.tex',longtable(['Unit','Reader','Pivot','Pair','Sim','No-time','Group','WC','WL','RAG','Context'],ar,
    'All 33 main-run cells and nine-arm accuracies. Pair corresponds to the archived arm named latebind; Pivot is the proposed query-pivot rule. WC and WL denote write-commit and write-log. The unit-reader inventory is unbalanced.','tab:sacc','ll'+'r'*9))
write('tab_structural_supp.tex',longtable(['Unit','Reader','Arm',r'$f_m$',r'$f_s$','Arrival','View','Eviction'],sr,
    'Write-time structural results for every main-run cell. (S) denotes a structural zero from retaining all observations. The query-pivot arm has no persistent partition, so partition errors and arrival signatures are inapplicable; its view sensitivity is zero throughout and physical eviction is structurally zero.','tab:sstruct','lllrrrrr'))
rr=[]
for x in D['rank']['results']:
    b,a=x['reader_b_minus_a'];name={'deepseekchat':'DS','qwenmax':'Q-mx','qwenplus':'Q-pl'}
    lo,hi=x['bonferroni_9_contrasts_percentile_interval']
    rr.append([x['unit'],str(x['m']),name[b]+' minus '+name[a],f(x['gain_a']),f(x['gain_b']),f(x['difference']),f'[{lo:.4f}, {hi:.4f}]'])
write('tab_rank_supp.tex',longtable(['Unit',r'$m$','B minus A','Gain A','Gain B','Contrast','Adjusted interval'],rr,
    'All nine paired reader contrasts in the judge-free rank run. Gains are relative to same-run RAG. Intervals use 20000 joint stream resamples and Bonferroni-adjusted percentile endpoints for nine contrasts; nominal family-wise coverage is 95 percent, conditional on the displayed cutoffs. Seed: 20261126.','tab:srank','lrlrrrr'))
cr=[]
for x in D['calibration']:
    if (x['features'],x['source'],x['target'])!=('sim','extracted','lme'):continue
    infeasible=x['infeasible']=='True'
    def v(k):return '--' if infeasible else f"{float(x[k+'_median']):.4f} [{float(x[k+'_q1']):.4f}, {float(x[k+'_q3']):.4f}]"
    cr.append(['Uniform' if x['mode']=='random' else 'Balanced',x['size'],v('fm'),v('fs'),'Infeasible' if infeasible else x['degenerate_draws']+'/10'])
write('tab_calibration_supp.tex',longtable(['Sampling','Size',r'$f_m$: median [Q1,Q3]',r'$f_s$: median [Q1,Q3]','Degenerate'],cr,
    'Repeated cosine-only Extr-to-Hum calibration. Ten draws per feasible setting, seed 20260821. Degenerate draws lack one class. Balanced size 256 is infeasible because Hum has only 74 positive pairs. Quartiles are not confidence intervals; the sum of marginal medians is not the median summed loss.','tab:scalib','lrlll'))
dr=[]
for x in D['deployed']:
    file=x['file']; unit=next(z for z in ['lme','p264','synth'] if '_'+z+'_' in file); reader='DS' if 'deepseekchat' in file else 'Q-pl'
    configuration='Mem0' if 'mem0' in file else ('LangMem default' if '_fd_' in file else 'LangMem custom')
    ops=x['operations']
    dr.append([configuration,unit,reader,str(ops['ADD']),str(ops['UPDATE']),str(ops['DELETE']),str(x['mis_targeted']),'N/A' if x['rate'] is None else f(x['rate'])])
deploy_headers=['Configuration','Unit','Reader','Adds','Updates','Deletes','Wrong','Rate']
deploy_note='N/A denotes no evaluated UPDATE/DELETE events.'
deploy_main=table(deploy_headers,dr,'Observed operations and target errors in deployed memory layers.','tab:deploymain','lllrrrrr').replace(r'\begin{table}[H]',r'\begin{table}[pos=htbp]')
write('tab_deployed_main.tex',deploy_main)
write('tab_deployed_supp.tex',longtable(deploy_headers,dr,'Observed operations and target errors in deployed memory layers. '+deploy_note,'tab:sdeploy','lllrrrrr'))


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'axes.titlesize':13,'legend.fontsize':11,'xtick.labelsize':10,'ytick.labelsize':10})
fig,axes=plt.subplots(1,3,figsize=(7.2,3.1),sharey=True)
for ax,unit in zip(axes,['lme','p264','synth']):
    xs=[x for x in D['thresholds'] if x['unit']==unit];t=[float(x['theta']) for x in xs]
    for key,lab,fmt,col in [('fm',r'$f_m$ false merge','o-','#0072B2'),('fs',r'$f_s$ false split','s-','#D55E00'),('acc','Answer accuracy','^--','#333333')]:
        ax.plot(t,[float(x[key]) for x in xs],fmt,label=lab,color=col,markersize=5)
    ax.axhline(D['threshold_pivot'][unit],color='#009E73',linestyle='-.',label='Query pivot')
    st=min(xs,key=lambda x:float(x['fm'])+float(x['fs']));ac=max(xs,key=lambda x:float(x['acc']))
    ax.axvline(float(st['theta']),color='#7A5195',linestyle=':');ax.axvline(float(ac['theta']),color='#7A5195',linestyle='--')
    ax.set(title=unit,xlabel=r'Threshold $\theta$',ylim=(-.03,1.06),xticks=t);ax.set_xticklabels([f'{a:.2f}' for a in t],rotation=45);ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Rate');fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='upper center',frameon=False)
fig.tight_layout(rect=(0,0,1,.80));fig.savefig(R/'fig_theta.pdf',bbox_inches='tight');plt.close(fig)
print('Generated audit tables and threshold plot from evidence_results.json')
