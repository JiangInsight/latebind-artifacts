"""Presentation only: tab_multiwoz.tex (main) and tab_multiwoz_supp.tex from analysis.json (frozen analysis output)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'tables'
NAMES = {'tfidf': 'TF-IDF', 'nomic': 'nomic', 'minilm': 'MiniLM', 'bge-m3': 'bge-m3'}
TASKS = ['A', 'B', 'C2', 'D', 'E']


def f(x):
    return 'N/A' if x is None else f'{x:.3f}'


def interval(pair):
    return f'[{pair[0]:.3f}, {pair[1]:.3f}]'


def main():
    a = json.loads((HERE / 'analysis.json').read_text(encoding='utf8'))
    OUT.mkdir(exist_ok=True)
    p = a['analyses']['primary']
    c = p['counts']
    rows = []
    for b, name in NAMES.items():
        rows.append(' & '.join([name] + [f(p['auroc'][b][t]) for t in TASKS] + [f"{p['d_minus_b'][b]['estimate']:+.3f} {interval(p['d_minus_b'][b]['interval'])}"]) + r' \\')
    counts = '; '.join(f"{t} {c[t]['positive']}/{c[t]['negative']}" for t in TASKS)
    main = [r'\begin{table}[htbp]', r'\centering\small', r'\setlength{\tabcolsep}{5pt}',
            r'\caption{MultiWOZ~2.2 replication with existing human state annotations as slot labels. AUROC of utterance similarity for the five readings; $D-B$ gives the value-controlled minus uncontrolled difference with a $95\%$ dialogue-bootstrap interval ('
            + f"{a['draws']}" + r' resamples of ' + f"{a['dialogues']}" + r' dialogues). Positive/negative pairs: ' + counts + '.}',
            r'\label{tab:multiwoz}', r'\begin{tabular}{@{}lrrrrrl@{}}', r'\toprule', r'Backend & $A$ & $B$ & C2 & $D$ & $E$ & $D-B$ [95\% interval] \\', r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (OUT / 'tab_multiwoz.tex').write_text('\n'.join(main) + '\n', encoding='utf8')
    srows = []
    for aname, block in a['analyses'].items():
        label = '(a) All pairs' if aname == 'primary' else '(b) Without restaurant-food'
        srows.append(r'\multicolumn{6}{@{}l}{\textit{' + label + r'}} \\')
        for b, name in NAMES.items():
            cells = [f"{f(block['auroc'][b][t])} {interval(block['intervals'][b][t])}" if block['auroc'][b][t] is not None else 'N/A' for t in TASKS]
            srows.append(' & '.join([name] + cells) + r' \\')
        srows.append(r'\midrule')
    srows = srows[:-1]
    sc = a['analyses'][[k for k in a['analyses'] if k != 'primary'][0]]['counts']
    supp = [r'{\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{longtable}{@{}lrrrrr@{}}',
            r'\caption{All MultiWOZ~2.2 AUROCs with $95\%$ dialogue-bootstrap intervals. The secondary analysis removes every pair involving restaurant-food (positive/negative pairs: '
            + '; '.join(f"{t} {sc[t]['positive']}/{sc[t]['negative']}" for t in TASKS) + r').}\label{tab:multiwozsupp}\\',
            r'\toprule', r'Backend & $A$ & $B$ & C2 & $D$ & $E$ \\', r'\midrule', r'\endfirsthead', r'\toprule', r'Backend & $A$ & $B$ & C2 & $D$ & $E$ \\', r'\midrule', r'\endhead',
            r'\bottomrule', r'\endlastfoot'] + srows + [r'\end{longtable}', '}']
    (OUT / 'tab_multiwoz_supp.tex').write_text('\n'.join(supp) + '\n', encoding='utf8')
    print('tables written')


if __name__ == '__main__':
    main()
