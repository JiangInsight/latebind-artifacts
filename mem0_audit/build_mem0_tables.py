"""Build manuscript tables for the Mem0 audit from analysis/summary.json only.

    python -I build_mem0_tables.py --summary analysis/summary.json --out tables
"""
import argparse
import json
from pathlib import Path

UNITS = ['p264', 'p36', 'synth']
VERSIONS = ['1.0.11', '2.2.1']
READERS = [('qwen2.5:1.5b-instruct', 'Q1.5'), ('gemma2:2b', 'G2'), ('qwen2.5:7b-instruct', 'Q7')]
BUDGET = {'k4': 'Top 4', 'all': 'All'}


def frac(cell):
    return f"{cell['numerator']}/{cell['denominator']}" if cell and cell['denominator'] else '--'


def num(x):
    return '--' if x is None else f'{x:.4f}'


def interval(row, key='estimate'):
    value = row.get(key)
    if value is None:
        return '--'
    if row.get('ci_low') is None:
        return f'{value:.4f}'
    return f"{value:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"


def table(caption, label, spec, header, rows, small=True):
    lines = [r'\begin{table}[htbp]', r'\centering' + (r'\small' if small else ''), r'\setlength{\tabcolsep}{4pt}', r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\begin{tabular}{' + spec + '}', r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    previous = None
    for row in rows:
        if previous is not None and row[0] != previous and row[0] != '':
            lines.append(r'\addlinespace[2pt]')
        lines.append(' & '.join(row) + r' \\')
        previous = row[0] if row[0] else previous
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines)


def longtable(caption, label, spec, header, rows):
    head = ' & '.join(header) + r' \\'
    lines = [r'\small', r'\setlength{\tabcolsep}{4pt}', r'\begin{longtable}{' + spec + '}', r'\caption{' + caption + r'}\label{' + label + r'}\\',
             r'\toprule', head, r'\midrule\endfirsthead', r'\toprule', head, r'\midrule\endhead', r'\bottomrule\endfoot']
    lines += [' & '.join(row) + r' \\' for row in rows]
    lines += [r'\end{longtable}', r'\normalsize', '']
    return '\n'.join(lines)


def index(rows, *keys):
    return {tuple(r[k] for k in keys): r for r in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    s = json.loads(args.summary.read_text(encoding='utf8'))
    w, r = s['write'], s['read']
    overlap = index(w['value_overlap'], 'version', 'unit')
    opening = index(w['slot_opening_not_added'], 'version', 'unit')
    lost = index(w['lost_updates'], 'version', 'unit')
    traces = index(r['traces'], 'version', 'unit', 'budget', 'measure')
    accuracy = index(r['strict_accuracy'], 'version', 'unit', 'budget', 'model')
    products = {}

    rows = []
    for v in VERSIONS:
        for u in UNITS:
            c = w['counts'].get(f'{v}|{u}', {})
            erased = f"{c.get('subject_erased', 0)}/{c.get('stored_memories', 0)}" if u != 'synth' else '--'
            rows.append([v if u == UNITS[0] else '', u, frac(overlap.get((v, u), {}).get('shared')), frac(overlap.get((v, u), {}).get('nonshared')),
                         frac(opening.get((v, u), {}).get('shared')), frac(opening.get((v, u), {}).get('nonshared')), frac(lost.get((v, u))), erased])
    products['tab_mem0_write.tex'] = table(
        'Write-time behavior of Mem0 on the 134 matched streams. Overwrite counts pairs of an incoming record and an existing memory last written for a different slot in which the record updates or deletes that memory, split by whether the two share a value. Absorbed counts slot-opening records that produce no added memory, split by whether a memory of another slot already holds their value. Lost counts superseding records whose call adds or updates nothing. Erased counts stored memories whose text omits the subject of their writer. Value-based counts exclude records with zero or several question-vocabulary values, so they need not match the operation counts in the text.',
        'tab:mem0write', '@{}llrrrrrr@{}', ['Version', 'Unit', 'Overwrite: shared', 'Non-shared', 'Absorbed: shared', 'Non-shared', 'Lost', 'Erased'], rows)

    rows = []
    for v in VERSIONS:
        for u in UNITS:
            for b in ['k4', 'all']:
                t = lambda m: num(traces.get((v, u, b, m), {}).get('estimate'))
                rows.append([v if (u, b) == (UNITS[0], 'k4') else '', u if b == 'k4' else '', BUDGET[b], t('target_retained'), t('target_served'), t('gold_without_stale_served')]
                            + [num(accuracy.get((v, u, b, m), {}).get('estimate')) for m, _ in READERS])
    products['tab_mem0_read.tex'] = table(
        'Read-time traces and strict accuracy of Mem0 on superseding queries, with streams weighted equally. Retained and Served indicate that a memory last written by the latest same-slot record remains in the store or reaches the served view; Gold only indicates that the served text contains the current value and no superseded value. Accuracy columns use the matched readers and presentation.',
        'tab:mem0read', '@{}lllrrrrrr@{}', ['Version', 'Unit', 'View', 'Retained', 'Served', 'Gold only'] + [name for _, name in READERS], rows)

    rows = []
    for row in s['matched']:
        if 'unmatched' in row or row['stratum'] != 'superseding':
            continue
        reader = dict(READERS)[row['model']]
        rows.append((VERSIONS.index(row['version']), UNITS.index(row['unit']), row['budget'] != 'k4', [m for m, _ in READERS].index(row['model']), row['contrast'], row['metric'],
                     [row['version'], row['unit'], BUDGET[row['budget']], reader, row['contrast'].replace('mem0_k4 minus ', 'Mem0 $-$ ').replace('mem0_all minus ', 'Mem0 $-$ ')
                      .replace('timestamp-RAGk4', 'R4').replace('timestamp-RAGfull', 'R7').replace('pivotk4', 'P4').replace('pivotfull', 'P7'), row['metric'], interval(row)]))
    rows.sort(key=lambda x: x[:6])
    products['tab_mem0_matched_supp.tex'] = longtable(
        'Paired differences between Mem0 views and matched procedures on identical superseding questions, readers, and presentation. Streams are weighted equally within each cell; intervals are 95\\% source-block bootstrap percentiles (seed 20261205, 10000 draws) and are omitted for synth, which forms one block. Strict denotes normalized exact match and parser the archived vocabulary-first scorer. These comparisons are descriptive.',
        'tab:mem0matched', '@{}lllllll@{}', ['Version', 'Unit', 'View', 'Reader', 'Contrast', 'Score', 'Difference [95\\% interval]'], [x[-1] for x in rows])

    rows = []
    for name, source in [('Overwrite', w['value_overlap']), ('Absorbed', w['slot_opening_not_added'])]:
        for row in sorted(source, key=lambda x: (VERSIONS.index(x['version']), UNITS.index(x['unit']) if x['unit'] in UNITS else 9)):
            d = row['shared_minus_nonshared']
            rows.append([name, row['version'], row['unit'], interval(row['shared']), interval(row['nonshared']),
                         interval(dict(estimate=d['difference'], ci_low=d['ci_low'], ci_high=d['ci_high']))])
    products['tab_mem0_overlap_supp.tex'] = table(
        'Shared-value and non-shared-value rates for cross-slot overwrites (prespecified) and absorbed slot-opening records (secondary, defined after the pilot), with pooled ratios and 95\\% source-block bootstrap intervals.',
        'tab:mem0overlap', '@{}lllrrr@{}', ['Outcome', 'Version', 'Unit', 'Shared', 'Non-shared', 'Difference'], rows)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in products.items():
        (args.out / name).write_text(text, encoding='utf8', newline='\n')
    print(json.dumps(sorted(products)))


if __name__ == '__main__':
    main()
