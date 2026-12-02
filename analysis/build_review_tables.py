import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=ROOT / 'generated')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def render(headers, rows, caption, label, align):
    head = ' & '.join(headers) + r' \\' + '\n'
    return ('\\begin{longtable}{@{}' + align + '@{}}\n'
            + '\\caption{' + caption + '}\\label{' + label + r'}\\' + '\n'
            + '\\toprule\n' + head + '\\midrule\\endfirsthead\n'
            + '\\toprule\n' + head + '\\midrule\\endhead\n'
            + '\\bottomrule\\endfoot\n'
            + '\n'.join(' & '.join(row) + r' \\' for row in rows)
            + '\n\\end{longtable}\n')

data = read('calibration_objective_summary.csv')
scenario_names = {'historical_pair_remainder': 'Pair remainder',
                  'source_without_lme_item_disjoint_calibration': 'Item-disjoint'}
method_names = {'unweighted': 'Balanced', 'prior_corrected': 'Prior-corrected',
                'importance_weighted': 'Weighted'}
selected = [r for r in data if r['scenario'] in scenario_names and r['mode'] == 'balanced' and r['size'] == '64']
assert len(selected) == 6
assert len({(r['scenario'], r['method']) for r in selected}) == 6
rows = []
for r in selected:
    values = [f"{float(r[k+'_median']):.4f} [{float(r[k+'_q1']):.4f}, {float(r[k+'_q3']):.4f}]" for k in ('fm', 'fs')]
    rows.append([scenario_names[r['scenario']], method_names[r['method']], *values])
(args.out / 'tab_calibration_objectives.tex').write_text(render(
    ['Evaluation', 'Fit', r'$f_m$: median [Q1,Q3]', r'$f_s$: median [Q1,Q3]'], rows,
    'Cosine Extr-to-Hum intercept objectives with 64 balanced calibration pairs and ten draws. Quartiles describe calibration-draw variation. Pair-remainder and item-disjoint rows use different source and evaluation populations.',
    'tab:calibrationobjectives', 'llll'), encoding='utf8', newline='\n')

expanded = read('expanded_66_cells_evidence.csv')
old = {(r['reader'], r['unit'].upper()): r for r in read('expanded_two_arm_66_cells.csv')}
assert len(expanded) == 66
numeric = []
missing = []
for r in expanded:
    key = (r['table_model_label'], r['unit'].upper())
    assert key in old
    assert float(r['table_reported_delta']) == float(old[key]['mean_accuracy_difference'])
    assert r['table_reported_interval_sign'] == old[key]['ci_status']
    if r['ci95_low'] == '':
        assert all(r[k] == '' for k in ('ci95_high', 'lb_sup_accuracy', 'rag_sup_accuracy', 'delta_sup'))
        missing.append(r)
        continue
    lower, upper = float(r['ci95_low']), float(r['ci95_high'])
    difference = float(r['delta_sup'])
    assert abs(float(r['lb_sup_accuracy']) - float(r['rag_sup_accuracy']) - difference) < 1e-12
    assert f'{difference:.2f}' == f"{float(r['table_reported_delta']):.2f}"
    status = 'above_zero' if lower > 0 else 'below_zero' if upper < 0 else 'includes_zero'
    assert status == r['numeric_interval_sign'] == r['table_reported_interval_sign']
    numeric.append(r)
assert len(numeric) == 43 and len(missing) == 23
rows = [[r['table_model_label'], r['unit'], r['n_streams'],
         f"{float(r['lb_sup_accuracy']):.4f}", f"{float(r['rag_sup_accuracy']):.4f}",
         f"{float(r['delta_sup']):.4f}", f"[{float(r['ci95_low']):.4f}, {float(r['ci95_high']):.4f}]"] for r in numeric]
(args.out / 'tab_expanded_numeric_bounds.tex').write_text(render(
    ['Reader', 'Unit', 'Streams', 'Pivot', 'RAG', r'$\Delta$', r'95\% interval'], rows,
    'Recovered expanded-study superseding-query accuracies and paired bootstrap intervals. The 43 recovered cells retain numerical bounds; the other 23 author-reported cells are not imputed. Bootstrap resampling uses streams within each cell.',
    'tab:expandednumeric', 'llrrrrl'), encoding='utf8', newline='\n')
report = dict(calibration_rows=len(selected), expanded_numeric_cells=len(numeric),
              expanded_summary_only_cells=len(missing),
              source='Deposited numerical summaries; no raw records, model calls, or bootstrap rerun are required.')
(args.out / 'review_tables_validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8', newline='\n')
print(json.dumps(report, indent=2))
