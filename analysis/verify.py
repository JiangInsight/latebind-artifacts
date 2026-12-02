from pathlib import Path
import json, csv, math, hashlib
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / 'data/evidence_results.json').read_text(encoding='utf-8'))

def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

for name, key in [('main_33_cells_all_arms.csv', 'main'),
                  ('learned_matrix_18_cells.csv', 'learned'),
                  ('calibration_repeats.csv', 'calibration'),
                  ('weighted_threshold_sensitivity.csv', 'weighted')]:
    assert read(name) == D[key], name

groups = defaultdict(dict)
for row in D['main']:
    cell = (row['unit'], row['reader'])
    assert row['arm'] not in groups[cell]
    groups[cell][row['arm']] = row
assert len(groups) == 33 and len(D['main']) == 297
assert all(len(v) == 9 for v in groups.values())
assert len({r['reader'] for r in D['main']}) == 10
assert len(D['learned']) == 18 and len(D['calibration']) == 108
assert len(D['weighted']) == 15

comparisons = []
for arm in ['lb-sim', 'write-commit', 'latebind', 'lb-notau', 'write-log',
            'lb-fullview', 'rag', 'full-context']:
    diffs = [float(v['lb-pivot']['acc']) - float(v[arm]['acc']) for v in groups.values()]
    wins = sum(x > 0 for x in diffs)
    losses = sum(x < 0 for x in diffs)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    comparisons.append(dict(archived_comparator=arm, wins=wins, losses=losses,
                            ties=33-n, mean_difference=sum(diffs)/33,
                            descriptive_two_sided_sign_p=p))

expanded = read('expanded_two_arm_66_cells.csv')
assert len(expanded) == 66 and len({(r['reader'], r['unit']) for r in expanded}) == 66
for csvrow, row in zip(expanded, D['expanded_two_arm']):
    assert (csvrow['reader'], csvrow['unit']) == (row['reader'], row['unit'])
    assert float(csvrow['mean_accuracy_difference']) == row['difference']
    assert csvrow['ci_status'] == {'positive':'above_zero','negative':'below_zero','crosses_zero':'includes_zero'}[row['interval_sign']]
    assert csvrow['ci_lower'] == csvrow['ci_upper'] == ''
non_generated = [r for r in expanded if r['unit'] != 'synth']
assert len(non_generated) == 55
positive = sum(r['ci_status'] == 'above_zero' for r in non_generated)
assert positive == 43
assert len(read('expanded_missing_raw_cells.csv')) == 23
assert D['subject']['subset_pairs'] == 830
assert sum(D['subject']['class_counts'].values()) == 830
assert len(D['rank']['results']) == 9
assert len(D['restricted_view']) == 6

calibration_audit = json.loads((ROOT/'data/calibration_objective_audit.json').read_text(encoding='utf-8'))
calibration_rows = read('calibration_objective_summary.csv')
calibration_by_key = {(r['scenario'], r['mode'], int(r['size']), r['method']):r for r in calibration_rows}
assert len(calibration_by_key) == len(calibration_rows)
expected_keys = set()
for scenario in calibration_audit['scenarios']:
    for setting in scenario['settings']:
        for method, values in setting.get('methods', {}).items():
            key = (scenario['scenario'], setting['mode'], setting['size'], method)
            expected_keys.add(key)
            row = calibration_by_key[key]
            assert int(row['degenerate']) == values['degenerate_draws']
            for metric in ('fm', 'fs', 'balanced_error', 'population_error', 'log_loss'):
                for quantile in ('median', 'q1', 'q3'):
                    assert float(row[metric+'_'+quantile]) == values[metric][quantile]
assert expected_keys == set(calibration_by_key)
assert all(metric['identical'] for r in calibration_audit['reproduction'] for metric in r['metrics'].values())
split = calibration_audit['metadata']['item_split']
assert 'calibration_ids' not in split and 'evaluation_ids' not in split
assert split['calibration_item_count'] == split['evaluation_item_count'] == 36
assert split['exact_text_overlap'] == 0

expanded_evidence = read('expanded_66_cells_evidence.csv')
assert len(expanded_evidence) == 66
table_cells = {(r['reader'], r['unit'].upper()):r for r in expanded}
recovered = 0
for row in expanded_evidence:
    cell = table_cells[(row['table_model_label'], row['unit'].upper())]
    assert float(row['table_reported_delta']) == float(cell['mean_accuracy_difference'])
    assert row['table_reported_interval_sign'] == cell['ci_status']
    if row['ci95_low'] == '':
        assert all(row[k] == '' for k in ('ci95_high', 'lb_sup_accuracy', 'rag_sup_accuracy', 'delta_sup'))
        continue
    recovered += 1
    lo, hi = float(row['ci95_low']), float(row['ci95_high'])
    sign = 'above_zero' if lo > 0 else 'below_zero' if hi < 0 else 'includes_zero'
    assert sign == row['numeric_interval_sign'] == row['table_reported_interval_sign']
    assert abs(float(row['lb_sup_accuracy']) - float(row['rag_sup_accuracy']) - float(row['delta_sup'])) < 1e-12
    assert f"{float(row['delta_sup']):.2f}" == f"{float(cell['mean_accuracy_difference']):.2f}"
assert recovered == 43

deployed = read('deployed_operation_counts.csv')
assert len(deployed) == len(D['deployed']) == 18
assert len({r['source_file'] for r in deployed}) == 18
for row, item in zip(deployed, D['deployed']):
    assert row['source_file'] == item['file']
    for column, key in [('adds', 'ADD'), ('updates', 'UPDATE'), ('deletes', 'DELETE')]:
        assert int(row[column]) == item['operations'][key]
    denominator = item['operations']['UPDATE'] + item['operations']['DELETE']
    assert denominator == item['operations_evaluated'] == int(row['operations_evaluated'])
    assert int(row['wrong']) == item['mis_targeted']
    assert item['operations']['DELETE'] == 0
    if denominator:
        assert item['rate'] == round(item['mis_targeted']/denominator, 4) == float(row['rate'])
        assert row['count_method'] == 'adjacent_store_state_changes'
    else:
        assert item['rate'] is None and row['rate'] == '' and item['mis_targeted'] == 0
        assert row['count_method'] == 'returned_write_events'
provenance = json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
assert provenance['deployed_operation_counts']['source_sha256'] == {r['source_file']:r['source_sha256'] for r in deployed}
assert provenance['source_sha256']['evidence_results.json'] == hashlib.sha256((ROOT/'data/evidence_results.json').read_bytes()).hexdigest()

out = ROOT / 'generated'
out.mkdir(exist_ok=True)
with (out / 'main_comparisons.csv').open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
    writer.writeheader()
    writer.writerows(comparisons)
report = {
    'validation': 'passed',
    'main_rows': 297, 'main_cells': 33, 'main_readers': 10,
    'deployed_runs': 18, 'deployed_zero_denominator_runs': 6,
    'deployed_all_delete_counts_zero': True,
    'expanded_cells': 66, 'expanded_non_generated_cells': 55,
    'expanded_non_generated_positive_ci_cells': positive,
    'expanded_non_generated_mean_from_rounded_cells': sum(float(r['mean_accuracy_difference']) for r in non_generated)/55,
    'expanded_all_mean_from_rounded_cells': sum(float(r['mean_accuracy_difference']) for r in expanded)/66,
    'precision_note': 'Aggregate differences computed from stored rounded summaries may differ in their last digits from unrounded author analyses.',
    'expanded_numeric_interval_cells': recovered,
    'expanded_summary_only_cells': 66-recovered,
    'derived_calibration_rows': len(calibration_rows),
    'calibration_historical_reproduction': 'passed',
    'calibration_disjoint_item_and_text_overlap': 0,
    'expanded_ci_note': 'The separate evidence CSV provides recovered bounds for 43 cells. The original author-table export and the other 23 cells retain blank endpoints; no missing-cell bootstrap is reconstructed.',
    'source_files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((ROOT/'data').iterdir()) if p.is_file()}
}
(out/'validation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
print(json.dumps({k:v for k,v in report.items() if k != 'source_files'}, indent=2))
