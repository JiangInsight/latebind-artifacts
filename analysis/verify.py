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

out = ROOT / 'generated'
out.mkdir(exist_ok=True)
with (out / 'main_comparisons.csv').open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
    writer.writeheader()
    writer.writerows(comparisons)
report = {
    'validation': 'passed',
    'main_rows': 297, 'main_cells': 33, 'main_readers': 10,
    'expanded_cells': 66, 'expanded_non_generated_cells': 55,
    'expanded_non_generated_positive_ci_cells': positive,
    'expanded_non_generated_mean_from_rounded_cells': sum(float(r['mean_accuracy_difference']) for r in non_generated)/55,
    'expanded_all_mean_from_rounded_cells': sum(float(r['mean_accuracy_difference']) for r in expanded)/66,
    'precision_note': 'Aggregate differences computed from stored rounded summaries may differ in their last digits from unrounded author analyses.',
    'expanded_ci_note': 'Interval direction is checked against author table flags. Endpoints and bootstrap recomputation are not available in this deposit.',
    'source_files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((ROOT/'data').iterdir()) if p.is_file()}
}
(out/'validation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k != 'source_files'}, indent=2))
