"""Post hoc stratification of the matched validation (prompted by a simulated TOIS review, 2026-12-05).

    python -I posthoc_offslot_strata.py --scores PATH/TO/gap_validation/data/anonymous_scores.csv

A base is 'hard' at a given length when latest-in-four, which serves the most recent of the four candidates, does not
select the latest target, i.e. a newer off-slot record is among the top four. Candidate rankings do not depend on the
reader, so the split is computed per model and checked for equality. Strict correct counts per stratum and arm.
Descriptive; the primary analysis (length 112, Holm over eight contrasts) is unchanged.
"""
import argparse
import csv
import json
from pathlib import Path

ARMS = ['latebind-k4', 'timestamp-rag-k4', 'latest-in-top4', 'oracle-latest', 'timestamp-full-context', 'nearest1']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('posthoc_offslot_strata.json'))
    args = parser.parse_args()
    with args.scores.open(encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1152
    table = {(r['component'], r['model'], r['history_length'], r['arm']): r for r in rows}
    relation = {r['component']: r['relation'] for r in rows}
    out = {'role': 'post_hoc_descriptive', 'definition': 'hard = latest-in-four does not select the latest target', 'cells': []}
    hard_sets = {}
    for model in sorted({r['model'] for r in rows}):
        for length in ['7', '112']:
            for rel in sorted(set(relation.values())):
                comps = sorted(c for c, rr in relation.items() if rr == rel)
                hard = [c for c in comps if table[(c, model, length, 'latest-in-top4')]['selected_latest'] == '0']
                hard_sets.setdefault((length, rel), set(hard))
                assert hard_sets[(length, rel)] == set(hard), 'hard split should not depend on the reader'
                easy = [c for c in comps if c not in hard]
                cell = {'model': model, 'history_length': int(length), 'relation': rel, 'n_hard': len(hard), 'n_easy': len(easy)}
                for name, group in [('hard', hard), ('easy', easy)]:
                    cell[name] = {arm: sum(int(table[(c, model, length, arm)]['strict']) for c in group) for arm in ARMS}
                    cell[name + '_latebind_selected_latest'] = sum(int(table[(c, model, length, 'latebind-k4')]['selected_latest']) for c in group)
                out['cells'].append(cell)
    args.out.write_text(json.dumps(out, indent=1) + '\n', encoding='utf8', newline='\n')
    for c in out['cells']:
        print(c['model'][:12], c['history_length'], c['relation'], 'hard', c['n_hard'], c['hard'], 'easy', c['easy'])


if __name__ == '__main__':
    main()
