"""Post hoc breakdown (prompted by review, after the frozen analysis): does the B inversion need a shared attribute name?

    python -I posthoc_attribute_breakdown.py
Different-slot pairs are split by whether the two domain-slots share the attribute name after the domain prefix
(e.g. hotel-area vs restaurant-area) or not (e.g. hotel-stars vs train-bookpeople). B is recomputed with all
supersession positives against each alias subset, and D against each different-value negative subset. Intervals use the
frozen dialogue bootstrap (10000 draws, seed 20261209). Descriptive; not part of the frozen hypotheses.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_multiwoz import BACKENDS, WeightedAUC, DRAWS, SEED  # noqa: E402


def main():
    data = json.loads((HERE / 'records.json').read_text(encoding='utf8'))
    scores = json.loads((HERE / 'scores.json').read_text(encoding='utf8'))
    pairs = data['pairs']
    assert scores['pair_ids'] == [[p['a'], p['b']] for p in pairs]
    slot = {r['record_id']: r['slot'] for r in data['records']}
    same_slot = np.array([p['same_slot'] for p in pairs])
    same_value = np.array([p['same_value'] for p in pairs])
    same_attr = np.array([slot[p['a']].split('-', 1)[1] == slot[p['b']].split('-', 1)[1] for p in pairs])
    dialogues = sorted({p['dialogue_id'] for p in pairs})
    lookup = {d: i for i, d in enumerate(dialogues)}
    dindex = np.array([lookup[p['dialogue_id']] for p in pairs])
    supersession = same_slot & ~same_value
    subsets = {
        'B_alias_same_attribute': (supersession | (~same_slot & same_value & same_attr)),
        'B_alias_different_attribute': (supersession | (~same_slot & same_value & ~same_attr)),
        'D_negatives_same_attribute': (supersession | (~same_slot & ~same_value & same_attr)),
        'D_negatives_different_attribute': (supersession | (~same_slot & ~same_value & ~same_attr)),
    }
    cells = {}
    for name, member in subsets.items():
        for backend in BACKENDS:
            s = np.asarray(scores['scores'][backend], dtype=float)
            cells[(name, backend)] = (WeightedAUC(s[member], same_slot[member]), dindex[member])
    boot = {k: np.full(DRAWS, np.nan) for k in cells}
    rng = np.random.default_rng(SEED)
    for k in range(DRAWS):
        mult = np.bincount(rng.integers(0, len(dialogues), size=len(dialogues)), minlength=len(dialogues)).astype(float)
        for key, (auc, idx) in cells.items():
            v = auc(mult[idx])
            if v is not None:
                boot[key][k] = v
    out = dict(role='post_hoc_descriptive', draws=DRAWS, seed=SEED, counts={}, auroc={})
    for name, member in subsets.items():
        out['counts'][name] = dict(positive=int((member & same_slot).sum()), negative=int((member & ~same_slot).sum()))
        out['auroc'][name] = {}
        for backend in BACKENDS:
            auc, idx = cells[(name, backend)]
            out['auroc'][name][backend] = dict(estimate=auc(np.ones(len(idx))), interval=[float(np.nanpercentile(boot[(name, backend)], 2.5)), float(np.nanpercentile(boot[(name, backend)], 97.5))])
    (HERE / 'posthoc_attribute_breakdown.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print(json.dumps(out['counts']))
    for name in subsets:
        print(name, {b: (round(v['estimate'], 3), [round(x, 3) for x in v['interval']]) for b, v in out['auroc'][name].items()})


if __name__ == '__main__':
    main()
