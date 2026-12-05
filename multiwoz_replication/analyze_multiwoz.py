"""Frozen analysis of the MultiWOZ slot-binding replication.

    python -I analyze_multiwoz.py
Tasks follow the main factorial: A same slot vs different slot; B supersession (same slot, different value) vs alias
(different slot, same value); C2 same vs different slot among shared values; D same vs different slot among different
values; E same vs different value. AUROC counts ties as one half. Intervals resample dialogues with replacement
(10000 draws, seed 20261209) and recompute every estimate on the multiplicity-weighted pairs of the drawn dialogues.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BACKENDS = ['tfidf', 'nomic', 'minilm', 'bge-m3']
DRAWS, SEED = 10000, 20261209
EXCLUDED_SECONDARY = 'restaurant-food'


def task_masks(same_slot, same_value):
    return {
        'A': (np.ones_like(same_slot, bool), same_slot),
        'B': ((same_slot & ~same_value) | (~same_slot & same_value), same_slot),
        'C2': (same_value, same_slot),
        'D': (~same_value, same_slot),
        'E': (np.ones_like(same_slot, bool), same_value),
    }


class WeightedAUC:
    """AUROC with ties = 1/2 for fixed scores and labels under varying nonnegative pair weights."""

    def __init__(self, scores, labels):
        order = np.argsort(scores, kind='mergesort')
        self.s, self.y = scores[order], labels[order].astype(bool)
        self.order = order
        _, self.group = np.unique(self.s, return_inverse=True)
        self.ngroups = self.group.max() + 1 if len(self.s) else 0

    def __call__(self, weights):
        w = weights[self.order]
        wp, wn = np.where(self.y, w, 0.0), np.where(~self.y, w, 0.0)
        P, N = wp.sum(), wn.sum()
        if P == 0 or N == 0:
            return None
        neg_by_group = np.bincount(self.group, weights=wn, minlength=self.ngroups)
        pos_by_group = np.bincount(self.group, weights=wp, minlength=self.ngroups)
        below = np.concatenate([[0.0], np.cumsum(neg_by_group)[:-1]])
        return float((pos_by_group * (below + 0.5 * neg_by_group)).sum() / (P * N))


def main():
    frozen = json.loads((HERE / 'FROZEN.json').read_text(encoding='utf8'))
    for name, digest in frozen['files_sha256'].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, f'{name} changed after freezing'
    data = json.loads((HERE / 'records.json').read_text(encoding='utf8'))
    scores = json.loads((HERE / 'scores.json').read_text(encoding='utf8'))
    pairs = data['pairs']
    assert scores['pair_ids'] == [[p['a'], p['b']] for p in pairs]
    slot = {r['record_id']: r['slot'] for r in data['records']}
    same_slot = np.array([p['same_slot'] for p in pairs])
    same_value = np.array([p['same_value'] for p in pairs])
    dialogues = sorted({p['dialogue_id'] for p in pairs})
    lookup = {d: i for i, d in enumerate(dialogues)}
    dindex = np.array([lookup[p['dialogue_id']] for p in pairs])
    involves_food = np.array([slot[p['a']] == EXCLUDED_SECONDARY or slot[p['b']] == EXCLUDED_SECONDARY for p in pairs])
    analyses = {'primary': np.ones(len(pairs), bool), f'secondary_without_{EXCLUDED_SECONDARY}': ~involves_food}
    masks = task_masks(same_slot, same_value)
    cells = {}
    for aname, keep in analyses.items():
        for backend in BACKENDS:
            s = np.asarray(scores['scores'][backend], dtype=float)
            for task, (member, label) in masks.items():
                m = member & keep
                cells[(aname, backend, task)] = (WeightedAUC(s[m], label[m]), dindex[m])
    boot = {key: np.full(DRAWS, np.nan) for key in cells}
    rng = np.random.default_rng(SEED)
    for k in range(DRAWS):
        mult = np.bincount(rng.integers(0, len(dialogues), size=len(dialogues)), minlength=len(dialogues)).astype(float)
        for key, (auc, idx) in cells.items():
            value = auc(mult[idx])
            if value is not None:
                boot[key][k] = value
    pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    result = dict(role='frozen_replication', draws=DRAWS, seed=SEED, dialogues=len(dialogues), pairs=len(pairs), analyses={})
    for aname, keep in analyses.items():
        block = dict(counts={}, auroc={}, intervals={}, d_minus_b={}, e_minus_half={})
        for task, (member, label) in masks.items():
            m = member & keep
            block['counts'][task] = dict(positive=int((label & m).sum()), negative=int((~label & m).sum()))
        for backend in BACKENDS:
            est = {task: cells[(aname, backend, task)][0](np.ones(len(cells[(aname, backend, task)][1]))) for task in masks}
            block['auroc'][backend] = est
            block['intervals'][backend] = {task: pct(boot[(aname, backend, task)]) for task in masks}
            diff = boot[(aname, backend, 'D')] - boot[(aname, backend, 'B')]
            block['d_minus_b'][backend] = dict(estimate=est['D'] - est['B'], interval=pct(diff), invalid_draws=int(np.isnan(diff).sum()))
            e = boot[(aname, backend, 'E')]
            block['e_minus_half'][backend] = dict(estimate=est['E'] - 0.5, interval=[x - 0.5 for x in pct(e)])
        result['analyses'][aname] = block
    (HERE / 'analysis.json').write_text(json.dumps(result, indent=1), encoding='utf8')
    for aname, block in result['analyses'].items():
        print(aname, block['counts'])
        for backend in BACKENDS:
            a = block['auroc'][backend]
            print(' ', backend, {t: (None if v is None else round(v, 4)) for t, v in a.items()}, 'D-B', round(block['d_minus_b'][backend]['estimate'], 4),
                  [round(x, 4) for x in block['d_minus_b'][backend]['interval']])


if __name__ == '__main__':
    main()
