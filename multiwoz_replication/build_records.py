"""Build slot-binding pair labels from MultiWOZ 2.2 human-annotated dialogue states (no similarity scores are computed here).

    python -I build_records.py
A record is a user turn whose annotated state changes exactly one domain-slot (newly set or changed), where that
slot is not boolean, the value is not 'dontcare', and some annotated surface variant of the value occurs in the
utterance as a whole word. Slot identity is the MultiWOZ domain-slot name; value identity holds when the variant
sets of two records intersect after lowercasing. Pairs are all unordered record pairs within one dialogue.
Labels come only from the existing MultiWOZ 2.2 annotations (MIT license); no author annotation is involved.
"""
import collections
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw_download'
FILES = [f'train/dialogues_{i:03d}.json' for i in range(1, 18)] + ['dev/dialogues_001.json', 'dev/dialogues_002.json', 'test/dialogues_001.json', 'test/dialogues_002.json']
EXCLUDED_SLOTS = {'hotel-parking', 'hotel-internet'}
EXCLUDED_VALUES = {'dontcare'}


def state(turn):
    out = {}
    for frame in turn['frames']:
        for slot, values in frame['state']['slot_values'].items():
            out[slot] = tuple(sorted({v.strip().lower() for v in values if v.strip()}))
    return out


def grounded(values, utterance):
    text = utterance.lower()
    return any(re.search(r'(?<!\w)' + re.escape(v) + r'(?!\w)', text) for v in values)


def records_of(dialogue):
    previous, out = {}, []
    for index, turn in enumerate(dialogue['turns']):
        if turn['speaker'] != 'USER':
            continue
        current = state(turn)
        delta = [s for s, v in current.items() if v and previous.get(s) != v]
        previous = current
        if len(delta) != 1:
            continue
        slot = delta[0]
        values = current[slot]
        if slot in EXCLUDED_SLOTS or set(values) & EXCLUDED_VALUES or not grounded(values, turn['utterance']):
            continue
        out.append(dict(dialogue_id=dialogue['dialogue_id'], turn_index=index, slot=slot, values=list(values), text=turn['utterance']))
    return out


def main():
    hashes, records, pairs = {}, [], []
    for name in FILES:
        path = RAW / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        split = name.split('/')[0]
        for dialogue in json.loads(path.read_text(encoding='utf8')):
            recs = records_of(dialogue)
            for r in recs:
                r['split'] = split
                r['record_id'] = f"{r['dialogue_id']}#{r['turn_index']}"
            records.extend(recs)
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    a, b = recs[i], recs[j]
                    if a['text'].strip().lower() == b['text'].strip().lower():
                        continue
                    pairs.append(dict(a=a['record_id'], b=b['record_id'], dialogue_id=a['dialogue_id'],
                                      same_slot=a['slot'] == b['slot'], same_value=bool(set(a['values']) & set(b['values']))))
    counts = collections.Counter((p['same_slot'], p['same_value']) for p in pairs)
    summary = dict(source='MultiWOZ 2.2, budzianowski/multiwoz commit 5baf9a9323062705e8e34d95ee4fd71d387a97d4, train, dev and test splits',
                   files_sha256=hashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   dialogues_with_records=len({r['dialogue_id'] for r in records}), records=len(records), pairs=len(pairs),
                   pair_classes={'same_slot_diff_value': counts[(True, False)], 'same_slot_same_value': counts[(True, True)],
                                 'diff_slot_same_value': counts[(False, True)], 'diff_slot_diff_value': counts[(False, False)]},
                   dialogues_with_pairs=len({p['dialogue_id'] for p in pairs}),
                   slots=dict(collections.Counter(r['slot'] for r in records).most_common()))
    (HERE / 'records.json').write_text(json.dumps(dict(records=records, pairs=pairs), ensure_ascii=False), encoding='utf8')
    (HERE / 'records_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf8')
    print(json.dumps({k: summary[k] for k in ('dialogues_with_records', 'records', 'pairs', 'pair_classes', 'dialogues_with_pairs')}, indent=1))


if __name__ == '__main__':
    main()
