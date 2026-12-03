import argparse
import copy
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--archive', required=True, type=Path)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('reconstruction_expected.json'))
args = parser.parse_args()
reconstruction_manifest=json.loads(args.manifest.read_text(encoding='utf8'))
args.out.mkdir(parents=True, exist_ok=True)
seed = 20261204
files = {'p264': 'data/cf_stratum_P264.json', 'p36': 'data/cf_stratum_P36.json'}
streams = {unit: json.loads((args.archive / name).read_text(encoding='utf8')) for unit, name in files.items()}

def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def slot_key(slot):
    subject, relation = slot.rsplit('|', 1)
    return normalized(subject) + '|' + relation

def item(unit, stream, record, role):
    return dict(text=record['text'], slot=record['slot'], t=record['t'], role=role,
                source_unit=unit, source_file=files[unit], source_stream_id=stream['id'],
                source_record_t=record['t'], source_case_id=stream['meta']['x_case'],
                source_slot=record['slot'], canonical_archived_slot=slot_key(record['slot']),
                provenance_slot=unit+'::'+stream['id']+'::'+record['slot'],
                text_sha256=hashlib.sha256(record['text'].encode('utf8')).hexdigest())

rng = random.Random(seed)
eligible = {u: [s for s in ss if ('P36' if u=='p264' else 'P264') not in {r['slot'].rsplit('|',1)[1] for r in s['stmts']}] for u,ss in streams.items()}
bases = {u: rng.sample(sorted(ss, key=lambda x: x['meta']['x_case']), 8) for u, ss in eligible.items()}
cases = []
inventory = []
for unit, chosen in bases.items():
    donor_unit = 'p36' if unit == 'p264' else 'p264'
    donor_relation = 'P36' if donor_unit == 'p36' else 'P264'
    for base in chosen:
        assert len(base['stmts']) == 7
        base_relations = {s['slot'].rsplit('|', 1)[1] for s in base['stmts']}
        assert donor_relation not in base_relations, (unit, base['id'], base_relations)
        base_subjects = {normalized(s['slot'].rsplit('|', 1)[0]) for s in base['stmts']}
        base_texts = {s['text'] for s in base['stmts']}
        by_slot = defaultdict(list)
        chains = []
        for donor in streams[donor_unit]:
            primary = [s for s in donor['stmts'] if s['t'] in (0, 1, 2)]
            assert len(primary) == 3 and len({s['slot'] for s in primary}) == 1
            primary_ok = True
            for s in donor['stmts']:
                if s['slot'].rsplit('|', 1)[1] != donor_relation:
                    continue
                text = normalized(s['text'])
                subject = normalized(s['slot'].rsplit('|', 1)[0])
                if subject in base_subjects or any(b in text for b in base_subjects) or s['text'] in base_texts:
                    if s['t'] in (0, 1, 2):
                        primary_ok = False
                    continue
                by_slot[slot_key(s['slot'])].append(item(donor_unit, donor, s, 'distractor'))
            if primary_ok:
                chains.append([item(donor_unit, donor, s, 'distractor') for s in primary])
        low_pool = []
        for key in sorted(by_slot):
            options = sorted(by_slot[key], key=lambda s: (s['source_case_id'], s['source_record_t']))
            low_pool.append(copy.deepcopy(options[0]))
        local_seed = int.from_bytes(hashlib.sha256(f'{seed}|{unit}|{base["id"]}'.encode()).digest()[:8], 'big')
        local_rng = random.Random(local_seed)
        local_rng.shuffle(low_pool)
        local_rng.shuffle(chains)
        high_pool = []
        used_slots = set()
        for chain in chains:
            key = chain[0]['canonical_archived_slot']
            if key in used_slots:
                continue
            used_slots.add(key)
            high_pool.extend(copy.deepcopy(chain))
        assert len(low_pool) >= 105 and len(high_pool) >= 105, (unit, base['id'], len(low_pool), len(high_pool))
        inventory.append(dict(unit=unit, base_stream_id=base['id'], base_case_id=base['meta']['x_case'],
                              donor_unit=donor_unit, donor_relation=donor_relation,
                              available_low_unique_slots=len(low_pool), available_high_three_record_chains=len(high_pool)//3))
        for length, mode in ((7, 'baseline'), (28, 'low'), (28, 'high'), (112, 'low'), (112, 'high')):
            additions = copy.deepcopy((low_pool if mode == 'low' else high_pool)[:length-7]) if length > 7 else []
            original = [item(unit, base, s, 'base') for s in base['stmts']]
            for offset, s in enumerate(additions, start=7):
                s['t'] = offset
            history = original + additions
            counts = Counter(s['canonical_archived_slot'] for s in additions)
            repeats = len(additions)-len(counts)
            assert [s['text'] for s in original] == [s['text'] for s in base['stmts']]
            assert [s['t'] for s in original] == [s['t'] for s in base['stmts']]
            assert not {s['slot'] for s in additions} & {q['slot'] for q in base['queries']}
            assert all(s['slot'].rsplit('|', 1)[1] not in base_relations for s in additions)
            for q in base['queries']:
                before = sorted((s['t'], s['text']) for s in base['stmts'] if s['slot'] == q['slot'])
                after = sorted((s['t'], s['text']) for s in history if s['slot'] == q['slot'])
                assert before == after
            cases.append(dict(id=f'{unit}-{base["id"]}-n{length}-{mode}',unit=unit,base_stream_id=base['id'],
                              history_length=length,distractor_mode=mode,stmts=history,
                              queries=copy.deepcopy(base['queries'][:1]),meta=copy.deepcopy(base['meta']),
                              n_distractors=len(additions),n_distinct_archived_distractor_slots=len(counts),
                              repeated_archived_slot_record_fraction=repeats/len(additions) if additions else None,
                              superseding_query_fraction=1.0,
                              full_history_partition_gold_available=False,
                              query_gold_status='Preserved archival base-query gold under relation-disjoint added records; source annotations have not been newly human-validated.'))

source_hashes = {name:hashlib.sha256((args.archive/name).read_bytes()).hexdigest() for name in files.values()}
for name in ['data/synth_streams.json','experiments/datasets/make_cf_stratum.py']:
    path=args.archive/name
    if path.exists():
        source_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        assert name=='experiments/datasets/make_cf_stratum.py'
        source_hashes[name]=reconstruction_manifest['constructor_source_sha256']['make_cf_stratum.py']
for name in ['data/cf_stratum_P264.json','data/cf_stratum_P36.json','data/synth_streams.json']:
    assert source_hashes[name]==reconstruction_manifest['products'][Path(name).name]['historical_file_sha256']
assert source_hashes['experiments/datasets/make_cf_stratum.py']==reconstruction_manifest['constructor_source_sha256']['make_cf_stratum.py']
out = dict(seed=seed,status='Prepared inputs only; no model calls or result estimates',
           design='Eight seeded eligible archival base streams per unit; 7/28/112 records; appended relation-disjoint distractors',
           source_hashes=source_hashes,base_inventory=inventory,eligible_counts={u:len(v) for u,v in eligible.items()},actual_query_scope='Only unchanged primary superseding query per history; sixteen base queries recur across five conditions',
           slot_policy='slot preserves original subject|relation; provenance_slot identifies origin but must not be used to declare semantic slot inequality across streams',
           density_policy='low/high vary repeated archived-slot records, not superseding-query fraction or independently adjudicated semantic update density',
           exclusion='Synthetic first-person streams are not concatenated because stream identity does not establish different subjects.',
           cases=cases)
(args.out/'long_cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
report=dict(case_count=len(cases),query_instances=sum(len(c['queries']) for c in cases),
            original_base_streams={u:[x['id'] for x in v] for u,v in bases.items()},
            history_lengths=sorted({c['history_length'] for c in cases}),
            source_hashes=source_hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256((args.out/'long_cases.json').read_bytes()).hexdigest(),
            unchanged_text_verified=True,primary_query_unchanged=True,base_timestamps_unchanged=True,
            no_added_base_relation=True,no_full_history_semantic_partition_claim=True)
(args.out/'long_cases_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
print(json.dumps(dict(report=report,inventory=inventory),indent=2))
