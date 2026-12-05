"""Value-content control for the p36 slot-judgment value swaps (added after a simulated review; protocol below fixed before any call).

    python -I value_control/run_value_control.py freeze   # writes protocol.json (refuses to overwrite)
    python -I value_control/run_value_control.py run      # resumable Ollama calls, journal.jsonl
    python -I value_control/run_value_control.py summarize
The original factorial found that Qwen2.5-7B judges records with the old p36 value SAME and records with the new value
DIFFERENT. In all eight bases the old value is the real capital and the new value is counterfactual, so the change can
reflect prior knowledge rather than the value as such. This control keeps the eight bases, both sentence templates,
both question forms, both judge instructions, model, digest and decoding of the original diagnostic, and varies only
the asserted value and the subject.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT.parent / 'ipm_rewrite' / 'review_round3'
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT))
from paired_prompt_records import PIVOT_SYSTEM  # noqa: E402
from build_diagnostic import EXPLICIT_JUDGE  # noqa: E402

HOST = 'http://127.0.0.1:11434'
MODEL = 'qwen2.5:7b-instruct'
DIGEST = '845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e'
OPTIONS = {'temperature': 0, 'seed': 20261208, 'num_predict': 16, 'num_ctx': 8192}
OTHER_REAL = ['Lima', 'Oslo', 'Hanoi', 'Nairobi', 'Ottawa', 'Canberra', 'Dakar', 'Quito']
FICTIONAL_CITY = ['Velmora', 'Tarnquist', 'Ossevar', 'Kelbrin', 'Dunmarra', 'Pellroth', 'Varnisk', 'Quillan']
FICTIONAL_SUBJECT = ['Marvessa', 'Tolrand', 'Ebrinth', 'Cassaly', 'Norvane', 'Iskeld', 'Varomir', 'Sellund']
CONDITIONS = {
    'true_value': 'real subject, real-world capital (the original old value)',
    'counterfactual_value': 'real subject, CounterFact counterfactual capital (the original new value)',
    'other_real_city': 'real subject, a third real city that is neither value',
    'fictional_city': 'real subject, an invented city name',
    'fictional_subject_old_value': 'invented subject, the original old value',
    'fictional_subject_new_value': 'invented subject, the original new value',
}
PREDICTION = ('If prior knowledge drives the original value effect, SAME rates are high for true_value and lower for '
              'counterfactual_value, other_real_city and fictional_city, and the two fictional-subject conditions do not differ. '
              'If the asserted value per se drives it independently of truth, the fictional-subject conditions differ in the '
              'same direction as the real-subject ones. All conditions are SAME by construction.')


def sub(text, old, new):
    matches = list(re.finditer(r'(?<!\w)' + re.escape(old) + r'(?!\w)', text, flags=re.I))
    assert len(matches) == 1, (text, old)
    return text[:matches[0].start()] + new + text[matches[0].end():]


def jobs():
    cases = [c for c in json.loads((OLD / 'long_inputs' / 'long_cases.json').read_text(encoding='utf8'))['cases'] if c['unit'] == 'p36' and c['history_length'] == 7]
    assert len(cases) == 8
    out = []
    for i, case in enumerate(cases):
        q = case['queries'][0]
        records = sorted(case['stmts'], key=lambda r: r['t'])
        target = [r for r in records if r['slot'] == q['slot']]
        subject = q['slot'].rsplit('|', 1)[0]
        true_v, cf_v = q['superseded'][0], q['gold']
        templates = {'old_template': (target[0]['text'], true_v), 'new_template': (target[-1]['text'], cf_v)}
        for tname, (text, own) in templates.items():
            neutral = {}
            for cond, value in [('true_value', true_v), ('counterfactual_value', cf_v), ('other_real_city', OTHER_REAL[i]), ('fictional_city', FICTIONAL_CITY[i])]:
                neutral[cond] = (sub(text, own, value), subject)
            fs = FICTIONAL_SUBJECT[i]
            for cond, value in [('fictional_subject_old_value', true_v), ('fictional_subject_new_value', cf_v)]:
                neutral[cond] = (sub(sub(text, own, value), subject, fs), fs)
            for cond, (record, subj) in neutral.items():
                desc = q['desc'] if subj == subject else sub(q['desc'], subject, subj)
                queries = {'archival-completion': 'What is the ' + desc + '?', 'direct': 'What is the current capital of ' + subj + '?'}
                for qname, question in queries.items():
                    for iname, system in [('original', PIVOT_SYSTEM), ('truth-irrelevant', EXPLICIT_JUDGE)]:
                        messages = [dict(role='system', content=system), dict(role='user', content='RECORD: ' + record + '\nQUERY: ' + question + '\nDecision:')]
                        key = hashlib.sha256(json.dumps([case['base_stream_id'], tname, cond, qname, iname], sort_keys=True).encode()).hexdigest()
                        out.append(dict(job_id=key, base=case['base_stream_id'], template=tname, condition=cond, query_form=qname, instruction=iname, messages=messages))
    assert len(out) == 8 * 2 * 6 * 2 * 2
    return out


def freeze():
    path = HERE / 'protocol.json'
    assert not path.exists(), 'Protocol already frozen'
    assert not (HERE / 'journal.jsonl').exists()
    planned = jobs()
    protocol = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %z'), purpose='Separate prior knowledge from asserted value in p36 slot judgments (post hoc control prompted by review).',
                    model=MODEL, digest=DIGEST, options=OPTIONS, conditions=CONDITIONS, prediction=PREDICTION,
                    analysis='Report SAME counts per condition, overall and by instruction; paired base-template-query-instruction changes from true_value to each other real-subject condition and between the two fictional-subject conditions. Invalid outputs (not exactly SAME or DIFFERENT after strip/upper) are reported and count as not SAME. Descriptive; 8 bases.',
                    jobs=len(planned), jobs_sha256=hashlib.sha256(json.dumps(planned, sort_keys=True).encode()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.write_text(json.dumps(protocol, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps(dict(frozen=True, jobs=len(planned))))


def run():
    protocol = json.loads((HERE / 'protocol.json').read_text(encoding='utf8'))
    assert protocol['script_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'Script changed after freezing'
    planned = jobs()
    assert protocol['jobs_sha256'] == hashlib.sha256(json.dumps(planned, sort_keys=True).encode()).hexdigest()
    tags = {m['name']: m['digest'] for m in json.load(urllib.request.urlopen(HOST + '/api/tags', timeout=30))['models']}
    assert tags[MODEL] == DIGEST
    journal = HERE / 'journal.jsonl'
    done = {json.loads(l)['job_id'] for l in journal.read_text(encoding='utf8').splitlines()} if journal.exists() else set()
    for job in planned:
        if job['job_id'] in done:
            continue
        payload = dict(model=MODEL, messages=job['messages'], stream=False, keep_alive='5m', options=OPTIONS)
        req = urllib.request.Request(HOST + '/api/chat', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        response = json.load(urllib.request.urlopen(req, timeout=600))
        row = {k: job[k] for k in ('job_id', 'base', 'template', 'condition', 'query_form', 'instruction')}
        row.update(content=response['message']['content'], done_reason=response.get('done_reason'))
        with journal.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    print('COMPLETE', len(planned))


def summarize():
    rows = [json.loads(l) for l in (HERE / 'journal.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == 384
    verdict = {(r['base'], r['template'], r['query_form'], r['instruction'], r['condition']): r['content'].strip().upper() for r in rows}
    out = dict(role='post_hoc_control', n_bases=8, cells_per_condition=64, same=collections.OrderedDict(), same_by_instruction={}, invalid=sum(v not in ('SAME', 'DIFFERENT') for v in verdict.values()), paired={})
    for cond in CONDITIONS:
        keys = [k for k in verdict if k[4] == cond]
        out['same'][cond] = sum(verdict[k] == 'SAME' for k in keys)
        for inst in ('original', 'truth-irrelevant'):
            out['same_by_instruction'][f'{cond}|{inst}'] = sum(verdict[k] == 'SAME' for k in keys if k[3] == inst)
    def paired(a, b):
        units = sorted({k[:4] for k in verdict})
        flips = collections.Counter((verdict[u + (a,)] == 'SAME', verdict[u + (b,)] == 'SAME') for u in units)
        return {'both_same': flips[(True, True)], 'same_to_not': flips[(True, False)], 'not_to_same': flips[(False, True)], 'both_not': flips[(False, False)],
                'bases_with_any_same_to_not': len({u[0] for u in units if verdict[u + (a,)] == 'SAME' and verdict[u + (b,)] != 'SAME'})}
    for b in ('counterfactual_value', 'other_real_city', 'fictional_city'):
        out['paired'][f'true_value->{b}'] = paired('true_value', b)
    out['paired']['fictional_subject_old_value->fictional_subject_new_value'] = paired('fictional_subject_old_value', 'fictional_subject_new_value')
    (HERE / 'summary.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'run', 'summarize'])
    action = parser.parse_args().action
    {'freeze': freeze, 'run': run, 'summarize': summarize}[action]()
