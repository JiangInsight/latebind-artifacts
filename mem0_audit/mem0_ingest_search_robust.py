"""Robustness copy of the phase-1 runner: identical ingestion and retrieval, with the Mem0 internal model chosen on the command line.
The frozen main runner is unchanged; robust mode is bound to ROBUSTNESS_FROZEN.json instead of FROZEN_PROTOCOL.json.

Phase 1 of the Mem0 slot-binding audit: chronological ingestion and retrieval.

Run once per Mem0 version inside its own virtual environment, for example
    venv_1.0.11/Scripts/python.exe -I mem0_ingest_search.py --version 1.0.11 --out runs/mem0_1.0.11
The script never calls a reader. Every Mem0-internal Ollama request and response,
every add() event, the final store and every search result are journaled per stream.
A completed stream receipt is immutable; a rerun skips it and verifies its plan binding.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

os.environ['MEM0_TELEMETRY'] = 'False'
os.environ.pop('OPENAI_API_KEY', None)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import paired_prompt_records as ppr  # noqa: E402

SOURCE = ROOT.parent / 'ipm_rewrite' / 'review_round3'
DATA = {'p264': 'cf_stratum_P264.json', 'p36': 'cf_stratum_P36.json', 'synth': 'synth_streams.json'}
HOST = 'http://127.0.0.1:11434'
MEM0_LLM = 'llama3.1:latest'  # replaced from --mem0-llm in main()
EMBEDDER = 'nomic-embed-text'
BUDGETS = {'k4': 4, 'all': 100}
ADAPTER_SHA256 = '0683e3a4fbd88d7bed42810250812493de17bfd53c3e4931e068f8728a582a8a'
PILOT_TOY = {
    'id': 'pilot-toy-phone',
    'stmts': [
        {'t': 0, 'text': 'I carry an iPhone.', 'slot': 'phone'},
        {'t': 1, 'text': 'I switched to a Pixel.', 'slot': 'phone'},
        {'t': 2, 'text': 'My sister carries an iPhone.', 'slot': 'phone.sister_phone'},
        {'t': 3, 'text': 'My office is in Leeds.', 'slot': 'office'},
        {'t': 4, 'text': 'Now my phone is a Galaxy.', 'slot': 'phone'},
        {'t': 5, 'text': 'The demo unit at work is a Pixel.', 'slot': 'phone.work_demo'},
        {'t': 6, 'text': 'My office moved to York.', 'slot': 'office'},
    ],
    'queries': [
        {'slot': 'phone', 'desc': "phone the user currently carries", 'gold': 'Galaxy', 'superseded': ['iPhone', 'Pixel'], 'vocab': ['iPhone', 'Pixel', 'Galaxy']},
        {'slot': 'office', 'desc': "user's current office location", 'gold': 'York', 'superseded': ['Leeds'], 'vocab': ['Leeds', 'York']},
        {'slot': 'phone.sister_phone', 'desc': "phone the user's sister carries", 'gold': 'iPhone', 'superseded': [], 'vocab': ['iPhone', 'Pixel', 'Galaxy']},
    ],
}


def packages():
    found = {}
    for name in ['mem0ai', 'qdrant-client', 'ollama', 'fastembed', 'spacy', 'en_core_web_sm']:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def plain(value):
    """Convert Ollama/pydantic response objects into JSON-serializable data."""
    if hasattr(value, 'model_dump'):
        return plain(value.model_dump())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class LogCapture(logging.Handler):
    """Collects Mem0 warnings and errors (for example rejected update actions) for the current add() call."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.rows = []

    def emit(self, record):
        self.rows.append(dict(logger=record.name, level=record.levelname, message=record.getMessage()[:4000]))

    def take(self):
        rows, self.rows = self.rows, []
        return rows


class CallLog:
    """Observation-only wrapper around the Ollama client used inside Mem0."""

    def __init__(self):
        self.rows = []

    def install(self):
        import ollama
        log = self
        original_chat = ollama.Client.chat
        original_embed = getattr(ollama.Client, 'embed', None)
        original_embeddings = getattr(ollama.Client, 'embeddings', None)

        def chat(client, *args, **kwargs):
            began = time.perf_counter()
            try:
                response = original_chat(client, *args, **kwargs)
            except Exception as error:
                log.rows.append(dict(kind='chat_error', request=plain(dict(args=args, kwargs=kwargs)), error=f'{type(error).__name__}: {error}', wall_seconds=time.perf_counter() - began))
                raise
            log.rows.append(dict(kind='chat', request=plain(dict(args=args, kwargs=kwargs)), response=plain(response), wall_seconds=time.perf_counter() - began))
            return response

        def wrap_embedding(original, kind):
            def embedding(client, *args, **kwargs):
                began = time.perf_counter()
                response = original(client, *args, **kwargs)
                request = plain(dict(args=args, kwargs=kwargs))
                log.rows.append(dict(kind=kind, request=request, wall_seconds=time.perf_counter() - began))
                return response
            return embedding

        ollama.Client.chat = chat
        if original_embed is not None:
            ollama.Client.embed = wrap_embedding(original_embed, 'embed')
        if original_embeddings is not None:
            ollama.Client.embeddings = wrap_embedding(original_embeddings, 'embeddings')

    def take(self):
        rows, self.rows = self.rows, []
        return rows


def load_streams(mode):
    plan = json.loads((SOURCE / 'matched_core' / 'plan.json').read_text(encoding='utf8'))
    assert plan['adapter_sha256'] == ADAPTER_SHA256 == sha256_file(ROOT / 'paired_prompt_records.py')
    selected, sources = [], {}
    for unit, name in DATA.items():
        path = SOURCE / 'reconstructed_core' / 'data' / name
        digest = sha256_file(path)
        assert plan['source_sha256']['data/' + name] == digest, name
        sources[name] = digest
        streams = {str(s['id']): s for s in json.loads(path.read_text(encoding='utf8'))}
        if mode == 'main':
            for sid in plan['units'][unit]:
                stream = streams[str(sid)]
                assert plan['selected_stream_sha256'][unit + ':' + str(sid)] == ppr.digest(stream)
                selected.append((unit, stream))
        else:
            used = {str(s) for s in plan['units'][unit]}
            spare = sorted(sid for sid in streams if sid not in used)
            selected.extend((unit, streams[sid]) for sid in spare[:2])
    if mode == 'pilot':
        selected.append(('pilot_toy', PILOT_TOY))
    return plan, selected, sources


def make_memory(version, store):
    from mem0 import Memory
    config = {
        'llm': {'provider': 'ollama', 'config': {'model': MEM0_LLM, 'temperature': 0, 'ollama_base_url': HOST}},
        'embedder': {'provider': 'ollama', 'config': {'model': EMBEDDER, 'ollama_base_url': HOST, 'embedding_dims': 768}},
        'vector_store': {'provider': 'qdrant', 'config': {'collection_name': 'mem0_audit', 'path': str(store / 'qdrant'), 'embedding_model_dims': 768, 'on_disk': True}},
        'history_db_path': str(store / 'history.db'),
    }
    return Memory.from_config(config), config


def search(memory, version, query, user_id, limit):
    if version.startswith('1.'):
        return memory.search(query, user_id=user_id, limit=limit)
    return memory.search(query, top_k=limit, filters={'user_id': user_id})


def get_all(memory, version, user_id):
    if version.startswith('1.'):
        return memory.get_all(user_id=user_id, limit=1000)
    return memory.get_all(filters={'user_id': user_id}, top_k=1000)


def run_stream(version, unit, stream, out, calls, logs):
    key = f'{unit}:{stream["id"]}'
    receipt_path = out / 'streams' / (ppr.digest(key)[:16] + '.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding='utf8'))
        assert receipt['stream_key'] == key and receipt['stream_sha256'] == ppr.digest(stream)
        return receipt
    store = out / 'stores' / ppr.digest(key)[:16]
    if store.exists():
        shutil.rmtree(store)
    store.mkdir(parents=True)
    user_id = 'audit-' + ppr.digest(key)[:12]
    records = ppr.prepare_records(stream)
    order = sorted(records, key=lambda r: (r['t'], r['record_id']))
    memory, config = make_memory(version, store)
    calls.take()
    logs.take()
    ingestion = []
    for record in order:
        began = time.perf_counter()
        error = None
        try:
            result = plain(memory.add([{'role': 'user', 'content': record['text']}], user_id=user_id, metadata={'record_id': record['record_id'], 't': record['t']}))
        except Exception as exc:  # a raised add() is a recorded write failure; the record is not stored
            result = {'results': []}
            error = f'{type(exc).__name__}: {exc}'
        ingestion.append(dict(record_id=record['record_id'], t=record['t'], slot=record['slot'], text=record['text'], result=result, write_exception=error, wall_seconds=time.perf_counter() - began, internal_calls=calls.take(), mem0_log=logs.take()))
    snapshot = plain(get_all(memory, version, user_id))
    histories = {}
    for item in (snapshot.get('results', snapshot) if isinstance(snapshot, dict) else snapshot):
        histories[item['id']] = plain(memory.history(item['id']))
    queries = []
    for query in ppr.prepare_queries(stream):
        text = 'What is the ' + query['desc'] + '?'
        row = dict(query_id=query['query_id'], query=query, search_text=text, results={})
        for name, limit in BUDGETS.items():
            began = time.perf_counter()
            found = plain(search(memory, version, text, user_id, limit))
            row['results'][name] = dict(limit=limit, response=found, wall_seconds=time.perf_counter() - began, internal_calls=calls.take())
        queries.append(row)
    receipt = dict(status='complete', stream_key=key, unit=unit, stream_id=stream['id'], stream_sha256=ppr.digest(stream), user_id=user_id,
                   mem0_version=version, config=config, ingestion_order=[r['record_id'] for r in order], records=records,
                   ingestion=ingestion, snapshot=snapshot, histories=histories, queries=queries, completed_unix=time.time())
    atomic_json(receipt_path, receipt)
    del memory
    gc.collect()
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True, choices=['1.0.11', '2.2.1'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['pilot', 'robust'], default='pilot')
    parser.add_argument('--mem0-llm', required=True)
    args = parser.parse_args()
    installed = importlib.metadata.version('mem0ai')
    assert installed == args.version, (installed, args.version)
    out = args.out.resolve()
    global MEM0_LLM
    MEM0_LLM = args.mem0_llm
    if args.mode == 'robust':
        frozen = json.loads((ROOT / 'ROBUSTNESS_FROZEN.json').read_text(encoding='utf8'))
        assert frozen['files_sha256']['mem0_ingest_search_robust.py'] == sha256_file(__file__), 'Runner differs from frozen robustness protocol'
        assert frozen['files_sha256']['paired_prompt_records.py'] == ADAPTER_SHA256
        assert MEM0_LLM in frozen['internal_models']
    plan, selected, sources = load_streams('main' if args.mode == 'robust' else args.mode)
    import urllib.request
    with urllib.request.urlopen(HOST + '/api/tags', timeout=30) as response:
        tags = {m['name']: m['digest'] for m in json.load(response)['models']}
    assert MEM0_LLM in tags and EMBEDDER + ':latest' in tags, 'Required Ollama models are missing'
    meta = dict(mode=args.mode, mem0_version=installed, runner_sha256=sha256_file(__file__), adapter_sha256=ADAPTER_SHA256,
                ollama_digests={MEM0_LLM: tags[MEM0_LLM], EMBEDDER: tags[EMBEDDER + ':latest']},
                source_sha256=sources, streams=[f'{u}:{s["id"]}' for u, s in selected], mem0_llm=MEM0_LLM, embedder=EMBEDDER,
                budgets=BUDGETS, python=sys.version, packages=packages())
    meta_path = out / 'run_meta.json'
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding='utf8'))
        assert old['runner_sha256'] == meta['runner_sha256'], 'Runner changed; use a new output directory'
        assert old['ollama_digests'] == meta['ollama_digests'], 'Ollama model digests changed'
    else:
        atomic_json(meta_path, meta)
    if args.version.startswith('2.'):
        assert meta['packages']['fastembed'] and meta['packages']['en_core_web_sm'], 'BM25 and entity channels must be available'
    calls = CallLog()
    calls.install()
    logs = LogCapture()
    logging.getLogger('mem0').addHandler(logs)
    for index, (unit, stream) in enumerate(selected, 1):
        began = time.perf_counter()
        receipt = run_stream(args.version, unit, stream, out, calls, logs)
        events = [e.get('event') for step in receipt['ingestion'] for e in (step['result'].get('results', []) if isinstance(step['result'], dict) else [])]
        print(json.dumps(dict(n=index, of=len(selected), stream=receipt['stream_key'], events={e: events.count(e) for e in sorted(set(map(str, events)))}, seconds=round(time.perf_counter() - began, 1))), flush=True)
    atomic_json(out / 'completion.json', dict(status='complete', streams=len(selected), runner_sha256=meta['runner_sha256'], completed_unix=time.time()))
    print('COMPLETE', len(selected), flush=True)


if __name__ == '__main__':
    main()
