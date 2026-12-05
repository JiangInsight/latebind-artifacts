"""Write FROZEN_PROTOCOL.json once, before any evaluation-stream call of the Mem0 audit."""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ['PROTOCOL.txt', 'mem0_ingest_search.py', 'mem0_readers.py', 'analyze_mem0_audit.py', 'paired_prompt_records.py', 'freeze_mem0_protocol.py']
MODELS = ['llama3.1:latest', 'nomic-embed-text:latest', 'qwen2.5:1.5b-instruct', 'gemma2:2b', 'qwen2.5:7b-instruct']
PACKAGES = ['mem0ai', 'qdrant-client', 'ollama', 'fastembed', 'spacy', 'en_core_web_sm', 'openai', 'pydantic']


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def venv_packages(version):
    code = ('import importlib.metadata as m, json\n'
            'out = {}\n'
            f'for p in {PACKAGES!r}:\n'
            '    try: out[p] = m.version(p)\n'
            '    except m.PackageNotFoundError: out[p] = None\n'
            'print(json.dumps(out))')
    python = ROOT / f'venv_{version}' / 'Scripts' / 'python.exe'
    return json.loads(subprocess.run([str(python), '-I', '-c', code], capture_output=True, text=True, check=True).stdout)


def main():
    target = ROOT / 'FROZEN_PROTOCOL.json'
    assert not target.exists(), 'Protocol already frozen'
    assert not (ROOT / 'runs').exists(), 'Evaluation outputs already exist'
    with urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=30) as response:
        tags = {m['name']: m['digest'] for m in json.load(response)['models']}
    plan = ROOT.parent / 'ipm_rewrite' / 'review_round3' / 'matched_core' / 'plan.json'
    frozen = dict(
        frozen_unix=time.time(),
        frozen_local=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        files_sha256={name: sha256_file(ROOT / name) for name in FILES},
        matched_plan_sha256=sha256_file(plan),
        ollama_digests={m: tags[m] for m in MODELS},
        packages={v: venv_packages(v) for v in ['1.0.11', '2.2.1']},
        base_python=sys.version,
        pilot_directories=[str(p.name) for p in sorted(ROOT.glob('pilot*')) if p.is_dir()],
        statement='No evaluation stream has been ingested, searched or read before this file was written.',
    )
    target.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(dict(frozen=True, files=frozen['files_sha256']), indent=1))


if __name__ == '__main__':
    main()
