"""Write FROZEN.json once, before any score exists."""
import hashlib, json, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert not (HERE / 'FROZEN.json').exists() and not (HERE / 'scores.json').exists()
files = ['PROTOCOL.txt', 'build_records.py', 'records.json', 'records_summary.json', 'embed_scores.py', 'analyze_multiwoz.py', 'TEST_ONLY_auc_check.py']
tags = {m['name']: m['digest'] for m in json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=30))['models']}
models = ['nomic-embed-text:latest', 'all-minilm:latest', 'bge-m3:latest']
out = dict(frozen=time.strftime('%Y-%m-%d %H:%M:%S %z'), files_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           ollama_digests={m: tags[m] for m in models})
(HERE / 'FROZEN.json').write_text(json.dumps(out, indent=1), encoding='utf8')
print(json.dumps(out, indent=1))
