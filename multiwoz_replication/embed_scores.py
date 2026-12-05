"""Pair similarity scores for the MultiWOZ slot-binding replication (run only after FROZEN.json exists).

    python -I embed_scores.py
TF-IDF: scikit-learn TfidfVectorizer defaults fitted on the sorted unique texts of all records; cosine uses norm+1e-9.
Neural: Ollama /api/embed on raw user utterances without prefixes; vectors are L2-normalized and compared by dot product.
Writes scores.json with one score per pair and backend; no labels are read here except pair identities.
"""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
HOST = 'http://127.0.0.1:11434'
NEURAL = {'nomic': 'nomic-embed-text:latest', 'minilm': 'all-minilm:latest', 'bge-m3': 'bge-m3:latest'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen():
    frozen = json.loads((HERE / 'FROZEN.json').read_text(encoding='utf8'))
    for name, digest in frozen['files_sha256'].items():
        assert sha(HERE / name) == digest, f'{name} changed after freezing'
    return frozen


def embed(model, texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        payload = json.dumps(dict(model=model, input=texts[i:i + batch], keep_alive='2m')).encode()
        request = urllib.request.Request(HOST + '/api/embed', data=payload, headers={'Content-Type': 'application/json'})
        out.extend(json.load(urllib.request.urlopen(request, timeout=600))['embeddings'])
    vectors = np.asarray(out, dtype=np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main():
    frozen = check_frozen()
    data = json.loads((HERE / 'records.json').read_text(encoding='utf8'))
    text = {r['record_id']: r['text'] for r in data['records']}
    pairs = data['pairs']
    used = sorted({p['a'] for p in pairs} | {p['b'] for p in pairs})
    index = {rid: i for i, rid in enumerate(used)}
    a = np.array([index[p['a']] for p in pairs])
    b = np.array([index[p['b']] for p in pairs])
    scores = {}
    corpus = sorted(set(text.values()))
    vectorizer = TfidfVectorizer().fit(corpus)
    matrix = vectorizer.transform([text[r] for r in used]).toarray()
    norms = np.linalg.norm(matrix, axis=1) + 1e-9
    scores['tfidf'] = ((matrix[a] * matrix[b]).sum(1) / (norms[a] * norms[b])).tolist()
    tags = {m['name']: m['digest'] for m in json.load(urllib.request.urlopen(HOST + '/api/tags', timeout=30))['models']}
    digests = {}
    for name, model in NEURAL.items():
        assert tags[model] == frozen['ollama_digests'][model], f'{model} digest changed'
        digests[model] = tags[model]
        started = time.time()
        vectors = embed(model, [text[r] for r in used])
        scores[name] = (vectors[a] * vectors[b]).sum(1).tolist()
        print(name, len(used), 'texts', round(time.time() - started, 1), 's', flush=True)
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %z'), pairs=len(pairs), embedded_texts=len(used), tfidf_corpus=len(corpus),
               ollama_digests=digests, pair_ids=[[p['a'], p['b']] for p in pairs], scores=scores)
    (HERE / 'scores.json').write_text(json.dumps(out), encoding='utf8')
    print('COMPLETE')


if __name__ == '__main__':
    main()
