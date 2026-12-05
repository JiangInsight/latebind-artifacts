import string
from collections import Counter

import numpy as np
import regex
from nltk.stem import PorterStemmer


_STEMMER = PorterStemmer()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_exact(text):
    _require(isinstance(text, str), 'Text must be a string')
    text = text.replace(',', '').lower()
    text = ''.join(c for c in text if c not in set(string.punctuation))
    return ' '.join(regex.sub(r'\b(a|an|the|and)\b', ' ', text).split())


def normalized_exact_match(prediction, reference):
    return float(normalize_exact(prediction) == normalize_exact(reference))


def _token_f1(prediction, reference):
    p = [_STEMMER.stem(w) for w in normalize_exact(prediction).split()]
    r = [_STEMMER.stem(w) for w in normalize_exact(reference).split()]
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def official_f1(questioncategory, pred, reference):
    _require(type(questioncategory) is int and questioncategory in (1, 2, 3, 4), 'Official F1 is restricted to answerable categories 1-4')
    _require(isinstance(pred, str) and isinstance(reference, str), 'Prediction and reference must be strings')
    if questioncategory == 3:
        reference = reference.split(';')[0].strip()
    if questioncategory == 1:
        predictions = [p.strip() for p in pred.split(',')]
        references = [r.strip() for r in reference.split(',')]
        return float(np.mean([max(_token_f1(p, r) for p in predictions) for r in references]))
    return float(_token_f1(pred, reference))
