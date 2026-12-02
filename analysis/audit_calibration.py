import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument('--archive', required=True, type=Path)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
ROOT = args.archive.resolve()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
PATHS = {"extracted": "data/external/extracted_pairs.jsonl", "lme": "data/external/lme_pairs.jsonl", "parachain": "data/parachain_pairs.jsonl"}
SEED = 20260821
ROWS = {n: [json.loads(s) for s in (ROOT / p).read_text(encoding="utf8").splitlines()] for n, p in PATHS.items()}
Z = np.load(ROOT / "results/embed_cache_pairs.npz", allow_pickle=True)
CACHE = dict(zip(Z["texts"], Z["vecs"]))
DATA = {}
for name, rows in ROWS.items():
    missing = sorted({r[k] for r in rows for k in ("a_text", "b_text")} - CACHE.keys())
    assert not missing, (name, len(missing))
    x = np.array([np.sum(CACHE[r["a_text"]] * CACHE[r["b_text"]]) for r in rows]).reshape(-1, 1)
    y = np.array([int(r["slot_same"]) for r in rows])
    DATA[name] = (x, y)

def fit_intercept(z, y, weights=None):
    weights = np.ones(len(y)) if weights is None else weights
    if y.sum() == 0:
        return -40., True
    if y.sum() == len(y):
        return 40., True
    lo, hi = -40., 40.
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.sum(weights * (y - expit(z + mid))) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False

def metrics(z, y, b):
    pred = z + b > 0
    pos, neg = y == 1, y == 0
    fm = float(pred[neg].mean()) if neg.any() else None
    fs = float((~pred[pos]).mean()) if pos.any() else None
    s = z + b
    return dict(n=len(y), n_positive=int(pos.sum()), fm=fm, fs=fs,
                balanced_error=(fm + fs) / 2 if fm is not None and fs is not None else None,
                population_error=float((pred != y).mean()),
                log_loss=float(np.mean(np.logaddexp(0, s) - y * s)),
                brier=float(np.mean((expit(s) - y) ** 2)),
                auroc=float(roc_auc_score(y, z)) if 0 < y.sum() < len(y) else None)

def summary(records):
    out = {}
    for key in ("fm", "fs", "balanced_error", "population_error", "log_loss", "brier", "auroc"):
        vals = [r[key] for r in records if r[key] is not None]
        out[key] = dict(zip(("median", "q1", "q3"), [float(v) for v in np.quantile(vals, [.5, .25, .75])])) if vals else None
    out["draws"] = len(records)
    out["degenerate_draws"] = sum(r["degenerate"] for r in records)
    return out

def provenance_ids(name, row):
    if name == "lme":
        return {row["slot_a"], row["slot_b"]}
    if name == "extracted":
        return {row[k].split("|", 1)[1] for k in ("slot_a", "slot_b") if row[k].startswith("lme-")}
    return set()

all_texts = {n: {r[k] for r in rows for k in ("a_text", "b_text")} for n, rows in ROWS.items()}
all_ids = {n: set().union(*(provenance_ids(n, r) for r in rows)) for n, rows in ROWS.items()}
overlap = []
for a in ROWS:
    for b in ROWS:
        if a == b:
            continue
        common = all_texts[a] & all_texts[b]
        normalized = lambda s: " ".join(s.casefold().split())
        normcommon = {normalized(s) for s in all_texts[a]} & {normalized(s) for s in all_texts[b]}
        shared_ids = all_ids[a] & all_ids[b]
        overlap.append(dict(source=a, target=b, exact_shared_texts=len(common),
                            casefold_whitespace_shared_texts=len(normcommon),
                            target_pairs_touching_shared_text=sum(bool({r["a_text"], r["b_text"]} & common) for r in ROWS[b]),
                            shared_longmemeval_item_ids=len(shared_ids),
                            target_pairs_touching_shared_item=sum(bool(provenance_ids(b, r) & shared_ids) for r in ROWS[b])))

rng = np.random.default_rng(SEED)
historical_draws = {}
for feat in ("sim", "emb"):
    for source in ROWS:
        for target in ROWS:
            _, y = DATA[target]
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            for mode in ("random", "balanced"):
                for n in (16, 64, 256):
                    half = n // 2
                    if mode == "balanced" and (min(len(pos), len(neg)) < half or len(pos) - half < 20):
                        continue
                    for draw in range(10):
                        idx = rng.choice(len(y), size=min(n, len(y)), replace=False) if mode == "random" else np.concatenate([rng.choice(pos, half, replace=False), rng.choice(neg, half, replace=False)])
                        if (feat, source, target) == ("sim", "extracted", "lme"):
                            historical_draws[(mode, n, draw)] = idx

raw = []
scenarios = []
source_x, source_y = DATA["extracted"]
target_x, target_y = DATA["lme"]
source_clean = np.array([not r["slot_a"].startswith("lme-") and not r["slot_b"].startswith("lme-") for r in ROWS["extracted"]])
assert not set().union(*(provenance_ids("extracted", r) for r, keep in zip(ROWS["extracted"], source_clean) if keep))
item_ids = sorted(all_ids["lme"])
parents = {i:i for i in item_ids}
def root(i):
    while parents[i] != i:
        parents[i] = parents[parents[i]]
        i = parents[i]
    return i
text_items = {}
for r in ROWS['lme']:
    for side in ('a','b'):
        text = ' '.join(r[side+'_text'].casefold().split())
        item = r['slot_'+side]
        if text in text_items:
            parents[root(item)] = root(text_items[text])
        else:
            text_items[text] = item
groups = {}
for i in item_ids:
    groups.setdefault(root(i),set()).add(i)
split_rng = np.random.default_rng(SEED)
shuffled = split_rng.permutation(sorted(groups))
cal_ids = set().union(*(groups[g] for g in shuffled[:len(shuffled)//2]))
eval_ids = set(item_ids)-cal_ids
cal_mask = np.array([provenance_ids("lme", r) <= cal_ids for r in ROWS["lme"]])
eval_mask_fixed = np.array([provenance_ids("lme", r) <= eval_ids for r in ROWS["lme"]])
cal_texts = {r[k] for r, keep in zip(ROWS["lme"], cal_mask) if keep for k in ("a_text", "b_text")}
eval_texts = {r[k] for r, keep in zip(ROWS["lme"], eval_mask_fixed) if keep for k in ("a_text", "b_text")}
assert not cal_texts & eval_texts
for name, clean, split in (("historical_pair_remainder", False, False), ("source_without_lme_pair_remainder", True, False), ("source_without_lme_item_disjoint_calibration", True, True)):
    keep = source_clean if clean else np.ones(len(source_y), bool)
    clf = LogisticRegression(max_iter=2000, C=1).fit(source_x[keep], source_y[keep])
    scores = target_x @ clf.coef_.ravel()
    pool = np.flatnonzero(cal_mask) if split else np.arange(len(target_y))
    prior = float(target_y[pool].mean())
    base_eval = eval_mask_fixed if split else np.ones(len(target_y), bool)
    current = dict(scenario=name, source_n=int(keep.sum()), source_positive=int(source_y[keep].sum()),
                   calibration_pool_n=len(pool), calibration_pool_positive=int(target_y[pool].sum()),
                   evaluation_n=int(base_eval.sum()), evaluation_positive=int(target_y[base_eval].sum()),
                   assumed_target_prior=prior, source_coefficient=float(clf.coef_[0, 0]),
                   source_intercept=float(clf.intercept_[0]),
                   source_baseline=metrics(scores[base_eval], target_y[base_eval], float(clf.intercept_[0])), settings=[])
    rrng = np.random.default_rng(SEED)
    for mode in ("random", "balanced"):
        for n in (16, 64, 256):
            pos = pool[target_y[pool] == 1]
            neg = pool[target_y[pool] == 0]
            if mode == "balanced" and (min(len(pos), len(neg)) < n // 2 or (not split and len(pos) - n // 2 < 20)):
                current["settings"].append(dict(mode=mode, size=n, infeasible=True))
                continue
            method_rows = {}
            for draw in range(10):
                if not split:
                    idx = historical_draws[(mode, n, draw)]
                else:
                    idx = rrng.choice(pool, min(n, len(pool)), replace=False) if mode == "random" else np.concatenate([rrng.choice(pos, n // 2, replace=False), rrng.choice(neg, n // 2, replace=False)])
                mask = base_eval.copy()
                if not split:
                    mask[idx] = False
                b, deg = fit_intercept(scores[idx], target_y[idx])
                fits = {"unweighted": b}
                if mode == "balanced":
                    sample_prior = float(target_y[idx].mean())
                    fits["prior_corrected"] = b + float(logit(prior) - logit(sample_prior))
                    weights = np.where(target_y[idx] == 1, prior / sample_prior, (1 - prior) / (1 - sample_prior))
                    fits["importance_weighted"], _ = fit_intercept(scores[idx], target_y[idx], weights)
                sampled_texts = {ROWS['lme'][i][k] for i in idx for k in ('a_text', 'b_text')}
                evaluation_touches = sum(bool({r['a_text'], r['b_text']} & sampled_texts) for r, selected in zip(ROWS['lme'], mask) if selected)
                for method, intercept in fits.items():
                    rec = dict(scenario=name, mode=mode, size=n, draw=draw, method=method,
                               intercept=intercept, degenerate=deg, n_calibration_positive=int(target_y[idx].sum()),
                               evaluation_pairs_sharing_calibration_text=evaluation_touches,
                               calibration_indices=[int(i) for i in idx], **metrics(scores[mask], target_y[mask], intercept))
                    raw.append(rec)
                    method_rows.setdefault(method, []).append(rec)
            current["settings"].append(dict(mode=mode, size=n, methods={k:summary(v) for k,v in method_rows.items()}))
    scenarios.append(current)

archived = json.loads((ROOT / 'results/learned_transfer.json').read_text())
old = next(r for r in archived['calibration'] if r['features']=='sim' and r['source']=='extracted' and r['target']=='lme')
reproduction = []
for st in scenarios[0]['settings']:
    if st.get('infeasible'):
        continue
    records = [r for r in raw if r['scenario']==scenarios[0]['scenario'] and r['mode']==st['mode'] and r['size']==st['size'] and r['method']=='unweighted']
    match = {}
    for key in ('fm', 'fs'):
        vals = [round(r[key],4) for r in records]
        new = dict(zip(('median','q1','q3'),[round(float(x),4) for x in np.quantile(vals,[.5,.25,.75])]))
        match[key] = dict(recomputed=new, archived=old['sizes'][st['mode']][str(st['size'])][key], identical=new==old['sizes'][st['mode']][str(st['size'])][key])
    reproduction.append(dict(mode=st['mode'],size=st['size'],metrics=match))

meta = dict(seed=SEED, sklearn=sklearn.__version__,numpy=np.__version__, threshold='score + intercept > 0 (probability > 0.5)',
            target_prior_note='Known finite-population prevalence from labeled target pool; a retrospective diagnostic assumption, not an unlabeled deployment prior. Item-disjoint run uses calibration-side prevalence only.',
            objective_note='Unweighted balanced fit minimizes equal-class logistic loss; importance weights target population logistic loss. Prior correction assumes class-conditional score stability and calibrated log odds. Frozen slope may be misspecified, so the two need not agree.',
            independence_note='Exact-text overlap is not semantic identity. LongMemEval provenance IDs establish shared source items. Source-clean removes all lme-stream extracted pairs; fixed target item split excludes every cross-item-partition pair and has zero shared raw text.',
            source_hashes={str(f):hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in list(PATHS.values())+['results/embed_cache_pairs.npz','experiments/run_learned_transfer.py','experiments/run_learned_cut.py','results/learned_transfer.json']},
            item_split=dict(total_components=len(groups),calibration_components=len(shuffled)//2,evaluation_components=len(shuffled)-len(shuffled)//2,calibration_ids=sorted(cal_ids),evaluation_ids=sorted(eval_ids),excluded_cross_partition_pairs=int((~(cal_mask|eval_mask_fixed)).sum()),exact_text_overlap=len(cal_texts&eval_texts)))
result=dict(metadata=meta,overlap=overlap,reproduction=reproduction,scenarios=scenarios)
(OUT/'calibration_objective_audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
(OUT/'calibration_objective_draws.json').write_text(json.dumps(raw,indent=2),encoding='utf8')
flat=[]
for s in scenarios:
    for st in s['settings']:
        for method, val in st.get('methods',{}).items():
            flat.append(dict(scenario=s['scenario'],mode=st['mode'],size=st['size'],method=method,degenerate=val['degenerate_draws'],**{k+'_'+q:v for k in ('fm','fs','balanced_error','population_error','log_loss') for q,v in val[k].items()}))
with (OUT/'calibration_objective_summary.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
six=[r for r in flat if r['scenario'] in ('historical_pair_remainder','source_without_lme_item_disjoint_calibration') and r['mode']=='balanced' and r['size']==64]
with (OUT/'calibration_six_rows.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=list(six[0]));writer.writeheader();writer.writerows(six)
manifest=dict(inputs=meta['source_hashes'],audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),outputs={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ['calibration_objective_audit.json','calibration_objective_draws.json','calibration_objective_summary.csv','calibration_six_rows.csv']})
(OUT/'calibration_hash_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print(json.dumps(dict(reproduction=reproduction,overlap=overlap,scenario_sizes=[{k:s[k] for k in ('scenario','source_n','calibration_pool_n','calibration_pool_positive','evaluation_n','evaluation_positive')} for s in scenarios]),indent=2))
