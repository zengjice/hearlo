from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VIEW = ROOT / 'datasets/2026-11-10-single-head-v1'
PREVIOUS = ROOT / 'build/research/meeting-primary-adaptation-v1'
spec = importlib.util.spec_from_file_location('prior_meeting_contract', PREVIOUS / 'experiment.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
THRESHOLD = engine.THRESHOLD


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    with (HERE / name).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def mask_stats(job, mask):
    true_keep = np.zeros(len(mask), bool)
    policy_keep = np.zeros(len(mask), bool)
    for a, b, label in job.get('source_safe_spans', []):
        if label == 0: true_keep[3*a:3*b] = True
    for a, b, label in job.get('source_action_spans', job.get('source_safe_spans', [])):
        if label == 0: policy_keep[3*a:3*b] = True
    targets, protected = [], []
    intervals = job.get('intervals', [])
    for row in intervals:
        a, b = row['selected_samples']
        fraction = float(mask[3*a:3*b].mean())
        result = {'id': row['candidate_id'], 'fraction': fraction, 'samples': (b-a)*3,
                  'predicted_samples': int(mask[3*a:3*b].sum())}
        if row['default_action'] == 1:
            targets.append({**result, 'covered_half': fraction >= .5})
        elif row['default_action'] == 0:
            protected.append(result)
    if not intervals:
        for i, (a, b, label) in enumerate(job.get('source_safe_spans', [])):
            if label == 1:
                fraction = float(mask[3*a:3*b].mean())
                targets.append({'id': f"{job['id']}-span-{i}", 'fraction': fraction,
                                'covered_half': fraction >= .5, 'supplemental': True})
    return {'targets': targets, 'protected': protected,
            'true_keep_predicted_samples': int((mask & true_keep).sum()),
            'policy_keep_predicted_samples': int((mask & policy_keep).sum())}


def union_length(spans):
    total, end = 0, -1
    for a, b in sorted(spans):
        total += max(0, b-max(a, end))
        end = max(end, b)
    return total


def keep_source_spans(job, mask):
    result = []
    if job.get('synthetic_zero'):
        return result
    for a, b, action in job.get('source_safe_spans', []):
        if action != 0: continue
        values = mask[3*a:3*b]
        edges = np.flatnonzero(np.diff(np.r_[False, values, False].astype(np.int8)))
        origin = (job['origin'] + a) * 3
        result.extend((origin + int(lo), origin + int(hi)) for lo, hi in zip(edges[::2], edges[1::2]))
    return result
