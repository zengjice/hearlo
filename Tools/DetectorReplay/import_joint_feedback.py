"""Audit saved listening snapshots without changing source labels or granting training."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import assisted_boundary_review as assisted
from joint_review_server import SCHEMA, load_packages, sha, validate_feedback

CONFIRMATION = 'Reviewer confirms listening to each submitted original clip'
IMPORT_SCHEMA = 'hearlo-joint-supervision-import-v1'
ANSWER_FIELDS = ('usage', 'overlap', 'scope', 'sound_identity', 'selected_samples')
DEFAULT_TARGET_SOUNDS = frozenset({'e', 'um', 'uh', 'er', 'erm'})
KNOWN_TARGET_SOUNDS = DEFAULT_TARGET_SOUNDS | {'en'}


def timestamp(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('Invalid review timestamp')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Review timestamp must include its timezone')
    return parsed.astimezone(timezone.utc)


def normalize_assisted_snapshot(payload, packages, loaded):
    checked = assisted.validate_saved_feedback(payload, loaded)
    items = {(i['package_id'], i['candidate_id']): i for i in loaded['package']['items']}
    parents = {p['id']: p for p in packages}
    groups = defaultdict(list)
    for row in checked['updates']:
        item = items[(row['package_id'], row['candidate_id'])]
        bounds = row['boundary_samples']
        scope = item.get('target_scope') or ('target_sound' if item['human_usage'] == 'filler' else 'uncertain')
        groups[row['package_id']].append({
            'candidate_id': row['candidate_id'], 'usage': row.get('reviewed_usage', row['original_human_usage']),
            'overlap': row.get('reviewed_overlap', row['original_human_overlap']),
            'scope': scope if row['verdict'] == 'accept' else 'uncertain',
            'sound_identity': row['sound_identity'], 'start_sample': bounds[0] if bounds else None,
            'end_sample': bounds[1] if bounds else None, 'listened': row['listened'], 'notes': row['notes']})
    body = {'schema': SCHEMA, 'reviewer': checked['reviewer'], 'confirmed': True,
            'packages': [{'id': key, 'package_sha256': parents[key]['package_sha256'], 'updates': rows}
                         for key, rows in groups.items()]}
    result = validate_feedback(body, packages)
    result.update(recorded_at=checked['recorded_at'], confirmation_method=checked['confirmation_method'],
                  source_schema=assisted.SCHEMA, assisted_package_sha256=loaded['package_sha256'])
    evidence = {(row['package_id'], row['candidate_id']): row for row in checked['updates']}
    for package in result['packages']:
        for row in package['updates']:
            row['assisted_evidence'] = evidence[(package['id'], row['candidate_id'])]
            row['scope_origin'] = 'assisted_package_target_scope_and_human_range_verdict'
    return result


def normalize_snapshot(payload, packages, assisted_package=None):
    if isinstance(payload, dict) and payload.get('schema') == assisted.SCHEMA:
        if assisted_package is None:
            raise ValueError('Assisted review requires its source package')
        return normalize_assisted_snapshot(payload, packages, assisted_package)
    if not isinstance(payload, dict) or payload.get('schema') != SCHEMA:
        raise ValueError('Unsupported listening feedback schema')
    for name in ('crosscheck_verified', 'training_gate', 'quality_accepted'):
        if name in payload and payload[name] is not False:
            raise ValueError('Listening feedback cannot grant crosscheck, training or quality approval')
    if payload.get('confirmed') is True:
        result = validate_feedback(payload, packages)
    else:
        if payload.get('confirmation_method') != CONFIRMATION or any(
                payload.get(name) is not False for name in ('crosscheck_verified', 'training_gate', 'quality_accepted')):
            raise ValueError('Missing saved listening attestation')
        converted = []
        for package in payload['packages']:
            updates = []
            for entry in package['updates']:
                bounds = entry['selected_samples']
                if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2):
                    raise ValueError('Invalid saved interval')
                updates.append({**{name: entry[name] for name in
                                   ('candidate_id', 'usage', 'overlap', 'listened', 'scope', 'sound_identity', 'notes')},
                                'start_sample': bounds[0] if bounds is not None else None,
                                'end_sample': bounds[1] if bounds is not None else None})
            converted.append({'id': package['id'], 'package_sha256': package['package_sha256'], 'updates': updates})
        result = validate_feedback({'schema': SCHEMA, 'reviewer': payload['reviewer'],
                                    'confirmed': True, 'packages': converted}, packages)
        if result['packages'] != payload['packages']:
            raise ValueError('Saved coordinates, audio hashes, status or source bindings differ')
    when = payload.get('recorded_at')
    if payload.get('confirmed') is not True and when is None:
        raise ValueError('Saved feedback needs its original timestamp')
    timestamp(when)
    # Downloaded backups historically lacked review timestamps; do not invent one.
    result['recorded_at'] = when
    return result


def answer(entry):
    return {name: entry[name] for name in ANSWER_FIELDS}


def compatible(a, b):
    for name in ANSWER_FIELDS:
        if a[name] not in (None, '') and b[name] not in (None, '') and a[name] != b[name]:
            return False
    return True


def consolidate(history):
    reviewers = defaultdict(list)
    for row in history:
        reviewers[row['reviewer']].append(row)
    latest = []
    for rows in reviewers.values():
        distinct = {json.dumps(answer(row['entry']), sort_keys=True) for row in rows}
        if len(distinct) > 1 and any(row['recorded_at'] is None for row in rows):
            return None, 'unordered_revisions'
        ordered = sorted(rows, key=lambda row: timestamp(row['recorded_at']) or datetime.min.replace(tzinfo=timezone.utc))
        last = ordered[-1]
        tied = [row for row in ordered if row['recorded_at'] == last['recorded_at']]
        if any(answer(row['entry']) != answer(last['entry']) for row in tied):
            return None, 'same_time_conflict'
        latest.append(last)
    if any(not compatible(a['entry'], b['entry']) for a in latest for b in latest):
        return None, 'reviewer_conflict'
    selected = max(latest, key=lambda row: sum(row['entry'][key] not in (None, '') for key in ANSWER_FIELDS))
    return selected['entry'], None


def action_label(entry, enabled_sounds=DEFAULT_TARGET_SOUNDS):
    if entry['usage'] == 'uncertain' or entry['scope'] == 'uncertain':
        return None, 'uncertain'
    if entry['selected_samples'] is None:
        return None, 'needs_boundary'
    usage, scope = entry['usage'], entry['scope']
    # Confirmed normal content stays protected whether or not another speaker overlaps.
    if usage in {'semantic', 'backchannel'} and scope in {'target_sound', 'semantic_word', 'non_target_region'}:
        return 0, 'reviewed_content'
    if usage == 'non_target' and scope == 'non_target_region':
        return 0, 'reviewed_non_target_region'
    if entry['overlap'] == 'uncertain':
        return None, 'uncertain'
    if usage == 'filler':
        if scope != 'target_sound':
            return None, 'scope_conflict'
        if entry['overlap'] == 'yes':
            return 0, 'overlap_protection'
        if entry['sound_identity'] not in KNOWN_TARGET_SOUNDS:
            return None, 'needs_target_identity'
        if entry['sound_identity'] not in enabled_sounds:
            return 0, 'optional_target_disabled'
        return 1, 'reviewed_filler'
    return None, 'scope_conflict'


def import_feedback(root, files, enabled_sounds=DEFAULT_TARGET_SOUNDS):
    enabled_sounds = frozenset(enabled_sounds)
    if not enabled_sounds.issubset(KNOWN_TARGET_SOUNDS):
        raise ValueError('Unknown target sound policy')
    root = Path(root).resolve()
    packages, audio = load_packages(root)
    bound = {}
    contexts = {}
    known = {}
    for package in packages:
        directory = root / package['id']
        source = json.loads((directory / 'source.json').read_text())
        clips = {clip['file']: clip for clip in source['clips']}
        for name in ['source.json', 'review.csv']:
            path = directory / name
            bound[str(path)] = sha(path.read_bytes())
        for item in package['items']:
            key = (package['id'], item['candidate_id'])
            known[key] = item
            contexts[key] = clips[item['clip']]
    for path in audio.values():
        bound[str(path)] = sha(path.read_bytes())
    histories = defaultdict(list)
    snapshots = []
    assisted_packages = {}
    for path in sorted(set(Path(name).resolve() for name in files)):
        raw = path.read_bytes()
        bound[str(path)] = sha(raw)
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError('Unsupported listening feedback schema')
        loaded = None
        if payload.get('schema') == assisted.SCHEMA:
            version = payload.get('package_sha256')
            if version not in assisted_packages:
                matches = [p for p in root.glob('joint-assisted-boundaries-v*/package.json')
                           if sha(p.read_bytes()) == version]
                if len(matches) != 1:
                    raise ValueError('Unknown or ambiguous assisted review version')
                assisted_packages[version] = assisted.load_package(matches[0], packages)
            loaded = assisted_packages[version]
            bound[loaded['path']] = loaded['package_sha256']
            bound.update(loaded['package']['input_sha256'])
        snapshot = normalize_snapshot(payload, packages, loaded)
        snapshots.append({'file': str(path), 'reviewer': snapshot['reviewer'], 'recorded_at': snapshot['recorded_at'],
                          'source_schema': payload['schema'], 'confirmation_method': snapshot['confirmation_method']})
        for package in snapshot['packages']:
            for entry in package['updates']:
                histories[(package['id'], entry['candidate_id'])].append({
                    'reviewer': snapshot['reviewer'], 'recorded_at': snapshot['recorded_at'],
                    'file': str(path), 'entry': entry})
    records, intervals = [], []
    for key, item in known.items():
        history = histories[key]
        selected, conflict = consolidate(history) if history else (None, 'unanswered')
        label, reason = action_label(selected, enabled_sounds) if selected is not None else (None, conflict)
        record = {'package_id': key[0], 'candidate_id': key[1], 'reason': reason,
                  'action': label, 'history': history, 'selected': selected}
        records.append(record)
        if label is not None:
            clip = contexts[key]
            intervals.append({'package_id': key[0], 'candidate_id': key[1], 'action': label,
                              'clip_path': str(root / key[0] / item['clip']), 'audio_sha256': item['audio_sha256'],
                              'recording': item['recording'], 'speaker': item['speaker'],
                              'source_audio': clip.get('source_audio'), 'source_audio_sha256': clip.get('source_sha256'),
                              'role': clip.get('role', 'unassigned'),
                              'selected_samples': selected['selected_samples'], 'source_samples': selected['source_samples'],
                              'sample_rate': item['sample_rate'], 'reviewers': sorted({row['reviewer'] for row in history}),
                              'qualification': 'primary_review_only'})
    conflicts, excluded = [], set()
    for index, a in enumerate(intervals):
        for b in intervals[index + 1:]:
            same_source = (a['package_id'], a['source_audio_sha256'] or a['recording']) == (b['package_id'], b['source_audio_sha256'] or b['recording'])
            if same_source and a['action'] != b['action'] and max(a['source_samples'][0], b['source_samples'][0]) < min(a['source_samples'][1], b['source_samples'][1]):
                pair = [(row['package_id'], row['candidate_id']) for row in [a, b]]
                excluded.update(pair)
                conflicts.append(pair)
    intervals = [row for row in intervals if (row['package_id'], row['candidate_id']) not in excluded]
    for record in records:
        if (record['package_id'], record['candidate_id']) in excluded:
            record.update(action=None, reason='source_interval_conflict')
    unique = {(row['package_id'], row['source_audio_sha256'] or row['recording'], tuple(row['source_samples']), row['action']) for row in intervals}
    return {'schema': IMPORT_SCHEMA, 'imported_at': datetime.now(timezone.utc).isoformat(),
            'enabled_target_sounds': sorted(enabled_sounds),
            'input_sha256': bound, 'snapshots': snapshots, 'records': records, 'intervals': intervals,
            'source_interval_conflicts': conflicts,
            'counts': {'snapshots': len(snapshots), 'answered_items': sum(bool(row['history']) for row in records),
                       'candidate_intervals': len(intervals), 'distinct_source_intervals': len(unique),
                       'reasons': dict(Counter(row['reason'] for row in records)),
                       'action_intervals': dict(Counter(str(row['action']) for row in intervals))},
            'training_gate': False, 'crosscheck_verified': False, 'quality_accepted': False,
            'limits': 'Primary listening evidence only; duplicates are not independent examples. Boundary accuracy, source-group isolation and E0 quotas require separate qualification.'}


def label_cells(cells, intervals):
    """Label only fully reviewed cells; conflicting or partly unknown cells stay ignored."""
    intervals = list(intervals)
    if any(type(a) is not int or type(b) is not int or not 0 <= a < b or type(label) is not int or label not in (0, 1) for a, b, label in intervals):
        raise ValueError('Invalid reviewed interval')
    labels = []
    for left, right in cells:
        if not (type(left) is int and type(right) is int and 0 <= left < right):
            raise ValueError('Invalid source cell')
        spans = [(max(left, a), min(right, b), label) for a, b, label in intervals if a < right and b > left]
        actions = {label for _, _, label in spans}
        if len(actions) != 1 or not actions.issubset({0, 1}):
            labels.append(-100)
            continue
        covered = left
        for a, b, _ in sorted(spans):
            if a > covered:
                break
            covered = max(covered, b)
        labels.append(next(iter(actions)) if covered >= right else -100)
    return labels


def load_training_intervals(path):
    report = json.loads(Path(path).read_text())
    if report.get('schema') != IMPORT_SCHEMA or report.get('training_gate') is not True:
        raise ValueError('E0 qualification is required before training; this import is only a preview')
    for name, expected in report['input_sha256'].items():
        if sha(Path(name).read_bytes()) != expected:
            raise ValueError('Review input changed after qualification')
    return report['intervals']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2] / 'build/review')
    parser.add_argument('--feedback-dir', type=Path)
    parser.add_argument('--assisted-feedback-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = args.feedback_dir if args.feedback_dir is not None else args.root / 'joint-feedback'
    assisted_directory = args.assisted_feedback_dir if args.assisted_feedback_dir is not None else args.root / 'joint-assisted-feedback'
    report = import_feedback(args.root, list(original.glob('*.json')) + list(assisted_directory.glob('*.json')))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
    print(json.dumps(report['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
