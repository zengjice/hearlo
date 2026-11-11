"""Validate adjustable review exports without replacing historical labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from quality_review import digest, validate_package


def validate_payload(feedback, package, package_sha256):
    if feedback.get('schema_version') != 2 or feedback.get('package_sha256') != package_sha256:
        raise ValueError('Wrong feedback version or review package')
    reviewer = feedback.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('Reviewer is required')
    if feedback.get('confirmation_method') != 'Reviewer confirms listening to original and chosen interval with adjacent audio':
        raise ValueError('Missing listening attestation')
    if (feedback.get('training_gate') is not False or feedback.get('crosscheck_verified') is not False
            or feedback.get('boundary_error_ms') is not None):
        raise ValueError('Listening feedback cannot claim training, crosscheck or timing precision')
    recorded_at = feedback.get('recorded_at')
    if not isinstance(recorded_at, str) or datetime.fromisoformat(recorded_at.replace('Z', '+00:00')).tzinfo is None:
        raise ValueError('Timestamp must include timezone')
    updates = feedback.get('updates')
    if not isinstance(updates, list) or not updates:
        raise ValueError('At least one answered item is required')
    items = {r['item_id']: r for r in package['items']}
    seen, checked = set(), []
    for update in updates:
        identity = update.get('item_id')
        if not isinstance(identity, str) or identity not in items or identity in seen:
            raise ValueError('Unknown or duplicate item; accepted old items cannot be overwritten')
        seen.add(identity)
        item = items[identity]
        if any(update.get(k) != item[k] for k in ['target_text', 'target_scope']):
            raise ValueError(f'{identity}: target identity changed')
        samples = update.get('selected_samples')
        if (not isinstance(samples, list) or len(samples) != 2 or any(type(n) is not int for n in samples)
                or not 0 <= samples[0] < samples[1] <= item['frames']):
            raise ValueError(f'{identity}: invalid sample interval')
        answers = update.get('answers')
        if (not isinstance(answers, dict) or set(answers) != {'complete', 'extra_words', 'residual'}
                or any(v not in (None, 'yes', 'no', 'uncertain') for v in answers.values())):
            raise ValueError(f'{identity}: invalid answers')
        conflict = update.get('original_usage_or_overlap_conflict')
        if type(conflict) is not bool or not isinstance(update.get('notes'), str):
            raise ValueError(f'{identity}: invalid conflict or notes')
        unchanged = item['must_adjust_rejected_interval'] and samples == item['initial_samples']
        accepted = answers == dict(complete='yes', extra_words='no', residual='no') and not conflict and not unchanged
        concern = (conflict or unchanged or 'uncertain' in answers.values() or answers['complete'] == 'no'
                   or answers['extra_words'] == 'yes' or answers['residual'] == 'yes')
        status = 'primary_auditory_partition_accepted' if accepted else ('needs_review' if concern else 'incomplete')
        expected = samples if accepted else None
        if update.get('status') != status or update.get('boundary_samples') != expected:
            raise ValueError(f'{identity}: status or boundaries disagree with answers')
        if expected is not None and any(type(n) is not int for n in update['boundary_samples']):
            raise ValueError(f'{identity}: confirmed samples must be integers')
        rate, origin = item['sample_rate'], item['recording_first_sample']
        checked.append(dict(item_id=identity, target_text=item['target_text'], target_scope=item['target_scope'],
                            usage=item['usage'], overlap=item['overlap'], source_id=item['source_id'],
                            recording=item['recording'], speaker=item['speaker'],
                            usage_reviewer=item['usage_reviewer'], boundary_reviewer=reviewer.strip(),
                            status=status, selected_samples=samples, answers=answers, notes=update['notes'],
                            original_usage_or_overlap_conflict=conflict,
                            boundary_samples=expected,
                            source_boundary_samples=[origin+n for n in samples] if accepted else None,
                            boundary_seconds=[n/rate for n in samples] if accepted else None,
                            previous_feedback=item['prior_feedback'],
                            requires_crosscheck=item['prior_feedback'] is not None or status == 'needs_review',
                            crosscheck_verified=False, boundary_error_ms=None))
    return dict(schema_version=2, reviewer=reviewer.strip(), recorded_at=recorded_at, updates=checked,
                status_counts=dict(Counter(r['status'] for r in checked)),
                untouched_item_ids=[identity for identity in items if identity not in seen],
                previously_accepted_item_ids=package['accepted_item_ids'], training_gate=False,
                crosscheck_verified=False, independent_evaluation_verified=False, original_review_modified=False)


def validate_feedback(feedback_path, package_path, root):
    feedback_path, package_path, root = map(lambda p: Path(p).resolve(), (feedback_path, package_path, root))
    package = json.loads(package_path.read_text())
    package_sha = digest(package_path)
    if package.get('schema_version') != 2:
        raise ValueError('Unsupported review package')
    bound = {str(root / p): h for p, h in package['input_sha256'].items()}
    for name, expected in bound.items():
        if digest(Path(name)) != expected:
            raise ValueError('Review inputs changed: ' + name)
    pilot = root / 'build/review/model-quality-pilot-v1'
    validate_package(pilot, root)
    prior = json.loads((root / package['prior_feedback_report']).read_text())
    accepted = [r['item_id'] for r in prior['updates'] if r['status'] == 'primary_auditory_partition_accepted']
    if accepted != package['accepted_item_ids'] or set(accepted) & {r['item_id'] for r in package['items']}:
        raise ValueError('Accepted prior boundaries must be retained outside this batch')
    bound[str(package_path)] = package_sha
    bound[str(feedback_path)] = digest(feedback_path)
    result = validate_payload(json.loads(feedback_path.read_text()), package, package_sha)
    if any(digest(Path(p)) != h for p, h in bound.items()):
        raise ValueError('Inputs changed during validation')
    return dict(result, validated_at=datetime.now(timezone.utc).isoformat(), input_sha256=bound)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', type=Path, required=True)
    parser.add_argument('--package', type=Path, default=Path('build/review/chinese-boundary-review-v2/package.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate_feedback(args.feedback, args.package, Path(__file__).resolve().parents[2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'counts': result['status_counts'], 'training_gate': False}))


if __name__ == '__main__':
    main()
