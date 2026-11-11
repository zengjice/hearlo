"""Record an explicit reviewer correction without changing earlier feedback."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from import_adjusted_boundary_feedback import validate_payload as validate_v2
from quality_review import digest, validate_package


def validate_payload(feedback, package, package_sha256):
    if (feedback.get('schema_version') != 3 or package.get('schema_version') != 3
            or feedback.get('previous_feedback_sha256') != package.get('latest_feedback_sha256')):
        raise ValueError('Wrong resolution version or previous feedback')
    adapted = copy.deepcopy(package)
    items = {row['item_id']: row for row in adapted['items']}
    for update in feedback.get('updates', []):
        reaffirm = update.get('reaffirm_unchanged_boundary')
        reason = update.get('correction_reason')
        if type(reaffirm) is not bool or not isinstance(reason, str):
            raise ValueError('Explicit correction flag and reason are required')
        item = items.get(update.get('item_id'))
        if item is None:
            raise ValueError('Unknown resolution item')
        if reaffirm:
            if (not item['must_adjust_rejected_interval']
                    or update.get('selected_samples') != item['initial_samples']
                    or update.get('answers') != dict(complete='yes', extra_words='no', residual='no')
                    or update.get('original_usage_or_overlap_conflict') is not False
                    or not reason.strip()):
                raise ValueError('Reaffirming unchanged boundaries requires clear answers and an explicit reason')
            item['must_adjust_rejected_interval'] = False
    v2 = copy.deepcopy(feedback)
    v2['schema_version'] = 2
    result = validate_v2(v2, adapted, package_sha256)
    for source, row in zip(feedback['updates'], result['updates'], strict=True):
        row['reaffirm_unchanged_boundary'] = source['reaffirm_unchanged_boundary']
        row['correction_reason'] = source['correction_reason'].strip()
        row['previous_feedback_sha256'] = package['latest_feedback_sha256']
    return dict(result, schema_version=3, previous_feedback_sha256=package['latest_feedback_sha256'])


def validate_feedback(feedback_path, package_path, root):
    feedback_path, package_path, root = map(lambda p: Path(p).resolve(), (feedback_path, package_path, root))
    package = json.loads(package_path.read_text())
    if package.get('schema_version') != 3:
        raise ValueError('Unsupported resolution package')
    bindings = {str(root / name): value for name, value in package['input_sha256'].items()}
    bindings[str(package_path)] = digest(package_path)
    bindings[str(feedback_path)] = digest(feedback_path)
    for path, expected in bindings.items():
        if digest(Path(path)) != expected:
            raise ValueError('Review source changed: ' + path)
    validate_package(root / 'build/review/model-quality-pilot-v1', root)
    previous_path = root / package['latest_feedback_report']
    if digest(previous_path) != package['latest_feedback_sha256']:
        raise ValueError('Previous feedback changed')
    previous = json.loads(previous_path.read_text())
    previous_rows = {row['item_id']: row for row in previous['updates']}
    labels = json.loads((root / package['accepted_labels_report']).read_text())['labels']
    accepted = sorted(k for k, row in labels.items() if row['primary_accepted'])
    if accepted != package['accepted_item_ids']:
        raise ValueError('Accepted label set changed')
    for item in package['items']:
        if item['item_id'] in accepted or item['prior_feedback'] != previous_rows[item['item_id']]:
            raise ValueError('Resolution must retain prior feedback and exclude accepted items')
    result = validate_payload(json.loads(feedback_path.read_text()), package, digest(package_path))
    for path, expected in bindings.items():
        if digest(Path(path)) != expected:
            raise ValueError('Inputs changed during validation')
    return dict(result, validated_at=datetime.now(timezone.utc).isoformat(), input_sha256=bindings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', type=Path, required=True)
    parser.add_argument('--package', type=Path, default=Path('build/review/chinese-boundary-resolution-v3/package.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate_feedback(args.feedback, args.package, Path(__file__).resolve().parents[2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'counts': result['status_counts'], 'training_gate': False}))


if __name__ == '__main__':
    main()
