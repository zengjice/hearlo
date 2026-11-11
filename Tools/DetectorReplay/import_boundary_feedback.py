"""Validate exported listening feedback; keep original labels and audio unchanged."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import wave

from quality_review import digest, validate_package


def validate_feedback(feedback_path, review, proposals, root):
    feedback_path, review, proposals = map(lambda p: Path(p).resolve(), (feedback_path, review, proposals))
    if review.parent != proposals.parent:
        raise ValueError('Review and proposal directories must share the export audio root')
    base = validate_package(review, root)
    bound = dict(base['input_sha256'])
    bound[str(feedback_path)] = digest(feedback_path)
    feedback = json.loads(feedback_path.read_text())
    if feedback.get('schema_version') != 1:
        raise ValueError('Unsupported feedback schema')
    for key, filename in [('base_review_sha256', 'review.csv'), ('base_manifest_sha256', 'manifest.json')]:
        if feedback.get(key) != bound[str(review / filename)]:
            raise ValueError(f'Stale or mismatched {key}; do not merge against changed inputs')
    reviewer = feedback.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('A boundary reviewer is required')
    if feedback.get('confirmation_method') != 'Reviewer confirms listening to original and before/target/after clips':
        raise ValueError('Missing listening attestation')
    if (feedback.get('boundary_error_ms') is not None or feedback.get('crosscheck_verified') is not False
            or feedback.get('training_gate') is not False):
        raise ValueError('This export cannot claim timing accuracy, crosscheck or training approval')
    recorded_at = feedback.get('recorded_at')
    if not isinstance(recorded_at, str) or datetime.fromisoformat(recorded_at.replace('Z', '+00:00')).tzinfo is None:
        raise ValueError('Feedback needs a timestamp with timezone')
    updates = feedback.get('updates')
    if not isinstance(updates, list) or not updates:
        raise ValueError('Feedback must contain at least one answered item')
    manifest = json.loads((review / 'manifest.json').read_text())
    items = {item['item_id']: item for item in manifest['items_manifest']}
    with (review / 'review.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = {row['item_id']: row for row in csv.DictReader(stream)}
    checked, seen = [], set()
    for update in updates:
        identity = update.get('item_id')
        if not isinstance(identity, str) or identity not in items or identity in seen:
            raise ValueError('Unknown or duplicate feedback item')
        seen.add(identity)
        item, row = items[identity], rows[identity]
        if (item['language'] != 'zh' or row['review_usage'] not in ('filler', 'semantic')
                or row['review_overlap'] != 'no'):
            raise ValueError(f'{identity}: feedback does not match the Chinese boundary task')
        if row['review_start_clip_sec'] or row['review_end_clip_sec']:
            raise ValueError(f'{identity}: existing boundaries must not be replaced by this import')
        path = proposals / identity / 'proposal.json'
        bound[str(path)] = digest(path)
        if update.get('proposal_sha256') != bound[str(path)]:
            raise ValueError(f'{identity}: proposal changed')
        proposal = json.loads(path.read_text())
        if proposal.get('id') != identity or proposal.get('valid_proposal') is not True or proposal.get('reviewed') is not False:
            raise ValueError(f'{identity}: invalid proposal identity or state')
        interval = proposal['proposed_interval_in_review_samples']
        frames = item['last_sample_exclusive'] - item['first_sample']
        if (len(interval) != 2 or any(type(n) is not int for n in interval)
                or not 0 <= interval[0] < interval[1] <= frames
                or update.get('candidate_samples') != interval
                or any(type(n) is not int for n in update['candidate_samples'])):
            raise ValueError(f'{identity}: candidate sample coordinates differ')
        source = review / item['file']
        expected_audio = {str(source.relative_to(review.parent)): bound[str(source)]}
        previews = proposal['previews']
        if {entry['file'] for entry in previews} != {'1-before.wav', '2-candidate.wav', '3-after.wav'} or len(previews) != 3:
            raise ValueError(f'{identity}: expected before/target/after previews')
        for preview in previews:
            audio = path.parent / preview['file']
            bound[str(audio)] = digest(audio)
            if bound[str(audio)] != preview['sha256']:
                raise ValueError(f'{identity}: preview audio changed')
            expected_audio[str(audio.relative_to(review.parent))] = bound[str(audio)]
            first, last = preview['source_samples']
            if not 0 <= first < last <= frames:
                raise ValueError(f'{identity}: invalid preview coordinates')
            if preview['file'] == '2-candidate.wav' and [first, last] != interval:
                raise ValueError(f'{identity}: target preview differs from candidate')
            if ((preview['file'] == '1-before.wav' and last != interval[0])
                    or (preview['file'] == '3-after.wav' and first != interval[1])):
                raise ValueError(f'{identity}: neighboring preview is not adjacent to target')
            with wave.open(str(audio)) as wav, wave.open(str(source)) as original:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
                        original.getframerate(), original.getnchannels(), original.getsampwidth(), last - first):
                    raise ValueError(f'{identity}: preview format or frame count changed')
                original.setpos(first)
                if wav.readframes(last - first) != original.readframes(last - first):
                    raise ValueError(f'{identity}: preview PCM differs from original')
        if update.get('audio_sha256') != expected_audio:
            raise ValueError(f'{identity}: exported audio references differ')
        answers = update.get('answers', {})
        if set(answers) != {'complete', 'extra_words', 'residual'} or any(
                value not in (None, 'yes', 'no', 'uncertain') for value in answers.values()):
            raise ValueError(f'{identity}: invalid listening answers')
        conflict = update.get('original_usage_or_overlap_conflict')
        if type(conflict) is not bool or not isinstance(update.get('notes'), str):
            raise ValueError(f'{identity}: invalid conflict or notes')
        accepted = answers == dict(complete='yes', extra_words='no', residual='no') and not conflict
        concern = (conflict or 'uncertain' in answers.values() or answers['complete'] == 'no'
                   or answers['extra_words'] == 'yes' or answers['residual'] == 'yes')
        status = 'primary_auditory_partition_accepted' if accepted else ('needs_review' if concern else 'incomplete')
        uncertain = True if concern else (False if accepted else None)
        expected_group = 'isolated_filler_boundaries' if row['review_usage'] == 'filler' else 'semantic_boundaries'
        times = [n / item['sample_rate'] for n in interval]
        fields = update.get('fields')
        expected_fields = dict(zip(('review_start_clip_sec', 'review_end_clip_sec'), times if accepted else (None, None)))
        if (update.get('status') != status or update.get('boundary_uncertain') is not uncertain
                or update.get('group') != expected_group or fields != expected_fields):
            raise ValueError(f'{identity}: exported decision does not match answers and source coordinates')
        if accepted and any(type(value) not in (int, float) or not math.isfinite(value) for value in fields.values()):
            raise ValueError(f'{identity}: boundaries must be finite numbers')
        origin = item['first_sample'] / item['sample_rate']
        checked.append(dict(item_id=identity, source_id=item['source_id'], recording=item['recording'],
                            speaker=item['speaker'], group=item['group'], usage=row['review_usage'],
                            overlap=row['review_overlap'], usage_reviewer=row['reviewer'],
                            boundary_reviewer=reviewer.strip(), status=status, answers=answers,
                            original_usage_or_overlap_conflict=conflict, notes=update['notes'],
                            start_clip_seconds=times[0] if accepted else None,
                            end_clip_seconds=times[1] if accepted else None,
                            start_source_seconds=origin + times[0] if accepted else None,
                            end_source_seconds=origin + times[1] if accepted else None,
                            original_crosscheck_needed=row['crosscheck_needed'],
                            crosscheck_verified=False, boundary_error_ms=None))
    if not all(digest(Path(name)) == value for name, value in bound.items()):
        raise ValueError('Inputs changed during validation')
    return dict(schema_version=1, validated_at=datetime.now(timezone.utc).isoformat(),
                reviewer=reviewer.strip(), recorded_at=recorded_at, updates=checked,
                status_counts=dict(Counter(row['status'] for row in checked)),
                untouched_item_ids=[identity for identity in items if identity not in seen],
                input_sha256=bound, training_gate=False, independent_evaluation_verified=False,
                crosscheck_verified=False, boundary_error_ms=None, original_review_modified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', type=Path, required=True)
    parser.add_argument('--review', type=Path, default=Path('build/review/model-quality-pilot-v1'))
    parser.add_argument('--proposals', type=Path, default=Path('build/review/chinese-boundary-proposals-v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate_feedback(args.feedback, args.review, args.proposals, Path(__file__).resolve().parents[2])
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(encoded)
    print(json.dumps({'output': str(args.output), 'counts': result['status_counts'], 'training_gate': False}))


if __name__ == '__main__':
    main()
