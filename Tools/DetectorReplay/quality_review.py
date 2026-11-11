"""Validate the bilingual pilot without modifying labels or admitting training data."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
import wave


SOURCE_FIELDS = (
    'item_id', 'language', 'audio_file', 'hint_text', 'hint_character',
    'hint_character_offset', 'hint_start_clip_sec', 'hint_end_clip_sec',
    'clip_duration_sec', 'clip_origin_sec', 'source_id',
)
REVIEW_FIELDS = (
    'review_usage', 'review_start_clip_sec', 'review_end_clip_sec',
    'review_overlap', 'reviewer', 'crosscheck_needed', 'notes',
)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def source_fields(item):
    origin = item['first_sample'] / item['sample_rate']
    duration = (item['last_sample_exclusive']-item['first_sample']) / item['sample_rate']
    return dict(item_id=item['item_id'], language=item['language'], audio_file=item['file'],
                hint_text=item['hint_text'], hint_character=item['character'],
                hint_character_offset=item['character_offset'],
                hint_start_clip_sec=f'{item["source_start"]-origin:.6f}',
                hint_end_clip_sec=f'{item["source_end"]-origin:.6f}',
                clip_duration_sec=f'{duration:.6f}', clip_origin_sec=f'{origin:.6f}',
                source_id=item['source_id'])


def validate_row(row, item):
    identity = item['item_id']
    if any(row[k] != v for k,v in source_fields(item).items()):
        raise ValueError(f'{identity}: source columns changed; edit only review fields')
    review = {key:row[key].strip() for key in REVIEW_FIELDS}
    for key, allowed in [
        ('review_usage', {'filler', 'semantic', 'backchannel', 'non_target', 'uncertain'}),
        ('review_overlap', {'yes', 'no', 'uncertain'}),
        ('crosscheck_needed', {'yes', 'no'}),
    ]:
        if review[key] and review[key] not in allowed:
            raise ValueError(f'{identity}: invalid {key}: {review[key]}')
    origin = item['first_sample'] / item['sample_rate']
    duration = (item['last_sample_exclusive']-item['first_sample']) / item['sample_rate']
    times = []
    for key in ['review_start_clip_sec', 'review_end_clip_sec']:
        number = float(review[key]) if review[key] else None
        if number is not None and (not math.isfinite(number) or not 0 <= number <= duration):
            raise ValueError(f'{identity}: {key} must use seconds within this clip (0–{duration})')
        times.append(number)
    start, end = times
    if start is not None and end is not None and start >= end:
        raise ValueError(f'{identity}: reviewed start must precede end')
    required = ['review_usage', 'review_overlap', 'reviewer', 'crosscheck_needed']
    if review['review_usage'] in {'filler', 'semantic'} or any(t is not None for t in times):
        required += ['review_start_clip_sec', 'review_end_clip_sec']
    if review['crosscheck_needed'] == 'yes' or 'uncertain' in (review['review_usage'], review['review_overlap']):
        required.append('notes')
    missing = [key for key in required if not review[key]]
    if not any(review.values()):
        status = 'pending'
    elif missing:
        status = 'incomplete'
    elif review['crosscheck_needed'] == 'yes':
        status = 'needs_crosscheck'
    elif 'uncertain' in (review['review_usage'], review['review_overlap']):
        status = 'uncertain'
    else:
        status = 'primary_reviewed'
    default_targets = {'en': {'uh', 'um'}, 'zh': {'呃', '额'}}
    eligible = (status == 'primary_reviewed' and review['review_usage'] == 'filler'
                and review['review_overlap'] == 'no'
                and item['character'].casefold() in default_targets[item['language']])
    # Source coordinates use the exact sample origin, never the rounded CSV hint.
    return dict(item_id=identity, source_id=item['source_id'], language=item['language'],
                recording=item['recording'], speaker=item['speaker'], group=item['group'],
                status=status, missing_fields=missing, primary_annotation_complete=not missing,
                review=review, start_clip_seconds=start, end_clip_seconds=end,
                start_source_seconds=origin+start if start is not None else None,
                end_source_seconds=origin+end if end is not None else None,
                isolated_default_filler_candidate=eligible,
                evidence='none' if status == 'pending' else 'primary_review_entry',
                crosscheck_verified=False)


def validate_package(directory, root):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    plan_path, manifest_path, sheet_path = [directory/name for name in ['plan.json', 'manifest.json', 'review.csv']]
    plan = json.loads(plan_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    items = manifest['items_manifest']
    if len(items) != manifest['items'] or len(items) != len(plan['selected']):
        raise ValueError('Plan/manifest row count mismatch')
    if len({item['source_id'] for item in items}) != len(items):
        raise ValueError('Duplicate source candidate in manifest')
    bound = {str(path):digest(path) for path in [plan_path, manifest_path, sheet_path]}
    originals = {}
    for item, selected in zip(items, plan['selected']):
        if any(item.get(k) != v for k,v in selected.items()):
            raise ValueError(f'{item["item_id"]}: manifest differs from frozen selection')
        source = (root/item['audio_file']).resolve()
        clip = (directory/item['file']).resolve()
        if source not in originals:
            bound[str(source)] = digest(source)
            with wave.open(str(source), 'rb') as wav:
                originals[source] = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes())
        if bound[str(source)] != item['source_sha256']:
            raise ValueError(f'Original audio changed: {source}')
        rate, channels, width, frames = originals[source]
        first, last = item['first_sample'], item['last_sample_exclusive']
        expected_first = max(0, math.floor((item['source_start']-plan['context_seconds'])*rate))
        expected_last = min(frames, math.ceil((item['source_end']+plan['context_seconds'])*rate))
        if (first, last) != (expected_first, expected_last) or not 0 <= first < last <= frames:
            raise ValueError(f'{item["item_id"]}: crop does not match frozen source interval')
        if item['sample_rate'] != rate or item['channels'] != channels:
            raise ValueError(f'{item["item_id"]}: manifest audio format mismatch')
        bound[str(clip)] = digest(clip)
        if bound[str(clip)] != item['sha256']:
            raise ValueError(f'Review audio changed: {clip}')
        with wave.open(str(clip), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (rate, channels, width, last-first):
                raise ValueError(f'{item["item_id"]}: crop format/frame count mismatch')
            pcm = wav.readframes(last-first)
        with wave.open(str(source), 'rb') as wav:
            wav.setpos(first)
            if wav.readframes(last-first) != pcm:
                raise ValueError(f'{item["item_id"]}: crop PCM differs from original')
    with sheet_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(SOURCE_FIELDS+REVIEW_FIELDS):
            raise ValueError('Unexpected review columns')
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Review CSV has missing or extra cells')
    by_id = {item['item_id']:item for item in items}
    if (len(by_id) != len(items) or len(rows) != len(items)
            or len({r['item_id'] for r in rows}) != len(rows)
            or {r['item_id'] for r in rows} != set(by_id)):
        raise ValueError('Review rows missing, duplicated or unknown')
    if digest(sheet_path) != bound[str(sheet_path)]:
        raise ValueError('Review sheet changed during validation; rerun after saving')
    checked = [validate_row(row, by_id[row['item_id']]) for row in rows]
    return dict(schema_version=1, time=datetime.now(timezone.utc).isoformat(),
                validator_sha256=digest(Path(__file__)), input_sha256=bound,
                status_counts=dict(Counter(row['status'] for row in checked)),
                complete_primary_rows=sum(row['primary_annotation_complete'] for row in checked),
                isolated_default_filler_candidates=sum(row['isolated_default_filler_candidate'] for row in checked),
                rows=checked, training_gate=False, independent_evaluation_verified=False,
                paired_agreement=None,
                notes='Annotation validation only. Unknown/overlapping/unresolved samples are not positive candidates; no labels or training data are modified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, default=Path('build/review/model-quality-pilot-v1'))
    parser.add_argument('--output', type=Path, default=Path('build/reports/model-quality-pilot-reviewed.json'))
    args = parser.parse_args()
    result = validate_package(args.review, Path(__file__).resolve().parents[2])
    if str(args.output.resolve()) in result['input_sha256']:
        raise ValueError('Output must not replace review inputs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent,
                                     prefix=args.output.name+'.', suffix='.partial', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    temporary.replace(args.output)
    print(json.dumps(dict(output=str(args.output), counts=result['status_counts'],
                          positive_candidates=result['isolated_default_filler_candidates'], training_gate=False)))


if __name__ == '__main__':
    main()
