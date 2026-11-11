"""Bind human range checks to separate, explicitly machine-generated proposals."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

SCHEMA = 'hearlo-assisted-boundary-v1'
PACKAGE_SCHEMA = 'hearlo-assisted-boundary-package-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_package(path, packages):
    path = Path(path)
    if not path.exists():
        return None
    package = json.loads(path.read_text())
    if package.get('schema') != PACKAGE_SCHEMA or package.get('training_gate') is not False:
        raise ValueError('Invalid assisted boundary package')
    for source, expected in package['input_sha256'].items():
        if digest(source) != expected:
            raise ValueError('Assisted review input changed: ' + source)
    known = {(p['id'], i['candidate_id']): (p, i) for p in packages for i in p['items']}
    seen = set()
    for item in package['items']:
        key = (item['package_id'], item['candidate_id'])
        if key in seen or key not in known:
            raise ValueError('Unknown or duplicate assisted item')
        seen.add(key)
        parent, original = known[key]
        if item['package_sha256'] != parent['package_sha256']:
            raise ValueError('Assisted material version changed')
        for name in ['audio_sha256', 'sample_rate', 'frames', 'source_start_sample', 'audio_url']:
            if item[name] != original[name]:
                raise ValueError('Assisted source coordinates or audio changed')
        proposed = item['proposed_samples']
        if proposed is not None:
            a, b = proposed
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= item['frames']:
                raise ValueError('Invalid proposed range')
        elif item.get('range_status') != 'unresolved':
            raise ValueError('Missing range must remain explicitly unresolved')
        proposal = json.loads(Path(item['proposal_path']).read_text())
        if (digest(item['proposal_path']) != item['proposal_sha256']
                or proposal['candidate_id'] != item['candidate_id']
                or proposal['proposed_samples'] != item['proposed_samples']
                or proposal['human_boundary_confirmed'] is not False):
            raise ValueError('Machine proposal differs from review package')
        if 'original_proposed_samples' in item and any(
                proposal.get(key) != item[key] for key in ['original_proposed_samples', 'tail_extension']):
            raise ValueError('Tail suggestion provenance differs from review package')
    return {'package': package, 'package_sha256': digest(path), 'path': str(path)}


def public_package(loaded):
    return {'package_sha256': loaded['package_sha256'], 'model': loaded['package']['model'],
            **{key: loaded['package'][key] for key in ['previous_package_sha256', 'priority_review', 'review_intro'] if key in loaded['package']},
            'items': [{**{key: item[key] for key in ['package_id', 'candidate_id', 'audio_url', 'audio_sha256', 'sample_rate', 'frames',
                      'proposed_samples', 'text', 'target_text_hint', 'target_offset', 'human_usage', 'human_overlap',
                      'human_reviewers']},
                       **{key: item[key] for key in ['suggested_usage', 'suggested_sound_identity', 'suggestion_basis',
                           'target_scope', 'original_index', 'preview_samples', 'range_status', 'existing_review',
                           'allow_usage_revision', 'original_proposed_samples', 'tail_extension',
                           'requires_mixed_confirmation', 'review_priority'] if key in item}}
                      for item in loaded['package']['items']]}


def check_inputs(loaded):
    for source, expected in loaded['package']['input_sha256'].items():
        if digest(source) != expected:
            raise ValueError('初标来源有变化，请先保留草稿。')


def validate_feedback(payload, loaded, *, verify_inputs=True):
    if (payload.get('schema') != SCHEMA or payload.get('package_sha256') != loaded['package_sha256']
            or payload.get('confirmed') is not True):
        raise ValueError('请确认听音，并使用当前机器初标版本。')
    reviewer = payload.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
        raise ValueError('请填写复核者代号。')
    if verify_inputs:
        check_inputs(loaded)
    known = {(i['package_id'], i['candidate_id']): i for i in loaded['package']['items']}
    updates, seen = [], set()
    if not isinstance(payload.get('updates'), list) or not payload['updates']:
        raise ValueError('请先回答至少一条。')
    for answer in payload['updates']:
        key = (answer.get('package_id'), answer.get('candidate_id'))
        if key not in known or key in seen:
            raise ValueError('条目未知或重复。')
        seen.add(key)
        item = known[key]
        if answer.get('listened') is not True:
            raise ValueError('请确认已听原声、建议范围及前后。')
        verdict = answer.get('verdict')
        if verdict not in {'accept', 'adjust', 'uncertain'}:
            raise ValueError('请选择切分是否合适。')
        sound = answer.get('sound_identity', '')
        if sound not in {'', 'e', 'en', 'um', 'uh', 'er', 'erm', 'other', 'uncertain'}:
            raise ValueError('声音类型不正确。')
        notes = answer.get('notes', '')
        if not isinstance(notes, str) or len(notes) > 4000:
            raise ValueError('备注最多4000字。')
        selected = answer.get('selected_samples', item['proposed_samples'])
        if selected is not None and (not isinstance(selected, list) or len(selected) != 2
                or any(type(n) is not int for n in selected)
                or not 0 <= selected[0] < selected[1] <= item['frames']):
            raise ValueError('微调范围必须在原声片段内，且起点早于终点。')
        if verdict == 'accept' and selected is None:
            raise ValueError('本条尚未定位，请先选择范围，或标为需要调整／不确定。')
        accepted = selected if verdict == 'accept' else None
        update = {'package_id': key[0], 'candidate_id': key[1], 'verdict': verdict,
                        'boundary_status': 'primary_boundary_confirmed' if verdict == 'accept' else 'needs_review',
                        'boundary_samples': accepted,
                        'source_boundary_samples': [item['source_start_sample'] + n for n in accepted] if accepted else None,
                        'sound_identity': sound, 'sound_identity_confirmed': sound not in {'', 'uncertain'},
                        'listened': True, 'notes': notes.strip(),
                        'original_human_usage': item['human_usage'], 'original_human_overlap': item['human_overlap'],
                        'usage_reviewers': item['human_reviewers'], 'audio_sha256': item['audio_sha256'],
                        'proposal_path': item['proposal_path'], 'proposal_sha256': item['proposal_sha256'],
                        'machine_proposed_samples': item['proposed_samples'],
                        'annotation_method': 'machine_proposal_with_human_range_check',
                        'crosscheck_verified': False, 'boundary_error_ms': None}
        if 'original_proposed_samples' in item:
            update.update(original_machine_proposed_samples=item['original_proposed_samples'],
                          tail_extension=item['tail_extension'])
        if item.get('requires_mixed_confirmation'):
            language_mix = answer.get('language_mix')
            if language_mix not in {'yes', 'no', 'uncertain'}:
                raise ValueError('请确认原声是否同时含中文和英文，或选择不确定。')
            update['reviewed_language_mix'] = language_mix
        if 'selected_samples' in answer:
            update['selected_samples'] = selected
            if selected != item['proposed_samples']:
                update['annotation_method'] = ('human_range_with_machine_unresolved' if item['proposed_samples'] is None
                                               else 'machine_proposal_with_human_range_adjustment')
        revision = item.get('allow_usage_revision') is True
        if item['human_usage'] is None or item['human_overlap'] is None or revision:
            usage = answer.get('usage') if revision or item['human_usage'] is None else item['human_usage']
            overlap = answer.get('overlap') if revision or item['human_overlap'] is None else item['human_overlap']
            if usage not in {'filler', 'semantic', 'backchannel', 'non_target', 'uncertain'}:
                raise ValueError('本条用法尚未确认，请选择用法或不确定。')
            if overlap not in {'yes', 'no', 'uncertain'}:
                raise ValueError('本条重叠尚未确认，请选择重叠情况或不确定。')
            update.update(reviewed_usage=usage, reviewed_overlap=overlap,
                          new_usage_reviewer=reviewer.strip(),
                          usage_annotation_method='text_suggestion_with_human_listening_review')
        updates.append(update)
    return {'schema': SCHEMA, 'package_sha256': loaded['package_sha256'], 'reviewer': reviewer.strip(),
            'recorded_at': datetime.now(timezone.utc).isoformat(),
            'confirmation_method': 'Reviewer confirms listening to original and proposed interval with adjacent audio',
            'updates': updates, 'training_gate': False, 'quality_accepted': False, 'crosscheck_verified': False}


def validate_saved_feedback(payload, loaded, *, verify_inputs=True):
    """Reconstruct saved answers against source proposals; never trust saved acceptance flags."""
    stamp = payload.get('recorded_at')
    if not isinstance(stamp, str) or datetime.fromisoformat(stamp.replace('Z', '+00:00')).tzinfo is None:
        raise ValueError('Saved review needs its original zoned timestamp')
    body = {'schema': payload.get('schema'), 'package_sha256': payload.get('package_sha256'),
            'reviewer': payload.get('reviewer'), 'confirmed': True, 'updates': []}
    for row in payload.get('updates', []):
        answer = {key: row[key] for key in ['package_id', 'candidate_id', 'verdict', 'sound_identity', 'listened', 'notes']}
        if 'reviewed_usage' in row:
            answer.update(usage=row['reviewed_usage'], overlap=row['reviewed_overlap'])
        if 'selected_samples' in row:
            answer['selected_samples'] = row['selected_samples']
        if 'reviewed_language_mix' in row:
            answer['language_mix'] = row['reviewed_language_mix']
        body['updates'].append(answer)
    result = validate_feedback(body, loaded, verify_inputs=verify_inputs)
    result['recorded_at'] = stamp
    if result != payload:
        raise ValueError('Saved range, provenance or qualification differs from reconstructed answers')
    return result


def saved_progress(loaded, directory):
    """Restore the most recently saved opinion; snapshots themselves remain append-only."""
    check_inputs(loaded)
    latest = {}
    for path in sorted(Path(directory).glob('*.json')):
        payload = json.loads(path.read_text())
        if payload.get('package_sha256') != loaded['package_sha256']:
            continue
        result = validate_saved_feedback(payload, loaded, verify_inputs=False)
        stamp = datetime.fromisoformat(result['recorded_at'].replace('Z', '+00:00'))
        for row in result['updates']:
            key = row['package_id'] + '/' + row['candidate_id']
            if key not in latest or stamp >= latest[key][0]:
                latest[key] = (stamp, {**row, 'reviewer': result['reviewer'], 'recorded_at': result['recorded_at']})
    return {key: value[1] for key, value in latest.items()}
