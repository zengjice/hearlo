"""Join validated legacy listening evidence without replacing accepted records."""
from copy import deepcopy
import re

from safe_filler_contract import safe_filler_label


CONFIRMATIONS = {
    'Reviewer confirms listening to original and before/target/after clips',
    'Reviewer confirms listening to original and chosen interval with adjacent audio',
}


def merge_primary_evidence(current, additions, *, package_id):
    """The caller must verify the addition artifact and its original-source hashes."""
    result = dict(current)
    for source in additions:
        if source.get('listened') is not True or source.get('original_confirmation_method') not in CONFIRMATIONS:
            raise ValueError('Original listening attestation required')
        for key in ('raw_feedback_sha256','clip_sha256','source_sha256'):
            if not isinstance(source.get(key),str) or not re.fullmatch('[0-9a-f]{64}',source[key]):
                raise ValueError('Bound original evidence hashes required')
        if any(source.get(key) is not False for key in ('training_gate','quality_accepted','crosscheck_verified')):
            raise ValueError('Legacy primary evidence cannot upgrade qualification')
        if source.get('scope') not in ('target_sound','semantic_word'):
            raise ValueError('Explicit confirmed scope required')
        if source.get('sound_identity') is not None or source.get('pool_label') != -100:
            raise ValueError('No inferred phonetic identity in the legacy evidence route')
        action,reason=safe_filler_label(source)
        if action < 0 or type(source.get('safe_action')) is not int or source['safe_action'] != action:
            raise ValueError('Unproven or inconsistent safe action')
        if source.get('safe_reason') != reason:
            raise ValueError('Safe-action evidence reason differs')
        candidate=source.get('source_id')
        if not isinstance(candidate,str) or not candidate:
            raise ValueError('Original candidate identity required')
        entry=deepcopy(source)
        entry.update(candidate_id=candidate,audio_sha256=source['clip_sha256'])
        key=(package_id,candidate)
        previous=result.get(key)
        if previous is not None:
            fields=('selected_samples','source_samples','usage','overlap','scope','audio_sha256')
            if any(previous.get(field) != entry.get(field) for field in fields):
                raise ValueError('Conflicting accepted evidence: '+candidate)
            continue
        result[key]=entry
    return result
