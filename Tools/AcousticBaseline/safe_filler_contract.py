"""Separate audible safe-filler supervision from an optional sound filter policy."""

IGNORE = -100
KEEP = 0
SAFE_FILLER = 1


def safe_filler_label(entry):
    """Accept a bound listening record; sound_identity never decides this label."""
    if entry is None or entry.get('listened') is not True:
        return IGNORE, 'missing_listening_evidence'
    clip = entry.get('selected_samples')
    source = entry.get('source_samples')
    if clip is None or source is None:
        return IGNORE, 'unconfirmed_interval'
    for interval in (clip, source):
        if (len(interval) != 2 or any(type(v) is not int for v in interval)
                or not 0 <= interval[0] < interval[1]):
            raise ValueError('Invalid confirmed sample interval')
    if clip[1] - clip[0] != source[1] - source[0]:
        raise ValueError('Source and clip interval lengths differ')
    usage, overlap, scope = (entry.get(key) for key in ('usage', 'overlap', 'scope'))
    if overlap == 'yes':
        return KEEP, 'overlapping_speech'
    if usage in ('semantic', 'backchannel', 'non_target'):
        return KEEP, 'explicit_protected_usage'
    if overlap != 'no':
        return IGNORE, 'uncertain_overlap'
    if usage == 'filler' and scope == 'target_sound':
        return SAFE_FILLER, 'confirmed_safe_filler'
    return IGNORE, 'unconfirmed_usage_or_scope'


def policy_allows(semantic_decision, sound_identity=None, *, enabled_sounds=None):
    """Apply a policy after the model's confidence and interval safety checks.

    None enables all safe fillers without requiring a phonetic decision.
    A restricted set requires a separately confident sound identity.
    """
    if semantic_decision not in (IGNORE, KEEP, SAFE_FILLER):
        raise ValueError('Unknown safe-filler decision')
    return semantic_decision == SAFE_FILLER and (
        enabled_sounds is None or sound_identity in enabled_sounds)
