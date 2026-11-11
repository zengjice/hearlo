"""Experimental local edge refinement for an already detected sound interval.

This is a replay-only acoustic heuristic, not a filler classifier. It reads only
unplayed, captured PCM and leaves boundaries alone without quiet/active contrast.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EdgeConfig:
    max_shift_ms: int = 20
    quiet_ms: int = 10
    active_ms: int = 5
    hop_ms: int = 1
    quiet_ratio: float = 0.20
    active_ratio: float = 0.35
    contrast_ratio: float = 3.0


def refine_interval(pcm, rate, start, end, played, captured, config=EdgeConfig()):
    """Return a half-open interval plus evidence, using source-sample coordinates.

    The caller must apply results at the original decision arrival. This does
    not revoke earlier commands, revise played samples, or wait for future PCM.
    """
    if rate <= 0 or not 0 <= played <= captured <= len(pcm) or not 0 <= start < end <= captured:
        raise ValueError('Invalid source interval or observation cursors')
    if end <= played:
        return start, end, {'status': 'already_played'}
    start = max(start, played)
    shift = round(rate * config.max_shift_ms / 1000)
    quiet = max(1, round(rate * config.quiet_ms / 1000))
    active = max(1, round(rate * config.active_ms / 1000))
    hop = max(1, round(rate * config.hop_ms / 1000))
    lo, hi = max(played, start - shift - quiet), min(captured, end + shift + quiet)
    local = np.asarray(pcm[lo:hi], dtype=np.float64)
    if not np.isfinite(local).all():
        raise ValueError('Non-finite observed PCM')
    if local.ndim == 2:
        # Do not mistake opposite-phase stereo speech for silence.
        energy = np.max(local * local, axis=1)
    elif local.ndim == 1:
        energy = local * local
    else:
        raise ValueError('Expected mono or interleaved-channel PCM')
    sums = np.r_[0.0, np.cumsum(energy)]

    def rms(a, b):
        if not lo <= a < b <= hi:
            return None
        return float(np.sqrt(max(0.0, sums[b-lo] - sums[a-lo]) / (b-a)))

    core = [rms(a, a+active) for a in range(start, end-active+1, hop)]
    reference = float(np.percentile(core, 75)) if core else 0.0
    if reference < 1e-5:
        return start, end, {'status': 'no_active_anchor'}

    def edge(original, entering):
        candidates = []
        for point in range(max(start if not entering else played, original-shift),
                           min(end if entering else captured, original+shift)+1, hop):
            silent = rms(point-quiet, point) if entering else rms(point, point+quiet)
            sound = rms(point, point+active) if entering else rms(point-active, point)
            if silent is None or sound is None:
                continue
            if (silent <= reference*config.quiet_ratio and sound >= reference*config.active_ratio
                    and sound >= max(1e-5, silent*config.contrast_ratio)):
                candidates.append((abs(point-original), point, silent, sound))
        if not candidates:
            return original, {'status': 'no_supported_transition'}
        _, point, silent, sound = min(candidates)
        return point, {'status': 'supported_transition', 'quiet_rms': silent, 'active_rms': sound}

    new_start, left = edge(start, True)
    new_end, right = edge(end, False)
    if new_end-new_start < 2*active:
        return start, end, {'status': 'would_remove_core'}
    assert played <= new_start < new_end <= captured
    assert abs(new_start-start) <= shift and abs(new_end-end) <= shift
    return new_start, new_end, {'status': 'adjusted' if (new_start,new_end)!=(start,end) else 'unchanged',
                              'reference_rms': reference, 'start': left, 'end': right,
                              'read_start': lo, 'read_end': hi}
