"""Observed source coordinates and explicit masks for the proposed four-bin head."""
import numpy as np

RATE = 16000
HOP = 1280
POSITIONS = 26
DIMENSIONS = 1024


def cells(end):
    if type(end) is not int or end < HOP or end % HOP:
        raise ValueError('Need a complete observed80ms source block')
    return [{'cell_start': end - HOP + i * 320, 'cell_end': end - HOP + (i + 1) * 320} for i in range(4)]


def pack_numpy(sequence, last_real_index):
    if (sequence.ndim != 2 or sequence.shape[1] != DIMENSIONS or sequence.dtype != np.float32
            or type(last_real_index) is not int or not 0 <= last_real_index < len(sequence)
            or last_real_index + 1 > POSITIONS):
        raise ValueError('Need the actual full sequence and an admitted real position')
    result = np.zeros((1, DIMENSIONS, POSITIONS), np.float32)
    result[0, :, -(last_real_index + 1):] = sequence[:last_real_index + 1].T
    return result


def slice_pcm(raw, end):
    if end > len(raw) or end < HOP or end % HOP:
        raise ValueError('Cannot read beyond arrived source')
    return raw[max(0, end - 32000):end].copy()


def positive_bin(first, last, targets, protected):
    if any(a < last and first < b for a, b in protected):
        return False
    return any(a <= first < last <= b for a, b in targets)
