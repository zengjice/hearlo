"""Preserved independent NumPy TCN and source-envelope equations, without models."""
import numpy as np
from scipy.special import erf


def layer_norm(x, state, prefix):
    mean = x.mean(-1, keepdims=True); variance = ((x - mean)**2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + 1e-5) * state[prefix + '.weight'] + state[prefix + '.bias']


def gelu(x):
    return .5 * x * (1 + erf(x / np.sqrt(2)))


def independent_head(features, state):
    x = features.astype(np.float64).transpose(0, 2, 1)
    x = gelu(layer_norm(x, state, 'input_norm') @ state['project.weight'].T + state['project.bias'])
    for block, dilation in enumerate((1, 2, 4)):
        residual = x
        for conv in (0, 1):
            x = gelu(layer_norm(x, state, f'blocks.{block}.norms.{conv}'))
            weight = state[f'blocks.{block}.convs.{conv}.weight']; bias = state[f'blocks.{block}.convs.{conv}.bias']
            result = np.broadcast_to(bias, x.shape).copy()
            for kernel in range(3):
                lag = (2 - kernel) * dilation
                if lag:
                    result[:, lag:] += x[:, :-lag] @ weight[:, :, kernel].T
                else:
                    result += x @ weight[:, :, kernel].T
            x = result
        x += residual
    return {task: (x @ state[task + '.weight'].T + state[task + '.bias']).reshape(len(x), x.shape[1], 4, classes)
            for task, classes in (('action', 2), ('pool', 3))}


def independent_gain(count, spans):
    result = np.ones(count, np.float32)
    times = np.arange(0, count + 1600, 80, dtype=np.int64) / 16000
    for span in spans:
        callback = int(np.searchsorted(times, span['available_at'], side='left'))
        if callback == len(times):
            continue
        captured = callback * 80
        if span['end'] > captured:
            continue
        played = max(0, captured - 1600)
        if span['end'] <= played:
            continue
        start, end = max(span['start'], played), span['end']
        offset = np.arange(end - start, dtype=np.float32)
        attack = np.minimum(np.float32(1), offset / np.float32(80))
        release = np.minimum(np.float32(1), (np.float32(end - start - 1) - offset) / np.float32(160))
        curve = np.float32(1) - (np.float32(1) - np.float32(span['gain'])) * np.minimum(attack, release)
        last = min(count, end)
        if last > start:
            np.minimum(result[start:last], curve[:last - start], out=result[start:last])
    return result
