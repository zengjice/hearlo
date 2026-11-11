"""Eight 10ms decisions from one already-available native 80ms projection."""

import numpy as np
import torch
from torch import nn


class NativeStreamHead(nn.Module):
    def __init__(self, mean, std, kind):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        if self.mean.shape != (640,) or self.std.shape != (640,) or not torch.all(self.std > 0):
            raise ValueError('Expected 640 training-only normalization statistics')
        if kind == 'linear':
            self.classifier = nn.Linear(640, 16)
        elif kind == 'mlp128':
            self.classifier = nn.Sequential(nn.Linear(640, 128), nn.ReLU(), nn.Linear(128, 16))
        else:
            raise ValueError('Unknown streaming head')

    def forward(self, features):
        return self.classifier((features - self.mean) / self.std).reshape(*features.shape[:-1], 8, 2)


def subframe_targets(labels, normal, uncertain, frames):
    if labels.shape != normal.shape or labels.shape != uncertain.shape or frames * 8 > len(labels):
        raise ValueError('Native frame grid and label/protection arrays disagree')
    labels = labels[:frames * 8]
    target = ((labels >= 2) & ~normal[:len(labels)] & ~uncertain[:len(labels)]).astype(np.int64)
    target[labels == -100] = -100
    return target.reshape(frames, 8)


def expand_for_render(probabilities, step_available_at, total_subframes, extra_ms):
    if probabilities.shape != (len(step_available_at), 8, 2) or probabilities.shape[0] * 8 > total_subframes:
        raise ValueError('Expected eight chronological two-class predictions per available encoder frame')
    if extra_ms < 0 or not np.all(np.isfinite(step_available_at)) or np.any(np.diff(step_available_at) < 0):
        raise ValueError('Expected finite, ordered caller-visible availability and a nonnegative reserve')
    flat = probabilities.reshape(-1, 2)
    result = np.zeros((total_subframes, 3), dtype=np.float32)
    result[:, 0] = 1
    result[:len(flat), 0] = flat[:, 0]
    result[:len(flat), 2] = flat[:, 1]
    ready = np.full(total_subframes, np.inf)
    ready[:len(flat)] = np.repeat(step_available_at, 8) + extra_ms / 1000
    return result, ready
