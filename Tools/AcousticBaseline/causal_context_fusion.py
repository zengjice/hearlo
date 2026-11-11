"""Current causal acoustics with the most recent already-returned native context."""

import numpy as np
import torch
from torch import nn

from model import FillerTCN


def context_indices(available_at, decision_at):
    available_at, decision_at = np.asarray(available_at), np.asarray(decision_at)
    if (available_at.ndim != 1 or decision_at.ndim != 1 or
            not np.isfinite(available_at).all() or not np.isfinite(decision_at).all() or
            np.any(np.diff(available_at) < 0) or np.any(np.diff(decision_at) < 0)):
        raise ValueError('Context and decision times must be finite, ordered vectors')
    return np.searchsorted(available_at, decision_at, side='right') - 1


def gather_context(normalized, indices, decision_at):
    indices, decision_at = np.asarray(indices), np.asarray(decision_at)
    if normalized.ndim != 2 or normalized.shape[1] != 640 or indices.shape != decision_at.shape:
        raise ValueError('Expected 640-dimensional context and matching decision coordinates')
    if np.any(indices < -1) or np.any(indices >= len(normalized)):
        raise ValueError('Invalid native context index')
    result = np.zeros((*indices.shape, 642), dtype=np.float32)
    valid = indices >= 0
    result[valid, :640] = normalized[indices[valid]]
    # Source age is known without future audio; availability is already enforced by the index map.
    age = decision_at[valid] - (indices[valid] + 1) * .08
    if np.any(age < -1e-9):
        raise ValueError('Context source audio lies in the future')
    result[valid, 640] = age
    result[valid, 641] = 1
    return result


def action_targets(labels, normal, uncertain):
    if labels.shape != normal.shape or labels.shape != uncertain.shape:
        raise ValueError('Label and protection grids disagree')
    result = ((labels >= 2) & ~normal & ~uncertain).astype(np.int64)
    result[labels == -100] = -100
    return result


class CausalContextFusion(nn.Module):
    def __init__(self, acoustic_state, use_context):
        super().__init__()
        width = acoustic_state['input.weight'].shape[0]
        self.acoustic = FillerTCN(acoustic_state['mean'].reshape(-1),
                                  acoustic_state['std'].reshape(-1), width)
        self.acoustic.load_state_dict(acoustic_state)
        self.acoustic.output = nn.Identity()
        self.classifier = nn.Sequential(nn.Conv1d(width + 642, 128, 1), nn.ReLU(), nn.Conv1d(128, 2, 1))
        self.use_context = use_context

    def forward(self, acoustics, context):
        if context.shape[1] != 642 or not 0 < context.shape[2] <= acoustics.shape[2]:
            raise ValueError('Expected a context row per output time')
        current = self.acoustic(acoustics)[:, :, -context.shape[2]:]
        if not self.use_context:
            context = torch.zeros_like(context)
        return self.classifier(torch.cat((current, context), dim=1))
