"""Commit confirmed source intervals once; never revise already seen audio cells."""
import math
import numpy as np

RATE = 16000
BUFFER = 1600
CONFIRMATION = 480
GAIN = 10 ** (-18 / 20)


class ActionPolicy:
    def __init__(self, threshold, target_classes=(1,)):
        if not 0 <= threshold <= 1 or not target_classes or min(target_classes) < 0:
            raise ValueError('Invalid action threshold or target classes')
        self.threshold = threshold
        self.target_classes = frozenset(target_classes)
        self.last_end = 0
        self.run_start = None
        self.last_ready = 0.

    def push(self, cells, probabilities, available_at):
        p = np.asarray(probabilities)
        if (p.ndim != 2 or p.shape[0] != len(cells) or max(self.target_classes) >= p.shape[1]
                or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
                or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5)):
            raise ValueError('Invalid action probabilities')
        if not math.isfinite(available_at) or available_at < self.last_ready:
            raise ValueError('Action availability must be finite and monotonic')
        previous = -1
        for cell in cells:
            a, b = cell['cell_start'], cell['cell_end']
            if (type(a) is not int or type(b) is not int or not 0 <= a < b
                    or a < previous or b > available_at * RATE + 1e-6):
                raise ValueError('Invalid or unavailable source cell')
            if a < self.last_end < b:
                raise ValueError('Partially overlapping committed cell')
            previous = b
        spans = []
        for cell, scores in zip(cells, p):
            a, b = cell['cell_start'], cell['cell_end']
            if b <= self.last_end:
                continue
            if a != self.last_end:
                self.run_start = None
            winner = int(scores.argmax())
            if winner in self.target_classes and scores[winner] >= self.threshold:
                if self.run_start is None:
                    self.run_start = a
                if b - self.run_start >= CONFIRMATION:
                    spans.append({'start': max(self.run_start, b - BUFFER), 'end': b,
                                  'available_at': float(available_at), 'gain': GAIN})
            else:
                self.run_start = None
            self.last_end = b
        self.last_ready = available_at
        return spans
