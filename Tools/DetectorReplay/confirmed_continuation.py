"""Replay-only: strict three-cell entry, adjacent two-cell continuation."""


class ContinuationGate:
    def __init__(self, threshold):
        self.threshold = threshold
        self.last_end_cell = None

    def accept(self, cell, probabilities):
        first, second, guard = probabilities
        pair = min(first, second) >= self.threshold
        strict = pair and guard >= self.threshold
        adjacent = self.last_end_cell is not None and cell-2 <= self.last_end_cell
        accepted = strict or (adjacent and pair)
        if accepted:
            self.last_end_cell = cell
        return accepted
