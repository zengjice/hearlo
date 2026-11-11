"""20ms trailing log-Mel windows, 10ms hop; no per-recording normalization."""

import numpy as np

SAMPLE_RATE = 16000
HOP = 160
WINDOW = 320
BINS = 40


def mel_filters():
    frequencies = np.arange(257) * SAMPLE_RATE / 512
    low = 2595 * np.log10(1 + 60 / 700)
    high = 2595 * np.log10(1 + 7600 / 700)
    centers = 700 * (10 ** (np.linspace(low, high, BINS + 2) / 2595) - 1)
    filters = np.zeros((257, BINS), dtype=np.float32)
    for i in range(BINS):
        filters[:, i] = np.maximum(0, np.minimum((frequencies - centers[i]) / (centers[i + 1] - centers[i]),
                                                (centers[i + 2] - frequencies) / (centers[i + 2] - centers[i + 1])))
    return filters


FILTERS = mel_filters()
HANN = np.hanning(WINDOW).astype(np.float32)


class StreamingFeatures:
    def __init__(self):
        self.previous = np.zeros(WINDOW - HOP, dtype=np.float32)

    def push(self, block):
        if block.shape != (HOP,) or block.dtype != np.float32:
            raise ValueError("Expected 10ms mono float32 at 16kHz")
        window = np.concatenate((self.previous, block))
        self.previous = window[HOP:].copy()
        spectrum = np.abs(np.fft.rfft(window * HANN, n=512)) ** 2
        return np.log(np.maximum(spectrum @ FILTERS, 1e-8)).astype(np.float32)


def extract(audio):
    count = len(audio) // HOP
    if count == 0:
        return np.empty((0, BINS), dtype=np.float32)
    padded = np.pad(audio[:count * HOP], (WINDOW - HOP, 0))
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    features = []
    for offset in range(0, len(windows), 4096):
        spectrum = np.abs(np.fft.rfft(windows[offset:offset + 4096] * HANN, n=512)) ** 2
        features.append(np.log(np.maximum(spectrum @ FILTERS, 1e-8)).astype(np.float32))
    return np.concatenate(features)
