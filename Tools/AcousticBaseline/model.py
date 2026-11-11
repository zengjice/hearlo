import torch
from torch import nn
from torch.nn import functional as F

from features import BINS

LABELS = ["normal_speech", "non_speech_or_uncertain", "um", "uh", "er_or_erm"]
DILATIONS = (1, 2, 4, 8, 16)
CONTEXT = 1 + 2 * sum(DILATIONS)


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)

    def forward(self, x):
        return F.relu(x + self.conv(F.pad(x, (self.left, 0))))


class FillerTCN(nn.Module):
    def __init__(self, mean, std, width=64):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32)[None, :, None])
        self.input = nn.Conv1d(BINS, width, 1)
        self.blocks = nn.ModuleList([CausalBlock(width, dilation) for dilation in DILATIONS])
        self.output = nn.Conv1d(width, len(LABELS), 1)

    def forward(self, features):
        x = F.relu(self.input((features - self.mean) / self.std))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class LastFrame(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return torch.softmax(self.model(features)[:, :, -1], dim=1)
