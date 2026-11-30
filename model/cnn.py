"""The step 9 CNN: 4 blocks of [conv 3x3, batch norm, ReLU, max pool 2x2] with
16, 32, 64 and 128 channels, then global average pooling and one linear output.
Input is one window, 1 x F x T (background subtracted, standardised per bin)."""
import resource

import torch
from torch import nn

CHANNELS = (16, 32, 64, 128)
OPEN_FILES = 10_240


class ChirpCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 1
        for c in CHANNELS:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.mean(dim=(2, 3))).squeeze(1)


def raise_open_files():
    """Each shard is a memory-mapped file; macOS allows 256 open files by default."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]
