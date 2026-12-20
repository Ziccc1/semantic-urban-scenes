"""Small masked road U-Net and the deterministic column baseline."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


class RoadUNet(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.first = conv_block(6, width)
        self.second = conv_block(width, 2 * width)
        self.middle = conv_block(2 * width, 4 * width)
        self.up_second = conv_block(6 * width, 2 * width)
        self.up_first = conv_block(3 * width, width)
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, inputs):
        first = self.first(inputs)
        second = self.second(F.max_pool2d(first, 2))
        middle = self.middle(F.max_pool2d(second, 2))
        up_second = self.up_second(torch.cat((second, F.interpolate(middle, scale_factor=2)), dim=1))
        up_first = self.up_first(torch.cat((first, F.interpolate(up_second, scale_factor=2)), dim=1))
        return self.output(up_first)[:, 0]


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RoadUNet(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["threshold"]


def rule_repair(damaged, edit, blocked):
    """Bridge a single column if observed road bounds both ends of its edit band."""
    result = damaged.copy()
    for col in np.flatnonzero(edit.any(axis=0)):
        rows = np.flatnonzero(edit[:, col])
        upper, lower = rows[0] - 1, rows[-1] + 1
        if upper >= 0 and lower < len(edit) and damaged[upper, col] and damaged[lower, col]:
            result[rows, col] |= ~blocked[rows, col]
    return result
