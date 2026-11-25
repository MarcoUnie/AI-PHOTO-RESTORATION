"""Compact residual CNN for supervised photographic restoration."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs) * 0.1


class RestorationCNN(nn.Module):
    def __init__(self, channels: int = 32, blocks: int = 5) -> None:
        super().__init__()
        if channels < 4 or blocks < 1:
            raise ValueError("Se requieren al menos 4 canales y un bloque residual")
        self.head = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        restored = inputs + self.tail(self.body(self.head(inputs)))
        return restored.clamp(0, 1)
