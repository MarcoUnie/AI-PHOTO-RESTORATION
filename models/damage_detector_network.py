"""U-Net that predicts damaged pixels from a photograph."""

import torch
from torch import nn


class _DoubleConv(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class DamageDetectorUNet(nn.Module):
    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels debe ser como mínimo 4")
        channels = base_channels
        self.encoder1 = _DoubleConv(3, channels)
        self.encoder2 = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            _DoubleConv(channels * 2, channels * 2),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 4, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            _DoubleConv(channels * 4, channels * 4),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels * 4, channels * 8, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            _DoubleConv(channels * 8, channels * 8),
        )
        self.up3 = nn.ConvTranspose2d(channels * 8, channels * 4, 2, stride=2)
        self.decoder3 = _DoubleConv(channels * 8, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, stride=2)
        self.decoder2 = _DoubleConv(channels * 4, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.decoder1 = _DoubleConv(channels * 2, channels)
        self.output = nn.Conv2d(channels, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image debe tener forma BCHW con 3 canales")
        height, width = image.shape[-2:]
        padded_height = (-height) % 8
        padded_width = (-width) % 8
        inputs = image
        if padded_height or padded_width:
            inputs = nn.functional.pad(
                inputs,
                (0, padded_width, 0, padded_height),
                mode="replicate",
            )
        level1 = self.encoder1(inputs)
        level2 = self.encoder2(level1)
        level3 = self.encoder3(level2)
        middle = self.bottleneck(level3)
        decoded3 = self.decoder3(torch.cat((self.up3(middle), level3), dim=1))
        decoded2 = self.decoder2(torch.cat((self.up2(decoded3), level2), dim=1))
        decoded1 = self.decoder1(torch.cat((self.up1(decoded2), level1), dim=1))
        return torch.sigmoid(self.output(decoded1))[..., :height, :width]
