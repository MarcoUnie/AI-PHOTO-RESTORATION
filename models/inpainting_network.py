"""U-Net for filling masked regions in photographs."""

import torch
import torch.nn.functional as F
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


class _DilatedResidualBlock(nn.Module):
    """Widens the receptive field at the bottleneck without more downsampling."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.layers(inputs))


class InpaintingUNet(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels debe ser como mínimo 4")
        channels = base_channels
        self.encoder1 = _DoubleConv(4, channels)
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
            *(_DilatedResidualBlock(channels * 8, dilation) for dilation in (2, 4, 8)),
        )
        self.up3 = nn.ConvTranspose2d(channels * 8, channels * 4, 2, stride=2)
        self.decoder3 = _DoubleConv(channels * 8, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, stride=2)
        self.decoder2 = _DoubleConv(channels * 4, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.decoder1 = _DoubleConv(channels * 2, channels)
        self.output = nn.Conv2d(channels, 3, 1)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image debe tener forma BCHW con 3 canales")
        if mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[0] != image.shape[0]:
            raise ValueError("mask debe tener forma B1HW y coincidir con el batch")
        if mask.shape[2:] != image.shape[2:]:
            raise ValueError("image y mask deben tener las mismas dimensiones")

        height, width = image.shape[-2:]
        pad_height = (-height) % 8
        pad_width = (-width) % 8
        masked_image = image * (1 - mask)
        inputs = torch.cat((masked_image, mask.to(dtype=image.dtype)), dim=1)
        if pad_height or pad_width:
            inputs = F.pad(inputs, (0, pad_width, 0, pad_height), mode="replicate")

        level1 = self.encoder1(inputs)
        level2 = self.encoder2(level1)
        level3 = self.encoder3(level2)
        middle = self.bottleneck(level3)
        decoded3 = self.decoder3(torch.cat((self.up3(middle), level3), dim=1))
        decoded2 = self.decoder2(torch.cat((self.up2(decoded3), level2), dim=1))
        decoded1 = self.decoder1(torch.cat((self.up1(decoded2), level1), dim=1))
        prediction = torch.sigmoid(self.output(decoded1))
        return prediction[..., :height, :width]
