"""BODIPY prediction model architectures.

Exp 0 uses the exact UNet architecture from official_baseline.ipynb, with
out_channels=1 (BODIPY only).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def double_convolution(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions, each followed by BatchNorm2d and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Exact replica of the official baseline U-Net.

    Default Exp 0 settings:
        in_channels=4 (Hoechst, Phalloidin/WGA, Brightfield, condition plane)
        out_channels=1 (BODIPY only)
        width=32, depth=4 (levels: 32, 64, 128, 256; bottleneck: 512)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        width: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        widths = [width * 2**level for level in range(depth)]

        self.down = nn.ModuleList()
        channels = in_channels
        for level_width in widths:
            self.down.append(double_convolution(channels, level_width))
            channels = level_width

        self.bottom = double_convolution(channels, channels * 2)
        channels *= 2

        self.up = nn.ModuleList()
        self.decode = nn.ModuleList()
        for level_width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(channels, level_width, 2, stride=2))
            self.decode.append(double_convolution(2 * level_width, level_width))
            channels = level_width

        self.head = nn.Conv2d(channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        x = self.bottom(x)

        for up, decode, skip in zip(self.up, self.decode, reversed(skips)):
            x = decode(torch.cat([up(x), skip], dim=1))

        return self.head(x)


def build_channel_model(config: dict[str, Any], *, expected_out_channels: int = 1) -> UNet:
    """Instantiate a single- or multi-channel baseline UNet from config."""
    out_channels = int(config.get("out_channels", expected_out_channels))
    if out_channels != expected_out_channels:
        raise ValueError(
            f"Model expects out_channels={expected_out_channels}, got {out_channels}"
        )
    return UNet(
        in_channels=int(config.get("in_channels", 4)),
        out_channels=out_channels,
        width=int(config.get("width", 32)),
        depth=int(config.get("depth", 4)),
    )


def build_bodipy_model(config: dict[str, Any]) -> UNet:
    """Instantiate the BODIPY model specified by config."""
    return build_channel_model(config, expected_out_channels=1)
