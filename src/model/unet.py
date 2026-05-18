"""
U-Net implementation from scratch — Ronneberger et al. (2015).

Paper: https://arxiv.org/abs/1505.04597

Architecture faithfulness:
  - Encoder-decoder with skip connections via torch.cat: faithful.
  - Channel schedule (64 → 128 → 256 → 512 → 1024): faithful.
  - ConvTranspose2d for upsampling: faithful (paper uses bilinear + conv in some descriptions,
    but transposed conv is consistent with the original figure and common practice).
  - Padding=1 on all convolutions: DIVERGES from paper (paper uses valid/unpadded convs,
    producing output smaller than input). We use padding=1 so H/W are preserved, which
    simplifies skip connection alignment and allows full-image training at fixed resolution.
  - Optional BatchNorm after each conv: DIVERGES from paper (paper has no BN). Controlled
    by `use_batchnorm` flag — set False for strict replication.
  - Final activation: sigmoid not included in forward(); caller or loss handles it, consistent
    with using BCEWithLogitsLoss for numerical stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two successive (Conv2d → [BN] → ReLU) blocks, the basic U-Net building block.

    Padding=1 keeps spatial dimensions unchanged after each 3×3 conv.
    BatchNorm is optional to support strict paper replication.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        def conv_block(in_ch: int, out_ch: int) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_batchnorm),
            ]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.net = nn.Sequential(
            *conv_block(in_channels, out_channels),
            *conv_block(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    """One level of the contracting path: DoubleConv followed by MaxPool.

    Returns both the pre-pool feature map (skip connection) and the pooled output.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, use_batchnorm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(x)
        pooled = self.pool(skip)
        return pooled, skip


class DecoderBlock(nn.Module):
    """One level of the expansive path: upsample → concat skip → DoubleConv.

    ConvTranspose2d doubles spatial dimensions and halves channels.
    The skip connection is concatenated along the channel axis, so the DoubleConv
    input has 2× the expected channels (skip + upsampled).

    Odd-dimension padding: if the upsampled tensor is one pixel smaller than the skip
    (due to integer floor in MaxPool on odd sizes), we pad with F.pad before cat.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        # After concat: out_channels (upsampled) + out_channels (skip) = in_channels
        self.conv = DoubleConv(in_channels, out_channels, use_batchnorm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)

        # Align spatial dims if encoder used an odd-sized feature map
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        if dh > 0 or dw > 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net: Convolutional Networks for Biomedical Image Segmentation.

    Ronneberger, Fischer & Brox, MICCAI 2015 — https://arxiv.org/abs/1505.04597

    Args:
        in_channels:    Number of input channels (3 for RGB fundus images).
        out_channels:   Number of output channels (1 for binary vessel mask).
        base_channels:  Number of channels at the first encoder level (paper: 64).
        depth:          Number of encoder/decoder levels (paper: 4, giving 5 resolutions
                        including the bottleneck).
        use_batchnorm:  Add BatchNorm after each conv. Paper has none; this improves
                        training stability on small datasets.
        dropout:        Dropout probability after the bottleneck (0 = disabled).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        depth: int = 4,
        use_batchnorm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.depth = depth

        # Encoder
        self.encoders = nn.ModuleList()
        ch_in = in_channels
        ch_out = base_channels
        for _ in range(depth):
            self.encoders.append(EncoderBlock(ch_in, ch_out, use_batchnorm))
            ch_in = ch_out
            ch_out = ch_out * 2

        # Bottleneck
        self.bottleneck = DoubleConv(ch_in, ch_out, use_batchnorm)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        # Decoder
        self.decoders = nn.ModuleList()
        for _ in range(depth):
            self.decoders.append(DecoderBlock(ch_out, ch_out // 2, use_batchnorm))
            ch_out = ch_out // 2

        # Final 1×1 convolution — no activation; sigmoid applied by loss or caller
        self.final_conv = nn.Conv2d(ch_out, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, in_channels, H, W).

        Returns:
            Logits of shape (B, out_channels, H, W). Apply sigmoid for probabilities.
        """
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x, skip = encoder(x)
            skips.append(skip)

        x = self.bottleneck(x)
        x = self.dropout(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        return self.final_conv(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
