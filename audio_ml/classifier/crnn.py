import torch
import torch.nn as nn
from torch import Tensor

from audio_ml.classifier import GRU_HIDDEN
from audio_ml.features import N_MELS


class _ConvBlock(nn.Module):
    """Conv2d → BatchNorm2d → ReLU → MaxPool2d."""

    def __init__(self, in_ch: int, out_ch: int, pool: tuple[int, int]) -> None:
        super().__init__()
        
        # Conv2D - 3x3 conv, no bias since followed by batch norm
        # BatchNorm2D - normalizes activations across the batch to speed up training and improve stability
        # ReLU - zeroes out negative values, introduces non-linearity
        # MaxPool2D - downsample by taking max over non-overlapping windows of size `pool` (e.g., (2,2) halves the dimensions)

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),   
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CRNN(nn.Module):
    """Lightweight convolutional-recurrent network for audio scene classification.

    Architecture:
        _ConvBlock(1  → 32, pool=(2,2))   — time-frequency feature extraction
        _ConvBlock(32 → 64, pool=(2,2))   — deeper spectral patterns
        GRU(hidden=128, layers=1)          — temporal context over frames
        Dropout(0.3)
        Linear → n_classes

    Parameter count: ~280 k at n_mels=40, gru_hidden=128, n_classes=50 —
    comfortably under the 500 k / 1 MB budget.

    Input convention:  ``(B, 1, n_mels, T)``  log-mel spectrogram batch.

    Args:
        n_classes:  Number of output classes.
        n_mels:     Mel bands (must match the feature extractor).
        gru_hidden: GRU hidden-state dimension.
    """

    def __init__(
        self,
        n_classes: int,
        n_mels: int = N_MELS,
        gru_hidden: int = GRU_HIDDEN,
    ) -> None:
        super().__init__()
        self.conv1 = _ConvBlock(1, 32, pool=(2, 2))
        self.conv2 = _ConvBlock(32, 64, pool=(2, 2))

        # After two (2,2) max-pools the frequency axis is n_mels // 4
        freq_dim = n_mels // 4
        self.gru = nn.GRU(
            input_size=64 * freq_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(gru_hidden, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: ``(B, 1, n_mels, T)`` log-mel spectrogram.

        Returns:
            Logits of shape ``(B, n_classes)``.
        """
        x = self.conv1(x)  # (B, 32, n_mels/2, T/2)
        x = self.conv2(x)  # (B, 64, n_mels/4, T/4)

        B, C, F, T = x.shape  # Batch, Channels, Frequency, Time
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)  # (B, T, C*F)

        x, _ = self.gru(x)           # (B, T, gru_hidden)
        x = self.dropout(x[:, -1])   # last time step  (B, gru_hidden)
        return self.head(x)          # (B, n_classes)
