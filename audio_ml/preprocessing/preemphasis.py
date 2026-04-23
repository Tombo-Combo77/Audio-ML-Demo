import torch
from torch import Tensor

COEFF_DEFAULT: float = 0.97


def apply(signal: Tensor, coeff: float = COEFF_DEFAULT) -> Tensor:
    """First-order high-pass pre-emphasis filter:  y[n] = x[n] - coeff * x[n-1].

    Boosts high-frequency energy to partially compensate for the natural
    spectral roll-off of speech, improving filterbank / mel feature quality.

    Args:
        signal: 1-D float32 waveform tensor.
        coeff:  Pre-emphasis coefficient (typical range 0.95 – 0.99).

    Returns:
        Pre-emphasised signal, same shape as input.
    """
    emphasized = signal.clone()
    emphasized[..., 1:] = signal[..., 1:] - coeff * signal[..., :-1]
    return emphasized
