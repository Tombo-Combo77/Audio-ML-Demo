import torch
from torch import Tensor


def gcc_phat(
    x1: Tensor,
    x2: Tensor,
    fs: int,
    max_delay_samples: int | None = None,
) -> tuple[float, Tensor]:
    """Generalised cross-correlation with phase transform (GCC-PHAT).

    Whitens the cross-spectrum before computing the inverse DFT, which sharpens
    the TDOA peak in reverberant conditions.  Sub-sample accuracy is obtained
    via parabolic interpolation around the integer-sample peak.

    Args:
        x1:                 First microphone signal ``(n_samples,)``.
        x2:                 Second microphone signal ``(n_samples,)``.
        fs:                 Sample rate in Hz.
        max_delay_samples:  Search radius in samples; defaults to ``len(x1) // 2``.

    Returns:
        tdoa_seconds: Estimated TDOA in seconds.  Positive ⇒ x2 leads x1.
        gcc:          Correlation curve of length ``2 * max_delay_samples + 1``.
    """
    n = x1.shape[-1] + x2.shape[-1] - 1
    n_fft = 1 << (n - 1).bit_length()  # next power-of-two for FFT efficiency

    X1 = torch.fft.rfft(x1, n=n_fft)
    X2 = torch.fft.rfft(x2, n=n_fft)

    cross = X1 * X2.conj()
    phat = cross / cross.abs().clamp(min=1e-12)  # phase-only whitening

    gcc_full = torch.fft.irfft(phat, n=n_fft)  # circular correlation

    max_lag = max_delay_samples if max_delay_samples is not None else x1.shape[-1] // 2
    # Re-order: negative lags first, then zero, then positive lags
    gcc = torch.cat([gcc_full[-max_lag:], gcc_full[: max_lag + 1]])

    peak_idx = int(gcc.argmax())
    tdoa_samples = _parabolic_peak(gcc, peak_idx) - max_lag
    return float(tdoa_samples) / fs, gcc


def _parabolic_peak(y: Tensor, i: int) -> float:
    """Sub-sample peak via parabolic interpolation (3-point)."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a = y[i - 1].item()
    b = y[i].item()
    c = y[i + 1].item()
    offset = 0.5 * (a - c) / (a - 2.0 * b + c + 1e-12)
    return i + offset
