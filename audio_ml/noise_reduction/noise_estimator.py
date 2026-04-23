import torch
from torch import Tensor

from audio_ml.noise_reduction import NOISE_WINDOW_FRAMES


class NoiseEstimator:
    """Minimum-statistics noise floor tracker.

    Maintains a circular buffer of power spectra observed during non-speech
    frames and tracks the running per-bin minimum as the noise PSD estimate.
    This is a lightweight approximation of the full MCRA algorithm —
    sufficient for stationary-to-slowly-varying noise (HVAC, fan, road noise).

    Args:
        n_bins:        Number of FFT bins (``n_fft // 2 + 1``).
        window_frames: Size of the minimum-statistic sliding window.
    """

    def __init__(self, n_bins: int, window_frames: int = NOISE_WINDOW_FRAMES) -> None:
        self._buffer = torch.zeros(window_frames, n_bins)
        self._ptr: int = 0
        self._filled: bool = False
        self._noise_psd: Tensor = torch.zeros(n_bins)

    @property
    def estimate(self) -> Tensor:
        """Current per-bin noise PSD estimate."""
        return self._noise_psd

    def update(self, power_spectrum: Tensor, is_speech: bool) -> None:
        """Update the noise estimate with the current frame’s power spectrum.

        The buffer only advances during non-speech frames, so the noise floor
        stays frozen while the talker is active (voice-controlled update).

        Args:
            power_spectrum: Per-bin power values, shape ``(n_bins,)``.
            is_speech:      Whether the current frame is classified as speech.
        """
        if is_speech:
            return

        self._buffer[self._ptr] = power_spectrum.detach()
        self._ptr = (self._ptr + 1) % self._buffer.shape[0]
        if self._ptr == 0:
            self._filled = True

        valid = self._buffer if self._filled else self._buffer[: self._ptr + 1]
        self._noise_psd = valid.min(dim=0).values
