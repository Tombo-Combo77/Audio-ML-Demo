import torch
from torch import Tensor

from audio_ml.noise_reduction import OVER_SUBTRACTION, SPECTRAL_FLOOR
from audio_ml.noise_reduction.noise_estimator import NoiseEstimator


class SpectralSubtractor:
    """Power-domain spectral subtraction with adaptive noise floor.

    Operates frame-by-frame on time-domain input.  The denoised signal is
    reconstructed via inverse FFT, preserving the original phase.

    Subtraction rule (half-wave rectified):
        Ŝ(k) = max( |Y(k)|² - β * N(k), α * |Y(k)|² )
    where Y is the noisy spectrum, N is the noise PSD, β is the
    over-subtraction factor, and α is the spectral floor.

    Args:
        n_fft: FFT size.  Must be ≥ frame length.
        beta:  Over-subtraction factor β.
        floor: Spectral floor α (fraction of noisy power kept as minimum).
    """

    def __init__(
        self,
        n_fft: int = 256,
        beta: float = OVER_SUBTRACTION,
        floor: float = SPECTRAL_FLOOR,
    ) -> None:
        self.n_fft = n_fft
        self.beta = beta
        self.floor = floor
        self._estimator = NoiseEstimator(n_fft // 2 + 1)

    @property
    def noise_estimator(self) -> NoiseEstimator:
        return self._estimator

    def process(self, frame: Tensor, is_speech: bool = False) -> Tensor:
        """Denoise a single time-domain frame.

        Args:
            frame:      ``(frame_len,)`` float32 PCM samples.
            is_speech:  Pass-through from VAD; controls noise floor update.

        Returns:
            Denoised frame, same length as input.
        """
        spectrum = torch.fft.rfft(frame, n=self.n_fft)
        power = spectrum.abs().pow(2)

        self._estimator.update(power, is_speech)
        noise_psd = self._estimator.estimate

        denoised_power = torch.clamp(
            power - self.beta * noise_psd,
            min=self.floor * power,
        )
        # Wiener-like magnitude gain, preserve original phase
        gain = (denoised_power / power.clamp(min=1e-12)).sqrt()
        denoised_spectrum = spectrum * gain

        return torch.fft.irfft(denoised_spectrum, n=self.n_fft)[: frame.shape[-1]]
