import torch
import torchaudio.transforms as T
from torch import Tensor

from audio_ml.features import (
    F_MAX,
    F_MIN,
    HOP_LEN,
    LOG_OFFSET,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    WIN_LEN,
)


class MelSpectrogram:
    """Log-mel spectrogram extractor.

    Wraps ``torchaudio.transforms.MelSpectrogram`` for consistent parameter
    management across the pipeline.  Output is log-compressed:

        S_log(k, t) = log( S_mel(k, t) + LOG_OFFSET )

    The ``LOG_OFFSET`` (1e-6) prevents -inf in silence without meaningfully
    distorting voiced regions.

    Args:
        sample_rate: Input waveform sample rate.
        n_fft:       FFT size.
        win_length:  Analysis window length in samples.
        hop_length:  Frame hop in samples.
        n_mels:      Number of mel filterbank bands.
        f_min:       Lowest filterbank frequency (Hz).
        f_max:       Highest filterbank frequency (Hz).
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        win_length: int = WIN_LEN,
        hop_length: int = HOP_LEN,
        n_mels: int = N_MELS,
        f_min: float = F_MIN,
        f_max: float = F_MAX,
    ) -> None:
        self._transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

    def compute(self, waveform: Tensor) -> Tensor:
        """Compute the log-mel spectrogram.

        Args:
            waveform: ``(1, T)`` or ``(T,)`` float32 audio.

        Returns:
            Log-mel tensor of shape ``(n_mels, n_frames)``.
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self._transform(waveform).squeeze(0)  # (n_mels, n_frames)
        return torch.log(mel + LOG_OFFSET)
