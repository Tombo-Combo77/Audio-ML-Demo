import torchaudio.transforms as T
from torch import Tensor

from audio_ml.features import HOP_LEN, N_FFT, N_MELS, SAMPLE_RATE, WIN_LEN

N_MFCC: int = 13  # C0 – C12; C0 carries log-energy


class MFCC:
    """Mel-frequency cepstral coefficient extractor.

    Wraps ``torchaudio.transforms.MFCC``.  Returns the first ``n_mfcc``
    coefficients computed via DCT-II over the log-mel filterbank energies.

    Args:
        sample_rate: Input sample rate.
        n_mfcc:      Number of cepstral coefficients to return.
        n_mels:      Number of mel bands used internally.
        n_fft:       FFT size.
        hop_length:  Frame hop in samples.
        win_length:  Analysis window length in samples.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_mfcc: int = N_MFCC,
        n_mels: int = N_MELS,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LEN,
        win_length: int = WIN_LEN,
    ) -> None:
        self._transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "win_length": win_length,
                "hop_length": hop_length,
                "n_mels": n_mels,
            },
        )

    def compute(self, waveform: Tensor) -> Tensor:
        """Compute MFCCs.

        Args:
            waveform: ``(1, T)`` or ``(T,)`` float32 audio.

        Returns:
            MFCC tensor of shape ``(n_mfcc, n_frames)``.
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        return self._transform(waveform).squeeze(0)  # (n_mfcc, n_frames)
