import torch

from audio_ml.features import N_MELS
from audio_ml.features.mel_spectrogram import MelSpectrogram


def test_output_mel_axis():
    mel = MelSpectrogram()
    out = mel.compute(torch.randn(16_000))  # 1 second
    assert out.shape[0] == N_MELS


def test_log_compression_finite_on_silence():
    mel = MelSpectrogram()
    out = mel.compute(torch.zeros(16_000))
    assert torch.isfinite(out).all()


def test_mono_and_channel_first_agree():
    mel = MelSpectrogram()
    waveform = torch.randn(16_000)
    assert torch.allclose(mel.compute(waveform), mel.compute(waveform.unsqueeze(0)))


def test_output_is_log_compressed():
    """Log-mel values must be <= 0 for a signal with power below 1."""
    mel = MelSpectrogram()
    waveform = torch.randn(16_000) * 0.01  # low amplitude
    out = mel.compute(waveform)
    # log(x + 1e-6) is negative when x < ~1; with tiny amplitude all values < 0
    assert out.max().item() < 0.0
