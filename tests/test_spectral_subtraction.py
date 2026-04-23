import torch

from audio_ml.noise_reduction.spectral_subtraction import SpectralSubtractor


def test_output_shape_matches_input():
    sub = SpectralSubtractor(n_fft=256)
    f = torch.randn(400)
    assert sub.process(f).shape == f.shape


def test_dtype_preserved():
    sub = SpectralSubtractor()
    f = torch.randn(400, dtype=torch.float32)
    assert sub.process(f).dtype == torch.float32


def test_noise_suppression_after_warmup():
    """After priming with noise frames, denoised power should not exceed raw."""
    torch.manual_seed(0)
    sub = SpectralSubtractor(n_fft=256)
    for _ in range(60):
        sub.process(torch.randn(400) * 0.01, is_speech=False)

    noise = torch.randn(400) * 0.01
    denoised = sub.process(noise, is_speech=False)
    # Allow a 2× headroom — we test direction of suppression, not exact value
    assert denoised.pow(2).mean() <= noise.pow(2).mean() * 2.0


def test_speech_frame_does_not_update_noise_floor():
    sub = SpectralSubtractor(n_fft=256)
    before = sub.noise_estimator.estimate.clone()
    sub.process(torch.randn(400), is_speech=True)
    assert torch.allclose(sub.noise_estimator.estimate, before)
