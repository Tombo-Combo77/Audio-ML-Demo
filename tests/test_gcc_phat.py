import torch

from audio_ml.beamforming.gcc_phat import gcc_phat


def test_zero_tdoa_for_identical_signals():
    x = torch.randn(1024)
    tdoa, _ = gcc_phat(x, x, fs=16_000)
    assert abs(tdoa) < 1e-5


def test_known_integer_delay():
    fs = 16_000
    delay = 8  # samples
    x1 = torch.randn(1024)
    x2 = torch.cat([torch.zeros(delay), x1[:-delay]])
    tdoa, _ = gcc_phat(x1, x2, fs=fs)
    # x2 lags x1 by ``delay`` samples ⇒ tdoa should be negative
    assert abs(tdoa - (-delay / fs)) < 2 / fs  # within 2 samples


def test_gcc_curve_length():
    max_lag = 50
    _, gcc = gcc_phat(torch.randn(512), torch.randn(512), fs=16_000, max_delay_samples=max_lag)
    assert len(gcc) == 2 * max_lag + 1


def test_gcc_peak_at_centre_for_identical():
    x = torch.randn(512)
    max_lag = 64
    _, gcc = gcc_phat(x, x, fs=16_000, max_delay_samples=max_lag)
    assert int(gcc.argmax()) == max_lag  # zero-lag is at index max_lag
