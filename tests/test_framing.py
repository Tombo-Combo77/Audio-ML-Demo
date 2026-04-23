import pytest
import torch

from audio_ml.preprocessing.framing import apply_window, frame


def test_frame_output_shape():
    signal = torch.zeros(1600)
    frames = frame(signal, frame_len=400, hop_len=160)
    expected_n = 1 + (1600 - 400) // 160
    assert frames.shape == (expected_n, 400)


def test_frame_content_no_overlap():
    signal = torch.arange(800, dtype=torch.float32)
    frames = frame(signal, frame_len=400, hop_len=400)
    assert torch.allclose(frames[0], signal[:400])
    assert torch.allclose(frames[1], signal[400:800])


def test_apply_window_shape_preserved():
    frames = torch.ones(10, 400)
    windowed = apply_window(frames)
    assert windowed.shape == frames.shape


def test_hann_window_endpoints_near_zero():
    frames = torch.ones(1, 400)
    windowed = apply_window(frames, window_type="hann")
    assert windowed[0, 0].item() == pytest.approx(0.0, abs=1e-5)
    assert windowed[0, -1].item() == pytest.approx(0.0, abs=1e-5)


def test_unknown_window_type_raises():
    with pytest.raises(ValueError):
        apply_window(torch.ones(1, 400), window_type="blackman")
