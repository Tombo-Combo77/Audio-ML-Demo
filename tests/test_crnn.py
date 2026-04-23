import torch

from audio_ml.classifier.crnn import CRNN
from audio_ml.features import N_MELS


def _batch(B: int = 2, T: int = 64) -> torch.Tensor:
    return torch.randn(B, 1, N_MELS, T)


def test_output_shape_esc50():
    model = CRNN(n_classes=50)
    assert model(_batch()).shape == (2, 50)


def test_output_shape_us8k():
    model = CRNN(n_classes=10)
    assert model(_batch()).shape == (2, 10)


def test_parameter_count_under_500k():
    model = CRNN(n_classes=50)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 500_000, f"Got {n_params:,} parameters"


def test_variable_time_lengths():
    model = CRNN(n_classes=10)
    for T in (32, 64, 128):
        assert model(_batch(T=T)).shape == (2, 10)


def test_eval_mode_deterministic():
    model = CRNN(n_classes=50).eval()
    x = _batch()
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2)
