import torch

from audio_ml.vad.energy_vad import EnergyVAD
from audio_ml.vad.vad_smoother import VADSmoother


def _make_vad(init_frames: int = 5) -> EnergyVAD:
    vad = EnergyVAD(init_frames=init_frames)
    for _ in range(init_frames):
        vad.process(torch.zeros(400))  # bootstrap noise floor with silence
    return vad


def test_silence_is_not_speech():
    vad = _make_vad()
    assert vad.process(torch.zeros(400)) is False


def test_loud_signal_is_speech():
    vad = _make_vad()
    assert vad.process(torch.ones(400)) is True


def test_vad_returns_false_during_init():
    vad = EnergyVAD(init_frames=5)
    for _ in range(5):
        assert vad.process(torch.ones(400)) is False


def test_smoother_hangover_duration():
    smoother = VADSmoother(hop_ms=10, hangover_ms=30)  # 3 hangover frames
    assert smoother.process(True) is True    # speech on
    assert smoother.process(False) is True   # hangover frame 1
    assert smoother.process(False) is True   # hangover frame 2
    assert smoother.process(False) is True   # hangover frame 3
    assert smoother.process(False) is False  # expired


def test_smoother_reset_clears_counter():
    smoother = VADSmoother(hop_ms=10, hangover_ms=50)
    smoother.process(True)
    smoother.reset()
    assert smoother.process(False) is False
