import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from audio_ml.vad.energy_vad import EnergyVAD
from audio_ml.vad.vad_smoother import VADSmoother

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def _make_vad(init_frames: int = 5) -> EnergyVAD:
    vad = EnergyVAD(init_frames=init_frames)
    for _ in range(init_frames):
        vad.process(torch.zeros(400))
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
    smoother = VADSmoother(hop_ms=10, hangover_ms=30)
    assert smoother.process(True) is True
    assert smoother.process(False) is True
    assert smoother.process(False) is True
    assert smoother.process(False) is True
    assert smoother.process(False) is False


def test_smoother_reset_clears_counter():
    smoother = VADSmoother(hop_ms=10, hangover_ms=50)
    smoother.process(True)
    smoother.reset()
    assert smoother.process(False) is False


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(3)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Voice Activity Detection — Test Suite", fontsize=13)

    # ── 1. VAD decisions on a synthetic silence → speech → silence sequence ──
    ax = axes[0]
    vad = EnergyVAD(init_frames=5)
    decisions, energies = [], []
    for i in range(60):
        if i < 5:
            frame = torch.zeros(400)          # init phase: silence
        elif i < 20:
            frame = torch.zeros(400)          # non-speech silence
        elif i < 40:
            frame = torch.randn(400) * 0.8   # speech
        else:
            frame = torch.zeros(400)          # trailing silence
        dec = vad.process(frame)
        decisions.append(int(dec))
        energies.append(frame.pow(2).mean().sqrt().item())
    ax2 = ax.twinx()
    ax.plot(decisions, color="steelblue", linewidth=1.5, label="VAD decision")
    ax2.plot(energies, color="tomato", linewidth=0.9, alpha=0.6, linestyle="--", label="RMS")
    ax.axvspan(0, 5, alpha=0.08, color="gray", label="Init phase")
    ax.set_ylim(-0.1, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Non-speech", "Speech"])
    ax.set_title("VAD Decision Timeline\n(silence → speech → silence)")
    ax.set_xlabel("Frame index")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.set_ylabel("RMS", color="tomato")

    # ── 2. Hangover smoother effect ──────────────────────────────────────────
    ax = axes[1]
    raw_decisions = [0]*5 + [1]*8 + [0]*12  # 5 off, 8 on, 12 off
    smoother = VADSmoother(hop_ms=10, hangover_ms=40)
    smoothed = [int(smoother.process(bool(d))) for d in raw_decisions]
    ax.step(range(len(raw_decisions)), raw_decisions, where="post",
            color="tomato", linewidth=1.5, label="Raw VAD", linestyle="--")
    ax.step(range(len(smoothed)), smoothed, where="post",
            color="steelblue", linewidth=1.8, label="After hangover (40 ms)")
    ax.set_ylim(-0.15, 1.25)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Non-speech", "Speech"])
    ax.set_title("Hangover Smoother\n(prevents choppy output)")
    ax.set_xlabel("Frame index")
    ax.legend(fontsize=8)

    # ── 3. VAD false-detection rate on silence across thresholds ─────────────
    ax = axes[2]
    offsets = [5, 10, 15, 20, 25]
    false_positives = []
    for offset in offsets:
        vad_t = EnergyVAD(energy_offset_db=float(offset), init_frames=5)
        for _ in range(5):
            vad_t.process(torch.zeros(400))
        fp = sum(int(vad_t.process(torch.randn(400) * 0.005)) for _ in range(100))
        false_positives.append(fp)
    ax.bar([str(o) for o in offsets], false_positives, color="steelblue", alpha=0.8)
    ax.set_title("False Positives on Near-Silence\nvs Energy Offset (dB)")
    ax.set_xlabel("energy_offset_db")
    ax.set_ylabel("False positives / 100 frames")
    ax.axhline(5, color="tomato", linestyle="--", linewidth=1.2, label="5% tolerance")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_vad.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_silence_is_not_speech()
    test_loud_signal_is_speech()
    test_vad_returns_false_during_init()
    test_smoother_hangover_duration()
    test_smoother_reset_clears_counter()
    _save_figure()
    print("All VAD tests passed.")
