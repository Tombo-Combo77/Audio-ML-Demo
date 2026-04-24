import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

import pytest
from audio_ml.preprocessing.framing import apply_window, frame

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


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


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Framing & Windowing — Test Suite", fontsize=13)

    # ── 1. Frame extraction visualised on a chirp ────────────────────────────
    ax = axes[0]
    t = torch.linspace(0, 1, 1600)
    signal = torch.sin(2 * 3.14159 * (100 + 400 * t) * t)
    frames_out = frame(signal, frame_len=400, hop_len=160)
    ax.plot(signal.numpy(), color="lightsteelblue", linewidth=0.8, label="signal")
    for i in range(min(5, frames_out.shape[0])):
        start = i * 160
        ax.axvspan(start, start + 400, alpha=0.12, color=f"C{i}")
        ax.axvline(start, color=f"C{i}", linewidth=0.7)
    expected_n = 1 + (1600 - 400) // 160
    ax.set_title(f"Frame Extraction\n({expected_n} frames, hop=160)")
    ax.set_xlabel("Sample index")
    ax.legend(fontsize=8)

    # ── 2. Hann and Hamming window shapes ────────────────────────────────────
    ax = axes[1]
    ones = torch.ones(1, 400)
    hann = apply_window(ones, window_type="hann")[0].numpy()
    hamming = apply_window(ones, window_type="hamming")[0].numpy()
    ax.plot(hann, label="Hann", linewidth=1.5)
    ax.plot(hamming, label="Hamming", linewidth=1.5, linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_title("Window Shapes (frame_len=400)")
    ax.set_xlabel("Sample within frame")
    ax.set_ylabel("Amplitude")
    ax.legend()

    # ── 3. Effect of windowing on a constant frame ───────────────────────────
    ax = axes[2]
    raw_frame = torch.ones(1, 400) * 0.8
    windowed = apply_window(raw_frame, window_type="hann")[0].numpy()
    ax.plot(raw_frame[0].numpy(), label="Raw frame", linewidth=1.2, color="tomato", linestyle="--")
    ax.plot(windowed, label="After Hann window", linewidth=1.5, color="steelblue")
    ax.set_title("Windowing Effect\n(constant frame)")
    ax.set_xlabel("Sample within frame")
    ax.set_ylabel("Amplitude")
    ax.legend()

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_framing.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_frame_output_shape()
    test_frame_content_no_overlap()
    test_apply_window_shape_preserved()
    test_hann_window_endpoints_near_zero()
    test_unknown_window_type_raises()
    _save_figure()
    print("All framing tests passed.")
