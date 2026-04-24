import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from audio_ml.features import N_MELS
from audio_ml.features.mel_spectrogram import MelSpectrogram

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def test_output_mel_axis():
    mel = MelSpectrogram()
    out = mel.compute(torch.randn(16_000))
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
    mel = MelSpectrogram()
    waveform = torch.randn(16_000) * 0.01
    out = mel.compute(waveform)
    assert out.max().item() < 0.0


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(7)

    mel = MelSpectrogram()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Mel Spectrogram — Test Suite", fontsize=13)

    # ── 1. Log-mel spectrogram of a synthetic chirp ───────────────────────────
    ax = axes[0]
    t = torch.linspace(0, 1, 16_000)
    chirp = torch.sin(2 * 3.14159 * (200 + 3000 * t) * t) * 0.5
    spec = mel.compute(chirp).numpy()
    img = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
    fig.colorbar(img, ax=ax, label="Log-mel amplitude")
    ax.set_title(f"Log-Mel Spectrogram\n(chirp 200→3200 Hz, {N_MELS} bands)")
    ax.set_xlabel("Time frame")
    ax.set_ylabel("Mel band")

    # ── 2. Silence gives finite values everywhere (no -inf) ───────────────────
    ax = axes[1]
    silence_spec = mel.compute(torch.zeros(16_000)).numpy()
    ax.plot(silence_spec[:, 0], color="steelblue", linewidth=1.2, label="Frame 0")
    ax.plot(silence_spec[:, silence_spec.shape[1] // 2], color="tomato",
            linestyle="--", linewidth=1.2, label="Mid frame")
    ax.set_title("Log-Mel on Silence\n(all values must be finite)")
    ax.set_xlabel("Mel band index")
    ax.set_ylabel("Log-mel value")
    ax.legend(fontsize=8)
    finite_frac = (silence_spec > -1e6).mean()
    ax.text(0.05, 0.05, f"Finite: {finite_frac*100:.1f}%", transform=ax.transAxes,
            fontsize=9, color="green")

    # ── 3. Dynamic range — loud vs quiet signal ───────────────────────────────
    ax = axes[2]
    loud = mel.compute(torch.randn(16_000) * 0.5).numpy().mean(axis=1)
    quiet = mel.compute(torch.randn(16_000) * 0.01).numpy().mean(axis=1)
    ax.plot(loud, label="Loud (×0.5 RMS)", color="steelblue", linewidth=1.4)
    ax.plot(quiet, label="Quiet (×0.01 RMS)", color="tomato", linewidth=1.4, linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_title("Log Compression Dynamic Range\n(mean across time frames)")
    ax.set_xlabel("Mel band index")
    ax.set_ylabel("Mean log-mel value")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_mel_spectrogram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_output_mel_axis()
    test_log_compression_finite_on_silence()
    test_mono_and_channel_first_agree()
    test_output_is_log_compressed()
    _save_figure()
    print("All mel spectrogram tests passed.")
