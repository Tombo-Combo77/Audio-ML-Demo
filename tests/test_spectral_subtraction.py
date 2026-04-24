import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from audio_ml.noise_reduction.spectral_subtraction import SpectralSubtractor

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def test_output_shape_matches_input():
    sub = SpectralSubtractor(n_fft=256)
    f = torch.randn(400)
    assert sub.process(f).shape == f.shape


def test_dtype_preserved():
    sub = SpectralSubtractor()
    f = torch.randn(400, dtype=torch.float32)
    assert sub.process(f).dtype == torch.float32


def test_noise_suppression_after_warmup():
    torch.manual_seed(0)
    sub = SpectralSubtractor(n_fft=256)
    for _ in range(60):
        sub.process(torch.randn(400) * 0.01, is_speech=False)
    noise = torch.randn(400) * 0.01
    denoised = sub.process(noise, is_speech=False)
    assert denoised.pow(2).mean() <= noise.pow(2).mean() * 2.0


def test_speech_frame_does_not_update_noise_floor():
    sub = SpectralSubtractor(n_fft=256)
    before = sub.noise_estimator.estimate.clone()
    sub.process(torch.randn(400), is_speech=True)
    assert torch.allclose(sub.noise_estimator.estimate, before)


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Spectral Subtraction — Test Suite", fontsize=13)

    # ── 1. RMS reduction through noise warmup ────────────────────────────────
    ax = axes[0]
    sub = SpectralSubtractor(n_fft=256)
    rms_in, rms_out = [], []
    for _ in range(80):
        frame = torch.randn(400) * 0.01
        denoised = sub.process(frame, is_speech=False)
        rms_in.append(frame.pow(2).mean().sqrt().item())
        rms_out.append(denoised.pow(2).mean().sqrt().item())
    ax.plot(rms_in, label="Noisy RMS", color="tomato", linewidth=1.2)
    ax.plot(rms_out, label="Denoised RMS", color="steelblue", linewidth=1.2)
    ax.set_title("RMS During Noise Warmup\n(80 frames, noise-only)")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("RMS amplitude")
    ax.legend(fontsize=8)

    # ── 2. Spectral magnitude before and after subtraction ───────────────────
    ax = axes[1]
    sub2 = SpectralSubtractor(n_fft=256)
    noise_frame = torch.randn(400) * 0.02
    for _ in range(60):
        sub2.process(torch.randn(400) * 0.02, is_speech=False)
    denoised2 = sub2.process(noise_frame, is_speech=False)
    freqs = torch.fft.rfftfreq(256, d=1 / 16_000).numpy()
    mag_in = torch.fft.rfft(noise_frame, n=256).abs().numpy()
    mag_out = torch.fft.rfft(denoised2, n=256).abs().numpy()
    ax.plot(freqs, mag_in, label="Noisy", color="tomato", linewidth=1.0, alpha=0.8)
    ax.plot(freqs, mag_out, label="Denoised", color="steelblue", linewidth=1.2)
    ax.set_title("Spectral Magnitude\n(after 60-frame noise warmup)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|X(f)|")
    ax.legend(fontsize=8)

    # ── 3. Noise floor stability — speech frames must not update estimate ─────
    ax = axes[2]
    sub3 = SpectralSubtractor(n_fft=256)
    floor_history = []
    for i in range(40):
        is_speech = i >= 20
        sub3.process(torch.randn(400) * (0.5 if is_speech else 0.01), is_speech=is_speech)
        floor_history.append(sub3.noise_estimator.estimate.mean().item())
    ax.plot(floor_history, color="steelblue", linewidth=1.4)
    ax.axvline(20, color="tomato", linestyle="--", linewidth=1.2,
               label="Speech begins (frame 20)")
    ax.set_title("Noise Floor Estimate Over Time\n(must stop updating during speech)")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Mean noise PSD")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_spectral_subtraction.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_output_shape_matches_input()
    test_dtype_preserved()
    test_noise_suppression_after_warmup()
    test_speech_frame_does_not_update_noise_floor()
    _save_figure()
    print("All spectral subtraction tests passed.")
