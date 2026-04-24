import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from audio_ml.beamforming.gcc_phat import gcc_phat

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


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
    assert abs(tdoa - (-delay / fs)) < 2 / fs


def test_gcc_curve_length():
    max_lag = 50
    _, gcc = gcc_phat(torch.randn(512), torch.randn(512), fs=16_000, max_delay_samples=max_lag)
    assert len(gcc) == 2 * max_lag + 1


def test_gcc_peak_at_centre_for_identical():
    x = torch.randn(512)
    max_lag = 64
    _, gcc = gcc_phat(x, x, fs=16_000, max_delay_samples=max_lag)
    assert int(gcc.argmax()) == max_lag


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("GCC-PHAT TDOA — Test Suite", fontsize=13)

    # ── 1. GCC curve for identical signals (peak at zero lag) ────────────────
    ax = axes[0]
    x = torch.randn(512)
    max_lag = 64
    _, gcc_same = gcc_phat(x, x, fs=16_000, max_delay_samples=max_lag)
    lags = range(-max_lag, max_lag + 1)
    ax.plot(list(lags), gcc_same.numpy(), linewidth=1.2, color="steelblue")
    ax.axvline(0, color="tomato", linestyle="--", linewidth=1.2, label="Expected peak (lag=0)")
    ax.set_title("GCC Curve — Identical Signals\n(peak must be at lag 0)")
    ax.set_xlabel("Lag (samples)")
    ax.set_ylabel("GCC-PHAT amplitude")
    ax.legend(fontsize=8)

    # ── 2. GCC curve for a known integer delay ───────────────────────────────
    ax = axes[1]
    fs = 16_000
    delay = 8
    x1 = torch.randn(1024)
    x2 = torch.cat([torch.zeros(delay), x1[:-delay]])
    tdoa, gcc_delayed = gcc_phat(x1, x2, fs=fs, max_delay_samples=64)
    lags_d = range(-64, 65)
    ax.plot(list(lags_d), gcc_delayed.numpy(), linewidth=1.2, color="steelblue")
    ax.axvline(-delay, color="tomato", linestyle="--", linewidth=1.2,
               label=f"Expected peak (lag={-delay})")
    peak_sample = int(gcc_delayed.argmax()) - 64
    ax.axvline(peak_sample, color="forestgreen", linestyle=":", linewidth=1.4,
               label=f"Measured peak (lag={peak_sample})")
    ax.set_title(f"GCC Curve — {delay}-sample Delay\n(tdoa={tdoa*1000:.3f} ms)")
    ax.set_xlabel("Lag (samples)")
    ax.legend(fontsize=8)

    # ── 3. TDOA accuracy vs delay sweep ──────────────────────────────────────
    ax = axes[2]
    delays = list(range(1, 17))
    errors = []
    x_base = torch.randn(2048)
    for d in delays:
        x_shifted = torch.cat([torch.zeros(d), x_base[:-d]])
        tdoa_est, _ = gcc_phat(x_base, x_shifted, fs=fs, max_delay_samples=64)
        expected = -d / fs
        errors.append(abs(tdoa_est - expected) * fs)  # error in samples
    ax.bar(delays, errors, color="steelblue", alpha=0.8)
    ax.axhline(2.0, color="tomato", linestyle="--", linewidth=1.2, label="2-sample tolerance")
    ax.set_xlabel("True delay (samples)")
    ax.set_ylabel("Absolute error (samples)")
    ax.set_title("TDOA Estimation Error\nvs Known Delay")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_gcc_phat.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_zero_tdoa_for_identical_signals()
    test_known_integer_delay()
    test_gcc_curve_length()
    test_gcc_peak_at_centre_for_identical()
    _save_figure()
    print("All GCC-PHAT tests passed.")
