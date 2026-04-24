import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from audio_ml.classifier.crnn import CRNN
from audio_ml.features import N_MELS

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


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


def _save_figure() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    torch.manual_seed(42)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("CRNN Classifier — Test Suite", fontsize=14)

    # ── 1. Parameter count vs budget ─────────────────────────────────────────
    ax = axes[0, 0]
    model_50 = CRNN(n_classes=50)
    model_10 = CRNN(n_classes=10)
    param_50 = sum(p.numel() for p in model_50.parameters())
    param_10 = sum(p.numel() for p in model_10.parameters())
    budget = 500_000
    bars = ax.barh(
        ["CRNN (50 cls)", "CRNN (10 cls)"],
        [param_50, param_10],
        color=["steelblue", "cornflowerblue"],
    )
    ax.axvline(budget, color="tomato", linestyle="--", linewidth=1.4, label="500 k limit")
    for bar, val in zip(bars, [param_50, param_10]):
        ax.text(val + 2_000, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9)
    ax.set_xlabel("Parameter count")
    ax.set_title("Model Size vs Budget")
    ax.legend(fontsize=9)

    # ── 2. Output logit distribution by class count ───────────────────────────
    ax = axes[0, 1]
    model_50.eval()
    model_10.eval()
    with torch.no_grad():
        logits_50 = model_50(_batch(B=64)).numpy()
        logits_10 = model_10(_batch(B=64)).numpy()
    ax.boxplot(
        [logits_50.flatten(), logits_10.flatten()],
        labels=["ESC-50\n(50 cls)", "US8K\n(10 cls)"],
        patch_artist=True,
        boxprops=dict(facecolor="steelblue", alpha=0.6),
        medianprops=dict(color="tomato", linewidth=2),
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_ylabel("Logit value")
    ax.set_title("Output Logit Distribution\n(random input, B=64)")

    # ── 3. Max logit magnitude vs input time length ───────────────────────────
    ax = axes[1, 0]
    model_var = CRNN(n_classes=10).eval()
    time_lengths = [16, 32, 64, 128, 256]
    max_abs = []
    with torch.no_grad():
        for T in time_lengths:
            out = model_var(_batch(T=T))
            max_abs.append(out.abs().max().item())
    ax.plot(time_lengths, max_abs, marker="o", color="steelblue", linewidth=1.5)
    ax.set_xlabel("Input time frames (T)")
    ax.set_ylabel("Max |logit|")
    ax.set_title("Logit Magnitude vs Input Length\n(variable-T robustness)")
    ax.set_xticks(time_lengths)

    # ── 4. Eval-mode determinism scatter ──────────────────────────────────────
    ax = axes[1, 1]
    model_det = CRNN(n_classes=50).eval()
    x = _batch(B=16)
    with torch.no_grad():
        out1 = model_det(x).numpy().flatten()
        out2 = model_det(x).numpy().flatten()
    ax.scatter(out1, out2, s=22, alpha=0.8, color="steelblue", zorder=3)
    lo = min(out1.min(), out2.min()) - 0.1
    hi = max(out1.max(), out2.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="y = x (ideal)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Forward pass 1 logits")
    ax.set_ylabel("Forward pass 2 logits")
    ax.set_title("Eval-Mode Determinism\n(two passes must be identical)")
    ax.legend(fontsize=9)

    fig.tight_layout()
    out_path = FIGURES_DIR / "test_crnn.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    test_output_shape_esc50()
    test_output_shape_us8k()
    test_parameter_count_under_500k()
    test_variable_time_lengths()
    test_eval_mode_deterministic()
    _save_figure()
    print("All CRNN tests passed.")
