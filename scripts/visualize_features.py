"""Plot log-mel spectrogram, MFCC, and VAD decisions for a WAV file.

Usage::

    python scripts/visualize_features.py --input sample.wav
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio

from audio_ml.features.mel_spectrogram import MelSpectrogram
from audio_ml.features.mfcc import MFCC
from audio_ml.preprocessing import FRAME_LEN, HOP_LEN, SAMPLE_RATE
from audio_ml.preprocessing.framing import apply_window, frame
from audio_ml.preprocessing.preemphasis import apply as preemphasis
from audio_ml.vad.energy_vad import EnergyVAD
from audio_ml.vad.vad_smoother import VADSmoother


def visualize(input_path: Path) -> None:
    """Load a WAV file and display a 3-panel feature plot."""
    waveform, sr = torchaudio.load(input_path)
    waveform = waveform.mean(dim=0)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    signal = preemphasis(waveform)
    frames = apply_window(frame(signal, FRAME_LEN, HOP_LEN))

    vad = EnergyVAD()
    smoother = VADSmoother()
    vad_decisions = [smoother.process(vad.process(f)) for f in frames]

    log_mel = MelSpectrogram().compute(waveform).numpy()
    mfcc_data = MFCC().compute(waveform).numpy()

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)

    axes[0].imshow(log_mel, origin="lower", aspect="auto", interpolation="nearest")
    axes[0].set_title("Log-Mel Spectrogram")
    axes[0].set_ylabel("Mel Band")

    axes[1].imshow(mfcc_data, origin="lower", aspect="auto", interpolation="nearest")
    axes[1].set_title("MFCC")
    axes[1].set_ylabel("Coefficient")

    t = np.arange(len(vad_decisions)) * (HOP_LEN / SAMPLE_RATE)
    axes[2].step(t, vad_decisions, where="post", color="steelblue")
    axes[2].set_title("VAD Decision (with hangover)")
    axes[2].set_ylabel("Speech")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylim(-0.1, 1.1)

    fig.suptitle(input_path.name)
    plt.show()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualise audio features")
    parser.add_argument("--input", required=True, type=Path, help="Input WAV file")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    visualize(args.input)
