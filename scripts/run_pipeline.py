"""End-to-end audio ML pipeline demo.

Usage::

    python scripts/run_pipeline.py --input sample.wav
    python scripts/run_pipeline.py --input sample.wav --model checkpoints/crnn.pt --n-classes 50
"""

import argparse
from pathlib import Path

import torch
import torchaudio

from audio_ml.classifier.crnn import CRNN
from audio_ml.classifier.evaluate import predict
from audio_ml.features.mel_spectrogram import MelSpectrogram
from audio_ml.noise_reduction.spectral_subtraction import SpectralSubtractor
from audio_ml.preprocessing import FRAME_LEN, HOP_LEN, SAMPLE_RATE
from audio_ml.preprocessing.framing import apply_window, frame
from audio_ml.preprocessing.preemphasis import apply as preemphasis
from audio_ml.vad.energy_vad import EnergyVAD
from audio_ml.vad.vad_smoother import VADSmoother


def run_pipeline(
    input_path: Path,
    model_path: Path | None = None,
    device: str = "cpu",
    n_classes: int = 50,
) -> None:
    """Load a WAV file and run the full signal-processing + classification pipeline.

    Stages:
        1. Resample to 16 kHz, mix to mono.
        2. Pre-emphasis.
        3. Framing + Hann windowing.
        4. Frame-by-frame: VAD decision → spectral subtraction.
        5. Reconstruct speech signal from VAD-active frames.
        6. Log-mel feature extraction.
        7. CRNN classification (if model supplied).
    """
    waveform, sr = torchaudio.load(input_path)
    waveform = waveform.mean(dim=0)  # mix to mono
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    signal = preemphasis(waveform)
    frames = apply_window(frame(signal, FRAME_LEN, HOP_LEN))  # (N, frame_len)

    vad = EnergyVAD()
    smoother = VADSmoother()
    subtractor = SpectralSubtractor()

    speech_frames: list[torch.Tensor] = []
    for raw_frame in frames:
        is_speech_raw = vad.process(raw_frame)
        is_speech_smooth = smoother.process(is_speech_raw)
        denoised = subtractor.process(raw_frame, is_speech=is_speech_raw)
        if is_speech_smooth:
            speech_frames.append(denoised)

    if not speech_frames:
        print("No speech detected in input.")
        return

    speech_signal = torch.cat(speech_frames)
    features = MelSpectrogram().compute(speech_signal)  # (n_mels, T)
    print(f"Feature shape: {features.shape}")

    if model_path is None or not model_path.exists():
        print("No model checkpoint supplied — skipping classification.")
        return

    model = CRNN(n_classes=n_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    class_idx, confidence = predict(model, features.unsqueeze(0), device=device)
    print(f"Predicted class: {class_idx}  (confidence: {confidence:.2%})")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio ML pipeline demo")
    parser.add_argument("--input", required=True, type=Path, help="Input WAV file")
    parser.add_argument("--model", type=Path, default=None, help="Trained .pt checkpoint")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu / cuda / mps)")
    parser.add_argument("--n-classes", type=int, default=50, help="Number of output classes")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(args.input, args.model, args.device, args.n_classes)
