# Audio-ML-Demo

Edge-targeted audio signal processing and machine learning pipeline, implemented in Python/PyTorch.  
Designed around hearing-aid and TWS-class device constraints: **sub-millisecond processing per frame, minimal memory footprint, always-on assumptions**.

## Pipeline Overview

```
Mic Input → [Preprocessing] → [Noise Reduction] → [VAD] → [Features] → [Classifier]
                                      ↑
                              [Beamforming / DOA]  (multi-mic path)
```

## Modules

| Module | Description |
|---|---|
| `preprocessing/` | Framing, windowing, pre-emphasis |
| `noise_reduction/` | Spectral subtraction with adaptive noise floor estimation |
| `beamforming/` | GCC-PHAT TDOA estimation, geometry-aware DOA |
| `vad/` | Energy + ZCR voice activity detection with hangover smoothing |
| `features/` | Log-mel spectrogram, MFCC |
| `classifier/` | Lightweight CRNN for sound scene classification (ESC-50/UrbanSound8K) |

## Design Constraints

See [`docs/embedded_constraints.md`](docs/embedded_constraints.md) for the latency and memory budget rationale behind parameter choices.

## Quickstart

```bash
pip install -e ".[dev]"
python scripts/run_pipeline.py --input sample.wav
```

## Tests

```bash
pytest tests/ -v --cov=audio_ml
```
