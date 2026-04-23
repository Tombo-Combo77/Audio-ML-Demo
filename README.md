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

## Directory Structure
```
Audio-ML-Demo/
│
├── README.md                          # Top-level project overview
├── pyproject.toml                     # Build/dependency metadata (PEP 517)
├── .gitignore
│
├── docs/
│   ├── architecture.md                # System-level design overview
│   ├── dsp_decisions.md               # Rationale for DSP parameter choices
│   └── embedded_constraints.md        # Latency/memory budget documentation
│
├── audio_ml/                          # Main package (importable)
│   ├── __init__.py
│   │
│   ├── preprocessing/                 # Signal conditioning before features
│   │   ├── __init__.py
│   │   ├── framing.py                 # Windowing, overlap-add, framing
│   │   └── preemphasis.py             # High-freq boost for spectral balance
│   │
│   ├── noise_reduction/               # Spectral subtraction NR
│   │   ├── __init__.py
│   │   ├── spectral_subtraction.py    # Core SS algorithm
│   │   └── noise_estimator.py         # Noise floor tracker (MCRA / minstat)
│   │
│   ├── beamforming/                   # Multi-mic spatial processing
│   │   ├── __init__.py
│   │   ├── gcc_phat.py                # GCC-PHAT TDOA estimation
│   │   └── doa.py                     # DOA from TDOA, geometry-aware
│   │
│   ├── vad/                           # Voice activity detection
│   │   ├── __init__.py
│   │   ├── energy_vad.py              # Energy + ZCR threshold VAD
│   │   └── vad_smoother.py            # Hangover / hysteresis smoothing
│   │
│   ├── features/                      # Feature extraction
│   │   ├── __init__.py
│   │   ├── mel_spectrogram.py         # Mel filterbank + log compression
│   │   └── mfcc.py                    # DCT-based MFCC (optional extension)
│   │
│   └── classifier/                    # Scene / sound classification
│       ├── __init__.py
│       ├── crnn.py                    # Lightweight CRNN architecture
│       ├── train.py                   # Training loop (PyTorch)
│       ├── evaluate.py                # Inference + metrics
│       └── dataset.py                 # ESC-50 / UrbanSound8K data loader
│
├── scripts/
│   ├── run_pipeline.py                # End-to-end demo: mic → class label
│   └── visualise_features.py          # Plot spectrograms, VAD output etc.
│
└── tests/
    ├── test_framing.py
    ├── test_spectral_subtraction.py
    ├── test_gcc_phat.py
    ├── test_vad.py
    ├── test_mel_spectrogram.py
    └── test_crnn.py
```