# System Architecture

## Signal Flow

```
[ADC / WAV Input]
      │
      ▼
[Preprocessing]          preemphasis → framing → windowing (Hann)
      │
      ├──────────────────[Beamforming]   GCC-PHAT TDOA → DOA  (multi-mic only)
      │
      ▼
[Noise Reduction]        spectral subtraction with adaptive noise floor
      │
      ▼
[VAD]                    energy + ZCR → binary speech/non-speech per frame
      │  (speech frames only downstream)
      ▼
[Feature Extraction]     log-mel spectrogram  (40 bands, 25 ms frames, 10 ms hop)
      │
      ▼
[CRNN Classifier]        GRU over mel-time patches → softmax scene label
```

## Module Boundaries

Each module exposes a stateless `process(frame, ...)` function plus, where state
is required (noise estimator, VAD smoother), a thin stateful wrapper class.
PyTorch tensors are used throughout; `dtype=torch.float32`, channel-first convention.

## Parameter Defaults

All DSP parameters are centralised in each module's `__init__.py` as named
constants so they are trivially overridable for different sample-rate targets
without hunting through implementations.