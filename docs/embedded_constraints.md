# Embedded Deployment Constraints

## Target Profile
Hearing-aid / TWS earpiece class:
- **CPU**: Cortex-M33 or equivalent DSP core, ~100 MIPS budget for audio thread.
- **RAM**: < 1 MB working memory for the full pipeline.
- **Latency**: < 4 ms algorithmic delay per frame (excluding classifier, which runs async).
- **Power**: Always-on VAD must not prevent deep-sleep between active speech bursts.

## Python vs. Deployment
This repo implements the *reference pipeline* in Python/PyTorch.
On-device deployment would export to:
- **ONNX → TFLite** (classifier) via `torch.export` + `onnx2tf`.
- **C fixed-point** (DSP stages) generated from the Python reference.

## Memory Budget Per Module (Indicative, float32)

| Module | Buffers | Est. RAM |
|---|---|---|
| Framing (25 ms, 16 kHz) | 400 samples × 4 B | ~1.6 kB |
| Noise floor estimator | 256 FFT bins × 4 B | ~1 kB |
| Mel filterbank | 40 × 129 sparse matrix | ~20 kB |
| GRU hidden state (128 units) | 128 × 4 B | ~0.5 kB |

## Key Parameter Choices Driven by Constraints
- FFT size **256 pt** at 16 kHz → 16 ms window, single-cycle latency feasible on M33.
- Mel bands **40** (not 128) — keeps filterbank multiply cost proportional to bin count.
- GRU hidden size **64–128** — balances accuracy vs. MAC count per inference step.