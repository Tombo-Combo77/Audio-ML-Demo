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

## Model Compression for Deployment (Pruning & Distillation)

The CRNN is designed to sit within the 500 k parameter / 1 MB budget, but
further compression may be required for the most constrained targets (Cortex-M33
class devices with <512 kB flash). Two standard techniques apply:

### Structured Pruning
Remove entire filters or GRU hidden units whose L1-norm falls below a threshold
after training. A typical workflow:

1. Train the full model to convergence.
2. Rank filters by `||W||_1` and zero out the bottom p% (start with p = 20).
3. Fine-tune for a few epochs to recover accuracy.
4. Export the pruned (structurally smaller) model.

PyTorch utilities: `torch.nn.utils.prune` for unstructured sparsity;
`torch-pruning` (third-party) for structured / channel-level removal.

### Knowledge Distillation
Train a smaller *student* CRNN (e.g. halve `gru_hidden` to 64, reduce channels
to 16/32) to mimic the softened output distribution of the full *teacher* model.
The combined loss is:

```
L = (1 - α) * CE(student_logits, hard_labels)
  + α * KL(softmax(student/T) || softmax(teacher/T))
```

where T is the temperature (T = 4–8 works well for audio classification) and
α ∈ [0.5, 0.9]. Distillation typically recovers 2–4× the accuracy gap between
a pruned student and the teacher compared with training the student from scratch.

### Recommended Path
Prune first (easy accuracy-neutral wins up to ~30% sparsity), then distil if
the pruned model still exceeds the RAM/latency budget. Both techniques compose
with the ONNX → TFLite export path described in `embedded_constraints.md`.