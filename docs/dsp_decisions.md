# DSP Design Decisions

## Frame Parameters
- **Frame length**: 25 ms — standard for speech; balances time/freq resolution.
- **Hop length**: 10 ms (60% overlap) — sufficient temporal resolution for VAD and features.
- **Window**: Hann — good sidelobe rejection, unity COLA at 50%+ overlap.

## Noise Reduction — Spectral Subtraction
- Half-wave rectified to avoid spectral holes (no negative power subtraction).
- Over-subtraction factor β tunable; default β = 1.0, spectral floor α = 0.002.
- Noise floor updated during VAD-inactive frames only (voice-controlled update).

## GCC-PHAT
- Phase transform whitens the cross-spectrum, giving sharper TDOA peaks in
  reverberant conditions. Critical for TWS-class small mic spacings (~50 mm).
- Integer-sample TDOA resolution sufficient at 16 kHz for ~3 cm spacing quantisation;
  parabolic interpolation added for sub-sample accuracy.

## VAD
- Energy threshold derived as offset from per-session noise floor estimate.
- ZCR gate added to suppress low-energy tonal interference (HVAC, fan noise).
- Hangover (100 ms default) prevents choppy VAD on fricatives and plosives.

## Mel Filterbank
- 40 mel bands, 16 kHz, 0–8 kHz range — consistent with ESC-50 baseline literature.
- Log compression (log(x + 1e-6)) — numerically stable, avoids −∞ in silence.
- Filterbank implemented via `torchaudio.transforms.MelSpectrogram` to benefit
  from optimised C++ backend; no custom CUDA kernel required at this scale.

## CRNN Classifier
- 2× Conv2d (time-freq) + 1× GRU — minimal recurrence sufficient for 1–4 s clips.
- Kept under 500 k parameters — feasible for on-device inference in 8-bit quantised form.
- Needs to be under 1MB