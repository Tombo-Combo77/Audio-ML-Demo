from audio_ml.vad import HANGOVER_MS


class VADSmoother:
    """Hangover-based VAD smoother.

    Extends the speech-active flag for ``hangover_frames`` frames after the
    last positive detection, preventing choppy output on fricatives, plosives,
    and short inter-word pauses.

    Args:
        hop_ms:      Frame hop size in milliseconds (used to convert hangover
                     duration to a frame count).
        hangover_ms: How long (ms) to hold the speech flag after the last
                     speech frame.
    """

    def __init__(self, hop_ms: int = 10, hangover_ms: int = HANGOVER_MS) -> None:
        self.hangover_frames: int = max(1, hangover_ms // hop_ms)
        self._counter: int = 0

    def process(self, is_speech: bool) -> bool:
        """Return the smoothed VAD decision for the current frame."""
        if is_speech:
            self._counter = self.hangover_frames
        elif self._counter > 0:
            self._counter -= 1
        return self._counter > 0

    def reset(self) -> None:
        """Reset hangover counter (e.g. on stream restart)."""
        self._counter = 0
