import torch
from torch import Tensor


def frame(signal: Tensor, frame_len: int, hop_len: int) -> Tensor:
    """Slice a 1-D signal into overlapping frames.

    Args:
        signal:    1-D float32 waveform.  Samples beyond the last full frame
                   are discarded (no zero-padding).
        frame_len: Length of each frame in samples.
        hop_len:   Step between successive frame starts in samples.

    Returns:
        Tensor of shape (n_frames, frame_len).
    """
    n_frames = 1 + (signal.shape[-1] - frame_len) // hop_len
    frame_indices = (
        torch.arange(frame_len, device=signal.device).unsqueeze(0)
        + torch.arange(n_frames, device=signal.device).unsqueeze(1) * hop_len
    )
    return signal[..., frame_indices]  # (..., n_frames, frame_len)


def apply_window(frames: Tensor, window_type: str = "hann") -> Tensor:
    """Apply a synthesis window to each frame in-place.

    Args:
        frames:      (..., n_frames, frame_len) tensor.
        window_type: ``'hann'`` (default) or ``'hamming'``.

    Returns:
        Windowed frames, same shape as input.

    Raises:
        ValueError: On unknown window_type.
    """
    frame_len = frames.shape[-1]
    if window_type == "hann":
        window = torch.hann_window(frame_len, device=frames.device)
    elif window_type == "hamming":
        window = torch.hamming_window(frame_len, device=frames.device)
    else:
        raise ValueError(f"Unknown window type: {window_type!r}")
    return frames * window
