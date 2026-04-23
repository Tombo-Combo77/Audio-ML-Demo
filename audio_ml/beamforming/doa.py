import math
from dataclasses import dataclass

import torch
from torch import Tensor

from audio_ml.beamforming import MIC_SPACING, SAMPLE_RATE, SOUND_SPEED
from audio_ml.beamforming.gcc_phat import gcc_phat


@dataclass
class MicArray:
    """Geometry description for a linear microphone array.

    Attributes:
        positions:    x-coordinates of each microphone in metres.
        sample_rate:  Sample rate of the input signals.
        sound_speed:  Speed of sound in m/s.
    """

    positions: list[float]
    sample_rate: int = SAMPLE_RATE
    sound_speed: float = SOUND_SPEED

    @property
    def n_mics(self) -> int:
        return len(self.positions)

    @property
    def spacing(self) -> float:
        """Distance between first and last microphone in metres."""
        return abs(self.positions[-1] - self.positions[0])


class DOAEstimator:
    """Direction-of-arrival estimator for a 2-microphone linear array.

    Maps GCC-PHAT TDOA to azimuth angle using the far-field sinc model:

        θ = arcsin( tdoa * c / d )

    where ``c`` is the speed of sound and ``d`` is the inter-mic spacing.
    Valid range: −90° (source at mic 0) to +90° (source at mic 1).

    Args:
        mic_array: Geometry of the array.  Defaults to a 50 mm 2-mic array.
    """

    def __init__(self, mic_array: MicArray | None = None) -> None:
        if mic_array is None:
            mic_array = MicArray(positions=[0.0, MIC_SPACING])
        self.array = mic_array

    def estimate(self, x1: Tensor, x2: Tensor) -> float:
        """Estimate the DOA from two microphone signals.

        Args:
            x1: Signal from mic 0 (reference).
            x2: Signal from mic 1.

        Returns:
            Azimuth in degrees, range −90° … +90°.
        """
        tdoa, _ = gcc_phat(x1, x2, self.array.sample_rate)
        return tdoa_to_doa(tdoa, self.array.spacing, self.array.sound_speed)


def tdoa_to_doa(
    tdoa: float,
    mic_spacing: float = MIC_SPACING,
    sound_speed: float = SOUND_SPEED,
) -> float:
    """Convert TDOA (seconds) to DOA angle (degrees) for a linear array.

    Clips the argument of arcsin to [-1, 1] to handle numerical noise.
    """
    sin_theta = (tdoa * sound_speed) / mic_spacing
    sin_theta = max(-1.0, min(1.0, sin_theta))
    return math.degrees(math.asin(sin_theta))
