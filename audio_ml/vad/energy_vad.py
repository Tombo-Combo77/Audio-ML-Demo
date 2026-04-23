import math

import torch
from torch import Tensor

from audio_ml.vad import ENERGY_OFFSET_DB, ZCR_MAX


class EnergyVAD:
    """Frame-level voice activity detector using log-energy and zero-crossing rate.

    Decision rule (after initialisation):
        speech = (energy_dB > noise_floor_dB + offset) AND (zcr < ZCR_MAX)

    The noise floor is bootstrapped from the first ``init_frames`` frames,
    which are assumed to be silence or near-silence at the start of a session.
    The ZCR gate suppresses tonal interference (HVAC, fan) that can exceed
    the energy threshold while clearly not being speech.

    Args:
        energy_offset_db: dB margin above the noise floor for the speech threshold.
        zcr_max:          Zero-crossing rate ceiling.
        init_frames:      Number of frames used to estimate the initial noise floor.
    """

    def __init__(
        self,
        energy_offset_db: float = ENERGY_OFFSET_DB,
        zcr_max: float = ZCR_MAX,
        init_frames: int = 20,
    ) -> None:
        self.energy_offset_db = energy_offset_db
        self.zcr_max = zcr_max
        self.init_frames = init_frames
        self._init_energies: list[float] = []
        self._noise_floor_db: float | None = None

    @property
    def noise_floor_db(self) -> float:
        """Current noise floor estimate in dBFS."""
        return self._noise_floor_db if self._noise_floor_db is not None else -60.0

    def process(self, frame: Tensor) -> bool:
        """Classify a single frame as speech or non-speech.

        Returns ``False`` during the initialisation phase.
        """
        energy_db = _log_energy(frame)
        zcr = _zero_crossing_rate(frame)

        if self._noise_floor_db is None:
            self._init_energies.append(energy_db)
            if len(self._init_energies) >= self.init_frames:
                self._noise_floor_db = min(self._init_energies)
            return False

        threshold_db = self._noise_floor_db + self.energy_offset_db
        return bool(energy_db > threshold_db and zcr < self.zcr_max)

    def reset(self) -> None:
        """Reset internal state for a new session."""
        self._init_energies.clear()
        self._noise_floor_db = None


def _log_energy(frame: Tensor) -> float:
    energy = frame.pow(2).mean().item()
    return 10.0 * math.log10(max(energy, 1e-12))


def _zero_crossing_rate(frame: Tensor) -> float:
    signs = torch.sign(frame)
    crossings = (signs[1:] != signs[:-1]).sum().item()
    return float(crossings) / max(len(frame) - 1, 1)
