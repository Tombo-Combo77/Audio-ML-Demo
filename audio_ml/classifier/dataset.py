import csv
from pathlib import Path

import torchaudio
from torch import Tensor
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    """ESC-50 / UrbanSound8K audio classification dataset.

    Expects the standard ESC-50 directory layout::

        root/
          meta/esc50.csv          # columns: filename, fold, target, ...
          audio/<filename>.wav

    For UrbanSound8K, supply a pre-processed CSV in the same format with at
    least the columns ``filename``, ``fold``, and ``target``.

    Args:
        root:      Path to dataset root directory.
        folds:     Fold numbers to include; ``None`` loads all folds.
        transform: Optional callable applied to each ``(1, T)`` waveform tensor.
                   Typically a ``MelSpectrogram`` or similar feature extractor.
        target_sr: Resample audio to this rate when it differs from the file’s
                   native sample rate.
    """

    def __init__(
        self,
        root: str | Path,
        folds: list[int] | None = None,
        transform=None,
        target_sr: int = 16_000,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.target_sr = target_sr
        self._samples: list[tuple[Path, int]] = _load_manifest(self.root, folds)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        filepath, label = self._samples[idx]
        waveform, sr = torchaudio.load(filepath)
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)
        if self.transform is not None:
            waveform = self.transform(waveform)
        return waveform, label


def _load_manifest(root: Path, folds: list[int] | None) -> list[tuple[Path, int]]:
    csv_path = root / "meta" / "esc50.csv"
    samples: list[tuple[Path, int]] = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if folds is not None and int(row["fold"]) not in folds:
                continue
            samples.append((root / "audio" / row["filename"], int(row["target"])))
    return samples
