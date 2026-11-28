"""Load UCI HAR inertial windows while retaining subject identity."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

LABELS = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
CHANNELS = [f"{sensor}_{axis}" for sensor in ("total_acc", "body_gyro") for axis in "xyz"]

@dataclass(frozen=True)
class Dataset:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray


def load_dataset(root: str | Path) -> Dataset:
    root = Path(root)
    xs, ys, subjects = [], [], []
    for split in ("train", "test"):
        signal_dir = root / split / "Inertial Signals"
        if not signal_dir.is_dir():
            raise FileNotFoundError(f"UCI HAR introuvable : {signal_dir}. Voir data/README.md.")
        arrays = [np.loadtxt(signal_dir / f"{name}_{split}.txt", dtype=np.float32) for name in CHANNELS]
        x = np.stack(arrays, axis=-1)
        y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64, ndmin=1) - 1
        subject = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64, ndmin=1)
        if x.ndim != 3 or x.shape[1:] != (128, 6) or len(x) != len(y) or len(y) != len(subject):
            raise ValueError(f"Dimensions incohérentes dans {split}: {x.shape}, {y.shape}, {subject.shape}")
        if not np.isfinite(x).all() or np.any((y < 0) | (y >= len(LABELS))):
            raise ValueError(f"Valeurs ou labels invalides dans {split}")
        xs.append(x); ys.append(y); subjects.append(subject)
    return Dataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(subjects))
