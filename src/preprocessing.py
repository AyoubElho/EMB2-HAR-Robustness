"""Subject-aware splits and train-only per-channel standardization."""
from dataclasses import dataclass
import numpy as np


def segment_windows(samples: np.ndarray, size: int = 128, stride: int = 64):
    """Frame one continuous six-channel sequence; discard an incomplete tail.

    Call separately for each recording/subject to avoid crossing boundaries.
    UCI's distributed signals are already windowed and must not be reframed.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[1] != 6 or size < 1 or stride < 1:
        raise ValueError("Expected (time, 6), positive size and positive stride")
    return np.stack([samples[i:i + size] for i in range(0, len(samples) - size + 1, stride)]) if len(samples) >= size else np.empty((0, size, 6), dtype=np.float32)


def subject_split(subjects: np.ndarray, test_subject: int, seed: int, validation_fraction: float = .2):
    all_subjects = np.unique(subjects)
    if test_subject not in all_subjects:
        raise ValueError(f"Sujet de test inconnu : {test_subject}")
    remaining = all_subjects[all_subjects != test_subject]
    if len(remaining) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("Au moins trois sujets et une fraction de validation entre 0 et 1 sont requis.")
    rng = np.random.default_rng(seed)
    n_val = max(1, min(len(remaining) - 1, round(len(remaining) * validation_fraction)))
    val_subjects = rng.permutation(remaining)[:n_val]
    test = subjects == test_subject
    val = np.isin(subjects, val_subjects)
    train = ~(test | val)
    return train, val, test

@dataclass
class ChannelStandardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray):
        if len(x) == 0:
            raise ValueError("Le jeu d’entraînement est vide.")
        mean = x.mean(axis=(0, 1), dtype=np.float64)
        scale = x.std(axis=(0, 1), dtype=np.float64)
        return cls(mean.astype(np.float32), np.where(scale < 1e-8, 1., scale).astype(np.float32))

    def transform(self, x: np.ndarray):
        return ((x - self.mean) / self.scale).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "channels": ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"], "sampling_hz": 50, "window_size": 128, "accelerometer_unit": "g", "gyroscope_unit": "rad/s"}
