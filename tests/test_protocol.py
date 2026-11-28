import numpy as np
import pytest
from src.augmentation import augment, rotate_z
from src.preprocessing import ChannelStandardizer, subject_split, segment_windows
from src.data_loader import load_dataset


def test_subject_split_is_disjoint_and_reproducible():
    subjects = np.repeat(np.arange(1, 11), 5)
    train, val, test = subject_split(subjects, 4, 42)
    assert np.all((train.astype(int) + val.astype(int) + test.astype(int)) == 1)
    assert set(subjects[test]) == {4}
    assert not (set(subjects[train]) & set(subjects[val]))
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), subject_split(subjects, 4, 42)))


def test_normalization_fits_train_only():
    x = np.stack([np.ones((128,6)), np.full((128,6), 100)], axis=0).astype(np.float32)
    scaler = ChannelStandardizer.fit(x[:1])
    assert np.allclose(scaler.mean, 1)
    assert np.allclose(scaler.transform(x[:1]), 0)
    assert np.allclose(scaler.transform(x[1:]), 99)


def test_rotation_preserves_magnitudes_and_both_sensors_share_frame():
    x = np.zeros((1, 128, 6), dtype=np.float32)
    x[..., 0] = 1; x[..., 3] = 2
    y = rotate_z(x, 90)
    assert np.allclose(y[..., 1], 1, atol=1e-6)
    assert np.allclose(y[..., 4], 2, atol=1e-6)
    assert np.allclose(np.linalg.norm(x[..., :3], axis=-1), np.linalg.norm(y[..., :3], axis=-1))
    assert np.array_equal(x[..., 0], np.ones((1,128)))


def test_augment_is_seeded_and_no_mutation():
    x = np.ones((3,128,6), dtype=np.float32); original = x.copy()
    a = augment(x, ("rotation", "noise", "scaling"), np.random.default_rng(2))
    b = augment(x, ("rotation", "noise", "scaling"), np.random.default_rng(2))
    assert np.array_equal(a,b) and np.array_equal(x, original)
    with pytest.raises(ValueError): augment(x, ("bad",), np.random.default_rng(1))


def test_segmentation_respects_size_stride_and_incomplete_tail():
    samples = np.arange(10 * 6).reshape(10, 6)
    windows = segment_windows(samples, size=4, stride=3)
    assert windows.shape == (3, 4, 6)
    assert np.array_equal(windows[1], samples[3:7])
    assert segment_windows(samples[:2], size=4).shape == (0, 4, 6)
    with pytest.raises(ValueError): segment_windows(samples[:, :3])


def test_small_rotation_preserves_vector_norm_and_shared_alignment():
    x = np.zeros((2, 128, 6), dtype=np.float32)
    x[..., 0] = 1
    x[..., 3] = 2
    y = augment(x, ("rotation_small",), np.random.default_rng(3))
    assert np.allclose(np.linalg.norm(y[..., :3], axis=-1), 1, atol=1e-6)
    assert np.allclose(y[..., 3:], 2 * y[..., :3], atol=1e-6)


def test_dataset_extraction_rejects_traversal(tmp_path):
    import zipfile
    from src.download_data import extract_safely
    archive = tmp_path / 'unsafe.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../outside.txt', 'not allowed')
    destination = tmp_path / 'out'
    destination.mkdir()
    with zipfile.ZipFile(archive) as z, pytest.raises(ValueError):
        extract_safely(z, destination.resolve())
    assert not (tmp_path / 'outside.txt').exists()


def test_actual_dataset():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "UCI HAR Dataset"
    if not root.exists(): pytest.skip("dataset local absent")
    data = load_dataset(root)
    assert data.x.shape == (10299, 128, 6)
    assert len(np.unique(data.subjects)) == 30
    assert set(data.y) == set(range(6))


def test_summary_averages_seeds_within_each_subject():
    from src.summarize import summarize
    rows = [{"model":"m", "strategy":"none", "angle_degrees":0, "subject":s, "seed":seed, "f1_macro":f1} for s,seed,f1 in [(1,11,.2),(1,22,.4),(2,11,.8),(2,22,1.)]]
    summary = summarize(rows)[0]
    assert summary["subject_f1"] == {"1":pytest.approx(.3), "2":pytest.approx(.9)}
    assert summary["subject_mean_f1"]["mean"] == pytest.approx(.6)
    assert summary["n_subjects"] == 2 and summary["n_seeds"] == 2


def test_training_budget_and_summary_metrics():
    from src.run_experiment import training_windows
    from src.summarize import summarize
    x = np.ones((10, 128, 6), dtype=np.float32)
    augmented = training_windows(x, ("noise",), 11)
    assert augmented.shape == x.shape
    assert np.count_nonzero(np.any(augmented != x, axis=(1, 2))) == 5
    assert np.array_equal(augmented, training_windows(x, ("noise",), 11))
    assert np.array_equal(x, np.ones_like(x))
    assert np.array_equal(training_windows(x, (), 11), x)
    rows = [{"model": "cnn", "strategy": "none", "angle_degrees": 0, "subject": subject, "seed": seed,
             "f1_macro": value, "accuracy": value, "precision_macro": value, "recall_macro": value}
            for subject, seed, value in [(1, 11, .2), (1, 22, .4), (2, 11, .8), (2, 22, 1.)]]
    summary = summarize(rows)[0]
    for metric in ("accuracy", "precision_macro", "recall_macro"):
        assert summary[f"subject_mean_{metric}"]["mean"] == pytest.approx(.6)
        assert summary[f"subject_mean_{metric}"]["std"] == pytest.approx(np.std([.3, .9], ddof=1))
