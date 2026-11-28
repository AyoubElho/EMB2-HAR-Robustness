import numpy as np

from src.evaluate_pamap2_positions import windows


def test_windows_keep_positions_aligned_and_reject_invalid_samples():
    samples = np.zeros((256, 20))
    samples[:, 0] = np.arange(256) / 100
    samples[:, 1] = 4
    for position in range(3):
        samples[:, 2 + 6 * position: 8 + 6 * position] = position + 1

    x, y = windows(samples)
    assert x.shape == (3, 3, 128, 6)
    assert y.tolist() == [3, 3, 3]
    assert [x[0, position, 0, 0] for position in range(3)] == [1, 2, 3]

    samples[100, 8] = np.nan
    x, y = windows(samples)
    assert x.shape == (1, 3, 128, 6)
    assert y.tolist() == [3]

    samples[128:, 1] = 2
    x, y = windows(samples)
    assert x.shape == (1, 3, 128, 6)
    assert y.tolist() == [1]

    samples[:, 1] = 4
    samples[100, 8] = 2
    samples[128:, 0] += 1
    x, y = windows(samples)
    assert x.shape == (2, 3, 128, 6)
    assert y.tolist() == [3, 3]
