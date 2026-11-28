from types import SimpleNamespace
import numpy as np
from src.fair_experiment import dataset_digest, split_indices


def test_matched_loso_split_has_no_subject_overlap_and_is_reproducible():
    data = SimpleNamespace(subjects=np.repeat(np.arange(1, 31), 12), y=np.tile(np.arange(6), 60), x=np.zeros((360, 2, 6)))
    train, val, test = split_indices(data, 'loso', 7, 11)
    assert set(data.subjects[test]) == {7}
    assert not (set(data.subjects[train]) & set(data.subjects[val]))
    assert not (set(data.subjects[train]) & set(data.subjects[test]))
    assert not (set(data.subjects[val]) & set(data.subjects[test]))
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), split_indices(data, 'loso', 7, 11)))
    assert dataset_digest(data) == dataset_digest(data)


def test_random_split_is_stratified_disjoint_and_exposes_subject_overlap():
    data = SimpleNamespace(subjects=np.repeat(np.arange(1, 31), 60), y=np.tile(np.arange(6), 300))
    train, val, test = split_indices(data, 'random', None, 11)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert set(data.subjects[train]) & set(data.subjects[test])
    assert set(data.y[test]) == set(range(6))


def test_random_purging_prevents_known_cross_partition_overlap():
    from src.random_purged_experiment import overlap_edges, purged_indices
    samples = np.arange(256 * 6, dtype=np.float32).reshape(256, 6)
    windows = np.stack((samples[:128], samples[64:192], samples[128:256]))
    assert set(map(tuple, overlap_edges(windows, np.array([1, 1, 2])))) == {(0, 1), (1, 2)}
    data = SimpleNamespace(subjects=np.repeat(np.arange(1, 31), 12), y=np.tile(np.arange(6), 60))
    edges = np.array([(i, i + 1) for i in range(359) if data.subjects[i] == data.subjects[i + 1]])
    train, validation, test, excluded = purged_indices(data, 11, edges)
    original_test = split_indices(data, 'random', None, 11)[2]
    assert set(test) == set(original_test)
    parts = [set(a) for a in (train, validation, test, excluded)]
    assert sum(map(len, parts)) == len(data.y)
    assert all(not (parts[i] & parts[j]) for i in range(4) for j in range(i + 1, 4))
    assert all(not any(a in parts[i] and b in parts[j] or b in parts[i] and a in parts[j]
                       for i in range(3) for j in range(i + 1, 3)) for a, b in edges)


def test_paired_analysis_matches_scipy_and_corrects_family():
    from scipy.stats import ttest_rel
    from src.analyze_fair import compare
    a, b = np.linspace(.4, .8, 30), np.linspace(.2, .35, 30)
    result = compare(a, b, 3)
    reference = ttest_rel(a, b)
    interval = reference.confidence_interval()
    assert result['n_subjects'] == 30
    np.testing.assert_allclose(result['mean_difference'], np.mean(a - b))
    np.testing.assert_allclose(result['confidence_95_unadjusted'], [interval.low, interval.high])
    np.testing.assert_allclose(result['p_bonferroni'], min(1., 3 * reference.pvalue))


def test_campaign_digest_detects_changed_results_but_ignores_work_files(tmp_path):
    from src.analyze_fair import campaign_digest
    folder = tmp_path / 'subject_01_seed_11'
    folder.mkdir()
    (folder / 'result.json').write_text('{"f1": 0.8}')
    initial = campaign_digest(tmp_path)
    working = tmp_path / '.working_incomplete'
    working.mkdir()
    (working / 'result.json').write_text('partial')
    assert campaign_digest(tmp_path) == initial
    (folder / 'result.json').write_text('{"f1": 0.9}')
    assert campaign_digest(tmp_path) != initial
