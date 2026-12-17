from types import SimpleNamespace
import numpy as np

from src.h11_matched_experiment import build_matched_indices, decide_h11_status


def _synthetic_dataset():
    # 30 subjects, 120 windows each (20 per class, non-overlapping every step 2 -> 60 per subject, 10 per class)
    subjects = np.repeat(np.arange(1, 31), 120)
    y = np.tile(np.repeat(np.arange(6), 20), 30)
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, size=(len(y), 128, 6)).astype(np.float32)
    return SimpleNamespace(x=x, y=y, subjects=subjects)


def test_build_matched_indices_enforces_exact_parity():
    data = _synthetic_dataset()
    splits = build_matched_indices(data, subject=5, seed=77)
    ltr, lva, lte = splits["loso"]
    rtr, rva, rte = splits["random"]

    assert np.array_equal(lte, rte)
    assert len(ltr) == len(rtr)
    assert len(lva) == len(rva)
    assert np.array_equal(np.bincount(data.y[ltr], minlength=6), np.bincount(data.y[rtr], minlength=6))
    assert np.array_equal(np.bincount(data.y[lva], minlength=6), np.bincount(data.y[rva], minlength=6))
    assert 5 not in set(data.subjects[ltr])
    assert 5 not in set(data.subjects[lva])
    assert set(data.subjects[lte]) == {5}
    assert splits["subject_in_rand_train"] > 0


def test_decide_h11_status_rules():
    pos = {"mean_difference": 0.05, "confidence_95_unadjusted": [0.02, 0.08], "p_bonferroni": 0.001}
    neg = {"mean_difference": -0.04, "confidence_95_unadjusted": [-0.07, -0.01], "p_bonferroni": 0.01}
    ns = {"mean_difference": 0.005, "confidence_95_unadjusted": [-0.01, 0.02], "p_bonferroni": 0.90}

    assert decide_h11_status({"logistic": pos, "forest": pos, "cnn": pos})["status"] == "SUPPORTED"
    assert decide_h11_status({"logistic": pos, "forest": pos, "cnn": ns})["status"] == "PARTIALLY SUPPORTED"
    assert decide_h11_status({"logistic": pos, "forest": pos, "cnn": neg})["status"] == "PARTIALLY SUPPORTED"
    assert decide_h11_status({"logistic": ns, "forest": neg, "cnn": ns})["status"] == "NOT SUPPORTED"
