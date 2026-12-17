import numpy as np

from src.h31_equivalence_experiment import evaluate_h31_decision, paired_tost


def test_paired_tost_detects_equivalence_within_delta():
    rng = np.random.default_rng(123)
    baseline = np.full(30, 0.90) + rng.normal(0.0, 0.05, size=30)
    candidate = baseline + rng.normal(0.0005, 0.002, size=30)

    res = paired_tost(baseline, candidate, delta=0.01)
    assert res["n"] == 30
    assert res["df"] == 29
    assert res["equivalent"] is True
    assert res["non_inferior"] is True
    assert res["p_tost"] < 0.05
    assert res["ci95"][0] > -0.01


def test_paired_tost_rejects_equivalence_when_drop_exceeds_delta():
    rng = np.random.default_rng(456)
    baseline = np.full(30, 0.90) + rng.normal(0.0, 0.03, size=30)
    candidate = baseline - 0.025 + rng.normal(0.0, 0.003, size=30)

    res = paired_tost(baseline, candidate, delta=0.01)
    assert res["equivalent"] is False
    assert res["non_inferior"] is False
    assert res["p_tost"] > 0.05
    assert res["ci95"][0] < -0.01


def test_paired_tost_handles_zero_variance():
    baseline = np.full(10, 0.85)
    candidate = np.full(10, 0.85)
    res = paired_tost(baseline, candidate, delta=0.01)
    assert res["equivalent"] is True
    assert res["non_inferior"] is True
    assert res["p_tost"] == 0.0


def test_evaluate_h31_decision_outcomes():
    passing = {"equivalent": True, "non_inferior": True}
    failing = {"equivalent": False, "non_inferior": False}

    sup = evaluate_h31_decision(
        size_ratio=0.39,
        checks={"none_0": passing, "rotation_0": passing, "rotation_90": passing},
    )
    assert sup["status"] == "SUPPORTED"

    part = evaluate_h31_decision(
        size_ratio=0.39,
        checks={"none_0": passing, "rotation_0": passing, "rotation_90": failing},
    )
    assert part["status"] == "PARTIALLY SUPPORTED"

    fail_size = evaluate_h31_decision(
        size_ratio=0.60,
        checks={"none_0": passing, "rotation_0": passing, "rotation_90": passing},
    )
    assert fail_size["status"] == "NOT SUPPORTED"

    fail_zero = evaluate_h31_decision(
        size_ratio=0.39,
        checks={"none_0": failing, "rotation_0": passing, "rotation_90": passing},
    )
    assert fail_zero["status"] == "NOT SUPPORTED"
