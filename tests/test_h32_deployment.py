import numpy as np

from src.analyze_h32_deployment import audit_phase_a, decide_h32_status


def _dummy_sync():
    return {"acc_hz_mean": 50.1, "gyro_hz_mean": 50.0, "sync_skew_p95_ms": 0.02}


def _dummy_support():
    return {
        "WALKING": 10,
        "WALKING_UPSTAIRS": 10,
        "WALKING_DOWNSTAIRS": 10,
        "SITTING": 10,
        "STANDING": 10,
        "LAYING": 10,
    }


def _dummy_sessions(all_pass=True, release=True):
    rows = []
    for d in ["d1", "d2", "d3"]:
        for s in range(1, 6):
            rows.append(
                {
                    "device_tag": d,
                    "session_number": s,
                    "build_mode": "release" if release else "debug",
                    "session_passed": all_pass,
                }
            )
    return rows


def test_decide_h32_status_supported_on_latency_ram_even_when_stationary():
    audits = {
        d: {
            "sensor_sync": _dummy_sync(),
            "per_class_support": _dummy_support(),
            "is_physically_stationary": True,
        }
        for d in ["d1", "d2", "d3"]
    }
    res = decide_h32_status(_dummy_sessions(True, True), audits)
    assert res["status"] == "SUPPORTED"
    assert res["all_technical_thresholds_passed"] is True
    assert res["dynamic_motion_verified"] is False


def test_decide_h32_status_partially_supported_when_one_session_fails():
    audits = {
        d: {
            "sensor_sync": _dummy_sync(),
            "per_class_support": _dummy_support(),
            "is_physically_stationary": False,
        }
        for d in ["d1", "d2", "d3"]
    }
    sessions = _dummy_sessions(True, True)
    sessions[-1]["session_passed"] = False
    res = decide_h32_status(sessions, audits)
    assert res["status"] == "PARTIALLY SUPPORTED"


def test_audit_phase_a_detects_stationary_signal():
    rng = np.random.default_rng(7)
    base = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    wins = [{"window": (base + rng.normal(0.0, 0.001, size=(128, 6))).tolist()} for _ in range(6)]
    pa = {
        "phase_a_metadata": {
            "n_windows": 6,
            "sensor_sync": _dummy_sync(),
            "signal_collection_ms": {"mean": 1280.0},
            "window_processing_ms": {"mean": 0.5},
            "total_display_latency_ms": {"mean": 10.0},
            "live_classification": {
                "accuracy": 0.1667,
                "macro_f1": 0.0476,
                "per_class": {k: {"support": 1} for k in _dummy_support()},
                "confusion_matrix": [[0]],
            },
        },
        "windows": wins,
    }
    audit = audit_phase_a(pa)
    assert audit["is_physically_stationary"] is True
