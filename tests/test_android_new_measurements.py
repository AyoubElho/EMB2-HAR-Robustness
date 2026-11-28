"""Check the archived device measurements against their raw samples."""
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]


def test_new_android_sessions_match_raw_samples():
    folder = ROOT / 'experiments/results/android_benchmark_20261128_new'
    conditions = json.loads((folder / 'conditions.json').read_text())
    model = ROOT / 'flutter_app/assets/har_model_int8.tflite'
    model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    assert len(set(conditions['sessions'])) == 3
    for name in conditions['sessions']:
        record = json.loads((folder / name).read_text())
        values = sorted(record['latency_microseconds'])
        assert record['warmup_iterations'] == 50 and len(values) == 500
        assert record['device']['model_sha256'] == model_sha256
        assert math.isclose(record['latency_ms']['mean'], statistics.mean(values) / 1000)
        assert math.isclose(record['latency_ms']['median'], statistics.median(values) / 1000)
        assert math.isclose(record['latency_ms']['p95'], values[math.ceil(.95 * len(values)) - 1] / 1000)
        assert record['max_sampled_pss_kb'] == max(s['pss_kb'] for s in record['memory_samples'] if s['pss_kb'] is not None)
        assert record['latency_ms']['p95'] <= 128
        assert record['max_sampled_pss_kb'] <= 512 * 1024
