from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from scipy import stats
import tensorflow as tf

from .augmentation import rotate_z
from .data_loader import load_dataset
from .evaluation import calculate_metrics
from .export_tflite import predict as tflite_predict
from .fair_experiment import convert_models, dataset_digest, write_json
from .preprocessing import ChannelStandardizer, subject_split
from .run_experiment import STRATEGIES, train_cnn, training_windows

DEFAULT_SEEDS = [44, 55, 66]
DEFAULT_REGIMES = ["none", "rotation"]
DEFAULT_ANGLES = [0, 90]
DEFAULT_DELTA = 0.01
DEFAULT_MAX_SIZE_RATIO = 0.50


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_tost(
    baseline: np.ndarray | list[float],
    candidate: np.ndarray | list[float],
    delta: float = DEFAULT_DELTA,
    alpha: float = 0.05,
) -> dict:
    """Two One-Sided Tests (TOST) and 95% CI for paired difference (candidate - baseline)."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("baseline and candidate must be 1D arrays of equal length >= 2")

    diff = b - a
    n = len(diff)
    df = n - 1
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    se = sd_diff / np.sqrt(n)

    if se == 0.0:
        ci95_low = mean_diff
        ci95_high = mean_diff
        ci90_low = mean_diff
        ci90_high = mean_diff
        p_lower = 0.0 if mean_diff > -delta else 1.0
        p_upper = 0.0 if mean_diff < delta else 1.0
        t_lower = float("inf") if mean_diff > -delta else float("-inf")
        t_upper = float("-inf") if mean_diff < delta else float("inf")
    else:
        t_crit_95 = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        t_crit_90 = float(stats.t.ppf(1.0 - alpha, df=df))
        ci95_low = float(mean_diff - t_crit_95 * se)
        ci95_high = float(mean_diff + t_crit_95 * se)
        ci90_low = float(mean_diff - t_crit_90 * se)
        ci90_high = float(mean_diff + t_crit_90 * se)

        t_lower = float((mean_diff + delta) / se)
        t_upper = float((mean_diff - delta) / se)
        p_lower = float(stats.t.sf(t_lower, df=df))
        p_upper = float(stats.t.cdf(t_upper, df=df))

    p_tost = float(max(p_lower, p_upper))
    return {
        "n": int(n),
        "df": int(df),
        "delta": float(delta),
        "alpha": float(alpha),
        "mean_baseline": float(np.mean(a)),
        "sd_baseline": float(np.std(a, ddof=1)),
        "mean_candidate": float(np.mean(b)),
        "sd_candidate": float(np.std(b, ddof=1)),
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se": float(se),
        "ci95": [ci95_low, ci95_high],
        "ci90": [ci90_low, ci90_high],
        "t_lower": t_lower,
        "p_lower": p_lower,
        "t_upper": t_upper,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha),
        "non_inferior": bool(ci95_low > -delta),
    }


def evaluate_h31_decision(
    size_ratio: float,
    checks: dict[str, dict],
    max_size_ratio: float = DEFAULT_MAX_SIZE_RATIO,
) -> dict:
    """Apply the pre-registered decision rule for H3.1."""
    compression_ok = bool(size_ratio <= max_size_ratio)
    none_0 = checks["none_0"]
    rot_0 = checks["rotation_0"]
    rot_90 = checks["rotation_90"]

    zero_deg_ok = bool(
        none_0["equivalent"]
        and none_0["non_inferior"]
        and rot_0["equivalent"]
        and rot_0["non_inferior"]
    )
    rot_90_ok = bool(rot_90["equivalent"] and rot_90["non_inferior"])

    if compression_ok and zero_deg_ok and rot_90_ok:
        status = "SUPPORTED"
    elif compression_ok and zero_deg_ok:
        status = "PARTIALLY SUPPORTED"
    else:
        status = "NOT SUPPORTED"

    return {
        "status": status,
        "compression_ok": compression_ok,
        "zero_deg_ok": zero_deg_ok,
        "rot_90_ok": rot_90_ok,
        "size_ratio": float(size_ratio),
        "max_size_ratio": float(max_size_ratio),
    }


def _evaluate_angle(
    keras_model: tf.keras.Model,
    f32_interp: tf.lite.Interpreter,
    i8_interp: tf.lite.Interpreter,
    x_test_raw: np.ndarray,
    y_test: np.ndarray,
    standardizer: ChannelStandardizer,
    angle: int,
) -> dict:
    x_eval = x_test_raw if angle == 0 else rotate_z(x_test_raw, angle)
    x_eval_std = standardizer.transform(x_eval)

    keras_probs = keras_model.predict(x_eval_std, batch_size=256, verbose=0)
    keras_preds = np.argmax(keras_probs, axis=1)
    f32_preds, _, _ = tflite_predict(f32_interp, x_eval_std)
    i8_preds, _, _ = tflite_predict(i8_interp, x_eval_std)

    k_metrics = calculate_metrics(y_test, keras_preds)
    f32_metrics = calculate_metrics(y_test, f32_preds)
    i8_metrics = calculate_metrics(y_test, i8_preds)

    return {
        "angle": int(angle),
        "n_windows": int(len(y_test)),
        "keras": {"f1_macro": k_metrics["f1_macro"], "accuracy": k_metrics["accuracy"]},
        "float32": {"f1_macro": f32_metrics["f1_macro"], "accuracy": f32_metrics["accuracy"]},
        "int8": {"f1_macro": i8_metrics["f1_macro"], "accuracy": i8_metrics["accuracy"]},
        "agreement_int8_float32": float(np.mean(i8_preds == f32_preds)),
        "agreement_int8_keras": float(np.mean(i8_preds == keras_preds)),
    }


def run_fold(
    data,
    regime: str,
    test_subject: int,
    seed: int,
    angles: list[int],
    epochs: int,
    batch_size: int,
) -> dict:
    train_mask, val_mask, test_mask = subject_split(data.subjects, test_subject, seed)
    x_train_raw = training_windows(data.x[train_mask], STRATEGIES[regime], seed)
    standardizer = ChannelStandardizer.fit(x_train_raw)
    x_train = standardizer.transform(x_train_raw)
    x_val = standardizer.transform(data.x[val_mask])
    y_train = data.y[train_mask]
    y_val = data.y[val_mask]
    x_test_raw = data.x[test_mask]
    y_test = data.y[test_mask]

    model, history = train_cnn(
        x_train,
        y_train,
        x_val,
        y_val,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        fixed_epochs=True,
    )
    epochs_trained = len(history.get("loss", [])) if isinstance(history, dict) else int(epochs)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        float_model, int_model = convert_models(model, x_train[:256], tmp_path)
        bytes_f32 = len(float_model)
        bytes_i8 = len(int_model)

        f32_interp = tf.lite.Interpreter(model_path=str(tmp_path / "float32.tflite"))
        f32_interp.allocate_tensors()
        i8_interp = tf.lite.Interpreter(model_path=str(tmp_path / "int8.tflite"))
        i8_interp.allocate_tensors()

        angle_results = {
            str(angle): _evaluate_angle(
                model, f32_interp, i8_interp, x_test_raw, y_test, standardizer, angle
            )
            for angle in angles
        }

    return {
        "regime": regime,
        "test_subject": int(test_subject),
        "seed": int(seed),
        "epochs_trained": int(epochs_trained),
        "bytes_float32": int(bytes_f32),
        "bytes_int8": int(bytes_i8),
        "size_ratio": float(bytes_i8 / bytes_f32),
        "size_reduction_pct": float(100.0 * (1.0 - bytes_i8 / bytes_f32)),
        "angles": angle_results,
    }


def summarize_results(
    fold_records: list[dict],
    regimes: list[str],
    angles: list[int],
    delta: float = DEFAULT_DELTA,
) -> dict:
    by_condition: dict[str, dict] = {}
    tost_checks: dict[str, dict] = {}

    for regime in regimes:
        regime_rows = [r for r in fold_records if r["regime"] == regime]
        subjects = sorted({r["test_subject"] for r in regime_rows})
        for angle in angles:
            key = f"{regime}_{angle}"
            f32_subj, i8_subj, keras_subj = [], [], []
            agree_f32_subj, agree_k_subj = [], []

            for subj in subjects:
                s_rows = [r for r in regime_rows if r["test_subject"] == subj]
                f32_subj.append(float(np.mean([r["angles"][str(angle)]["float32"]["f1_macro"] for r in s_rows])))
                i8_subj.append(float(np.mean([r["angles"][str(angle)]["int8"]["f1_macro"] for r in s_rows])))
                keras_subj.append(float(np.mean([r["angles"][str(angle)]["keras"]["f1_macro"] for r in s_rows])))
                agree_f32_subj.append(
                    float(np.mean([r["angles"][str(angle)]["agreement_int8_float32"] for r in s_rows]))
                )
                agree_k_subj.append(
                    float(np.mean([r["angles"][str(angle)]["agreement_int8_keras"] for r in s_rows]))
                )

            tost = paired_tost(f32_subj, i8_subj, delta=delta) if len(subjects) >= 2 else None
            if tost is not None:
                tost_checks[key] = tost
            by_condition[key] = {
                "regime": regime,
                "angle": int(angle),
                "n_subjects": len(subjects),
                "n_folds": len(regime_rows),
                "keras_f1_mean": float(np.mean(keras_subj)),
                "keras_f1_sd": float(np.std(keras_subj, ddof=1)) if len(subjects) > 1 else 0.0,
                "float32_f1_mean": float(np.mean(f32_subj)),
                "float32_f1_sd": float(np.std(f32_subj, ddof=1)) if len(subjects) > 1 else 0.0,
                "int8_f1_mean": float(np.mean(i8_subj)),
                "int8_f1_sd": float(np.std(i8_subj, ddof=1)) if len(subjects) > 1 else 0.0,
                "agreement_int8_float32_mean": float(np.mean(agree_f32_subj)),
                "agreement_int8_keras_mean": float(np.mean(agree_k_subj)),
                "tost": tost,
            }

    mean_bytes_f32 = float(np.mean([r["bytes_float32"] for r in fold_records]))
    mean_bytes_i8 = float(np.mean([r["bytes_int8"] for r in fold_records]))
    mean_size_ratio = float(mean_bytes_i8 / mean_bytes_f32)

    decision = None
    if {"none_0", "rotation_0", "rotation_90"}.issubset(tost_checks.keys()):
        decision = evaluate_h31_decision(mean_size_ratio, tost_checks)

    return {
        "n_total_folds": len(fold_records),
        "bytes_float32_mean": mean_bytes_f32,
        "bytes_int8_mean": mean_bytes_i8,
        "size_ratio_mean": mean_size_ratio,
        "size_reduction_pct_mean": float(100.0 * (1.0 - mean_size_ratio)),
        "conditions": by_condition,
        "decision": decision,
    }


def _atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-registered H3.1 equivalence & rotation campaign.")
    parser.add_argument("--data-root", type=Path, default=Path("../UCI HAR Dataset"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/h31_equivalence_20261210"),
    )
    parser.add_argument(
        "--protocol-path",
        type=Path,
        default=Path("reports/protocole_h31_equivalence_20261210.md"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--regimes", type=str, nargs="+", default=DEFAULT_REGIMES)
    parser.add_argument("--angles", type=int, nargs="+", default=DEFAULT_ANGLES)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    data = load_dataset(args.data_root)
    subjects = sorted(args.subjects) if args.subjects else sorted(np.unique(data.subjects).tolist())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = args.output_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "data_root": str(args.data_root),
        "dataset_digest": dataset_digest(data),
        "protocol_path": str(args.protocol_path),
        "protocol_sha256": file_sha256(args.protocol_path) if args.protocol_path.exists() else None,
        "seeds": [int(s) for s in args.seeds],
        "regimes": list(args.regimes),
        "angles": [int(a) for a in args.angles],
        "subjects": [int(s) for s in subjects],
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "delta": float(args.delta),
    }
    write_json(args.output_dir / "config.json", config)

    fold_records: list[dict] = []
    total = len(args.regimes) * len(subjects) * len(args.seeds)
    done = 0

    for regime in args.regimes:
        for subj in subjects:
            for seed in args.seeds:
                fold_file = folds_dir / f"regime_{regime}_subject_{subj:02d}_seed_{seed}.json"
                if args.resume and fold_file.exists():
                    record = json.loads(fold_file.read_text())
                else:
                    record = run_fold(
                        data=data,
                        regime=regime,
                        test_subject=subj,
                        seed=seed,
                        angles=args.angles,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                    )
                    _atomic_write_json(fold_file, record)
                fold_records.append(record)
                done += 1
                if done % 10 == 0 or done == total:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[{done}/{total}] regime={regime} subj={subj:02d} seed={seed} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    summary = summarize_results(fold_records, args.regimes, args.angles, delta=args.delta)
    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    _atomic_write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
