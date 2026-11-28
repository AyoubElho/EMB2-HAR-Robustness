"""Train a pre-specified fold and export float and fully integer TFLite models.

This is a deployment demonstration, not selection of the best LOSO test fold.
"""
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
import numpy as np
import tensorflow as tf
from .augmentation import augment
from .data_loader import LABELS, load_dataset
from .preprocessing import ChannelStandardizer, subject_split
from .run_experiment import STRATEGIES, train_cnn
from .evaluation import calculate_metrics


def predict(interpreter, x):
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    result = []
    for sample in x:
        value = sample[None, ...].astype(np.float32)
        if np.issubdtype(input_details["dtype"], np.integer):
            scale, zero = input_details["quantization"]
            limits = np.iinfo(input_details["dtype"])
            value = np.clip(np.rint(value / scale + zero), limits.min, limits.max).astype(input_details["dtype"])
        interpreter.set_tensor(input_details["index"], value)
        interpreter.invoke()
        result.append(interpreter.get_tensor(output_details["index"])[0])
    return np.argmax(np.stack(result), axis=1), input_details, output_details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../UCI HAR Dataset")); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--subject", type=int, default=1); p.add_argument("--seed", type=int, default=11)
    p.add_argument("--strategy", choices=STRATEGIES, default="rotation"); p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-test-windows", type=int, default=None, help="Réduire uniquement pour un test technique")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_test_windows is not None and args.max_test_windows < 1): p.error("Valeurs numériques invalides")
    args.output.mkdir(parents=True, exist_ok=False)
    ds = load_dataset(args.data)
    train, val, test = subject_split(ds.subjects, args.subject, args.seed)
    normalizer = ChannelStandardizer.fit(ds.x[train])
    x_train, y_train = ds.x[train], ds.y[train]
    if STRATEGIES[args.strategy]:
        transformed = augment(x_train, STRATEGIES[args.strategy], np.random.default_rng(args.seed))
        x_train = np.concatenate([x_train, transformed]); y_train = np.tile(y_train, 2)
    model, history = train_cnn(normalizer.transform(x_train), y_train, normalizer.transform(ds.x[val]), ds.y[val], args.seed, args.epochs, args.batch_size)
    model.save(args.output / "best_model.keras")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite = converter.convert(); (args.output / "har_model.tflite").write_bytes(tflite)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    calibration_rng = np.random.default_rng(args.seed)
    calibration_x = ds.x[train]
    calibration_idx = calibration_rng.choice(len(calibration_x), size=min(256, len(calibration_x)), replace=False)
    calibration = normalizer.transform(calibration_x[calibration_idx])
    def representative():
        for item in calibration: yield [item[None,...]]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8; converter.inference_output_type = tf.int8
    int8 = converter.convert(); (args.output / "har_model_int8.tflite").write_bytes(int8)
    (args.output / "preprocessing_config.json").write_text(json.dumps(normalizer.to_dict(), indent=2))
    (args.output / "labels.json").write_text(json.dumps(LABELS, indent=2))
    (args.output / "history.json").write_text(json.dumps(history, indent=2))
    x_test, y_test = normalizer.transform(ds.x[test]), ds.y[test]
    if args.max_test_windows: x_test, y_test = x_test[:args.max_test_windows], y_test[:args.max_test_windows]
    keras_prediction = np.argmax(model(x_test, training=False).numpy(), axis=1)
    # Even a 30-epoch export evaluates only a single prespecified held-out subject.
    report = {"test_subject": args.subject, "seed": args.seed, "strategy": args.strategy, "epochs_requested": args.epochs, "n_test_windows": len(y_test), "pilot": True, "scope": "single pre-specified fold; not full LOSO or device validation", "keras": calculate_metrics(y_test, keras_prediction)}
    for name, model_bytes in [("float32", tflite), ("int8", int8)]:
        interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
        start = time.perf_counter(); predictions, inp, out = predict(interpreter, x_test); elapsed = time.perf_counter()-start
        report[name] = {**calculate_metrics(y_test, predictions), "bytes": len(model_bytes), "agreement_with_keras": float(np.mean(predictions == keras_prediction)), "mean_host_ms_per_window_including_io": 1000 * elapsed / len(y_test), "input_dtype": str(inp["dtype"]), "output_dtype": str(out["dtype"]), "input_quantization": list(inp["quantization"]), "output_quantization": list(out["quantization"])}
    (args.output / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == "__main__": main()
