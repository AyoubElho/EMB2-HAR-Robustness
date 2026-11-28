"""Exploratory Keras/INT8 agreement for a prespecified exported fold."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from .augmentation import rotate_z
from .data_loader import load_dataset
from .evaluation import calculate_metrics
from .export_tflite import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../UCI HAR Dataset"))
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 90])
    args = parser.parse_args(); p = args.export
    cfg = json.loads((p / "preprocessing_config.json").read_text())
    export_report = json.loads((p / "export_report.json").read_text())
    data = load_dataset(args.data); mask = data.subjects == export_report["test_subject"]
    model = tf.keras.models.load_model(p / "best_model.keras")
    report = {}
    for angle in args.angles:
        x = ((rotate_z(data.x[mask], angle) - np.asarray(cfg["mean"], dtype=np.float32)) / np.asarray(cfg["scale"], dtype=np.float32)).astype(np.float32)
        reference = np.argmax(model(x, training=False).numpy(), axis=1)
        interpreter = tf.lite.Interpreter(model_path=str(p / "har_model_int8.tflite"), num_threads=1)
        quantized, _, _ = predict(interpreter, x)
        report[f"{angle:g}"] = {"keras_f1_macro": calculate_metrics(data.y[mask], reference)["f1_macro"], "int8_f1_macro": calculate_metrics(data.y[mask], quantized)["f1_macro"], "agreement": float(np.mean(reference == quantized)), "n": len(quantized)}
    target = p / "rotation_parity_exploratory.json"; target.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
