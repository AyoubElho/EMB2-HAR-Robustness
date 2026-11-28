"""Run subject-independent experiments without selecting on held-out subjects."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np
from .augmentation import augment, rotate_z
from .data_loader import LABELS, load_dataset
from .evaluation import calculate_metrics
from .models import extract_features, make_baseline, make_cnn
from .preprocessing import ChannelStandardizer, subject_split

STRATEGIES = {"none": (), "noise": ("noise",), "scaling": ("scaling",), "rotation": ("rotation",), "noise_scaling": ("noise", "scaling"), "combined": ("noise", "scaling", "rotation")}
ABLATIONS = list(STRATEGIES)
STRATEGIES.update({"shift": ("shift",), "rotation_small": ("rotation_small",), "axis_gain": ("axis_gain",), "magnitude": ("magnitude",)})


def train_cnn(x_train, y_train, x_val, y_val, seed, epochs, batch_size, fixed_epochs=False):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    model = make_cnn(seed)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2, min_lr=1e-5)]
    if fixed_epochs:
        callbacks = callbacks[1:]
    # Explicit small thread pools also keep the experiment usable on shared CPUs.
    options = tf.data.Options(); options.threading.private_threadpool_size = 1; options.threading.max_intra_op_parallelism = 1
    train = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(len(x_train), seed=seed, reshuffle_each_iteration=True).batch(batch_size).with_options(options)
    val = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size).with_options(options)
    history = model.fit(train, validation_data=val, epochs=epochs, verbose=0, callbacks=callbacks, shuffle=False)
    return model, history.history


def training_windows(x, methods, seed):
    result = x.copy()
    if methods:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(x), size=len(x) // 2, replace=False)
        result[indices] = augment(x[indices], methods, rng)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../UCI HAR Dataset"))
    parser.add_argument("--output", type=Path, required=True, help="Dossier de sortie ; reprise possible avec --resume")
    parser.add_argument("--resume", action="store_true", help="Reprendre une campagne interrompue avec la configuration d'origine")
    parser.add_argument("--models", nargs="+", choices=["logistic", "forest", "cnn"], default=["logistic", "forest", "cnn"])
    parser.add_argument("--subjects", type=int, nargs="+", help="Par défaut tous les sujets ; sous-ensemble = pilote")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=ABLATIONS)
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 15, 30, 45, 90, 180])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not args.seeds: parser.error("Époques, taille de lot et graines doivent être valides.")
    for name in ("models", "seeds", "strategies", "angles"):
        values = getattr(args, name)
        if len(set(values)) != len(values): parser.error(f"Les valeurs de {name} doivent être uniques.")
    ds = load_dataset(args.data)
    all_subjects = np.unique(ds.subjects)
    subjects = args.subjects if args.subjects else all_subjects.tolist()
    if len(set(subjects)) != len(subjects) or not set(subjects).issubset(set(all_subjects.tolist())):
        parser.error("La liste des sujets doit être unique et appartenir au dataset.")
    config = vars(args).copy(); config.pop("resume"); config["data"] = str(args.data.resolve()); config["output"] = str(args.output.resolve())
    config["is_full_loso"] = set(subjects) == set(all_subjects.tolist())
    config["training_protocol"] = "fixed_epochs_half_augmented_v2"
    config["warning"] = "Les rotations synthétiques ne constituent pas un test de placement réel."
    config_path = args.output / "config.json"
    if args.resume:
        if not config_path.exists() or json.loads(config_path.read_text()) != config:
            parser.error("Reprise impossible : configuration absente ou différente de la campagne initiale.")
        result_path = args.output / "results.json"
        rows = json.loads(result_path.read_text()) if result_path.exists() else []
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
        rows = []
    for seed in args.seeds:
        for subject in subjects:
            train_mask, val_mask, test_mask = subject_split(ds.subjects, subject, seed)
            normalizer = ChannelStandardizer.fit(ds.x[train_mask])
            x_train, y_train = ds.x[train_mask], ds.y[train_mask]
            x_val, y_val = normalizer.transform(ds.x[val_mask]), ds.y[val_mask]
            y_test = ds.y[test_mask]
            for model_name in args.models:
                strategies = args.strategies if model_name == "cnn" else ["none"]
                for strategy in strategies:
                    done_angles = {r["angle_degrees"] for r in rows if r["subject"] == subject and r["seed"] == seed and r["model"] == model_name and r["strategy"] == strategy}
                    if done_angles == set(args.angles):
                        print(f"Sujet {subject:02d} | graine {seed} | {model_name} | {strategy} déjà terminé", flush=True)
                        continue
                    if done_angles:
                        raise RuntimeError("Checkpoint incomplet : vérifier results.json avant la reprise")
                    train_x = normalizer.transform(training_windows(x_train, STRATEGIES[strategy], seed))
                    train_y = y_train
                    start = time.perf_counter()
                    if model_name == "cnn":
                        model, history = train_cnn(train_x, train_y, x_val, y_val, seed, args.epochs, args.batch_size, fixed_epochs=True)
                    else:
                        model = make_baseline(model_name, seed)
                        model.fit(extract_features(train_x), train_y)
                        history = None
                    train_seconds = time.perf_counter() - start
                    for angle in args.angles:
                        x_test = normalizer.transform(rotate_z(ds.x[test_mask], angle))
                        start = time.perf_counter()
                        if model_name == "cnn": pred = np.argmax(model(x_test, training=False).numpy(), axis=1)
                        else: pred = model.predict(extract_features(x_test))
                        infer_seconds = time.perf_counter() - start
                        scores = calculate_metrics(y_test, pred)
                        rows.append({"subject": int(subject), "seed": int(seed), "model": model_name, "strategy": strategy, "angle_degrees": angle, "n_test": len(y_test), "train_seconds": train_seconds, "inference_ms_per_window": 1000 * infer_seconds / len(y_test), **scores})
                    print(f"Sujet {subject:02d} | graine {seed} | {model_name} | {strategy} terminé", flush=True)
                    # Checkpoint after each model, so an interrupted run keeps its completed results.
                    if history is not None:
                        (args.output / f"history_subject{subject}_seed{seed}_{strategy}.json").write_text(json.dumps(history, indent=2))
                    temporary = args.output / "results.json.tmp"
                    temporary.write_text(json.dumps(rows, indent=2))
                    os.replace(temporary, args.output / "results.json")
    columns = [k for k in rows[0] if k != "confusion_matrix"]
    with (args.output / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for row in rows: writer.writerow({k: row[k] for k in columns})
    (args.output / "labels.json").write_text(json.dumps(LABELS, indent=2))
    print(f"Résultats : {args.output}")

if __name__ == "__main__": main()
