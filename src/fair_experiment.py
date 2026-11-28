"""Run matched model comparisons and LOSO float/INT8 exports without overwriting runs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from sklearn.model_selection import train_test_split
from .data_loader import LABELS, load_dataset
from .evaluation import calculate_metrics
from .models import extract_features, make_baseline
from .preprocessing import ChannelStandardizer, subject_split
from .run_experiment import train_cnn


def split_indices(data, protocol, subject, seed):
    if protocol == 'loso':
        train, val, test = subject_split(data.subjects, subject, seed)
        return tuple(np.flatnonzero(mask) for mask in (train, val, test))
    indices = np.arange(len(data.y))
    train_val, test = train_test_split(indices, test_size=.2, random_state=seed, stratify=data.y)
    train, val = train_test_split(train_val, test_size=.2, random_state=seed, stratify=data.y[train_val])
    return train, val, test


def dataset_digest(data):
    digest = hashlib.sha256()
    for item in (data.x, data.y, data.subjects):
        digest.update(np.ascontiguousarray(item).tobytes())
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def convert_models(model, calibration, folder):
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_model = converter.convert()
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([item[None, ...]] for item in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int_model = converter.convert()
    for name, content in [('float32.tflite', float_model), ('int8.tflite', int_model)]:
        (folder / name).write_bytes(content)
    return float_model, int_model


def run_fold(data, protocol, subject, seed, epochs, batch_size, folder):
    from .export_tflite import predict
    import tensorflow as tf
    train, val, test = split_indices(data, protocol, subject, seed)
    if len(np.intersect1d(train, val)) or len(np.intersect1d(train, test)) or len(np.intersect1d(val, test)):
        raise ValueError('Window indices overlap across partitions')
    if protocol == 'loso':
        train_subjects, val_subjects, test_subjects = [set(data.subjects[ix]) for ix in (train, val, test)]
        if train_subjects & val_subjects or train_subjects & test_subjects or val_subjects & test_subjects:
            raise ValueError('Subject leakage in LOSO split')
    np.savez_compressed(folder / 'indices.npz', train=train, validation=val, test=test)
    scaler = ChannelStandardizer.fit(data.x[train])
    write_json(folder / 'normalization.json', scaler.to_dict())
    x_train = scaler.transform(data.x[train]); x_val = scaler.transform(data.x[val]); x_test = scaler.transform(data.x[test])
    y_train, y_val, y_test = data.y[train], data.y[val], data.y[test]
    result = {'protocol': protocol, 'subject': subject, 'seed': seed, 'counts': {'train': len(train), 'validation': len(val), 'test': len(test)},
              'subjects': {name: np.unique(data.subjects[ix]).tolist() for name, ix in [('train', train), ('validation', val), ('test', test)]}, 'models': {}}
    features = extract_features(x_train); test_features = extract_features(x_test)
    for name in ('logistic', 'forest'):
        start = time.perf_counter(); model = make_baseline(name, seed); model.fit(features, y_train)
        prediction = model.predict(test_features)
        result['models'][name] = {**calculate_metrics(y_test, prediction), 'train_and_predict_seconds': time.perf_counter() - start}
        if protocol == 'random':
            result['models'][name]['per_subject'] = {str(s): calculate_metrics(y_test[data.subjects[test] == s], prediction[data.subjects[test] == s]) for s in np.unique(data.subjects[test])}
    start = time.perf_counter()
    cnn, history = train_cnn(x_train, y_train, x_val, y_val, seed, epochs, batch_size, fixed_epochs=True)
    prediction = np.argmax(cnn(x_test, training=False).numpy(), axis=1)
    result['models']['cnn'] = {**calculate_metrics(y_test, prediction), 'train_and_predict_seconds': time.perf_counter() - start}
    if protocol == 'random':
        result['models']['cnn']['per_subject'] = {str(s): calculate_metrics(y_test[data.subjects[test] == s], prediction[data.subjects[test] == s]) for s in np.unique(data.subjects[test])}
    cnn.save(folder / 'model.keras')
    write_json(folder / 'history.json', history)
    if protocol == 'loso':
        rng = np.random.default_rng(seed)
        calibration_indices = rng.choice(train, size=min(256, len(train)), replace=False)
        np.save(folder / 'calibration_indices.npy', calibration_indices)
        float_bytes, int_bytes = convert_models(cnn, scaler.transform(data.x[calibration_indices]), folder)
        result['quantization'] = {}
        for name, content in [('float32', float_bytes), ('int8', int_bytes)]:
            p, inp, out = predict(tf.lite.Interpreter(model_content=content, num_threads=1), x_test)
            result['quantization'][name] = {**calculate_metrics(y_test, p), 'bytes': len(content), 'agreement_with_keras': float(np.mean(p == prediction)),
                                           'input_dtype': str(inp['dtype']), 'output_dtype': str(out['dtype'])}
    write_json(folder / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('../UCI HAR Dataset'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', choices=('loso', 'random'), required=True)
    p.add_argument('--subjects', type=int, nargs='+')
    p.add_argument('--seeds', type=int, nargs='+', default=[11,22,33])
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds): p.error('Invalid epochs, batch size or seeds')
    if args.protocol == 'random' and args.subjects: p.error('--subjects is only valid with loso')
    data = load_dataset(args.data)
    subjects = args.subjects if args.subjects else np.unique(data.subjects).tolist()
    if len(set(subjects)) != len(subjects) or not set(subjects).issubset(set(data.subjects.tolist())): p.error('Invalid subjects')
    source_files = [Path(__file__), Path(__file__).with_name('run_experiment.py'), Path(__file__).with_name('data_loader.py'), Path(__file__).with_name('preprocessing.py'), Path(__file__).with_name('models.py'), Path(__file__).with_name('evaluation.py'), Path(__file__).with_name('export_tflite.py')]
    config = {'protocol': args.protocol, 'subjects': subjects if args.protocol == 'loso' else None, 'seeds': args.seeds, 'epochs': args.epochs, 'batch_size': args.batch_size,
              'data': str(args.data.resolve()), 'dataset_sha256': dataset_digest(data), 'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
              'versions': {p: importlib.metadata.version(p) for p in ('numpy','scikit-learn','tensorflow-cpu')}, 'python': platform.python_version(),
              'random_split_warning': 'Random window split leaks subject identity and potentially overlaps windows; diagnostic only.' if args.protocol == 'random' else None}
    if args.resume:
        if not (args.output / 'config.json').is_file() or json.loads((args.output / 'config.json').read_text()) != config: p.error('Cannot resume: configuration, dataset, source or environment differs')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'config.json', config)
        write_json(args.output / 'labels.json', LABELS)
    for seed in args.seeds:
        for subject in subjects if args.protocol == 'loso' else [None]:
            name = f'subject_{subject:02d}_seed_{seed}' if subject is not None else f'random_seed_{seed}'
            final = args.output / name
            if final.exists():
                if not (final / 'result.json').is_file(): raise RuntimeError(f'Incomplete existing fold: {final}')
                print('SKIP', name, flush=True); continue
            work = Path(tempfile.mkdtemp(prefix='.working_', dir=args.output))
            try:
                result = run_fold(data, args.protocol, subject, seed, args.epochs, args.batch_size, work)
                work.rename(final)
            except Exception:
                shutil.rmtree(work, ignore_errors=True)
                raise
            print(f"DONE {name}: CNN F1={result['models']['cnn']['f1_macro']:.4f}", flush=True)
    print('Results saved to', args.output, flush=True)

if __name__ == '__main__': main()
