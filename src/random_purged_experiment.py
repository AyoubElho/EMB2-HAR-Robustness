"""Random window splits with shared-sample and adjacent-window purging."""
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
from .data_loader import LABELS, load_dataset
from .evaluation import calculate_metrics
from .fair_experiment import dataset_digest, split_indices, write_json
from .models import extract_features, make_baseline
from .preprocessing import ChannelStandardizer
from .run_experiment import train_cnn


def overlap_edges(x, subjects):
    """Conservatively include adjacent same-subject and exact half-window overlaps."""
    edges = {(i, i + 1) for i in range(len(x) - 1) if subjects[i] == subjects[i + 1]}
    heads = {}
    for i, window in enumerate(x):
        heads.setdefault(window[:64].tobytes(), []).append(i)
    for i, window in enumerate(x):
        for j in heads.get(window[64:].tobytes(), ()):
            if i != j:
                edges.add(tuple(sorted((i, j))))
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def purged_indices(data, seed, edges):
    train, val, test = split_indices(data, 'random', None, seed)
    partitions = np.full(len(data.y), -1, dtype=np.int8)
    partitions[train] = 0; partitions[val] = 1; partitions[test] = 2
    # Preserve test windows, remove validation neighbors of test, then train neighbors of either.
    for source, target in ((1, 2), (0, 2), (0, 1)):
        a, b = edges[:, 0], edges[:, 1]
        remove = np.concatenate((a[(partitions[a] == source) & (partitions[b] == target)],
                                 b[(partitions[b] == source) & (partitions[a] == target)]))
        partitions[remove] = -1
    a, b = edges[:, 0], edges[:, 1]
    if np.any((partitions[a] >= 0) & (partitions[b] >= 0) & (partitions[a] != partitions[b])):
        raise RuntimeError('Overlapping or adjacent windows cross partitions')
    return tuple(np.flatnonzero(partitions == i) for i in (0, 1, 2, -1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('../UCI HAR Dataset'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--epochs', type=int, default=5); p.add_argument('--batch-size', type=int, default=128)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.epochs < 1 or args.batch_size < 1: p.error('Invalid parameters')
    data = load_dataset(args.data)
    edges = overlap_edges(data.x, data.subjects)
    source_files = [Path(__file__), Path(__file__).with_name('fair_experiment.py'), Path(__file__).with_name('run_experiment.py'), Path(__file__).with_name('data_loader.py'), Path(__file__).with_name('preprocessing.py'), Path(__file__).with_name('models.py'), Path(__file__).with_name('evaluation.py')]
    config = {'protocol': 'random_window_purged', 'seeds': args.seeds, 'epochs': args.epochs, 'batch_size': args.batch_size,
              'data': str(args.data.resolve()), 'dataset_sha256': dataset_digest(data),
              'source_sha256': {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in source_files},
              'versions': {q: importlib.metadata.version(q) for q in ('numpy', 'scikit-learn', 'tensorflow-cpu')},
              'python': platform.python_version(), 'overlap_edges': len(edges),
              'caveat': 'Random split includes the same subjects in training/test and uses a smaller training set after purging; not subject-independent.'}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', config); write_json(args.output / 'labels.json', LABELS)
    for seed in args.seeds:
        work = Path(tempfile.mkdtemp(prefix='.working_', dir=args.output))
        try:
            train, val, test, excluded = purged_indices(data, seed, edges)
            np.savez_compressed(work / 'indices.npz', train=train, validation=val, test=test, excluded=excluded)
            scaler = ChannelStandardizer.fit(data.x[train]); write_json(work / 'normalization.json', scaler.to_dict())
            x_train, x_val, x_test = (scaler.transform(data.x[ix]) for ix in (train, val, test))
            y_train, y_val, y_test = (data.y[ix] for ix in (train, val, test))
            result = {'protocol': 'random_window_purged', 'seed': seed,
                      'counts': {'train': len(train), 'validation': len(val), 'test': len(test), 'excluded': len(excluded)},
                      'subjects': {name: np.unique(data.subjects[ix]).tolist() for name, ix in [('train', train), ('validation', val), ('test', test)]}, 'models': {}}
            features, test_features = extract_features(x_train), extract_features(x_test)
            for name in ('logistic', 'forest', 'cnn'):
                start = time.perf_counter()
                if name == 'cnn':
                    model, history = train_cnn(x_train, y_train, x_val, y_val, seed, args.epochs, args.batch_size, fixed_epochs=True)
                    prediction = np.argmax(model(x_test, training=False).numpy(), axis=1)
                    model.save(work / 'model.keras'); write_json(work / 'history.json', history)
                else:
                    model = make_baseline(name, seed); model.fit(features, y_train); prediction = model.predict(test_features)
                result['models'][name] = {**calculate_metrics(y_test, prediction), 'train_and_predict_seconds': time.perf_counter() - start,
                    'per_subject': {str(s): calculate_metrics(y_test[data.subjects[test] == s], prediction[data.subjects[test] == s]) for s in np.unique(data.subjects[test])}}
            write_json(work / 'result.json', result)
            work.rename(args.output / f'random_seed_{seed}')
            print(f"DONE seed={seed} train={len(train)} val={len(val)} test={len(test)} excluded={len(excluded)} CNN={result['models']['cnn']['f1_macro']:.4f}", flush=True)
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise
    print('Results saved to', args.output, flush=True)

if __name__ == '__main__': main()
