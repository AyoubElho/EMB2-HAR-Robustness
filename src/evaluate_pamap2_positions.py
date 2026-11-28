"""Evaluate subject-independent transfer between PAMAP2 IMU positions."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import statistics

import numpy as np

from .evaluation import calculate_metrics
from .models import extract_features, make_baseline
from .preprocessing import ChannelStandardizer, subject_split
from .run_experiment import train_cnn, training_windows


ACTIVITIES = (1, 2, 3, 4, 12, 13)
POSITIONS = ('hand', 'chest', 'ankle')
SEEDS = (11, 22, 33)
SOURCE_FILES = ('evaluate_pamap2_positions.py', 'augmentation.py', 'evaluation.py',
                'models.py', 'preprocessing.py', 'run_experiment.py')


def windows(samples):
    """Keep aligned windows valid at all positions, without crossing activity or time gaps."""
    x, labels = [], []
    for start in range(0, len(samples) - 127, 64):
        frame = samples[start:start + 128]
        label = frame[0, 1]
        dt = np.diff(frame[:, 0])
        if (label not in ACTIVITIES or not np.all(frame[:, 1] == label)
                or not np.isfinite(frame).all() or np.any(dt <= 0) or np.any(dt > .03)):
            continue
        x.append(frame[:, 2:].reshape(128, 3, 6).transpose(1, 0, 2))
        labels.append(ACTIVITIES.index(label))
    return (np.asarray(x, dtype=np.float32).reshape(-1, 3, 128, 6),
            np.asarray(labels, dtype=np.int64))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='PAMAP2 Protocol directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    files = sorted(args.data.glob('subject*.dat'))
    if not files:
        parser.error('Aucun fichier subject*.dat dans le dossier Protocol.')
    columns = [0, 1] + [i for start in (3, 20, 37) for i in (*range(start + 1, start + 4), *range(start + 7, start + 10))]
    config = {'data_sha256': {p.name: digest(p) for p in files},
              'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in SOURCE_FILES},
              'protocol_sha256': digest(Path('reports/protocole_positions_pamap2.md')),
              'seeds': SEEDS, 'epochs': 5, 'batch_size': 128,
              'python': platform.python_version(),
              'versions': {name: metadata.version(name) for name in ('numpy', 'scikit-learn', 'tensorflow-cpu')}}
    # Compare JSON-normalized values to allow safe resume after interruption.
    config = json.loads(json.dumps(config))
    if args.resume:
        if not (args.output / 'config.json').is_file() or json.loads((args.output / 'config.json').read_text()) != config:
            parser.error('Reprise refusée : données, sources, protocole ou environnement différents.')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'config.json', config)

    all_x, all_y, all_subjects, excluded = [], [], [], {}
    for path in files:
        subject = int(path.stem.removeprefix('subject'))
        samples = np.loadtxt(path, usecols=columns)
        x, y = windows(samples)
        counts = np.bincount(y, minlength=6).tolist()
        if not all(counts):
            excluded[str(subject)] = counts
            print(f'Exclusion sujet {subject} : fenêtres par classe {counts}', flush=True)
            continue
        all_x.append(x); all_y.append(y); all_subjects.append(np.full(len(y), subject))
        print(f'Sujet {subject} : {len(y)} fenêtres alignées ; classes {counts}', flush=True)
    if len(all_x) < 3:
        raise ValueError('Au moins trois sujets avec six classes sont nécessaires.')
    x = np.concatenate(all_x); y = np.concatenate(all_y); subjects = np.concatenate(all_subjects)
    del all_x, all_y, all_subjects
    result_path = args.output / 'results.json'
    rows = json.loads(result_path.read_text()) if args.resume and result_path.exists() else []
    for seed in SEEDS:
        for subject in np.unique(subjects):
            if any(r['subject'] == int(subject) and r['seed'] == seed for r in rows):
                continue
            train, val, test = subject_split(subjects, subject, seed)
            scaler = ChannelStandardizer.fit(x[train, 1])
            x_val = scaler.transform(x[val, 1])
            test_x = [scaler.transform(x[test, position]) for position in range(3)]
            model = make_baseline('logistic', seed)
            model.fit(extract_features(scaler.transform(x[train, 1])), y[train])
            predictions = {'logistic': [model.predict(extract_features(z)) for z in test_x]}
            for name, methods in (('cnn_none', ()), ('cnn_rotation', ('rotation',))):
                x_train = scaler.transform(training_windows(x[train, 1], methods, seed))
                cnn, _ = train_cnn(x_train, y[train], x_val, y[val], seed, 5, 128, fixed_epochs=True)
                predictions[name] = [np.argmax(cnn(z, training=False).numpy(), axis=1) for z in test_x]
            scores = {name: {position: calculate_metrics(y[test], pred) for position, pred in zip(POSITIONS, values)}
                      for name, values in predictions.items()}
            rows.append({'subject': int(subject), 'seed': seed, 'n_test': int(test.sum()),
                         'train_subjects': np.unique(subjects[train]).tolist(),
                         'validation_subjects': np.unique(subjects[val]).tolist(), 'scores': scores})
            write_json(result_path, rows)
            print(f'Sujet {subject}, graine {seed} terminé', flush=True)

    summary = {'subjects': np.unique(subjects).tolist(), 'excluded': excluded, 'models': {}}
    for model in ('logistic', 'cnn_none', 'cnn_rotation'):
        summary['models'][model] = {}
        for position in POSITIONS:
            per_subject = {int(s): statistics.mean(r['scores'][model][position]['f1_macro'] for r in rows if r['subject'] == s)
                           for s in np.unique(subjects)}
            chest = {int(s): statistics.mean(r['scores'][model]['chest']['f1_macro'] for r in rows if r['subject'] == s)
                     for s in np.unique(subjects)}
            values = list(per_subject.values())
            summary['models'][model][position] = {'mean': statistics.mean(values), 'std': statistics.stdev(values),
                'mean_delta_from_chest': statistics.mean(per_subject[s] - chest[s] for s in per_subject), 'subjects': per_subject}
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
