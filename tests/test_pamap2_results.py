"""Validate the saved placement campaign without retraining models."""
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]


def test_placement_results_are_complete_and_match_confusion_matrices():
    folder = ROOT / 'experiments/results/pamap2_positions_20261128'
    config = json.loads((folder / 'config.json').read_text())
    rows = json.loads((folder / 'results.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    pairs = [(row['subject'], row['seed']) for row in rows]
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == {(subject, seed) for subject in summary['subjects'] for seed in config['seeds']}
    for row in rows:
        train, validation = set(row['train_subjects']), set(row['validation_subjects'])
        assert row['subject'] not in train | validation and not train & validation
        assert train | validation | {row['subject']} == set(summary['subjects'])
        for positions in row['scores'].values():
            for metrics in positions.values():
                matrix = metrics['confusion_matrix']
                assert len(matrix) == 6 and all(len(line) == 6 for line in matrix)
                assert sum(map(sum, matrix)) == row['n_test']
                values = []
                for i in range(6):
                    denominator = sum(matrix[i]) + sum(line[i] for line in matrix)
                    values.append(2 * matrix[i][i] / denominator if denominator else 0)
                assert math.isclose(metrics['f1_macro'], statistics.mean(values), abs_tol=1e-12)
    for model, positions in summary['models'].items():
        for position, saved in positions.items():
            subject_scores = [statistics.mean(row['scores'][model][position]['f1_macro']
                                             for row in rows if row['subject'] == subject)
                              for subject in summary['subjects']]
            assert math.isclose(saved['mean'], statistics.mean(subject_scores), abs_tol=1e-12)
            assert math.isclose(saved['std'], statistics.stdev(subject_scores), abs_tol=1e-12)
