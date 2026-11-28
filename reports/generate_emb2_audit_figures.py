"""Reproduce EMB-2 audit figures and a read-only checkpoint inventory."""
import collections
import csv
import itertools
import json
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'
FIGURES = ROOT / 'reports/figures'
FIGURES.mkdir(exist_ok=True)
ANGLES = (0, 15, 30, 45, 90, 180)
STRATEGIES = ('none', 'noise', 'scaling', 'rotation', 'noise_scaling', 'combined')

def read_rows(name):
    return json.loads((RESULTS / name / 'results.json').read_text())

def stats(rows, model, strategy, angle):
    by_subject = collections.defaultdict(list)
    for r in rows:
        if (r['model'], r['strategy'], r['angle_degrees']) == (model, strategy, angle):
            by_subject[r['subject']].append(r['f1_macro'])
    values = [statistics.mean(v) for v in by_subject.values()]
    assert len(values) > 1 and all(len(v) == 3 for v in by_subject.values())
    return statistics.mean(values), statistics.stdev(values)

baseline = read_rows('baselines_loso_30sujets_3graines')
pilot = read_rows('ablation_pilote_3sujets_3graines')
assert len(baseline) == 1080 and len(pilot) == 432
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.dpi': 300})
fig, ax = plt.subplots(figsize=(7.0, 4.1), constrained_layout=True)
for name, label in [('logistic', 'Logistic regression'), ('forest', 'Random forest')]:
    z = [stats(baseline, name, 'none', a) for a in ANGLES]
    ax.errorbar(ANGLES, [p[0] for p in z], yerr=[p[1] for p in z], marker='o', capsize=3, label=label)
ax.set(xlabel='Synthetic Z-axis rotation (degrees)', ylabel='Macro-F1 (subject mean ± SD)', ylim=(0, 1.02), xticks=ANGLES, title='Baselines: 30 subjects, 3 seeds')
ax.legend(frameon=False); ax.grid(alpha=.2); fig.savefig(FIGURES / 'emb2_baseline_rotation.png'); plt.close(fig)
fig, ax = plt.subplots(figsize=(7.0, 4.3), constrained_layout=True)
for name in STRATEGIES:
    z = [stats(pilot, 'cnn', name, a)[0] for a in ANGLES]
    ax.plot(ANGLES, z, marker='o', label=name.replace('_', ' + '))
ax.set(xlabel='Synthetic Z-axis rotation (degrees)', ylabel='Macro-F1 (mean across subjects)', ylim=(0, 1.02), xticks=ANGLES, title='Exploratory CNN pilot: 3 subjects; unequal budget')
ax.legend(frameon=False, ncol=2, fontsize=8); ax.grid(alpha=.2); fig.savefig(FIGURES / 'emb2_cnn_pilot_rotation.png'); plt.close(fig)

live = read_rows('loso_cnn_complet_budget_egal')
keys = [(r['subject'], r['seed'], r['strategy'], r['angle_degrees']) for r in live]
counts = collections.Counter(keys)
expected = set(itertools.product(range(1, 31), (11, 22, 33), STRATEGIES, ANGLES))
missing = expected - set(keys)
invalid = set(keys) - expected
snapshot = {'local_time': datetime.now(ZoneInfo('Africa/Casablanca')).isoformat(timespec='seconds'), 'source': 'experiments/results/loso_cnn_complet_budget_egal/results.json', 'expected': len(expected), 'rows': len(keys), 'unique_expected': len(set(keys) & expected), 'missing': len(missing), 'duplicate_rows': sum(v - 1 for v in counts.values()), 'unexpected': len(invalid), 'missing_by_seed': {str(seed): sum(k[1] == seed for k in missing) for seed in (11, 22, 33)}, 'completed_by_subject_seed': {f'{s}/{seed}': sum(k[0] == s and k[1] == seed for k in set(keys) & expected) for seed in (11,22,33) for s in range(1,31)}, 'summary_exists': (RESULTS / 'loso_cnn_complet_budget_egal/summary.json').exists(), 'csv_exists': (RESULTS / 'loso_cnn_complet_budget_egal/results.csv').exists()}
assert snapshot['unique_expected'] + snapshot['missing'] == 3240
(ROOT / 'reports/EMB2_audit_snapshot.json').write_text(json.dumps(snapshot, indent=2) + '\n')
print(json.dumps({k:v for k,v in snapshot.items() if k != 'completed_by_subject_seed'}, indent=2))
