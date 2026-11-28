"""Check missing-evidence statuses without running training or Android benchmarks."""
import json
import math
from pathlib import Path

import numpy as np
import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/00_EMB2_Projet_Complet.ipynb'


def cell_source(marker):
    notebook = json.loads(NOTEBOOK.read_text())
    return next(''.join(cell['source']) for cell in notebook['cells']
                if cell['cell_type'] == 'code' and marker in ''.join(cell['source']))


@pytest.mark.parametrize('with_summary', [False, True])
def test_android_missing_files_is_not_tested(tmp_path, with_summary):
    folder = tmp_path / 'experiments/results/android_benchmark_device_1795822637738234'
    folder.mkdir(parents=True)
    if with_summary:
        (folder / 'summary.json').write_text(json.dumps({
            'model_format': 'int8', 'runs': [{'file': f'run-{i}.json'} for i in range(3)]
        }))
    namespace = {'ROOT': tmp_path, 'json': json, 'np': np, 'math': math,
                 'STATUTS': {}, 'PREUVES': {}}
    exec(cell_source("android_dir = ROOT /"), namespace)
    assert namespace['STATUTS']['H3.2'] == 'NOT TESTED'
    assert 'indisponibles' in namespace['PREUVES']['H3.2']


def test_h12_without_fair_analysis_does_not_promote_historical_results():
    namespace = {'analysis': None, 'STATUTS': {}, 'PREUVES': {},
                 'display': lambda _: None, 'Markdown': lambda x: x}
    exec(cell_source('def difference_non_nulle(r):'), namespace)
    assert namespace['STATUTS']['H1.2'] == 'NOT TESTED'
    assert 'historiques descriptifs' in namespace['PREUVES']['H1.2']
