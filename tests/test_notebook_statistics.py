"""Check the notebook's subject-paired statistics without training models."""
import ast
import json
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel


def test_paired_statistics_and_exploratory_conclusion():
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/00_EMB2_Projet_Complet.ipynb').read_text())
    wanted = {'paired_summary', 'analyser_comparaisons', 'classer_effet', 'conclusion_exploratoire'}
    namespace = {'np': np, 'math': math, 't': t, 'ttest_rel': ttest_rel}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<notebook>', 'exec'), namespace)
    assert wanted <= namespace.keys()
    a, b = np.linspace(.3, .6, 30), np.linspace(.1, .25, 30)
    results = namespace['analyser_comparaisons']([(0, a, b), (1, b, a), (2, a, b)])
    reference = ttest_rel(a, b)
    interval = reference.confidence_interval()
    np.testing.assert_allclose(results[0][1:7], [np.mean(a-b), np.std(a-b, ddof=1), interval.low,
                               interval.high, reference.pvalue, min(1, 3 * reference.pvalue)])
    conclusion = namespace['conclusion_exploratoire']
    assert conclusion([results[0]], 1) == 'SUPPORTED'
    assert conclusion([results[1]], 1) == 'NOT SUPPORTED'
    assert conclusion(results[:2], 1) == 'INCONCLUSIVE'
    classifier = namespace['classer_effet']
    assert classifier((0, .1, .1, 0., .2, .04, .12), 1) == 'INCONCLUSIVE'
    assert classifier((0, .1, .1, .01, .2, .04, .12), 1) == 'SUPPORTED'
    assert classifier(None, 1) == 'NOT TESTED'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        degenerate = namespace['analyser_comparaisons']([(0, a, a)])
    assert math.isnan(degenerate[0][6])
    assert conclusion(degenerate, 1) == 'INCONCLUSIVE'
