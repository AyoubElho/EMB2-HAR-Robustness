"""Verify orchestration without launching the expensive experiments."""
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_reproduction_uses_five_epochs_and_never_overwrites(tmp_path):
    data = tmp_path / 'UCI HAR Dataset'
    for split in ('train', 'test'):
        (data / split / 'Inertial Signals').mkdir(parents=True)
    log = tmp_path / 'calls'
    fake_python = tmp_path / 'fake python'
    fake_python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$EMB2_TEST_LOG"\n')
    fake_python.chmod(0o755)
    env = {**os.environ, 'EMB2_PYTHON': str(fake_python), 'EMB2_TEST_LOG': str(log)}
    output = tmp_path / 'new results'
    command = ['bash', str(ROOT / 'reproduce_results.sh'), str(output), str(data)]

    subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    calls = log.read_text().splitlines()
    assert len(calls) == 6
    assert [line.split()[1] for line in calls] == [
        'pip', 'src.run_experiment', 'src.summarize', 'src.fair_experiment',
        'src.random_purged_experiment', 'src.analyze_fair',
    ]
    assert all('--epochs 5' in calls[i] for i in (1, 3, 4))
    assert (output / 'source' / 'run_experiment.py').is_file()
    assert subprocess.run(command, cwd=ROOT, env=env, capture_output=True).returncode != 0
    assert log.read_text().splitlines() == calls
