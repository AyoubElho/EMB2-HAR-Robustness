#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 NOUVEAU_DOSSIER [CHEMIN_UCI_HAR]" >&2
    exit 2
fi

output=$1
data=${2:-../UCI HAR Dataset}
python=${EMB2_PYTHON:-python}
if [[ ! -d "$data/train/Inertial Signals" || ! -d "$data/test/Inertial Signals" ]]; then
    echo "Données UCI-HAR introuvables : $data" >&2
    exit 1
fi

mkdir -- "$output"
mkdir -- "$output/source"
cp src/*.py requirements.txt requirements-lock.txt reproduce_results.sh "$output/source/"
"$python" -m pip freeze > "$output/source/environment.txt"

"$python" -m src.run_experiment --data "$data" --output "$output/rotations" \
    --models cnn --seeds 11 22 33 --strategies none noise scaling rotation noise_scaling combined \
    --angles 0 15 30 45 90 180 --epochs 5 --batch-size 128
"$python" -m src.summarize "$output/rotations/results.csv"
"$python" -m src.fair_experiment --data "$data" --output "$output/loso" \
    --protocol loso --seeds 11 22 33 --epochs 5 --batch-size 128
"$python" -m src.random_purged_experiment --data "$data" --output "$output/random" \
    --seeds 11 22 33 --epochs 5 --batch-size 128
"$python" -m src.analyze_fair --data "$data" --loso "$output/loso" \
    --random "$output/random" --output "$output/analysis"

echo "Résultats enregistrés dans $output"
