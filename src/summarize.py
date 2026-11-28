"""Summarize completed results without treating seeds as independent subjects."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def mean_std(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else None}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["model"], row["strategy"], float(row["angle_degrees"]))
        groups[key].append(row)
    result = []
    for (model, strategy, angle), group in sorted(groups.items()):
        by_subject, by_seed = defaultdict(list), defaultdict(list)
        for row in group:
            by_subject[int(row["subject"])].append(float(row["f1_macro"]))
            by_seed[int(row["seed"])].append(float(row["f1_macro"]))
        subject_means = {k: statistics.mean(v) for k,v in by_subject.items()}
        seed_means = {k: statistics.mean(v) for k,v in by_seed.items()}
        summary = {"model": model, "strategy": strategy, "angle_degrees": angle, "n_subjects": len(by_subject), "n_seeds": len(by_seed), "subject_f1": {str(k):v for k,v in sorted(subject_means.items())}, "subject_mean_f1": mean_std(list(subject_means.values())), "seed_mean_f1": mean_std(list(seed_means.values())), "worst_subject": min(subject_means, key=subject_means.get), "best_subject": max(subject_means, key=subject_means.get)}
        for metric in ("accuracy", "precision_macro", "recall_macro"):
            if all(metric in row for row in group):
                values = defaultdict(list)
                for row in group:
                    values[int(row["subject"])].append(float(row[metric]))
                summary[f"subject_mean_{metric}"] = mean_std([statistics.mean(v) for v in values.values()])
        result.append(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("results", type=Path); args = parser.parse_args()
    with args.results.open(newline="") as f: rows = list(csv.DictReader(f))
    if not rows: parser.error("Aucun résultat à résumer")
    result = summarize(rows)
    target = args.results.with_name("summary.json")
    target.write_text(json.dumps(result, indent=2))
    print(f"Résumé écrit : {target}")
    for row in result:
        std = row["subject_mean_f1"]["std"]
        std_text = f"{std:.3f}" if std is not None else "n/a"
        print("{model:>8} {strategy:>14} {angle_degrees:>5.0f}° | F1 moyen par sujet {subject_mean_f1[mean]:.3f} ± {std} | n={n_subjects} sujets, {n_seeds} graines".format(**row, std=std_text))
if __name__ == "__main__": main()
