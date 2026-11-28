"""Make reproducible figures from experiment JSON and training histories."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=Path("reports/figures"))
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    rows = [row for directory in a.results for row in json.loads((directory / "results.json").read_text())]
    fig, ax = plt.subplots(figsize=(9, 5))
    groups = sorted({(r["model"], r["strategy"]) for r in rows})
    for model, strategy in groups:
        group = [r for r in rows if (r["model"], r["strategy"]) == (model, strategy)]
        angles = sorted({r["angle_degrees"] for r in group})
        means, deviations = [], []
        for angle in angles:
            selected = [r for r in group if r["angle_degrees"] == angle]
            scores = [np.mean([r["f1_macro"] for r in selected if r["subject"] == subject]) for subject in sorted({r["subject"] for r in selected})]
            means.append(float(np.mean(scores)))
            deviations.append(float(np.std(scores, ddof=1)) if len(scores) > 1 else 0)
        subjects = len({r["subject"] for r in group})
        ax.errorbar(angles, means, yerr=deviations, marker="o", capsize=2, label=f"{model} / {strategy} (n={subjects})")
    ax.set(xlabel="Rotation synthétique autour de Z (°)", ylabel="F1 macro moyen", ylim=(0, 1), title="Résultats disponibles — vérifier la couverture du protocole")
    ax.grid(alpha=.2); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(a.output / "robustesse.png", dpi=150); plt.close(fig)
    histories = sorted(history for directory in a.results for history in directory.glob("history_subject*.json"))
    if histories:
        hist = json.loads(histories[0].read_text()); fig, ax = plt.subplots(figsize=(7, 4))
        for key in ("loss", "val_loss"):
            if key in hist: ax.plot(range(1, len(hist[key]) + 1), hist[key], marker="o", label=key)
        ax.set(xlabel="Époque", ylabel="Perte", title=histories[0].stem); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(a.output / "apprentissage_exemple.png", dpi=150); plt.close(fig)
    selected = rows[0]; cm = np.asarray(selected["confusion_matrix"])
    fig, ax = plt.subplots(); im = ax.imshow(cm, cmap="Blues"); fig.colorbar(im, ax=ax)
    for (i,j), v in np.ndenumerate(cm): ax.text(j, i, str(v), ha="center", va="center")
    ax.set(xlabel="Classe prédite", ylabel="Classe réelle", title=f"{selected['model']} / sujet {selected['subject']} / {selected['angle_degrees']}°", xticks=range(6), yticks=range(6)); fig.tight_layout(); fig.savefig(a.output / "matrice_exemple.png", dpi=150); plt.close(fig)

if __name__ == "__main__": main()
