"""Produce transparent dataset summaries and exploratory figures."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data_loader import LABELS, CHANNELS, load_dataset


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", type=Path, default=Path("../UCI HAR Dataset")); p.add_argument("--output", type=Path, default=Path("reports/exploration")); args = p.parse_args()
    data = load_dataset(args.data); args.output.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(data.y, minlength=6)
    flat = np.ascontiguousarray(data.x).reshape(len(data.x), -1)
    duplicates = len(flat) - len(np.unique(flat, axis=0))
    report = {"n_windows": len(data.x), "n_subjects": len(np.unique(data.subjects)), "n_activities": len(LABELS), "shape": list(data.x.shape), "sampling_hz": 50, "window_seconds": 2.56, "channels": CHANNELS, "missing_values": int(np.isnan(data.x).sum()), "exact_duplicate_windows": int(duplicates), "activity_counts": dict(zip(LABELS, counts.tolist())), "class_imbalance_max_min_ratio": float(counts.max()/counts.min())}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2))
    plt.figure(figsize=(9,4)); plt.bar(LABELS, counts); plt.xticks(rotation=30, ha="right"); plt.ylabel("Nombre de fenêtres"); plt.tight_layout(); plt.savefig(args.output/"distribution_activites.png", dpi=150); plt.close()
    fig, axes = plt.subplots(2, 1, figsize=(10,6), sharex=True)
    idx = np.flatnonzero(data.y == 0)[0]; t = np.arange(128)/50
    for axis in range(3):
        axes[0].plot(t, data.x[idx,:,axis], label="xyz"[axis]); axes[1].plot(t, data.x[idx,:,axis+3], label="xyz"[axis])
    axes[0].set_ylabel("Accélération (g)"); axes[1].set_ylabel("Gyroscope (rad/s)"); axes[1].set_xlabel("Temps (s)")
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(f"Marche — sujet {data.subjects[idx]}"); fig.tight_layout(); fig.savefig(args.output/"exemple_signaux.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
    for activity, ax in enumerate(axes.flat):
        sample = np.flatnonzero(data.y == activity)[0]
        for channel in range(3): ax.plot(t, data.x[sample, :, channel], label="xyz"[channel])
        ax.set_title(f"{LABELS[activity]} — sujet {data.subjects[sample]}"); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.supxlabel("Temps (s)"); fig.supylabel("Accélération totale (g)"); fig.tight_layout(); fig.savefig(args.output/"activites_signaux.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for subject, ax in zip(np.unique(data.subjects)[:3], axes):
        candidates = np.flatnonzero((data.subjects == subject) & (data.y == 0))
        if len(candidates):
            for channel in range(3): ax.plot(t, data.x[candidates[0], :, channel], label="xyz"[channel])
        ax.set_title(f"Marche — sujet {subject}"); ax.set_ylabel("g"); ax.grid(alpha=.2)
    axes[0].legend(); axes[-1].set_xlabel("Temps (s)"); fig.tight_layout(); fig.savefig(args.output/"sujets_signaux.png", dpi=150); plt.close(fig)
    print(json.dumps(report, indent=2))
if __name__ == "__main__": main()
