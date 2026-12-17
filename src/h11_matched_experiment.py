from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from .analyze_fair import compare, summarize_subjects
from .data_loader import load_dataset
from .evaluation import calculate_metrics
from .fair_experiment import dataset_digest, write_json
from .models import extract_features, make_baseline
from .preprocessing import ChannelStandardizer, subject_split
from .random_purged_experiment import overlap_edges
from .run_experiment import train_cnn

DEFAULT_SEEDS = [77, 88, 99]
MODELS = ("logistic", "forest", "cnn")


def _sample_matched_by_class(
    pool_a: np.ndarray,
    pool_b: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    idx_a, idx_b, counts = [], [], []
    for c in range(6):
        a_c = pool_a[y[pool_a] == c]
        b_c = pool_b[y[pool_b] == c]
        k = min(len(a_c), len(b_c))
        if k == 0:
            raise ValueError(f"Empty class {c} during matched budget sampling")
        idx_a.append(rng.choice(a_c, size=k, replace=False))
        idx_b.append(rng.choice(b_c, size=k, replace=False))
        counts.append(int(k))
    out_a = np.sort(np.concatenate(idx_a))
    out_b = np.sort(np.concatenate(idx_b))
    return out_a, out_b, counts


def build_matched_indices(
    data,
    subject: int,
    seed: int,
    test_fraction: float = 0.33,
    edges: np.ndarray | None = None,
) -> dict:
    even_idx = np.arange(0, len(data.y), 2, dtype=np.int64)
    if edges is not None and len(edges) > 0:
        even_set = set(even_idx.tolist())
        cross = sum(1 for a, b in edges if int(a) in even_set and int(b) in even_set)
        if cross != 0:
            raise ValueError(f"even_idx contains {cross} overlap edges")

    subj_even = even_idx[data.subjects[even_idx] == subject]
    other_even = even_idx[data.subjects[even_idx] != subject]
    rem_s, test_idx = train_test_split(
        subj_even, test_size=test_fraction, random_state=seed, stratify=data.y[subj_even]
    )
    test_idx = np.sort(test_idx)

    tr_mask, va_mask, _ = subject_split(data.subjects, test_subject=subject, seed=seed)
    loso_train_pool = even_idx[tr_mask[even_idx]]
    loso_val_pool = even_idx[va_mask[even_idx]]

    rand_pool = np.sort(np.concatenate([other_even, rem_s]))
    rand_val_frac = len(loso_val_pool) / len(rand_pool)
    rand_train_pool, rand_val_pool = train_test_split(
        rand_pool, test_size=rand_val_frac, random_state=seed, stratify=data.y[rand_pool]
    )

    rng = np.random.default_rng(seed * 1000 + subject)
    loso_train, rand_train, train_counts = _sample_matched_by_class(
        loso_train_pool, rand_train_pool, data.y, rng
    )
    loso_val, rand_val, val_counts = _sample_matched_by_class(
        loso_val_pool, rand_val_pool, data.y, rng
    )

    # Strict invariants
    if set(loso_train) & set(loso_val) or set(loso_train) & set(test_idx) or set(loso_val) & set(test_idx):
        raise AssertionError("LOSO partitions overlap")
    if set(rand_train) & set(rand_val) or set(rand_train) & set(test_idx) or set(rand_val) & set(test_idx):
        raise AssertionError("Random partitions overlap")
    if subject in set(data.subjects[loso_train]) or subject in set(data.subjects[loso_val]):
        raise AssertionError("Subject leakage in LOSO")
    if not np.array_equal(np.bincount(data.y[loso_train], minlength=6), np.bincount(data.y[rand_train], minlength=6)):
        raise AssertionError("Train class counts differ")
    if not np.array_equal(np.bincount(data.y[loso_val], minlength=6), np.bincount(data.y[rand_val], minlength=6)):
        raise AssertionError("Val class counts differ")

    return {
        "loso": (loso_train, loso_val, test_idx),
        "random": (rand_train, rand_val, test_idx),
        "train_per_class": train_counts,
        "val_per_class": val_counts,
        "test_per_class": np.bincount(data.y[test_idx], minlength=6).tolist(),
        "subject_in_rand_train": int(np.sum(data.subjects[rand_train] == subject)),
        "subject_in_rand_val": int(np.sum(data.subjects[rand_val] == subject)),
    }


def _run_arm(data, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray, seed: int, epochs: int, batch_size: int) -> dict:
    scaler = ChannelStandardizer.fit(data.x[train_idx])
    x_tr = scaler.transform(data.x[train_idx])
    x_va = scaler.transform(data.x[val_idx])
    x_te = scaler.transform(data.x[test_idx])
    y_tr, y_va, y_te = data.y[train_idx], data.y[val_idx], data.y[test_idx]

    f_tr = extract_features(x_tr)
    f_te = extract_features(x_te)
    out = {}
    for name in ("logistic", "forest"):
        clf = make_baseline(name, seed)
        clf.fit(f_tr, y_tr)
        pred = clf.predict(f_te)
        m = calculate_metrics(y_te, pred)
        out[name] = {"f1_macro": m["f1_macro"], "accuracy": m["accuracy"]}

    cnn, _ = train_cnn(x_tr, y_tr, x_va, y_va, seed=seed, epochs=epochs, batch_size=batch_size, fixed_epochs=True)
    cnn_pred = np.argmax(cnn(x_te, training=False).numpy(), axis=1)
    m_cnn = calculate_metrics(y_te, cnn_pred)
    out["cnn"] = {"f1_macro": m_cnn["f1_macro"], "accuracy": m_cnn["accuracy"]}
    return out


def run_paired_fold(data, subject: int, seed: int, epochs: int, batch_size: int, edges: np.ndarray | None = None) -> dict:
    splits = build_matched_indices(data, subject, seed, edges=edges)
    loso_res = _run_arm(data, *splits["loso"], seed=seed, epochs=epochs, batch_size=batch_size)
    rand_res = _run_arm(data, *splits["random"], seed=seed, epochs=epochs, batch_size=batch_size)
    return {
        "subject": int(subject),
        "seed": int(seed),
        "n_train": int(len(splits["loso"][0])),
        "n_val": int(len(splits["loso"][1])),
        "n_test": int(len(splits["loso"][2])),
        "train_per_class": splits["train_per_class"],
        "val_per_class": splits["val_per_class"],
        "test_per_class": splits["test_per_class"],
        "subject_in_rand_train": splits["subject_in_rand_train"],
        "subject_in_rand_val": splits["subject_in_rand_val"],
        "loso": loso_res,
        "random": rand_res,
    }


def classify_contrast(c: dict, alpha: float = 0.05) -> str:
    p_b = c["p_bonferroni"]
    ci_lo, ci_hi = c["confidence_95_unadjusted"]
    d = c["mean_difference"]
    if p_b is not None and p_b < alpha:
        if d > 0 and ci_lo > 0:
            return "positive_significant"
        if d < 0 and ci_hi < 0:
            return "negative_significant"
    return "non_significant"


def decide_h11_status(model_contrasts: dict[str, dict]) -> dict:
    verdicts = {m: classify_contrast(c) for m, c in model_contrasts.items()}
    n_pos = sum(1 for v in verdicts.values() if v == "positive_significant")
    n_neg = sum(1 for v in verdicts.values() if v == "negative_significant")
    if n_pos == len(verdicts):
        status = "SUPPORTED"
    elif n_pos == 0:
        status = "NOT SUPPORTED"
    else:
        status = "PARTIALLY SUPPORTED"
    return {
        "status": status,
        "model_verdicts": verdicts,
        "n_positive_significant": n_pos,
        "n_negative_significant": n_neg,
        "note": "Non-significant results are never interpreted as evidence of equivalence.",
    }


def build_h11_plots(summary: dict, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    labels_fr = {"logistic": "Rég. logistique", "forest": "Random Forest", "cnn": "CNN 1D"}

    # 1. Grouped F1 comparison (LOSO vs Matched Non-Overlapping Random)
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(MODELS))
    w = 0.34
    loso_m = [summary["loso"][m]["mean"] for m in MODELS]
    loso_s = [summary["loso"][m]["std"] for m in MODELS]
    rand_m = [summary["random"][m]["mean"] for m in MODELS]
    rand_s = [summary["random"][m]["std"] for m in MODELS]

    ax.bar(x - w / 2, loso_m, w, yerr=loso_s, capsize=4, color="#334155", label="LOSO (sujet exclu)")
    ax.bar(x + w / 2, rand_m, w, yerr=rand_s, capsize=4, color="#311B92", label="Aléatoire sans chevauchement (budget & test égaux)")
    for xi, vl, sl, vr, sr in zip(x, loso_m, loso_s, rand_m, rand_s):
        ax.text(xi - w / 2, vl + sl + 0.018, f"{vl:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.text(xi + w / 2, vr + sr + 0.018, f"{vr:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_fr[m] for m in MODELS], fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1 macro (moy. ± ET sur n = 30 sujets)")
    ax.set_title("H1.1 à budget égal et test identique (graines 77, 88, 99 · 0 chevauchement)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(fig_dir / "h11_matched_f1_comparison.png", dpi=300, facecolor="#ffffff")
    fig.savefig(fig_dir / "h11_matched_f1_comparison.svg", facecolor="#ffffff")
    plt.close(fig)

    # 2. Forest plot of paired differences (Random - LOSO) with 95% CIs & Bonferroni p
    fig, ax = plt.subplots(figsize=(8.2, 3.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    y = np.arange(len(MODELS))[::-1]
    for yi, m in zip(y, MODELS):
        c = summary["random_minus_loso"][m]
        d = c["mean_difference"]
        lo, hi = c["confidence_95_unadjusted"]
        pb = c["p_bonferroni"]
        verdict = summary["decision"]["model_verdicts"][m]
        col = "#0d9488" if verdict == "positive_significant" else ("#b91c1c" if verdict == "negative_significant" else "#475569")
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="D", color=col, ecolor=col, elinewidth=2.4, capsize=5, markersize=7.5)
        ax.text(max(hi, 0.01) + 0.008, yi, f"{d:+.4f}  IC [{lo:+.4f}, {hi:+.4f}]  p_Bonf={pb:.2e}", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0f172a")

    ax.axvline(0.0, color="#0f172a", linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([labels_fr[m] for m in MODELS], fontsize=9.6, fontweight="bold")
    all_lo = min(summary["random_minus_loso"][m]["confidence_95_unadjusted"][0] for m in MODELS)
    all_hi = max(summary["random_minus_loso"][m]["confidence_95_unadjusted"][1] for m in MODELS)
    ax.set_xlim(min(-0.04, all_lo - 0.02), all_hi + 0.14)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("Différence appariée par sujet : ΔF1 = F1(Random) − F1(LOSO)")
    ax.set_title("H1.1 — Contrastes appariés (n = 30 sujets, IC 95 % et p Bonferroni)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(fig_dir / "h11_matched_contrasts_forest.png", dpi=300, facecolor="#ffffff")
    fig.savefig(fig_dir / "h11_matched_contrasts_forest.svg", facecolor="#ffffff")
    plt.close(fig)


def summarize_h11(fold_records: list[dict], subjects: list[int], seeds: list[int]) -> dict:
    def subj_arr(arm: str, model: str) -> np.ndarray:
        vals = []
        for s in subjects:
            s_rows = [r for r in fold_records if r["subject"] == s]
            vals.append(float(np.mean([r[arm][model]["f1_macro"] for r in s_rows])))
        return np.asarray(vals, dtype=np.float64)

    loso_sum = {m: summarize_subjects(subj_arr("loso", m)) for m in MODELS}
    rand_sum = {m: summarize_subjects(subj_arr("random", m)) for m in MODELS}
    contrasts = {m: compare(subj_arr("random", m), subj_arr("loso", m), len(MODELS)) for m in MODELS}
    decision = decide_h11_status(contrasts)

    return {
        "n_subjects": len(subjects),
        "seeds": seeds,
        "n_folds": len(fold_records),
        "n_train_mean": float(np.mean([r["n_train"] for r in fold_records])),
        "n_val_mean": float(np.mean([r["n_val"] for r in fold_records])),
        "n_test_mean": float(np.mean([r["n_test"] for r in fold_records])),
        "subject_in_rand_train_mean": float(np.mean([r["subject_in_rand_train"] for r in fold_records])),
        "loso": loso_sum,
        "random": rand_sum,
        "random_minus_loso": contrasts,
        "decision": decision,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered H1.1 matched-budget non-overlapping campaign.")
    parser.add_argument("--data-root", type=Path, default=Path("../UCI HAR Dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/h11_matched_20261217"))
    parser.add_argument("--protocol-path", type=Path, default=Path("reports/protocole_h11_matched_20261217.md"))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data = load_dataset(args.data_root)
    edges = overlap_edges(data.x, data.subjects)
    subjects = sorted(args.subjects) if args.subjects else sorted(np.unique(data.subjects).tolist())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = args.output_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "protocol_path": str(args.protocol_path),
        "protocol_sha256": hashlib.sha256(args.protocol_path.read_bytes()).hexdigest() if args.protocol_path.exists() else None,
        "dataset_sha256": dataset_digest(data),
        "seeds": [int(s) for s in args.seeds],
        "subjects": [int(s) for s in subjects],
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "models": list(MODELS),
        "non_overlapping_base_windows": int(len(np.arange(0, len(data.y), 2))),
        "test_fraction_per_subject": 0.33,
    }
    write_json(args.output_dir / "config.json", config)

    records: list[dict] = []
    total = len(subjects) * len(args.seeds)
    done = 0
    for subj in subjects:
        for seed in args.seeds:
            f_path = folds_dir / f"subject_{subj:02d}_seed_{seed}.json"
            if args.resume and f_path.is_file():
                rec = json.loads(f_path.read_text())
            else:
                rec = run_paired_fold(data, subj, seed, args.epochs, args.batch_size, edges=edges)
                tmp = f_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, indent=2, sort_keys=True))
                tmp.replace(f_path)
            records.append(rec)
            done += 1
            if done % 10 == 0 or done == total:
                print(f"[{done}/{total}] subj={subj:02d} seed={seed} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    summary = summarize_h11(records, subjects, [int(s) for s in args.seeds])
    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    write_json(args.output_dir / "summary.json", summary)
    if len(subjects) >= 2:
        build_h11_plots(summary, args.output_dir / "figures")
    print(json.dumps(summary["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
